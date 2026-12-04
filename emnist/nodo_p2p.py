#!/usr/bin/env python3
# /// script
# dependencies = ["numpy"]
# requires-python = ">=3.10"
# ///
"""
nodo_p2p.py — Red P2P Dinámica con Gossip Asíncrono sobre Tailscale
====================================================================

Permite que cualquier nodo (en tu PC o en la VM) ENTRE, SALGA o VUELVA A ENTRAR
en cualquier momento sin detener ni bloquear al resto de la red:

  1. Descubrimiento P2P (PEX): Solo pasas 1 o más `--semillas` (peers conocidos).
     Al conectar con cualquier nodo activo, intercambian listas de peers y
     descubren automáticamente al resto del enjambre.
  2. Entrenamiento sin bloqueos: El bucle principal nunca se queda esperando por
     sockets. Un hilo Gossip en segundo plano sincroniza pesos con peers vivos.
  3. Catch-up automático al entrar tarde: Si un nodo arranca desde cero y entra
     a una red que ya lleva ventaja entrenando, adopta los pesos del enjambre
     sin contaminar el modelo ya aprendido.
  4. Tolerante a desconexiones: Si una máquina sale (Ctrl+C envía BYE, o caída
     abrupta por timeout de 2s), los demás nodos la descartan sin colgarse y
     siguen entrenando normalmente.

Ejemplos:
  # Nodo semilla en tu PC (puede arrancar completamente solo):
  uv run nodo_p2p.py --host 100.73.6.90 --port 5001

  # Otro nodo que se une después (en tu PC o en la VM):
  uv run nodo_p2p.py --host 100.81.21.26 --port 5001 --semillas 100.73.6.90:5001
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
import json
import random
import signal
import socket
import struct
import argparse
import tempfile
import threading
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

try:
    from emnistSecuencial import (
        init_params, forward_prop, backward_prop, update_params
    )
    from distribuidor import pack_tensors, unpack_tensors, SHAPES
except ImportError as e:
    print(f"[ERROR] No se pudo importar desde emnistSecuencial.py o distribuidor.py: {e}")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
# PROTOCOLO BINARIO + JSON SOBRE TCP
# ══════════════════════════════════════════════════════════════════════════════
# Frame:
#   [ 4 bytes uint32: len(meta_json) ]
#   [ meta_json UTF-8                ]  {"tipo": ..., "de": ..., "gen": ..., "peers": [...], "bytes": ...}
#   [ meta["bytes"] bytes float32    ]  (solo si bytes > 0)

HEADER_FMT = ">I"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
EXPECTED_FLOATS = int(sum(np.prod(s) for s in SHAPES))
EXPECTED_BYTES = EXPECTED_FLOATS * 4


def _configurar_socket(sock, timeout=2.5):
    try:
        sock.settimeout(timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


def _recv_exacto(sock, n):
    chunks = []
    recibido = 0
    while recibido < n:
        chunk = sock.recv(min(65536, n - recibido))
        if not chunk:
            return None
        chunks.append(chunk)
        recibido += len(chunk)
    return b"".join(chunks)


def enviar_frame(sock, meta, payload_bytes=b""):
    meta["bytes"] = len(payload_bytes)
    meta_raw = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack(HEADER_FMT, len(meta_raw)) + meta_raw + payload_bytes)


def recibir_frame(sock):
    len_buf = _recv_exacto(sock, HEADER_SIZE)
    if len_buf is None:
        return None
    meta_len = struct.unpack(HEADER_FMT, len_buf)[0]
    if meta_len > 1_048_576:
        raise ValueError(f"Metadata demasiado grande: {meta_len}")
    meta_raw = _recv_exacto(sock, meta_len)
    if meta_raw is None:
        return None
    meta = json.loads(meta_raw.decode("utf-8"))
    n_bytes = int(meta.get("bytes", 0))
    payload = b""
    if n_bytes > 0:
        if n_bytes != EXPECTED_BYTES:
            raise ValueError(f"Payload inesperado: {n_bytes} bytes (esperados {EXPECTED_BYTES})")
        payload = _recv_exacto(sock, n_bytes)
        if payload is None:
            return None
    return meta, payload


# ══════════════════════════════════════════════════════════════════════════════
# ESTADO COMPARTIDO DEL NODO + TABLA DINÁMICA DE PEERS (PEX)
# ══════════════════════════════════════════════════════════════════════════════

class EstadoP2P:
    """
    Mantiene los pesos del modelo, la generación actual y la lista viva de peers.
    Tanto el hilo de entrenamiento como el hilo Gossip/Servidor operan aquí de forma segura.
    """

    def __init__(self, mi_addr, params_iniciales, semillas, umbral_catchup=25):
        self.mi_addr = mi_addr
        self.semillas = [s for s in semillas if s and s != mi_addr]
        self.umbral_catchup = umbral_catchup

        self.lock = threading.Lock()
        self.pesos_1d = pack_tensors(params_iniciales)
        self.generacion = 0
        self.catchup_seq = 0
        self.pausado = False
        self.detener_por_regroup = False
        self.mejor_acc = -1.0
        self.mejor_pesos_1d = None

        # { "ip:port": {"estado": "desconocido"|"activo"|"caido", "fallos": int, "ultimo_visto": float, "es_semilla": bool} }
        self.peers = {}
        for s in self.semillas:
            self.peers[s] = {
                "estado": "desconocido",
                "fallos": 0,
                "ultimo_visto": 0.0,
                "es_semilla": True,
            }

    def registrar_eval(self, acc, pesos_1d):
        with self.lock:
            if acc > self.mejor_acc:
                self.mejor_acc = acc
                self.mejor_pesos_1d = pesos_1d.copy()

    def aplicar_regroup_commit(self, pesos_ganador_bytes, detener=True):
        pesos = np.frombuffer(pesos_ganador_bytes, dtype=np.float32).copy()
        with self.lock:
            self.pesos_1d = pesos
            self.catchup_seq += 1
            self.pausado = detener
            self.detener_por_regroup = detener

    def snapshot_para_batch(self):
        with self.lock:
            return self.pesos_1d.copy(), self.catchup_seq, self.pausado, self.detener_por_regroup

    def aplicar_gradiente_local(self, delta_1d, catchup_seq_inicio):
        """Suma el paso de gradiente local salvo que acabemos de hacer catch-up desde un peer."""
        with self.lock:
            if self.catchup_seq == catchup_seq_inicio and not self.pausado:
                self.pesos_1d = (self.pesos_1d + delta_1d).astype(np.float32)
                self.generacion += 1
            return self.generacion

    def snapshot_para_gossip(self):
        ahora = time.monotonic()
        with self.lock:
            vivos = [
                addr for addr, info in self.peers.items()
                if info["estado"] == "activo" and (ahora - info["ultimo_visto"] < 15.0)
            ]
            return self.generacion, self.pesos_1d.tobytes(), vivos

    def registrar_peers_descubiertos(self, lista_peers):
        with self.lock:
            for addr in lista_peers:
                if not addr or addr == self.mi_addr or ":" not in addr:
                    continue
                if addr not in self.peers:
                    self.peers[addr] = {
                        "estado": "desconocido",
                        "fallos": 0,
                        "ultimo_visto": 0.0,
                        "es_semilla": False,
                    }

    def marcar_activo(self, addr):
        if not addr or addr == self.mi_addr:
            return
        with self.lock:
            era_activo = self.peers.get(addr, {}).get("estado") == "activo"
            es_sem = self.peers.get(addr, {}).get("es_semilla", addr in self.semillas)
            self.peers[addr] = {
                "estado": "activo",
                "fallos": 0,
                "ultimo_visto": time.monotonic(),
                "es_semilla": es_sem,
            }
            activos = sum(1 for v in self.peers.values() if v["estado"] == "activo")
        if not era_activo:
            print(f"[P2P {self.mi_addr}] + Peer conectado: {addr} (activos: {activos})")

    def marcar_fallo(self, addr, motivo="sin respuesta"):
        if not addr:
            return
        imprimir_baja = False
        activos = 0
        with self.lock:
            info = self.peers.get(addr)
            if not info:
                return
            info["fallos"] += 1
            if info["estado"] == "activo" and (motivo == "bye" or info["fallos"] >= 2):
                imprimir_baja = True
                info["estado"] = "caido"
                info["ultimo_intento"] = time.monotonic()
            if (motivo == "bye" and not info["es_semilla"]) or (not info["es_semilla"] and info["fallos"] >= 3):
                del self.peers[addr]
            activos = sum(1 for v in self.peers.values() if v["estado"] == "activo")
        if imprimir_baja:
            print(f"[P2P {self.mi_addr}] - Peer salió ({motivo}): {addr} (activos: {activos})")

    def elegir_peer_gossip(self):
        """
        Elige 1 peer activo al azar para promediar pesos, y ocasionalmente
        reintenta peers desconocidos/semillas por si acaba de entrar una máquina nueva.
        """
        ahora = time.monotonic()
        with self.lock:
            activos = [a for a, info in self.peers.items() if info["estado"] == "activo"]
            candidatos_descubrir = [
                a for a, info in self.peers.items()
                if info["estado"] != "activo" and (ahora - info.get("ultimo_intento", 0.0) >= 3.0)
            ]
            elegido_gossip = random.choice(activos) if activos else None
            elegido_descubrir = random.choice(candidatos_descubrir) if candidatos_descubrir else None
            if elegido_descubrir:
                self.peers[elegido_descubrir]["ultimo_intento"] = ahora
        return elegido_gossip, elegido_descubrir

    def listar_activos(self):
        with self.lock:
            return [a for a, info in self.peers.items() if info["estado"] == "activo"]

    def fusionar_gossip(self, peer_addr, peer_gen, pesos_peer_bytes):
        """
        Mezcla pesos con un peer:
          - Si el peer lleva mucha ventaja, hacemos catch-up adoptando sus pesos.
          - Si nosotros llevamos mucha ventaja, ignoramos sus pesos viejos para no degradar el modelo.
          - Si ambos estamos en rango similar, promediamos 50/50 (Gossip).
        """
        pesos_peer = np.frombuffer(pesos_peer_bytes, dtype=np.float32).copy()
        accion = None
        gen_antes = 0
        with self.lock:
            gen_antes = self.generacion
            if (self.generacion == 0 and peer_gen > 0) or (peer_gen > self.generacion + self.umbral_catchup):
                self.pesos_1d = pesos_peer
                self.generacion = peer_gen
                self.catchup_seq += 1
                accion = "catchup"
            elif (peer_gen == 0 and self.generacion > 0) or (self.generacion > peer_gen + self.umbral_catchup):
                accion = "ignorado_peer_atrasado"
            else:
                self.pesos_1d = (0.5 * self.pesos_1d + 0.5 * pesos_peer).astype(np.float32)
                self.generacion = max(self.generacion, peer_gen) + 1
                accion = "promedio"

        if accion == "catchup":
            print(f"[P2P {self.mi_addr}] ↑ Catch-up desde {peer_addr} (gen {gen_antes} → {peer_gen})")


# ══════════════════════════════════════════════════════════════════════════════
# SERVIDOR TCP + CLIENTE GOSSIP EN SEGUNDO PLANO
# ══════════════════════════════════════════════════════════════════════════════

class RedGossip:
    """Gestiona conexiones entrantes (servidor), Gossip/PEX y Stop & Regroup."""

    def __init__(self, estado, puerto, intervalo_gossip=0.5, X_test=None, Y_test=None):
        self.estado = estado
        self.puerto = puerto
        self.intervalo_gossip = intervalo_gossip
        self.X_test = X_test
        self.Y_test = Y_test
        self._srv_sock = None
        self._activo = False
        self._hilos = []

    def iniciar(self):
        self._srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv_sock.bind(("0.0.0.0", self.puerto))
        self._srv_sock.listen(16)
        self._srv_sock.settimeout(1.0)
        self._activo = True

        h_srv = threading.Thread(target=self._bucle_servidor, daemon=True)
        h_gossip = threading.Thread(target=self._bucle_gossip, daemon=True)
        h_srv.start()
        h_gossip.start()
        self._hilos = [h_srv, h_gossip]
        print(
            f"[P2P {self.estado.mi_addr}] Escuchando en 0.0.0.0:{self.puerto} | "
            f"Semillas: {self.estado.semillas if self.estado.semillas else '[ninguna — esperando conexiones]'}"
        )

    def _bucle_servidor(self):
        while self._activo:
            try:
                conn, _ = self._srv_sock.accept()
                _configurar_socket(conn, timeout=3.0)
                threading.Thread(target=self._atender_cliente, args=(conn,), daemon=True).start()
            except socket.timeout:
                continue
            except OSError:
                break

    def _atender_cliente(self, conn):
        try:
            res = recibir_frame(conn)
            if res is None:
                return
            meta, payload = res
            tipo = meta.get("tipo")
            peer_addr = meta.get("de")

            if tipo == "bye":
                self.estado.marcar_fallo(peer_addr, motivo="bye")
                return

            if tipo == "regroup_collect":
                with self.estado.lock:
                    self.estado.pausado = True
                    mi_gen = self.estado.generacion
                    pesos_bytes = self.estado.pesos_1d.tobytes()
                enviar_frame(
                    conn,
                    {"tipo": "regroup_collect_resp", "de": self.estado.mi_addr, "gen": mi_gen},
                    pesos_bytes,
                )
                return

            if tipo == "regroup_commit":
                self.estado.aplicar_regroup_commit(payload, detener=bool(meta.get("parar", True)))
                print(
                    f"[REGROUP {self.estado.mi_addr}] Consenso recibido: "
                    f"{meta.get('ganador')} (Test Acc: {meta.get('ganador_acc', 0.0):.4f})"
                )
                return

            if tipo == "regroup_trigger":
                _configurar_socket(conn, timeout=120.0)
                resumen = self.ejecutar_regroup(parar=bool(meta.get("parar", True)))
                enviar_frame(conn, {"tipo": "regroup_trigger_resp", "resumen": resumen})
                return

            if tipo == "gossip_req":
                # Registrar peer remitente y su lista de peers conocidos (PEX)
                self.estado.marcar_activo(peer_addr)
                self.estado.registrar_peers_descubiertos(meta.get("peers", []))

                # Capturar estado local ANTES de fusionar para dar respuesta simétrica
                mi_gen, mi_pesos_bytes, mis_peers = self.estado.snapshot_para_gossip()
                enviar_frame(
                    conn,
                    {
                        "tipo": "gossip_resp",
                        "de": self.estado.mi_addr,
                        "gen": mi_gen,
                        "peers": mis_peers,
                    },
                    mi_pesos_bytes,
                )
                if payload:
                    self.estado.fusionar_gossip(peer_addr, int(meta.get("gen", 0)), payload)
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _intercambiar_con(self, peer_addr):
        host, p_str = peer_addr.rsplit(":", 1)
        puerto = int(p_str)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            _configurar_socket(sock, timeout=2.0)
            sock.connect((host, puerto))
            mi_gen, mi_pesos_bytes, mis_peers = self.estado.snapshot_para_gossip()
            enviar_frame(
                sock,
                {
                    "tipo": "gossip_req",
                    "de": self.estado.mi_addr,
                    "gen": mi_gen,
                    "peers": mis_peers,
                },
                mi_pesos_bytes,
            )
            res = recibir_frame(sock)
            if res is None:
                self.estado.marcar_fallo(peer_addr)
                return
            meta, payload = res
            if meta.get("tipo") == "gossip_resp":
                self.estado.marcar_activo(peer_addr)
                self.estado.registrar_peers_descubiertos(meta.get("peers", []))
                if payload:
                    self.estado.fusionar_gossip(peer_addr, int(meta.get("gen", 0)), payload)
        except OSError:
            self.estado.marcar_fallo(peer_addr)
        finally:
            try:
                sock.close()
            except OSError:
                pass

    def _bucle_gossip(self):
        while self._activo:
            if not self.estado.pausado:
                peer_activo, peer_nuevo = self.estado.elegir_peer_gossip()
                if peer_activo:
                    self._intercambiar_con(peer_activo)
                if peer_nuevo and peer_nuevo != peer_activo:
                    self._intercambiar_con(peer_nuevo)
            time.sleep(self.intervalo_gossip)

    def ejecutar_regroup(self, parar=True):
        """
        Stop & Regroup global:
          1. Pausa este nodo y recolecta los pesos actuales de todos los peers vivos.
          2. Evalúa en X_test cada nodo individual, el promedio (Consenso) y el mejor checkpoint.
          3. Elige el de mayor Test Accuracy, lo distribuye a todos y detiene el entrenamiento.
        """
        with self.estado.lock:
            self.estado.pausado = True
            mis_pesos = self.estado.pesos_1d.copy()
            mejor_chk = self.estado.mejor_pesos_1d.copy() if self.estado.mejor_pesos_1d is not None else None
            peers_vivos = [a for a, info in self.estado.peers.items() if info["estado"] == "activo"]

        recolectados = [(self.estado.mi_addr, mis_pesos)]
        for addr in peers_vivos:
            host, p_str = addr.rsplit(":", 1)
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    _configurar_socket(s, timeout=3.0)
                    s.connect((host, int(p_str)))
                    enviar_frame(s, {"tipo": "regroup_collect", "de": self.estado.mi_addr})
                    res = recibir_frame(s)
                    if res is not None and res[1]:
                        vec = np.frombuffer(res[1], dtype=np.float32).copy()
                        recolectados.append((addr, vec))
            except OSError:
                pass

        candidatos = []
        if len(recolectados) > 1:
            consenso = np.mean([w for _, w in recolectados], axis=0).astype(np.float32)
            candidatos.append(("Consenso (promedio)", consenso))
        candidatos.extend(recolectados)
        if mejor_chk is not None:
            candidatos.append(("Mejor checkpoint", mejor_chk))

        puntajes = []
        ganador_nombre, ganador_acc, ganador_pesos = candidatos[0][0], -1.0, candidatos[0][1]
        for nombre, w in candidatos:
            acc = evaluar_test(w, self.X_test, self.Y_test)
            puntajes.append({"nodo": nombre, "test_acc": round(acc, 4)})
            if acc > ganador_acc:
                ganador_nombre, ganador_acc, ganador_pesos = nombre, acc, w

        print(f"\n[REGROUP {self.estado.mi_addr}] Resultados ({len(recolectados)} nodos reunidos):")
        for item in puntajes:
            marca = " ← GANADOR" if item["nodo"] == ganador_nombre else ""
            print(f"    • {item['nodo']:22s} | Test Acc: {item['test_acc']:.4f}{marca}")

        ganador_bytes = ganador_pesos.tobytes()
        for addr in peers_vivos:
            host, p_str = addr.rsplit(":", 1)
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    _configurar_socket(s, timeout=3.0)
                    s.connect((host, int(p_str)))
                    enviar_frame(
                        s,
                        {
                            "tipo": "regroup_commit",
                            "de": self.estado.mi_addr,
                            "ganador": ganador_nombre,
                            "ganador_acc": float(ganador_acc),
                            "parar": parar,
                        },
                        ganador_bytes,
                    )
            except OSError:
                pass

        self.estado.aplicar_regroup_commit(ganador_bytes, detener=parar)
        return {
            "nodos_reunidos": len(recolectados),
            "ganador": ganador_nombre,
            "ganador_acc": round(ganador_acc, 4),
            "puntajes": puntajes,
        }

    def enviar_bye_y_detener(self):
        self._activo = False
        activos = self.estado.listar_activos()
        for addr in activos:
            try:
                host, p_str = addr.rsplit(":", 1)
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    _configurar_socket(s, timeout=0.8)
                    s.connect((host, int(p_str)))
                    enviar_frame(s, {"tipo": "bye", "de": self.estado.mi_addr})
            except OSError:
                pass
        if self._srv_sock:
            try:
                self._srv_sock.close()
            except OSError:
                pass


# ══════════════════════════════════════════════════════════════════════════════
# CARGA DEL DATASET EMNIST EN NUMPY PURO
# ══════════════════════════════════════════════════════════════════════════════

def _leer_idx_imagenes(ruta):
    with open(ruta, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Header IDX inválido ({magic}) en {ruta}")
        return np.fromfile(f, dtype=np.uint8).reshape(n, rows, cols)


def _leer_idx_etiquetas(ruta):
    with open(ruta, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Header IDX inválido ({magic}) en {ruta}")
        return np.fromfile(f, dtype=np.uint8).astype(np.int64)


def cargar_emnist_completo(solo_n=None):
    """Carga EMNIST Balanced completo para muestreo aleatorio por nodo."""
    ruta_datos = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    ruta_raw = os.path.join(ruta_datos, "EMNIST", "raw")
    archivos = {
        "tr_img": os.path.join(ruta_raw, "emnist-balanced-train-images-idx3-ubyte"),
        "tr_lbl": os.path.join(ruta_raw, "emnist-balanced-train-labels-idx1-ubyte"),
        "te_img": os.path.join(ruta_raw, "emnist-balanced-test-images-idx3-ubyte"),
        "te_lbl": os.path.join(ruta_raw, "emnist-balanced-test-labels-idx1-ubyte"),
    }

    if all(os.path.exists(p) for p in archivos.values()):
        tr_img = _leer_idx_imagenes(archivos["tr_img"])
        Y_train = _leer_idx_etiquetas(archivos["tr_lbl"])
        te_img = _leer_idx_imagenes(archivos["te_img"])
        Y_test = _leer_idx_etiquetas(archivos["te_lbl"])
    else:
        try:
            import torchvision
        except ImportError:
            print(f"[ERROR] No se encontraron archivos EMNIST en {ruta_raw}")
            sys.exit(1)
        os.makedirs(ruta_datos, exist_ok=True)
        train_raw = torchvision.datasets.EMNIST(root=ruta_datos, split="balanced", train=True, download=True)
        test_raw = torchvision.datasets.EMNIST(root=ruta_datos, split="balanced", train=False, download=True)
        tr_img = train_raw.data.numpy()
        Y_train = train_raw.targets.numpy()
        te_img = test_raw.data.numpy()
        Y_test = test_raw.targets.numpy()

    X_train = (tr_img.transpose(0, 2, 1)[:, np.newaxis, :, :] / 255.0).astype(np.float32)
    X_test = (te_img.transpose(0, 2, 1)[:, np.newaxis, :, :] / 255.0).astype(np.float32)

    if solo_n is not None:
        X_train = X_train[:solo_n]
        Y_train = Y_train[:solo_n]

    return X_train, Y_train, X_test, Y_test


def evaluar_test(pesos_1d, X_test, Y_test):
    """Calcula Test Accuracy dado un vector plano de pesos."""
    params = unpack_tensors(pesos_1d)
    preds = []
    for i in range(0, X_test.shape[0], 500):
        A2_test, _ = forward_prop(*params, X_test[i:i + 500])
        preds.append(np.argmax(A2_test, axis=0))
    return float(np.mean(np.concatenate(preds) == Y_test))


def guardar_pesos_atomico(ruta, pesos_1d):
    """Guarda pesos usando archivo temporal + os.replace para evitar corrupción entre procesos."""
    params = unpack_tensors(pesos_1d)
    directorio = os.path.dirname(os.path.abspath(ruta)) or "."
    fd, tmp_ruta = tempfile.mkstemp(prefix=".tmp_pesos_", suffix=".npz", dir=directorio)
    os.close(fd)
    try:
        np.savez_compressed(
            tmp_ruta,
            Wc1=params[0], bc1=params[1],
            W1=params[2], b1=params[3],
            W2=params[4], b2=params[5],
        )
        os.replace(tmp_ruta, ruta)
    except Exception:
        if os.path.exists(tmp_ruta):
            os.remove(tmp_ruta)
        raise


# ══════════════════════════════════════════════════════════════════════════════
# BUCLE PRINCIPAL DE ENTRENAMIENTO P2P LIBRE
# ══════════════════════════════════════════════════════════════════════════════

def entrenar_nodo(args):
    semillas = [s.strip() for s in args.semillas.split(",") if s.strip()] if args.semillas else []
    mi_addr = f"{args.host}:{args.port}"
    etiqueta = f"Nodo {mi_addr}"

    print("=" * 68)
    print(f"  NODO P2P DINÁMICO — {mi_addr}")
    print(f"  Semillas: {semillas if semillas else '[ninguna — nodo raíz]'}")
    print(
        f"  Épocas: {'continuo (Ctrl+C para salir)' if args.epochs == 0 else args.epochs} | "
        f"Batch: {args.batch_size} | Alpha: {args.alpha} | Gossip cada {args.intervalo_gossip}s"
    )
    print("=" * 68)

    X_train, Y_train, X_test, Y_test = cargar_emnist_completo(solo_n=args.solo_n)
    num_samples = X_train.shape[0]
    num_batches = max(1, num_samples // args.batch_size)
    print(f"[{etiqueta}] Dataset cargado: {num_samples} train | {X_test.shape[0]} test ({num_batches} batches/época)")

    if args.cargar_pesos and os.path.exists(args.cargar_pesos):
        print(f"[{etiqueta}] Cargando pesos desde '{args.cargar_pesos}'...")
        npz = np.load(args.cargar_pesos)
        params_init = tuple(npz[k].astype(np.float32).copy() for k in ("Wc1", "bc1", "W1", "b1", "W2", "b2"))
    else:
        params_init = init_params(num_classes=47)

    estado = EstadoP2P(
        mi_addr=mi_addr,
        params_iniciales=params_init,
        semillas=semillas,
        umbral_catchup=args.umbral_catchup,
    )
    red = RedGossip(estado, args.port, intervalo_gossip=args.intervalo_gossip, X_test=X_test, Y_test=Y_test)
    red.iniciar()

    def manejar_senal(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, manejar_senal)

    # Semilla aleatoria independiente por proceso/arranque para muestrear distinto orden
    rng = np.random.default_rng(int(time.time_ns()) ^ os.getpid())
    epoca = 0

    try:
        while (args.epochs == 0 or epoca < args.epochs) and not estado.detener_por_regroup:
            epoca += 1
            t_inicio = time.time()
            perm = rng.permutation(num_samples)
            X_shuffled = X_train[perm]
            Y_shuffled = Y_train[perm]

            loss_acum = 0.0
            acc_acum = 0.0
            lotes_hechos = 0

            for b in range(num_batches):
                while True:
                    pesos_snap, catchup_seq_snap, pausado, detener = estado.snapshot_para_batch()
                    if detener or not pausado:
                        break
                    time.sleep(0.05)
                if detener:
                    break

                inicio = b * args.batch_size
                fin = inicio + args.batch_size
                X_batch = X_shuffled[inicio:fin]
                Y_batch = Y_shuffled[inicio:fin]

                params_snap = unpack_tensors(pesos_snap)

                A2, cache = forward_prop(*params_snap, X_batch)
                preds = np.argmax(A2, axis=0)
                acc_local = float(np.mean(preds == Y_batch))
                loss_local = float(-np.mean(np.log(A2[Y_batch, np.arange(Y_batch.size)] + 1e-8)))

                grads = backward_prop(cache, params_snap[0], params_snap[2], params_snap[4], Y_batch)
                delta_1d = -args.alpha * pack_tensors(grads)
                gen_actual = estado.aplicar_gradiente_local(delta_1d, catchup_seq_snap)

                loss_acum += loss_local
                acc_acum += acc_local
                lotes_hechos += 1

                if (b + 1) % 50 == 0 or b == 0 or (b + 1) == num_batches:
                    peers_vivos = len(estado.listar_activos())
                    ep_txt = f"{epoca}" if args.epochs == 0 else f"{epoca}/{args.epochs}"
                    print(
                        f"  [{etiqueta}] Época {ep_txt} | Lote {b + 1:4d}/{num_batches} | "
                        f"Loss: {loss_local:.4f} | Acc: {acc_local:.3f} | "
                        f"Peers activos: {peers_vivos} | Gen: {gen_actual}"
                    )

            if estado.detener_por_regroup:
                break

            pesos_eval, _, _, _ = estado.snapshot_para_batch()
            test_acc = evaluar_test(pesos_eval, X_test, Y_test)
            estado.registrar_eval(test_acc, pesos_eval)
            t_fin = time.time() - t_inicio
            divisor = max(1, lotes_hechos)

            print(f"\n{'=' * 60}")
            print(f"  [{etiqueta}] ★ Fin Época {epoca} ({t_fin:.1f}s) | Peers activos: {len(estado.listar_activos())}")
            print(f"  Train Loss: {loss_acum / divisor:.4f} | Train Acc: {acc_acum / divisor:.4f}")
            print(f"  TEST  Acc : {test_acc:.4f}")
            print(f"{'=' * 60}\n")

            if args.guardar_pesos:
                guardar_pesos_atomico(args.guardar_pesos, pesos_eval)
                print(f"  [{etiqueta}] Pesos guardados en '{args.guardar_pesos}'\n")

        if estado.detener_por_regroup and args.guardar_pesos:
            pesos_final, _, _, _ = estado.snapshot_para_batch()
            guardar_pesos_atomico(args.guardar_pesos, pesos_final)
            print(f"[{etiqueta}] ✓ Modelo ganador de Stop & Regroup guardado en '{args.guardar_pesos}'.")

    except KeyboardInterrupt:
        print(f"\n[{etiqueta}] Saliendo limpiamente de la red P2P (enviando BYE)...")
        if args.guardar_pesos and estado.generacion > 0:
            pesos_final, _, _, _ = estado.snapshot_para_batch()
            guardar_pesos_atomico(args.guardar_pesos, pesos_final)
            print(f"[{etiqueta}] Progreso guardado en '{args.guardar_pesos}'.")
    finally:
        if not estado.detener_por_regroup:
            red.enviar_bye_y_detener()
        elif red._srv_sock:
            red._activo = False
            try:
                red._srv_sock.close()
            except OSError:
                pass
        print(f"[{etiqueta}] ✓ Desconectado.")


def solicitar_regroup(destino):
    """Envía la orden de Stop & Regroup a cualquier nodo activo del enjambre."""
    host, p_str = destino.rsplit(":", 1)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        _configurar_socket(s, timeout=120.0)
        s.connect((host, int(p_str)))
        enviar_frame(s, {"tipo": "regroup_trigger", "parar": True})
        res = recibir_frame(s)
        if res is None:
            raise RuntimeError("El nodo no respondió al comando de regroup.")
        resumen = res[0].get("resumen", {})
        print("\n" + "=" * 60)
        print(f"  ✓ STOP & REGROUP COMPLETADO ({resumen.get('nodos_reunidos', 1)} nodos)")
        for item in resumen.get("puntajes", []):
            marca = " ← GANADOR" if item["nodo"] == resumen.get("ganador") else ""
            print(f"    • {item['nodo']:22s} | Test Acc: {item['test_acc']:.4f}{marca}")
        print(f"  Modelo final ganador: {resumen.get('ganador')} ({resumen.get('ganador_acc'):.4f})")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Nodo P2P dinámico (entrada/salida libre) para EMNIST CNN sobre Tailscale",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument("--host", type=str, default="127.0.0.1", help="IP anunciada de este nodo (Tailscale o 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Puerto TCP de este nodo")
    parser.add_argument("--regroup", type=str, default=None, metavar="IP:PUERTO",
                        help="Ejecuta Stop & Regroup global contra el nodo indicado y guarda el mejor modelo")
    parser.add_argument("--semillas", "--peers", dest="semillas", type=str, default="",
                        help="Uno o más peers de entrada separados por coma (ej: 100.73.6.90:5001)")

    parser.add_argument("--epochs", type=int, default=3,
                        help="Épocas a entrenar (0 = infinito hasta Ctrl+C, default: 3)")
    parser.add_argument("--batch_size", type=int, default=128, help="Tamaño de mini-batch (default: 128)")
    parser.add_argument("--alpha", type=float, default=0.05, help="Learning rate (default: 0.05)")
    parser.add_argument("--intervalo_gossip", type=float, default=0.5,
                        help="Segundos entre rondas de Gossip con peers activos (default: 0.5)")
    parser.add_argument("--umbral_catchup", type=int, default=25,
                        help="Diferencia mínima de pasos para que un nodo recién llegado adopte los pesos del enjambre")

    parser.add_argument("--solo_n", type=int, default=None, help="Limitar muestras (pruebas rápidas)")
    parser.add_argument("--cargar_pesos", type=str, default=None, help="Cargar .npz inicial")
    parser.add_argument("--guardar_pesos", type=str, default="modelo_pesos.npz",
                        help="Ruta para guardar pesos al fin de época o al salir ('' para desactivar)")

    args = parser.parse_args()
    if args.regroup:
        solicitar_regroup(args.regroup)
        return
    if args.port is None:
        parser.error("Debes especificar --port o --regroup IP:PUERTO")
    entrenar_nodo(args)


if __name__ == "__main__":
    main()
