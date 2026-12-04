#!/usr/bin/env python3
# /// script
# dependencies = ["numpy"]
# requires-python = ">=3.10"
# ///
"""
lanzar_p2p.py — Lanzador Multi-Proceso para Red P2P Dinámica (Entrada/Salida Libre)
===================================================================================

Lanza N procesos locales en esta máquina que se conectan automáticamente entre sí
y con cualquier semilla remota (como tu PC principal o tu VM Arch). Cada máquina
puede entrar o salir en cualquier momento sin afectar a las demás.

Ejemplos:
  1) En tu PC principal (100.73.6.90) con 2 procesos (puede arrancar sola):
       uv run lanzar_p2p.py --procesos 2 --semillas 100.81.21.26:5001

  2) En tu VM de VMware (100.81.21.26) cuando quieras unirte o salir:
       ~/.local/bin/uv run lanzar_p2p.py --procesos 2 --semillas 100.73.6.90:5001

  3) Prueba local en esta PC (ej: lanzar 2 procesos y luego sumar otros 2 aparte):
       uv run lanzar_p2p.py --local 2 --puerto_base 5001 --epochs 1 --solo_n 4096
       uv run lanzar_p2p.py --local 2 --puerto_base 5003 --semillas 127.0.0.1:5001 --epochs 1 --solo_n 4096
"""

import os
import re
import sys
import time
import signal
import argparse
import threading
import subprocess


def detectar_ips_locales():
    """Obtiene IPv4 de Tailscale y de interfaces locales."""
    ips = []
    try:
        res = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=5, check=True)
        for line in res.stdout.splitlines():
            ip = line.strip()
            if ip and ip not in ips:
                ips.append(ip)
    except Exception:
        pass

    try:
        res = subprocess.run(["ip", "-4", "-o", "addr", "show"], capture_output=True, text=True, timeout=5, check=True)
        for match in re.finditer(r"inet\s+(\d+\.\d+\.\d+\.\d+)/", res.stdout):
            ip = match.group(1)
            if ip != "127.0.0.1" and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    return ips


def parsear_cluster(cluster_str, puerto_base=5001):
    """Compatibilidad con formato IP1:N1,IP2:N2 -> devuelve dict {ip: cantidad} y primera IP como semilla."""
    mapa = {}
    for item in cluster_str.split(","):
        item = item.strip()
        if not item:
            continue
        ip, n_str = item.rsplit(":", 1)
        mapa[ip.strip()] = int(n_str.strip())
    return mapa


def _reenviar_salida(stream, lock):
    try:
        for linea in iter(stream.readline, ""):
            with lock:
                sys.stdout.write(linea)
                sys.stdout.flush()
    finally:
        stream.close()


def main():
    parser = argparse.ArgumentParser(
        description="Lanza múltiples procesos P2P dinámicos en esta máquina",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--procesos", type=int, default=None, help="Cantidad de procesos locales a lanzar (ej: 2)")
    parser.add_argument("--semillas", type=str, default="", help="Peers semilla separados por coma (ej: 100.73.6.90:5001)")
    parser.add_argument("--local", type=int, default=None, help="Atajo para probar N procesos en 127.0.0.1")
    parser.add_argument("--mi_ip", type=str, default=None, help="IP a anunciar (por defecto detecta Tailscale)")
    parser.add_argument("--puerto_base", type=int, default=5001, help="Primer puerto local (default: 5001)")
    parser.add_argument("--cluster", type=str, default=None, help="Opcional: IP1:N1,IP2:N2 (equivale a --procesos + --semillas)")

    parser.add_argument("--epochs", type=int, default=3, help="Épocas (0 = continuo hasta Ctrl+C)")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--intervalo_gossip", type=float, default=0.5)
    parser.add_argument("--umbral_catchup", type=int, default=25)
    parser.add_argument("--solo_n", type=int, default=None)
    parser.add_argument("--cargar_pesos", type=str, default=None)
    parser.add_argument("--guardar_pesos", type=str, default="modelo_pesos.npz")
    parser.add_argument("--regroup", nargs="?", const="AUTO", default=None, metavar="IP:PUERTO",
                        help="Detiene y reagrupa el enjambre eligiendo el mejor resultado (default: nodo local :5001)")
    parser.add_argument("--mostrar_comandos", action="store_true")

    args = parser.parse_args()

    if args.regroup is not None:
        from nodo_p2p import solicitar_regroup
        if args.regroup == "AUTO":
            ip_target = args.mi_ip or (detectar_ips_locales()[0] if detectar_ips_locales() else "127.0.0.1")
            destino = f"{ip_target}:{args.puerto_base}"
        else:
            destino = args.regroup
        solicitar_regroup(destino)
        return

    semillas_lista = [s.strip() for s in args.semillas.split(",") if s.strip()] if args.semillas else []

    if args.local is not None:
        mi_ip = "127.0.0.1"
        num_procesos = args.local
    elif args.cluster:
        mapa = parsear_cluster(args.cluster, args.puerto_base)
        ips_locales = detectar_ips_locales()
        if args.mi_ip:
            mi_ip = args.mi_ip
        else:
            coincidencias = [ip for ip in ips_locales if ip in mapa]
            if not coincidencias:
                print(f"[ERROR] Ninguna IP local ({ips_locales}) está en --cluster ({list(mapa.keys())}).")
                sys.exit(1)
            mi_ip = coincidencias[0]
        num_procesos = mapa[mi_ip]
        for ip_remota in mapa:
            if ip_remota != mi_ip:
                semillas_lista.append(f"{ip_remota}:{args.puerto_base}")
    elif args.procesos is not None:
        num_procesos = args.procesos
        if args.mi_ip:
            mi_ip = args.mi_ip
        else:
            ips = detectar_ips_locales()
            if not ips:
                print("[ERROR] No se detectó IP local/Tailscale. Pasa --mi_ip.")
                sys.exit(1)
            mi_ip = ips[0]
    else:
        parser.error("Debes indicar --procesos N, --local N o --cluster IP1:N1,IP2:N2")

    puertos_locales = [args.puerto_base + i for i in range(num_procesos)]
    script_nodo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nodo_p2p.py")

    print("=" * 68)
    print(f"  LANZADOR P2P DINÁMICO — Máquina: {mi_ip} ({num_procesos} procesos)")
    print(f"  Puertos locales: {puertos_locales}")
    print(f"  Semillas externas: {semillas_lista if semillas_lista else '[ninguna — escucha libre]'}")
    print("=" * 68)

    comandos = []
    for idx, puerto in enumerate(puertos_locales):
        # Cada proceso local conoce al primer proceso local + semillas externas
        semillas_nodo = list(semillas_lista)
        if idx > 0:
            semillas_nodo.insert(0, f"{mi_ip}:{args.puerto_base}")
        # Solo el primer proceso local escribe el archivo final de pesos para evitar escrituras redundantes
        guardar_esta = args.guardar_pesos if idx == 0 else ""

        cmd = [
            sys.executable,
            "-u",
            script_nodo,
            "--host", mi_ip,
            "--port", str(puerto),
            "--semillas", ",".join(dict.fromkeys(semillas_nodo)),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--alpha", str(args.alpha),
            "--intervalo_gossip", str(args.intervalo_gossip),
            "--umbral_catchup", str(args.umbral_catchup),
            "--guardar_pesos", guardar_esta,
        ]
        if args.solo_n is not None:
            cmd.extend(["--solo_n", str(args.solo_n)])
        if args.cargar_pesos:
            cmd.extend(["--cargar_pesos", args.cargar_pesos])
        comandos.append((puerto, cmd))

    if args.mostrar_comandos:
        for puerto, cmd in comandos:
            print(f"\n# {mi_ip}:{puerto}\n" + " ".join(cmd))
        return

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    procesos = []
    hilos_log = []
    print_lock = threading.Lock()

    def terminar_hijos(signum=None, frame=None):
        with print_lock:
            print("\n[LANZADOR] Enviando salida limpia (BYE) a todos los procesos locales...")
        for _, proc in procesos:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, terminar_hijos)
    signal.signal(signal.SIGTERM, terminar_hijos)

    try:
        for puerto, cmd in comandos:
            with print_lock:
                print(f"[LANZADOR] Levantando nodo {mi_ip}:{puerto}...")
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            procesos.append((puerto, proc))
            hilo = threading.Thread(target=_reenviar_salida, args=(proc.stdout, print_lock), daemon=True)
            hilo.start()
            hilos_log.append(hilo)

        fallos = 0
        while procesos:
            restantes = []
            for puerto, proc in procesos:
                ret = proc.poll()
                if ret is None:
                    restantes.append((puerto, proc))
                elif ret != 0:
                    with print_lock:
                        print(f"[LANZADOR] ✗ Nodo :{puerto} salió con código {ret}")
                    fallos += 1
                else:
                    with print_lock:
                        print(f"[LANZADOR] ✓ Nodo :{puerto} salió limpiamente.")
            procesos = restantes
            if procesos:
                time.sleep(0.2)

        for hilo in hilos_log:
            hilo.join(timeout=2.0)

        if fallos:
            sys.exit(1)
    finally:
        for _, proc in procesos:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    main()
