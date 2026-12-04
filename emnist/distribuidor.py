import multiprocessing as mp
import numpy as np

# Formas exactas de los 6 tensores de nuestra CNN: (Wc1, bc1, W1, b1, W2, b2)
SHAPES = [
    (8, 1, 3, 3),
    (8, 1),
    (128, 8 * 14 * 14),
    (128, 1),
    (47, 128),
    (47, 1)
]

def pack_tensors(tensors):
    """Aplana cualquier lista de tensores (pesos o gradientes) a un vector 1D continuo."""
    return np.concatenate([t.ravel() for t in tensors]).astype(np.float32)

def unpack_tensors(flat_vector):
    """Reconstruye las 6 matrices originales a partir del vector 1D plano."""
    tensors = []
    offset = 0
    for shape in SHAPES:
        size = int(np.prod(shape))
        tensors.append(flat_vector[offset:offset + size].reshape(shape))
        offset += size
    return tuple(tensors)


# --- FUNCIÓN TRABAJADORA PARA MULTIPROCESSING ---
def _worker_gradiente(args):
    """Ejecutada por cada proceso hijo: calcula Forward y Backward sobre un sub-lote."""
    from emnistSecuencial import forward_prop, backward_prop
    params, X_sub, Y_sub = args
    Wc1, bc1, W1, b1, W2, b2 = params

    A2, cache = forward_prop(Wc1, bc1, W1, b1, W2, b2, X_sub)
    grads = backward_prop(cache, Wc1, W1, W2, Y_sub)

    # Métricas locales del sub-lote
    preds = np.argmax(A2, axis=0)
    acc = float(np.mean(preds == Y_sub))
    loss = float(-np.mean(np.log(A2[Y_sub, np.arange(Y_sub.size)] + 1e-8)))

    return pack_tensors(grads), loss, acc


class GestorDistribucion:
    """
    Controlador unificado de paralelización.
    Cambiando 'modo' eliges entre:
      - 'secuencial'       : 1 solo proceso (original)
      - 'local_pool'       : Paralelización multi-proceso en CPU local (Data Parallelism)
      - 'cliente_servidor' : Simulación de Parameter Server con procesos aislados
      - 'p2p_gossip'       : Procesos independientes que promedian pesos por fragmentos (Chunks)
    """
    def __init__(self, modo="local_pool", num_workers=4, chunks_p2p=4):
        self.modo = modo
        self.num_workers = num_workers
        self.chunks_p2p = chunks_p2p
        self.pool = None

        if self.modo in ("local_pool", "cliente_servidor"):
            # Crear el pool de procesos una sola vez para no pagar el costo de creación en cada batch
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(processes=self.num_workers)
            print(f"[DISTRIBUIDOR] Iniciado en modo '{self.modo}' con {self.num_workers} procesos activos.")
        elif self.modo == "p2p_gossip":
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(processes=self.num_workers)
            print(f"[DISTRIBUIDOR] Iniciado en modo P2P Gossip ({self.num_workers} peers, {self.chunks_p2p} chunks).")
        else:
            print("[DISTRIBUIDOR] Iniciado en modo 'secuencial' (1 proceso).")

    def paso_entrenamiento(self, params, X_batch, Y_batch, alpha, forward_prop, backward_prop, update_params):
        """
        Ejecuta un paso de entrenamiento según la arquitectura elegida.
        Devuelve: (nuevos_params, loss_promedio, acc_promedio)
        """
        # 1. MODO SECUENCIAL CLÁSICO
        if self.modo == "secuencial" or len(X_batch) < self.num_workers:
            A2, cache = forward_prop(*params, X_batch)
            grads = backward_prop(cache, params[0], params[2], params[4], Y_batch)
            nuevos_params = update_params(*params, *grads, alpha)
            preds = np.argmax(A2, axis=0)
            acc = float(np.mean(preds == Y_batch))
            loss = float(-np.mean(np.log(A2[Y_batch, np.arange(Y_batch.size)] + 1e-8)))
            return nuevos_params, loss, acc

        # Dividir el mini-batch actual en K sub-lotes (uno para cada proceso/nodo)
        X_splits = np.array_split(X_batch, self.num_workers)
        Y_splits = np.array_split(Y_batch, self.num_workers)

        # 2. MODO CLIENTE-SERVIDOR / LOCAL POOL (Sincronización de Gradientes)
        if self.modo in ("local_pool", "cliente_servidor"):
            tareas = [(params, X_splits[i], Y_splits[i]) for i in range(self.num_workers)]
            resultados = self.pool.map(_worker_gradiente, tareas)

            # El servidor central recibe los vectores 1D de gradientes y los promedia:
            # G_global = (1/K) * sum(G_i)
            grad_promedio_1d = np.mean([r[0] for r in resultados], axis=0)
            loss_promedio = float(np.mean([r[1] for r in resultados]))
            acc_promedio = float(np.mean([r[2] for r in resultados]))

            grads_desempaquetados = unpack_tensors(grad_promedio_1d)
            nuevos_params = update_params(*params, *grads_desempaquetados, alpha)
            return nuevos_params, loss_promedio, acc_promedio

        # 3. MODO P2P GOSSIP (Cada nodo actualiza sus pesos y luego intercambian Chunks)
        elif self.modo == "p2p_gossip":
            tareas = [(params, X_splits[i], Y_splits[i]) for i in range(self.num_workers)]
            resultados = self.pool.map(_worker_gradiente, tareas)

            # En P2P, cada nodo aplica primero su propio gradiente localmente: W_i = W - alpha * G_i
            pesos_base_1d = pack_tensors(params)
            pesos_nodos = [pesos_base_1d - alpha * r[0] for r in resultados]

            # Simulación de intercambio de Chunks estilo BitTorrent / Gossip:
            # Dividimos el vector de pesos en 'chunks_p2p' fragmentos y cada par promedia piezas con un vecino
            chunk_indices = np.array_split(np.arange(pesos_base_1d.size), self.chunks_p2p)
            pesos_gossip_final = np.zeros_like(pesos_base_1d)

            for c_idx in chunk_indices:
                # Promedio descentralizado del chunk entre los peers activos
                Fragmentos_chunk = [w_nodo[c_idx] for w_nodo in pesos_nodos]
                pesos_gossip_final[c_idx] = np.mean(Fragmentos_chunk, axis=0)

            loss_promedio = float(np.mean([r[1] for r in resultados]))
            acc_promedio = float(np.mean([r[2] for r in resultados]))

            return unpack_tensors(pesos_gossip_final), loss_promedio, acc_promedio

    def cerrar(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()