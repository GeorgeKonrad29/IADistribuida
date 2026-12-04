# /// script
# dependencies = [
#     "numpy",
#     "torch",
#     "torchvision",
# ]
# requires-python = ">=3.10"
# ///

import os
# EVITAR QUE BLAS BLOQUEE EL MULTIPROCESSING EN LINUX (Poner antes de import numpy)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
import time
import numpy as np


from distribuidor import GestorDistribucion, pack_tensors
# =====================================================================
# 1. TRANSFORMACIONES ESPACIALES A MATRICES (El secreto de velocidad en NumPy)
# =====================================================================

def im2col(X, kh, kw, stride=1, pad=0):
    """
    Transforma un lote de imágenes 4D (N, C, H, W) en una matriz 2D donde cada 
    fila es una región espacial aplanada sobre la que se aplicará el filtro.
    Usa numpy.lib.stride_tricks para evitar bucles lentos en el canal espacial.
    """
    N, C, H, W = X.shape
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1

    # Aplicar padding de ceros alrededor de la altura y anchura
    X_pad = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')

    # Crear vista de memoria de 6 dimensiones (N, C, kh, kw, out_h, out_w) sin copiar datos
    shape = (N, C, kh, kw, out_h, out_w)
    strides = (
        X_pad.strides[0],
        X_pad.strides[1],
        X_pad.strides[2],
        X_pad.strides[3],
        X_pad.strides[2] * stride,
        X_pad.strides[3] * stride
    )
    cols = np.lib.stride_tricks.as_strided(X_pad, shape=shape, strides=strides)
    
    # Reordenar a (N, out_h, out_w, C, kh, kw) y aplanar a 2D: (N * out_h * out_w, C * kh * kw)
    cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)
    return cols, X_pad.shape


def col2im(dX_col, X_shape, kh, kw, stride=1, pad=0):
    """
    Operación adjunta (inversa diferencial) de im2col. 
    Toma los gradientes de las columnas y los acumula de vuelta en la forma de imagen 4D.
    """
    N, C, H, W = X_shape
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1

    # Devolver a 6D y transponer a (N, C, kh, kw, out_h, out_w)
    dX_col_reshaped = dX_col.reshape(N, out_h, out_w, C, kh, kw).transpose(0, 3, 4, 5, 1, 2)
    dX_pad = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=dX_col.dtype)

    # Acumular gradientes en las posiciones espaciales correspondientes (solo 9 iteraciones para kernel 3x3)
    for y in range(kh):
        y_max = y + stride * out_h
        for x in range(kw):
            x_max = x + stride * out_w
            dX_pad[:, :, y:y_max:stride, x:x_max:stride] += dX_col_reshaped[:, :, y, x, :, :]

    if pad > 0:
        return dX_pad[:, :, pad:-pad, pad:-pad]
    return dX_pad


# =====================================================================
# 2. FUNCIONES MATEMÁTICAS AUXILIARES Y DERIVADAS (Estilo mnist_2.py)
# =====================================================================

def relu(Z):
    """Activación ReLU: max(0, Z). Evita el desvanecimiento de gradiente de la sigmoide en CNNs."""
    return np.maximum(0, Z)

def deriv_relu(Z):
    """Derivada analítica de ReLU: 1 si Z > 0, de lo contrario 0."""
    return (Z > 0).astype(np.float32)

def softmax(Z):
    """Softmax numéricamente estable a lo largo de las columnas (eje 0)."""
    expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return expZ / np.sum(expZ, axis=0, keepdims=True)

def one_hot(Y, num_classes=47):
    """Codificación One-Hot transpuesta a (num_classes, batch_size) igual que en mnist_2.py."""
    oh = np.zeros((Y.size, num_classes), dtype=np.float32)
    oh[np.arange(Y.size), Y] = 1.0
    return oh.T


# =====================================================================
# 3. INICIALIZACIÓN DE PARÁMETROS (init_params)
# =====================================================================

def init_params(num_classes=47):
    """
    Inicializa los tensores de pesos con escalado de He (óptimo para ReLU).
    Arquitectura:
      - Conv1: 8 filtros de (1 canal, 3x3), padding=1 -> salida (N, 8, 28, 28)
      - MaxPool 2x2, stride=2                         -> salida (N, 8, 14, 14)
      - Flatten                                       -> vector de 8 * 14 * 14 = 1568
      - FC1 (Capa oculta): 128 neuronas               -> (128, 1568)
      - FC2 (Capa salida): 47 clases (EMNIST)         -> (47, 128)
    """
    # Pesos Convolucionales: (F=8, C=1, KH=3, KW=3)
    Wc1 = (np.random.randn(8, 1, 3, 3) * np.sqrt(2.0 / (1 * 3 * 3))).astype(np.float32)
    bc1 = np.zeros((8, 1), dtype=np.float32)

    # Pesos Densa 1 (Oculta): (128, 1568)
    W1 = (np.random.randn(128, 8 * 14 * 14) * np.sqrt(2.0 / (8 * 14 * 14))).astype(np.float32)
    b1 = np.zeros((128, 1), dtype=np.float32)

    # Pesos Densa 2 (Salida): (47, 128)
    W2 = (np.random.randn(num_classes, 128) * np.sqrt(2.0 / 128)).astype(np.float32)
    b2 = np.zeros((num_classes, 1), dtype=np.float32)

    return Wc1, bc1, W1, b1, W2, b2


# =====================================================================
# 4. EVALUACIÓN HACIA ADELANTE (forward_prop)
# =====================================================================

def forward_prop(Wc1, bc1, W1, b1, W2, b2, X):
    """
    Ejecuta el paso hacia adelante guardando los estados intermedios en 'cache'
    para poder aplicar la regla de la cadena en backward_prop.
    X tiene dimensión: (N, 1, 28, 28)
    """
    N, C, H, W = X.shape
    F, _, kh, kw = Wc1.shape

    # --- PASO 1: Convolución 2D (vía im2col) ---
    X_col, _ = im2col(X, kh=3, kw=3, stride=1, pad=1)      # Forma: (N*28*28, 9)
    Wc1_flat = Wc1.reshape(F, -1)                          # Forma: (8, 9)
    
    # Producto matricial puro: (N*28*28, 9) @ (9, 8) + (1, 8) -> (N*28*28, 8)
    Zc1_col = X_col.dot(Wc1_flat.T) + bc1.T
    
    # Reconstruir forma espacial (N, 8, 28, 28)
    Zc1 = Zc1_col.reshape(N, H, W, F).transpose(0, 3, 1, 2)
    Ac1 = relu(Zc1)

    # --- PASO 2: Max-Pooling 2x2 (stride 2) ---
    # Dividimos los ejes espaciales (28, 28) en bloques de (14, 2, 14, 2) para hallar el máximo sin bucles
    Ac1_reshaped = Ac1.reshape(N, F, H // 2, 2, W // 2, 2)
    P1 = Ac1_reshaped.max(axis=(3, 5))                     # Forma: (N, 8, 14, 14)

    # --- PASO 3: Flatten (Aplanado a formato de columnas para capas densas) ---
    # Transponemos para que cada columna sea una imagen del lote: (1568, N), idéntico a mnist_2.py
    Flat = P1.reshape(N, -1).T                             # Forma: (1568, N)

    # --- PASO 4: Capas Densas (Exactamente igual a tu mnist_2.py) ---
    Z1 = W1.dot(Flat) + b1                                 # Forma: (128, N)
    A1 = relu(Z1)                                          # Forma: (128, N)
    Z2 = W2.dot(A1) + b2                                   # Forma: (47, N)
    A2 = softmax(Z2)                                       # Forma: (47, N)

    cache = (X, X_col, Zc1, Ac1_reshaped, P1, Flat, Z1, A1, Z2, A2)
    return A2, cache


# =====================================================================
# 5. RETROPROPAGACIÓN DIFERENCIAL (backward_prop)
# =====================================================================

def backward_prop(cache, Wc1, W1, W2, Y):
    """
    Calcula las derivadas parciales exactas (dWc1, dbc1, dW1, db1, dW2, db2)
    aplicando la regla de la cadena desde la salida hasta los filtros convolucionales.
    """
    X, X_col, Zc1, Ac1_reshaped, P1, Flat, Z1, A1, Z2, A2 = cache
    m = Y.size # Tamaño del mini-batch (N)
    F, C, kh, kw = Wc1.shape
    Y_oh = one_hot(Y, num_classes=W2.shape[0])

    # --- 1. Gradientes de la Capa de Salida (FC2) ---
    # Derivada de Cross-Entropy con Softmax: dL/dZ2 = A2 - Y_oh
    dZ2 = A2 - Y_oh                                        # Forma: (47, N)
    dW2 = (1.0 / m) * dZ2.dot(A1.T)                        # Forma: (47, 128)
    db2 = (1.0 / m) * np.sum(dZ2, axis=1, keepdims=True)   # Forma: (47, 1)

    # --- 2. Gradientes de la Capa Oculta (FC1) ---
    dA1 = W2.T.dot(dZ2)                                    # Forma: (128, N)
    dZ1 = dA1 * deriv_relu(Z1)                             # Forma: (128, N)
    dW1 = (1.0 / m) * dZ1.dot(Flat.T)                      # Forma: (128, 1568)
    db1 = (1.0 / m) * np.sum(dZ1, axis=1, keepdims=True)   # Forma: (128, 1)

    # --- 3. Paso Inverso del Flatten ---
    dFlat = W1.T.dot(dZ1)                                  # Forma: (1568, N)
    dP1 = dFlat.T.reshape(P1.shape)                        # Forma: (N, 8, 14, 14)

    # --- 4. Derivada del Max-Pooling 2x2 ---
    # Creamos una máscara donde solo la posición que tuvo el valor máximo recibe el gradiente
    P1_expanded = P1[:, :, :, np.newaxis, :, np.newaxis]   # Forma: (N, 8, 14, 1, 14, 1)
    mask = (Ac1_reshaped == P1_expanded)                   # Booleano (N, 8, 14, 2, 14, 2)
    # Normalizamos por si hubo empates en el valor máximo dentro de la ventana 2x2
    mask = mask / np.sum(mask, axis=(3, 5), keepdims=True)
    dAc1_reshaped = mask * dP1[:, :, :, np.newaxis, :, np.newaxis]
    dAc1 = dAc1_reshaped.reshape(Zc1.shape)                # Forma: (N, 8, 28, 28)

    # --- 5. Gradientes de la Convolución 2D ---
    # Derivada a través de la activación ReLU de la convolución
    dZc1 = dAc1 * deriv_relu(Zc1)                          # Forma: (N, 8, 28, 28)

    # Reordenar dZc1 a formato matricial de columnas: (N*28*28, 8)
    dZc1_col = dZc1.transpose(0, 2, 3, 1).reshape(-1, F)

    # Gradiente de los filtros: dWc1 = (1/m) * (dZc1_col^T @ X_col)
    dWc1_flat = (1.0 / m) * dZc1_col.T.dot(X_col)          # Forma: (8, 9)
    dWc1 = dWc1_flat.reshape(Wc1.shape)                    # Forma: (8, 1, 3, 3)

    # Gradiente del sesgo convolucional: suma sobre lotes y dimensiones espaciales
    dbc1 = (1.0 / m) * np.sum(dZc1_col, axis=0, keepdims=True).T  # Forma: (8, 1)

    # (Nota: Si hubiera otra capa convolucional detrás, aquí llamaríamos a:
    #  dX_col = dZc1_col.dot(Wc1.reshape(F, -1))
    #  dX = col2im(dX_col, X.shape, kh=3, kw=3, stride=1, pad=1) )

    return dWc1, dbc1, dW1, db1, dW2, db2


# =====================================================================
# 6. ACTUALIZACIÓN DE PESOS (update_params) Y SERIALIZACIÓN PARA RED
# =====================================================================

def update_params(Wc1, bc1, W1, b1, W2, b2, dWc1, dbc1, dW1, db1, dW2, db2, alpha):
    """Actualización por descenso de gradiente idéntica a mnist_2.py."""
    Wc1 -= alpha * dWc1
    bc1 -= alpha * dbc1
    W1  -= alpha * dW1
    b1  -= alpha * db1
    W2  -= alpha * dW2
    b2  -= alpha * db2
    return Wc1, bc1, W1, b1, W2, b2


def pack_gradients(dWc1, dbc1, dW1, db1, dW2, db2):
    """
    [PUENTE PARA TU RED DISTRIBUIDA]
    Empaqueta todos los tensores de gradientes en un único vector plano 1D de float32.
    Este es el arreglo que convertirás a bytes (.tobytes()) para enviar por SSH o P2P.
    """
    return np.concatenate([g.ravel() for g in (dWc1, dbc1, dW1, db1, dW2, db2)])


# =====================================================================
# 7. CICLO DE ENTRENAMIENTO SECUENCIAL POR MINI-BATCHES
# =====================================================================

def train_model(
    X_train, Y_train, X_test, Y_test,
    epochs=3, batch_size=128, alpha=0.05,
    modo_distribucion="local_pool", num_workers=4
):
    params = init_params(num_classes=47)
    num_samples = X_train.shape[0]
    num_batches = num_samples // batch_size

    # Instanciar el distribuidor eligiendo el modo con un solo parámetro
    dist = GestorDistribucion(modo=modo_distribucion, num_workers=num_workers)

    try:
        for epoch in range(epochs):
            start_time = time.time()
            perm = np.random.permutation(num_samples)
            X_shuffled = X_train[perm]
            Y_shuffled = Y_train[perm]

            for b in range(num_batches):
                inicio = b * batch_size
                fin = inicio + batch_size
                X_batch = X_shuffled[inicio:fin]
                Y_batch = Y_shuffled[inicio:fin]

                # El distribuidor ejecuta Forward, Backward, Sincronización y Update
                params, loss, acc = dist.paso_entrenamiento(
                    params, X_batch, Y_batch, alpha,
                    forward_prop, backward_prop, update_params
                )

                if (b + 1) % 100 == 0:
                    print(f"[{modo_distribucion}] Época {epoch+1}/{epochs} | Lote {b+1}/{num_batches} | Loss: {loss:.4f} | Train Acc: {acc:.4f}")

            # Evaluación en Test
            test_preds = []
            for i in range(0, X_test.shape[0], 500):
                A2_test, _ = forward_prop(*params, X_test[i:i+500])
                test_preds.append(np.argmax(A2_test, axis=0))
            test_preds = np.concatenate(test_preds)
            test_acc = np.mean(test_preds == Y_test)
            print(f"---> Fin Época {epoch+1} ({time.time() - start_time:.1f}s) | Test Accuracy: {test_acc:.4f}\n")
    finally:
        dist.cerrar()

    return params


if __name__ == "__main__":
    # Soporte para modo de prueba rápida con datos sintéticos: python emnistSecuencial.py --test
    
    if "--test" in sys.argv:
        print("[MODO TEST] Ejecutando verificación rápida con datos sintéticos...")
        N_tr, N_te = 200, 50
        X_tr = np.random.randn(N_tr, 1, 28, 28).astype(np.float32)
        Y_tr = np.random.randint(0, 47, size=N_tr)
        X_te = np.random.randn(N_te, 1, 28, 28).astype(np.float32)
        Y_te = np.random.randint(0, 47, size=N_te)
        params_test = train_model(X_tr, Y_tr, X_te, Y_te, epochs=1, batch_size=32, alpha=0.05)
        np.savez_compressed(
            "modelo_pesos.npz",
            Wc1=params_test[0], bc1=params_test[1],
            W1=params_test[2], b1=params_test[3],
            W2=params_test[4], b2=params_test[5]
        )
        print("[MODO TEST] Pesos de prueba guardados en 'modelo_pesos.npz'")
        sys.exit(0)

    try:
        import torchvision
    except ImportError:
        print("\n[ERROR] No se encontró 'torchvision' en este entorno Python.")
        print("Para ejecutar este script tienes dos opciones:")
        print("  1. Usando 'uv' (recomendado):")
        print("     uv run emnistSecuencial.py")
        print("  2. O instalándolo en tu entorno actual:")
        print("     pip install torch torchvision\n")
        sys.exit(1)

    ruta_datos = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(ruta_datos, exist_ok=True)

    print("Cargando EMNIST (Balanced - 47 clases)...")
    print("(Nota: La primera vez descargará el archivo gzip.zip de ~535MB desde los servidores de NIST)")

    try:
        train_raw = torchvision.datasets.EMNIST(root=ruta_datos, split='balanced', train=True, download=True)
        test_raw  = torchvision.datasets.EMNIST(root=ruta_datos, split='balanced', train=False, download=True)
    except Exception as e:
        print(f"\n[ERROR al descargar o leer EMNIST]: {e}")
        print("\nSugerencia: El servidor de NIST (biometrics.nist.gov) suele fallar o dar timeout.")
        print("Si la descarga falla repetidamente:")
        print("  1. Descarga manualmente 'gzip.zip' desde https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip")
        print("  2. Crea la carpeta './data/EMNIST/raw/' y colócalo allí.")
        print("  3. O ejecuta 'python emnistSecuencial.py --test' para probar el modelo con datos sintéticos.")
        sys.exit(1)

    # Convertir tensores de datos crudos a arreglos de NumPy 4D: (N, Canales=1, Alto=28, Ancho=28)
    # Transponemos los ejes (1, 2) porque EMNIST viene rotado por defecto
    X_train = (train_raw.data.numpy().transpose(0, 2, 1)[:, np.newaxis, :, :] / 255.0).astype(np.float32)
    Y_train = train_raw.targets.numpy()

    X_test = (test_raw.data.numpy().transpose(0, 2, 1)[:, np.newaxis, :, :] / 255.0).astype(np.float32)
    Y_test = test_raw.targets.numpy()

    print(f"Dimensiones X_train: {X_train.shape} | Clases totales: 47")
    # Por defecto usa 'local_pool', o pasa: python emnistSecuencial.py p2p_gossip
    modo = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "local_pool"
    params = train_model(
        X_train, Y_train, X_test, Y_test,
        epochs=4, batch_size=256, alpha=0.05,
        modo_distribucion=modo, num_workers=4
    )
    # Guardar los pesos entrenados para que el archivo de visualización pueda cargarlos
    np.savez_compressed(
        "modelo_pesos.npz",
        Wc1=params[0], bc1=params[1],
        W1=params[2], b1=params[3],
        W2=params[4], b2=params[5]
    )
    print("\n[OK] Entrenamiento finalizado. Pesos guardados en 'modelo_pesos.npz'.")
    print("Para visualizar las estimaciones gráficamente, abre 'visualizacion_emnist.ipynb' en Google Colab o Jupyter.")