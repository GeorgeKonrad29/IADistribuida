# /// script
# dependencies = [
#     "numpy",
#     "torch",
#     "torchvision",
#     "matplotlib",
# ]
# requires-python = ">=3.10"
# ///

"""
Script de visualización gráfica para el modelo CNN de EMNIST (47 clases).
Carga los pesos guardados en 'modelo_pesos.npz' y muestra las imágenes
con sus predicciones frente a las etiquetas reales.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# 1. MAPEO OFICIAL EMNIST BALANCED
# =====================================================================
EMNIST_BALANCED_CLASSES = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z',
    'a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't'
]

def obtener_etiqueta_clase(idx):
    if 0 <= idx < len(EMNIST_BALANCED_CLASSES):
        return EMNIST_BALANCED_CLASSES[idx]
    return str(idx)


# =====================================================================
# 2. FUNCIONES DE INFERENCIA
# =====================================================================
def im2col(X, kh=3, kw=3, stride=1, pad=1):
    N, C, H, W = X.shape
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1
    X_pad = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')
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
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)


def relu(Z):
    return np.maximum(0, Z)


def softmax(Z):
    expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return expZ / np.sum(expZ, axis=0, keepdims=True)


def forward_prop(Wc1, bc1, W1, b1, W2, b2, X):
    N, C, H, W = X.shape
    F, _, kh, kw = Wc1.shape
    X_col = im2col(X, kh=3, kw=3, stride=1, pad=1)
    Wc1_flat = Wc1.reshape(F, -1)
    Zc1_col = X_col.dot(Wc1_flat.T) + bc1.T
    Zc1 = Zc1_col.reshape(N, H, W, F).transpose(0, 3, 1, 2)
    Ac1 = relu(Zc1)
    Ac1_reshaped = Ac1.reshape(N, F, H // 2, 2, W // 2, 2)
    P1 = Ac1_reshaped.max(axis=(3, 5))
    Flat = P1.reshape(N, -1).T
    Z1 = W1.dot(Flat) + b1
    A1 = relu(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return A2


# =====================================================================
# 3. VISUALIZACIÓN GRÁFICA EN CUADRÍCULA
# =====================================================================
def visualizar_predicciones(
    Wc1, bc1, W1, b1, W2, b2, X, Y,
    num_samples=15,
    rows=3, cols=5,
    show_only_errors=False,
    random_choice=True,
    save_path="predicciones_emnist.png"
):
    if show_only_errors:
        eval_size = min(3000, len(X))
        A2_eval = forward_prop(Wc1, bc1, W1, b1, W2, b2, X[:eval_size])
        preds_all = np.argmax(A2_eval, axis=0)
        error_indices = np.where(preds_all != Y[:eval_size])[0]
        if len(error_indices) == 0:
            print("[INFO] No se encontraron errores en la muestra evaluada.")
            return
        chosen_count = min(num_samples, len(error_indices))
        selected_indices = np.random.choice(error_indices, size=chosen_count, replace=False)
    else:
        chosen_count = min(num_samples, len(X))
        selected_indices = np.random.choice(len(X), size=chosen_count, replace=False)

    X_sel = X[selected_indices]
    Y_sel = Y[selected_indices]
    A2_sel = forward_prop(Wc1, bc1, W1, b1, W2, b2, X_sel)
    preds = np.argmax(A2_sel, axis=0)
    confs = np.max(A2_sel, axis=0) * 100.0

    if rows * cols < chosen_count:
        cols = 5
        rows = int(np.ceil(chosen_count / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.2), dpi=120)
    axes = np.array(axes).reshape(-1)

    correct = 0
    for idx, ax in enumerate(axes):
        if idx < chosen_count:
            img = X_sel[idx, 0]
            p_label = preds[idx]
            t_label = Y_sel[idx]
            conf = confs[idx]

            p_char = obtener_etiqueta_clase(p_label)
            t_char = obtener_etiqueta_clase(t_label)

            is_correct = (p_label == t_label)
            if is_correct:
                correct += 1
                color = '#2ca02c'
                icon = '✓'
            else:
                color = '#d62728'
                icon = '✗'

            ax.imshow(img, cmap='gray', interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(2.8)

            ax.set_title(
                f"{icon} Pred: '{p_char}' ({conf:.1f}%)\nReal: '{t_char}' [c{t_label}]",
                fontsize=10, fontweight='bold', color=color, pad=6
            )
        else:
            ax.axis('off')

    title = "Estimaciones del Modelo frente a Etiquetas Reales (EMNIST)"
    if show_only_errors:
        title += " [Solo Fallos]"
    else:
        acc_s = (correct / chosen_count) * 100.0
        title += f" [Aciertos: {correct}/{chosen_count} ({acc_s:.1f}%)]"

    fig.suptitle(title, fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"[IMAGEN GUARDADA] Gráfico guardado en: {save_path}")

    try:
        if os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'):
            plt.show()
    except Exception:
        pass
    finally:
        plt.close(fig)


if __name__ == "__main__":
    pesos_path = "modelo_pesos.npz"
    if not os.path.exists(pesos_path):
        print(f"[ERROR] No se encontró '{pesos_path}'.")
        print("Ejecuta primero 'python emnistSecuencial.py' para entrenar el modelo y generar los pesos.")
        sys.exit(1)

    print(f"Cargando pesos desde '{pesos_path}'...")
    data = np.load(pesos_path)
    params = (data['Wc1'], data['bc1'], data['W1'], data['b1'], data['W2'], data['b2'])

    import torchvision
    print("Cargando conjunto de prueba EMNIST...")
    test_raw = torchvision.datasets.EMNIST(root='./data', split='balanced', train=False, download=False)
    X_test = (test_raw.data.numpy().transpose(0, 2, 1)[:, np.newaxis, :, :] / 255.0).astype(np.float32)
    Y_test = test_raw.targets.numpy()

    # Evaluar precisión global
    eval_size = min(2000, len(X_test))
    A2_eval = forward_prop(*params, X_test[:eval_size])
    acc = float(np.mean(np.argmax(A2_eval, axis=0) == Y_test[:eval_size])) * 100.0
    print(f"Precisión estimada en test: {acc:.2f}%\n")

    print("Generando visualización gráfica...")
    visualizar_predicciones(*params, X_test, Y_test, num_samples=15, rows=3, cols=5, save_path="predicciones_emnist.png")
    print("\nVisualización generada con éxito.")
