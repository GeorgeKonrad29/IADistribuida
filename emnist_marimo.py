# /// script
# dependencies = [
#     "marimo>=0.23.3",
#     "numpy",
#     "torch",
#     "torchvision",
#     "matplotlib",
# ]
# requires-python = ">=3.10"
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", app_title="EMNIST CNN Visualizer")


@app.cell
def _(mo):
    mo.md(r"""
    # 🧠 Red Convolucional (CNN) en NumPy — EMNIST Balanced (47 Clases)
    ### Motor de Entrenamiento, Estimaciones Gráficas e Inspector Reactivo

    Este notebook de **Marimo** implementa desde cero una CNN en NumPy puro con retropropagación diferencial explícita:
    1. **📦 Carga de Datos**: Subconjunto Balanced de EMNIST (dígitos `0-9`, mayúsculas `A-Z` y minúsculas seleccionadas).
    2. **⚙️ Motor Diferencial**: Convolución 2D (`im2col`), Max-Pooling, Capas Densas y Cross-Entropy con Softmax.
    3. **🚀 Ciclo de Entrenamiento**: `train_model` interactivo con control de épocas, batches, learning rate y curvas de métricas.
    4. **🖼️ Galería de Predicciones**: Visualización de caracteres con estimación vs etiqueta real, confianza (%) y filtro de errores.
    5. **🔍 Inspector Individual**: Análisis de una muestra con su distribución de probabilidades Top-K.
    """)
    return


@app.cell
def _():
    import os
    import sys
    import time
    import numpy as np
    import matplotlib.pyplot as plt
    import marimo as mo

    plt.style.use('default')
    return mo, np, os, plt, time


@app.cell
def _():
    # 47 Clases de EMNIST Balanced:
    # 0-9: dígitos '0'-'9' (ASCII 48-57)
    # 10-35: mayúsculas 'A'-'Z' (ASCII 65-90)
    # 36-46: minúsculas 'a','b','d','e','f','g','h','n','q','r','t'
    EMNIST_BALANCED_CLASSES = [
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
        'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
        'U', 'V', 'W', 'X', 'Y', 'Z',
        'a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't'
    ]

    def obtener_etiqueta_clase(idx, classes=EMNIST_BALANCED_CLASSES):
        """Devuelve el carácter legible correspondiente al índice de clase de EMNIST."""
        if classes is not None and 0 <= idx < len(classes):
            return classes[idx]
        return str(idx)

    return (obtener_etiqueta_clase,)


@app.cell
def _(np):
    def im2col(X, kh, kw, stride=1, pad=0):
        """Transforma lote 4D (N, C, H, W) en matriz 2D para convolución matricial."""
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
        cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)
        return cols, X_pad.shape

    def col2im(dX_col, X_shape, kh, kw, stride=1, pad=0):
        """Acumula gradientes de columnas en la forma original 4D de la imagen."""
        N, C, H, W = X_shape
        out_h = (H + 2 * pad - kh) // stride + 1
        out_w = (W + 2 * pad - kw) // stride + 1
        dX_col_reshaped = dX_col.reshape(N, out_h, out_w, C, kh, kw).transpose(0, 3, 4, 5, 1, 2)
        dX_pad = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=dX_col.dtype)
        for y in range(kh):
            y_max = y + stride * out_h
            for x in range(kw):
                x_max = x + stride * out_w
                dX_pad[:, :, y:y_max:stride, x:x_max:stride] += dX_col_reshaped[:, :, y, x, :, :]
        if pad > 0:
            return dX_pad[:, :, pad:-pad, pad:-pad]
        return dX_pad

    return (im2col,)


@app.cell
def _(np):
    def relu(Z):
        return np.maximum(0, Z)

    def deriv_relu(Z):
        return (Z > 0).astype(np.float32)

    def softmax(Z):
        expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))
        return expZ / np.sum(expZ, axis=0, keepdims=True)

    def one_hot(Y, num_classes=47):
        oh = np.zeros((Y.size, num_classes), dtype=np.float32)
        oh[np.arange(Y.size), Y] = 1.0
        return oh.T

    return deriv_relu, one_hot, relu, softmax


@app.cell
def _(deriv_relu, im2col, np, one_hot, relu, softmax):
    def init_params(num_classes=47):
        Wc1 = (np.random.randn(8, 1, 3, 3) * np.sqrt(2.0 / (1 * 3 * 3))).astype(np.float32)
        bc1 = np.zeros((8, 1), dtype=np.float32)
        W1 = (np.random.randn(128, 8 * 14 * 14) * np.sqrt(2.0 / (8 * 14 * 14))).astype(np.float32)
        b1 = np.zeros((128, 1), dtype=np.float32)
        W2 = (np.random.randn(num_classes, 128) * np.sqrt(2.0 / 128)).astype(np.float32)
        b2 = np.zeros((num_classes, 1), dtype=np.float32)
        return Wc1, bc1, W1, b1, W2, b2

    def forward_prop(Wc1, bc1, W1, b1, W2, b2, X):
        N, C, H, W = X.shape
        F, _, kh, kw = Wc1.shape
        X_col, _ = im2col(X, kh=3, kw=3, stride=1, pad=1)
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
        cache = (X, X_col, Zc1, Ac1_reshaped, P1, Flat, Z1, A1, Z2, A2)
        return A2, cache

    def backward_prop(cache, Wc1, W1, W2, Y):
        X, X_col, Zc1, Ac1_reshaped, P1, Flat, Z1, A1, Z2, A2 = cache
        m = Y.size
        F, C, kh, kw = Wc1.shape
        Y_oh = one_hot(Y, num_classes=W2.shape[0])
        dZ2 = A2 - Y_oh
        dW2 = (1.0 / m) * dZ2.dot(A1.T)
        db2 = (1.0 / m) * np.sum(dZ2, axis=1, keepdims=True)
        dA1 = W2.T.dot(dZ2)
        dZ1 = dA1 * deriv_relu(Z1)
        dW1 = (1.0 / m) * dZ1.dot(Flat.T)
        db1 = (1.0 / m) * np.sum(dZ1, axis=1, keepdims=True)
        dFlat = W1.T.dot(dZ1)
        dP1 = dFlat.T.reshape(P1.shape)
        P1_expanded = P1[:, :, :, np.newaxis, :, np.newaxis]
        mask = (Ac1_reshaped == P1_expanded)
        mask = mask / np.sum(mask, axis=(3, 5), keepdims=True)
        dAc1_reshaped = mask * dP1[:, :, :, np.newaxis, :, np.newaxis]
        dAc1 = dAc1_reshaped.reshape(Zc1.shape)
        dZc1 = dAc1 * deriv_relu(Zc1)
        dZc1_col = dZc1.transpose(0, 2, 3, 1).reshape(-1, F)
        dWc1_flat = (1.0 / m) * dZc1_col.T.dot(X_col)
        dWc1 = dWc1_flat.reshape(Wc1.shape)
        dbc1 = (1.0 / m) * np.sum(dZc1_col, axis=0, keepdims=True).T
        return dWc1, dbc1, dW1, db1, dW2, db2

    def update_params(Wc1, bc1, W1, b1, W2, b2, dWc1, dbc1, dW1, db1, dW2, db2, alpha):
        Wc1 -= alpha * dWc1
        bc1 -= alpha * dbc1
        W1 -= alpha * dW1
        b1 -= alpha * db1
        W2 -= alpha * dW2
        b2 -= alpha * db2
        return Wc1, bc1, W1, b1, W2, b2

    def pack_gradients(dWc1, dbc1, dW1, db1, dW2, db2):
        """Empaqueta los gradientes en un vector 1D (para transmisión en red distribuida P2P / All-Reduce)."""
        return np.concatenate([g.ravel() for g in (dWc1, dbc1, dW1, db1, dW2, db2)])

    return backward_prop, forward_prop, init_params, update_params


@app.cell
def _(backward_prop, forward_prop, init_params, np, time, update_params):
    def train_model(
        X_train, Y_train, X_test, Y_test,
        epochs=3, batch_size=64, alpha=0.05,
        max_samples=None,
        log_interval=250
    ):
        """
        Ciclo completo de entrenamiento por descenso de gradiente estocástico (SGD) por mini-batches.
        Devuelve:
          params: tupla (Wc1, bc1, W1, b1, W2, b2)
          history: diccionario con métricas por época (train_loss, train_acc, test_acc, epoch_time)
        """
        Wc1, bc1, W1, b1, W2, b2 = init_params(num_classes=47)
        total_samples = len(X_train) if max_samples is None else min(max_samples, len(X_train))
        num_batches = total_samples // batch_size

        history = {
            'train_loss': [],
            'train_acc': [],
            'test_acc': [],
            'epoch_time': [],
            'logs': []
        }

        for epoch in range(epochs):
            start_time = time.time()
            perm = np.random.permutation(total_samples)
            X_shuffled = X_train[perm]
            Y_shuffled = Y_train[perm]

            accum_loss = 0.0
            accum_acc = 0.0

            for b in range(num_batches):
                inicio = b * batch_size
                fin = inicio + batch_size
                X_batch = X_shuffled[inicio:fin]
                Y_batch = Y_shuffled[inicio:fin]

                # 1. Forward Pass
                A2, cache = forward_prop(Wc1, bc1, W1, b1, W2, b2, X_batch)

                # 2. Backward Pass
                dWc1, dbc1, dW1, db1, dW2, db2 = backward_prop(cache, Wc1, W1, W2, Y_batch)

                # 3. Actualización de Parámetros
                Wc1, bc1, W1, b1, W2, b2 = update_params(
                    Wc1, bc1, W1, b1, W2, b2,
                    dWc1, dbc1, dW1, db1, dW2, db2,
                    alpha
                )

                preds = np.argmax(A2, axis=0)
                batch_acc = float(np.mean(preds == Y_batch))
                batch_loss = float(-np.mean(np.log(A2[Y_batch, np.arange(Y_batch.size)] + 1e-8)))
                accum_loss += batch_loss
                accum_acc += batch_acc

                if (b + 1) % log_interval == 0 or (b + 1) == num_batches:
                    log_line = f"Época {epoch+1}/{epochs} | Lote {b+1}/{num_batches} | Loss: {batch_loss:.4f} | Train Acc: {batch_acc:.4f}"
                    history['logs'].append(log_line)
                    print(log_line)

            # Evaluación en conjunto de prueba
            eval_size = min(3000, len(X_test))
            test_preds = []
            for i in range(0, eval_size, 500):
                A2_test, _ = forward_prop(Wc1, bc1, W1, b1, W2, b2, X_test[i:i + 500])
                test_preds.append(np.argmax(A2_test, axis=0))
            test_preds = np.concatenate(test_preds)
            test_acc = float(np.mean(test_preds == Y_test[:eval_size]))
            elapsed = time.time() - start_time

            avg_loss = accum_loss / num_batches
            avg_acc = accum_acc / num_batches

            history['train_loss'].append(avg_loss)
            history['train_acc'].append(avg_acc)
            history['test_acc'].append(test_acc)
            history['epoch_time'].append(elapsed)

            summary_line = f"---> Fin Época {epoch+1} ({elapsed:.1f}s) | Test Accuracy: {test_acc:.4f}"
            history['logs'].append(summary_line)
            print(summary_line + "\n")

        params = (Wc1, bc1, W1, b1, W2, b2)
        return params, history

    return (train_model,)


@app.cell
def _(mo, np):
    X_train, Y_train, X_test, Y_test = None, None, None, None
    data_banner = None

    try:
        import torchvision
        _train_raw = torchvision.datasets.EMNIST(root='./data', split='balanced', train=True, download=False)
        _test_raw = torchvision.datasets.EMNIST(root='./data', split='balanced', train=False, download=False)

        X_train = (_train_raw.data.numpy().transpose(0, 2, 1)[:, np.newaxis, :, :] / 255.0).astype(np.float32)
        Y_train = _train_raw.targets.numpy()
        X_test = (_test_raw.data.numpy().transpose(0, 2, 1)[:, np.newaxis, :, :] / 255.0).astype(np.float32)
        Y_test = _test_raw.targets.numpy()

        data_banner = mo.callout(
            mo.md(f"**Dataset EMNIST Balanced Cargado**: {len(X_train):,} muestras de entrenamiento, {len(X_test):,} de prueba | **47 Clases**"),
            kind="success"
        )
    except Exception as _e:
        _N_tr, _N_te = 1000, 200
        X_train = np.random.randn(_N_tr, 1, 28, 28).astype(np.float32)
        Y_train = np.random.randint(0, 47, size=_N_tr)
        X_test = np.random.randn(_N_te, 1, 28, 28).astype(np.float32)
        Y_test = np.random.randint(0, 47, size=_N_te)
        data_banner = mo.callout(
            mo.md(f"⚠️ No se encontró EMNIST descargado ({_e}). Se generaron datos de prueba sintéticos."),
            kind="warn"
        )
    return X_test, X_train, Y_test, Y_train


@app.cell
def _():
    return


@app.cell
def _(X_train, mo, os):
    _has_saved = os.path.exists("modelo_pesos.npz")
    slider_train_samples = mo.ui.slider(
        start=2000,
        stop=len(X_train),
        step=2000,
        value=min(10000, len(X_train)),
        label="Muestras de entrenamiento:"
    )
    slider_train_epochs = mo.ui.slider(start=1, stop=10, step=1, value=3, label="Épocas:")
    slider_train_lr = mo.ui.slider(start=0.01, stop=0.2, step=0.01, value=0.08, label="Learning Rate (Alpha):")
    dropdown_train_batch = mo.ui.dropdown(options=[32, 64, 128], value=64, label="Batch Size:")
    checkbox_use_saved = mo.ui.checkbox(
        value=_has_saved,
        label="Usar pesos guardados en disco (modelo_pesos.npz)" if _has_saved else "Sin pesos guardados en disco"
    )
    btn_start_training = mo.ui.run_button(label="🚀 Iniciar Entrenamiento (train_model)", kind="success")

    panel_entrenamiento = mo.vstack([
        mo.md("---"),
        mo.md("## ⚡ 1. Ciclo de Entrenamiento del Modelo (`train_model`)"),
        mo.md(
            "Configura los hiperparámetros y ejecuta el ciclo de entrenamiento con retropropagación explícita, "
            "o utiliza los pesos ya guardados para explorar de inmediato las estimaciones gráficas:"
        ),
        mo.hstack([slider_train_samples, slider_train_epochs, slider_train_lr, dropdown_train_batch], justify="start", gap=2),
        mo.hstack([checkbox_use_saved, btn_start_training], justify="start", align="center", gap=3)
    ])
    return (
        btn_start_training,
        checkbox_use_saved,
        dropdown_train_batch,
        slider_train_epochs,
        slider_train_lr,
        slider_train_samples,
    )


@app.cell
def _():
    return


@app.cell
def _(
    X_test,
    X_train,
    Y_test,
    Y_train,
    btn_start_training,
    checkbox_use_saved,
    dropdown_train_batch,
    forward_prop,
    mo,
    np,
    os,
    plt,
    slider_train_epochs,
    slider_train_lr,
    slider_train_samples,
    train_model,
):
    pesos_path = "modelo_pesos.npz"
    model_params = None
    _views = []

    # CASO A: El usuario presionó el botón de iniciar entrenamiento
    if btn_start_training.value:
        _samples = slider_train_samples.value
        _epochs = slider_train_epochs.value
        _lr = slider_train_lr.value
        _bs = dropdown_train_batch.value

        _trained_params, _history = train_model(
            X_train, Y_train, X_test, Y_test,
            epochs=_epochs,
            batch_size=_bs,
            alpha=_lr,
            max_samples=_samples,
            log_interval=100
        )
        model_params = _trained_params

        # Guardar automáticamente los nuevos pesos
        np.savez_compressed(
            pesos_path,
            Wc1=model_params[0], bc1=model_params[1],
            W1=model_params[2], b1=model_params[3],
            W2=model_params[4], b2=model_params[5]
        )

        _final_test_acc = _history['test_acc'][-1] * 100.0
        _views.append(
            mo.callout(
                mo.md(f"🎉 **¡Entrenamiento completado exitosamente!**\n\n"
                      f"* Épocas: `{_epochs}` | Muestras: `{_samples:,}` | Batch: `{_bs}` | Learning Rate: `{_lr}`\n"
                      f"* **Precisión Final en Test**: **{_final_test_acc:.2f}%**\n"
                      f"* Pesos guardados en `{pesos_path}`."),
                kind="success"
            )
        )

        # Gráfico interactivo de curvas de entrenamiento
        if len(_history['train_loss']) > 1:
            _fig_hist, (_ax_loss, _ax_acc) = plt.subplots(1, 2, figsize=(10, 3.5))
            _epochs_range = range(1, len(_history['train_loss']) + 1)

            _ax_loss.plot(_epochs_range, _history['train_loss'], 'o-', color='#d62728', linewidth=2, label='Train Loss')
            _ax_loss.set_xlabel('Época', fontweight='bold')
            _ax_loss.set_ylabel('Loss (Cross-Entropy)', fontweight='bold')
            _ax_loss.set_title('Evolución de la Pérdida', fontweight='bold')
            _ax_loss.grid(True, linestyle='--', alpha=0.6)
            _ax_loss.legend()

            _ax_acc.plot(_epochs_range, [a * 100 for a in _history['test_acc']], 's-', color='#2ca02c', linewidth=2, label='Test Accuracy (%)')
            _ax_acc.set_xlabel('Época', fontweight='bold')
            _ax_acc.set_ylabel('Precisión (%)', fontweight='bold')
            _ax_acc.set_title('Evolución de la Precisión en Prueba', fontweight='bold')
            _ax_acc.grid(True, linestyle='--', alpha=0.6)
            _ax_acc.legend()

            plt.tight_layout()
            _views.append(_fig_hist)

    # CASO B: Cargar pesos existentes en disco
    elif checkbox_use_saved.value and os.path.exists(pesos_path):
        _data = np.load(pesos_path)
        model_params = (
            _data['Wc1'], _data['bc1'],
            _data['W1'], _data['b1'],
            _data['W2'], _data['b2']
        )
        _eval_size = min(2000, len(X_test))
        _A2_eval, _ = forward_prop(*model_params, X_test[:_eval_size])
        _acc = float(np.mean(np.argmax(_A2_eval, axis=0) == Y_test[:_eval_size]))
        _views.append(
            mo.callout(
                mo.md(f"✅ **Pesos cargados desde `{pesos_path}`** | Test Accuracy estimada: **{_acc*100:.2f}%** (evaluado sobre {_eval_size:,} muestras de prueba)."),
                kind="success"
            )
        )

    # CASO C: Inicialización y entrenamiento rápido por defecto
    else:
        _trained_params, _history = train_model(
            X_train, Y_train, X_test, Y_test,
            epochs=2,
            batch_size=64,
            alpha=0.08,
            max_samples=min(6000, len(X_train)),
            log_interval=50
        )
        model_params = _trained_params
        np.savez_compressed(
            pesos_path,
            Wc1=model_params[0], bc1=model_params[1],
            W1=model_params[2], b1=model_params[3],
            W2=model_params[4], b2=model_params[5]
        )
        _acc = _history['test_acc'][-1]
        _views.append(
            mo.callout(
                mo.md(f"⚡ **Entrenamiento inicial rápido completado (6,000 muestras)** | Test Acc: **{_acc*100:.2f}%** | Pesos guardados en `{pesos_path}`.\n"
                      f"*(Puedes entrenar más épocas o el dataset completo usando el botón 'Iniciar Entrenamiento' arriba)*"),
                kind="info"
            )
        )

    training_status_view = mo.vstack(_views)
    return (model_params,)


@app.cell
def _():
    return


@app.cell
def _(mo):
    slider_samples = mo.ui.slider(start=4, stop=25, step=1, value=15, label="Número de imágenes:")
    dropdown_cols = mo.ui.dropdown(options=[3, 4, 5, 6], value=5, label="Columnas:")
    checkbox_errors = mo.ui.checkbox(value=False, label="Mostrar solo fallos (errores de clasificación)")
    button_shuffle = mo.ui.button(label="🎲 Aleatorizar Muestras", kind="success")

    panel_galeria_controles = mo.vstack([
        mo.md("---"),
        mo.md("## 🖼️ 2. Galería de Predicciones del Modelo frente a Etiquetas Reales"),
        mo.md("Visualiza las imágenes del conjunto de prueba con la predicción del modelo frente a lo que realmente son:"),
        mo.hstack([slider_samples, dropdown_cols, checkbox_errors, button_shuffle], justify="start", align="center", gap=2)
    ])
    return button_shuffle, checkbox_errors, dropdown_cols, slider_samples


@app.cell
def _():
    return


@app.cell
def _(
    X_test,
    Y_test,
    button_shuffle,
    checkbox_errors,
    dropdown_cols,
    forward_prop,
    mo,
    model_params,
    np,
    obtener_etiqueta_clase,
    plt,
    slider_samples,
):
    _ = button_shuffle.value
    _num_samples = slider_samples.value
    _cols = dropdown_cols.value
    _show_only_errors = checkbox_errors.value

    _selected_indices = None
    _no_errors_found = False

    if _show_only_errors:
        _eval_size = min(3000, len(X_test))
        _A2_eval, _ = forward_prop(*model_params, X_test[:_eval_size])
        _preds_eval = np.argmax(_A2_eval, axis=0)
        _error_indices = np.where(_preds_eval != Y_test[:_eval_size])[0]

        if len(_error_indices) == 0:
            _no_errors_found = True
        else:
            _chosen_count = min(_num_samples, len(_error_indices))
            _selected_indices = np.random.choice(_error_indices, size=_chosen_count, replace=False)
    else:
        _chosen_count = min(_num_samples, len(X_test))
        _selected_indices = np.random.choice(len(X_test), size=_chosen_count, replace=False)

    if _no_errors_found:
        gallery_view = mo.callout(
            mo.md("🎉 **¡No se encontraron errores en el bloque evaluado! (100% de aciertos en la muestra)**"),
            kind="success"
        )
    else:
        _X_sel = X_test[_selected_indices]
        _Y_sel = Y_test[_selected_indices]
        _A2_sel, _ = forward_prop(*model_params, _X_sel)
        _preds = np.argmax(_A2_sel, axis=0)
        _confs = np.max(_A2_sel, axis=0) * 100.0

        _rows = int(np.ceil(_chosen_count / _cols))
        _fig, _axes = plt.subplots(_rows, _cols, figsize=(_cols * 2.8, _rows * 3.3))
        _axes = np.array(_axes).reshape(-1)

        _correct_count = 0
        for _idx, _ax in enumerate(_axes):
            if _idx < _chosen_count:
                _img = _X_sel[_idx, 0]
                _p_label = _preds[_idx]
                _t_label = _Y_sel[_idx]
                _p_char = obtener_etiqueta_clase(_p_label)
                _t_char = obtener_etiqueta_clase(_t_label)
                _conf = _confs[_idx]

                _is_correct = (_p_label == _t_label)
                if _is_correct:
                    _correct_count += 1
                    _color = '#2ca02c'
                    _icon = '✓'
                else:
                    _color = '#d62728'
                    _icon = '✗'

                _ax.imshow(_img, cmap='gray', interpolation='nearest')
                _ax.set_xticks([])
                _ax.set_yticks([])

                for _spine in _ax.spines.values():
                    _spine.set_edgecolor(_color)
                    _spine.set_linewidth(2.8)

                _ax.set_title(
                    f"{_icon} Pred: '{_p_char}' ({_conf:.1f}%)\nReal: '{_t_char}' [c{_t_label}]",
                    fontsize=10,
                    fontweight='bold',
                    color=_color,
                    pad=6
                )
            else:
                _ax.axis('off')

        plt.tight_layout()

        _acc_sample = (_correct_count / _chosen_count) * 100.0
        _stats_card = mo.hstack([
            mo.stat(value=f"{_chosen_count}", label="Imágenes Mostradas"),
            mo.stat(value=f"{_correct_count}/{_chosen_count}", label="Aciertos en Vista"),
            mo.stat(value=f"{_acc_sample:.1f}%", label="Precisión en Vista"),
        ], justify="start", gap=3)

        gallery_view = mo.vstack([
            _stats_card,
            _fig
        ])
    return


@app.cell
def _():
    return


@app.cell
def _(X_test, mo):
    slider_index = mo.ui.slider(start=0, stop=len(X_test) - 1, value=0, label="Índice de muestra en test:")
    slider_topk = mo.ui.slider(start=3, stop=10, value=5, label="Top-K clases más probables:")
    button_random_single = mo.ui.button(label="🎲 Elegir Otra Muestra al Azar")

    inspector_panel_header = mo.vstack([
        mo.md("---"),
        mo.md("## 🔍 3. Inspector Individual de Muestra y Distribución de Probabilidades"),
        mo.md("Inspecciona una imagen individual con la predicción del modelo y el gráfico de barras del Top-K de probabilidades más altas:"),
        mo.hstack([slider_index, slider_topk, button_random_single], justify="start", align="center", gap=2)
    ])
    return button_random_single, slider_index, slider_topk


@app.cell
def _():
    return


@app.cell
def _(
    X_test,
    Y_test,
    button_random_single,
    forward_prop,
    mo,
    model_params,
    np,
    obtener_etiqueta_clase,
    plt,
    slider_index,
    slider_topk,
):
    _ = button_random_single.value
    _idx = slider_index.value
    _top_k = slider_topk.value

    if button_random_single.value:
        _idx = int(np.random.randint(0, len(X_test)))

    _sample_img = X_test[_idx:_idx + 1]
    _A2, _ = forward_prop(*model_params, _sample_img)
    _probs = _A2[:, 0]

    _pred_idx = np.argmax(_probs)
    _true_idx = Y_test[_idx]
    _is_correct = (_pred_idx == _true_idx)

    _top_indices = np.argsort(_probs)[::-1][:_top_k]
    _top_probs = _probs[_top_indices] * 100.0
    _top_labels = [f"'{obtener_etiqueta_clase(i)}' (c{i})" for i in _top_indices]

    _fig_single, (_ax_img, _ax_bar) = plt.subplots(
        1, 2, figsize=(9, 4), gridspec_kw={'width_ratios': [1, 1.6]}
    )

    _color_border = '#2ca02c' if _is_correct else '#d62728'
    _icon = '✓' if _is_correct else '✗'

    _ax_img.imshow(_sample_img[0, 0], cmap='gray', interpolation='nearest')
    _ax_img.set_xticks([])
    _ax_img.set_yticks([])
    for _spine in _ax_img.spines.values():
        _spine.set_edgecolor(_color_border)
        _spine.set_linewidth(3.5)

    _ax_img.set_title(
        f"{_icon} Predicción: '{obtener_etiqueta_clase(_pred_idx)}' ({_probs[_pred_idx]*100:.1f}%)\n"
        f"Real: '{obtener_etiqueta_clase(_true_idx)}' [Clase {_true_idx}]",
        fontsize=12,
        fontweight='bold',
        color=_color_border,
        pad=8
    )

    _y_pos = np.arange(len(_top_indices))[::-1]
    _bar_colors = [
        '#2ca02c' if i == _true_idx else ('#d62728' if i == _pred_idx else '#1f77b4')
        for i in _top_indices
    ]

    _bars = _ax_bar.barh(_y_pos, _top_probs, color=_bar_colors, edgecolor='black', linewidth=0.8, alpha=0.85)
    _ax_bar.set_yticks(_y_pos)
    _ax_bar.set_yticklabels(_top_labels, fontsize=11, fontweight='bold')
    _ax_bar.set_xlabel("Confianza / Probabilidad (%)", fontsize=10, fontweight='bold')
    _ax_bar.set_xlim(0, max(float(np.max(_top_probs)) * 1.25, 10.0))
    _ax_bar.set_title(f"Top {_top_k} Estimaciones de la Red", fontsize=12, fontweight='bold')
    _ax_bar.grid(axis='x', linestyle='--', alpha=0.5)

    for _bar in _bars:
        _w = _bar.get_width()
        _ax_bar.text(
            _w + 0.8, _bar.get_y() + _bar.get_height() / 2,
            f"{_w:.1f}%", va='center', ha='left', fontsize=10, fontweight='bold'
        )

    plt.tight_layout()

    single_view = mo.vstack([
        _fig_single
    ])
    return


@app.cell
def _():
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 🔬 4. Visualización Interna: ¿Qué ven los Filtros Convolucionales?
    Aquí puedes ver la activación de cada uno de los **8 filtros convolucionales de 3×3** de la primera capa sobre la imagen seleccionada arriba.
    """)
    return


@app.cell
def _(
    X_test,
    button_random_single,
    forward_prop,
    model_params,
    np,
    plt,
    slider_index,
):
    _ = button_random_single.value
    _idx = slider_index.value
    if button_random_single.value:
        _idx = int(np.random.randint(0, len(X_test)))

    _sample_img = X_test[_idx:_idx + 1]
    _, _cache = forward_prop(*model_params, _sample_img)
    # Ac1 tiene forma: (1, F=8, H=28, W=28)
    _Zc1 = _cache[2]
    _Ac1 = np.maximum(0, _Zc1)

    _fig_fmaps, _axes_f = plt.subplots(2, 4, figsize=(10, 4.5))
    _axes_f = _axes_f.reshape(-1)

    for _k, _ax in enumerate(_axes_f):
        _fmap = _Ac1[0, _k]
        _ax.imshow(_fmap, cmap='viridis', interpolation='nearest')
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.set_title(f"Filtro {_k+1}", fontsize=10, fontweight='bold')

    _fig_fmaps.suptitle("Mapas de Características Conv1 (8 Filtros ReLU)", fontsize=12, fontweight='bold')
    plt.tight_layout()
    return


if __name__ == "__main__":
    app.run()
