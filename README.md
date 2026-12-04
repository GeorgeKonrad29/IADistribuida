# IADistribuida — CNN EMNIST en NumPy Puro con Red P2P Dinámica

Entrenamiento distribuido de una Red Neuronal Convolucional (**CNN en NumPy puro**) sobre **EMNIST Balanced (47 clases, 28×28)**, con soporte de ejecución secuencial, multiproceso local y **red P2P real sobre TCP/Tailscale** con entrada/salida libre de nodos y consenso **Stop & Regroup**.

---

## Estructura del proyecto

### `emnist/` (núcleo de entrenamiento y red P2P)
| Archivo | Función |
|---|---|
| `emnist/emnistSecuencial.py` | Motor CNN (`im2col`, `col2im`, `Conv -> ReLU -> MaxPool -> FC1 -> FC2`) y modos locales (`secuencial`, `local_pool`, `p2p_gossip`, `--test`) |
| `emnist/distribuidor.py` | `GestorDistribucion` para paralelización local con `multiprocessing` y empaquetado de tensores (`pack_tensors` / `unpack_tensors`) |
| `emnist/nodo_p2p.py` | Nodo P2P dinámico sobre TCP: lectura IDX en NumPy puro, Gossip asíncrono, descubrimiento PEX, *catch-up* automático y `--regroup` |
| `emnist/lanzar_p2p.py` | Lanzador multi-proceso que detecta la IP de Tailscale y levanta `N` nodos locales coordinados |
| `emnist/setup_nodo.sh` | Script para copiar el código de `emnist/` y solo los 4 archivos `emnist-balanced-*` (~99 MB) a una VM Arch vía `tar+ssh`/`rsync` |

### Raíz (visualización)
| Archivo | Función |
|---|---|
| `visualizar_resultados.py` | Genera la grilla visual `predicciones_emnist.png` desde `modelo_pesos.npz` |
| `emnist_marimo.py` | Interfaz interactiva en Marimo para entrenar e inspeccionar predicciones |
| `visualizacion_emnist.ipynb` | Notebook listo para abrir en Google Colab / Jupyter |

---

## Uso rápido (desde `emnist/`)

```bash
cd emnist
```

### 1. Entrenamiento local clásico
```bash
uv run emnistSecuencial.py local_pool   # o p2p_gossip / secuencial / --test
```

### 2. Prueba multi-proceso P2P local (4 nodos por TCP)
```bash
uv run lanzar_p2p.py --local 4 --epochs 1 --solo_n 4096
```

### 3. Red P2P real entre PC principal y VM Arch sobre Tailscale

1. **Preparar la VM (desde la PC principal):**
   ```bash
   ./setup_nodo.sh <IP_SSH_VM> <USUARIO_VM>
   ```
2. **Lanzar procesos en cada máquina** (pueden entrar y salir en cualquier momento con `--epochs 0`):
   - **En la PC principal:**
     ```bash
     uv run lanzar_p2p.py --procesos 2 --semillas <IP_TAILSCALE_VM>:5001 --epochs 0
     ```
   - **En la VM:**
     ```bash
     cd ~/Desktop/IADistribuida/emnist
     ~/.local/bin/uv run lanzar_p2p.py --procesos 2 --semillas <IP_TAILSCALE_PC>:5001 --epochs 0
     ```
3. **Stop & Regroup** (pausa todo el enjambre, compara consenso promedio vs. cada nodo individual, distribuye el ganador en `modelo_pesos.npz` y cierra):
   ```bash
   uv run lanzar_p2p.py --regroup
   ```

---

## Visualización de resultados (desde la raíz)

- Script local: `uv run visualizar_resultados.py`
- Notebook interactivo Marimo: `uv run marimo run emnist_marimo.py`
- Notebook Colab: abre `visualizacion_emnist.ipynb` junto con `modelo_pesos.npz`.
