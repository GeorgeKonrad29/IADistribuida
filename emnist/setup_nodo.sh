#!/usr/bin/env bash
# =============================================================================
# setup_nodo.sh — Configura la VM Arch Linux (VMware Workstation) para la red P2P
# =============================================================================
# Uso (ejecutar desde la máquina principal):
#   ./setup_nodo.sh <IP_SSH_VM> [USUARIO_VM]
#
# Ejemplo:
#   ./setup_nodo.sh 192.168.1.57 george
#   ./setup_nodo.sh 100.81.21.26 george
#
# Lo que hace:
#   1. Copia los scripts del proyecto + solo los 4 archivos de EMNIST Balanced
#      (~104 MB en lugar de 2.2 GB). Usa rsync si existe en la VM, o tar+ssh.
#   2. Instala `uv` si falta y prepara el entorno ligero (solo numpy).
#   3. Verifica que `nodo_p2p.py` y `lanzar_p2p.py` funcionan en la VM.
# =============================================================================

set -e

IP_REMOTA="${1:-192.168.1.57}"
USUARIO="${2:-george}"
RUTA_LOCAL="$(cd "$(dirname "$0")"; pwd)"
RUTA_REMOTA="/home/${USUARIO}/Desktop/IADistribuida/emnist"
MI_IP_TS="$(tailscale ip -4 2>/dev/null | head -n1 || echo '100.A.B.C')"

echo "======================================================================"
echo "  Setup de nodo remoto Arch Linux"
echo "  Destino    : ${USUARIO}@${IP_REMOTA}:${RUTA_REMOTA}"
echo "  IP Local TS: ${MI_IP_TS}"
echo "======================================================================"

echo ""
echo "[1/3] Copiando proyecto y dataset EMNIST Balanced (~104 MB)..."
TIENE_RSYNC_REMOTO="$(ssh "${USUARIO}@${IP_REMOTA}" "command -v rsync >/dev/null && echo yes || echo no")"
ssh "${USUARIO}@${IP_REMOTA}" "mkdir -p '${RUTA_REMOTA}'"

if [ "$TIENE_RSYNC_REMOTO" = "yes" ] && command -v rsync >/dev/null 2>&1; then
    rsync -avz --progress \
        --exclude="__pycache__" \
        --exclude="*.pyc" \
        --exclude=".git" \
        --exclude=".venv" \
        --exclude="__marimo__" \
        --exclude="*.ipynb_checkpoints" \
        --include="data/" \
        --include="data/EMNIST/" \
        --include="data/EMNIST/raw/" \
        --include="data/EMNIST/raw/emnist-balanced-*" \
        --exclude="data/EMNIST/raw/*" \
        "${RUTA_LOCAL}/" \
        "${USUARIO}@${IP_REMOTA}:${RUTA_REMOTA}/"
else
    echo "  (Usando tar+ssh porque rsync no está instalado en la VM)"
    (
        cd "${RUTA_LOCAL}"
        tar -czf - \
            --exclude="__pycache__" \
            --exclude="*.pyc" \
            distribuidor.py \
            emnistSecuencial.py \
            nodo_p2p.py \
            lanzar_p2p.py \
            setup_nodo.sh \
            data/EMNIST/raw/emnist-balanced-train-images-idx3-ubyte \
            data/EMNIST/raw/emnist-balanced-train-labels-idx1-ubyte \
            data/EMNIST/raw/emnist-balanced-test-images-idx3-ubyte \
            data/EMNIST/raw/emnist-balanced-test-labels-idx1-ubyte
    ) | ssh "${USUARIO}@${IP_REMOTA}" "tar -xzf - -C '${RUTA_REMOTA}'"
fi

echo "✓ Archivos copiados correctamente."

echo ""
echo "[2/3] Verificando Python, uv y numpy en la VM Arch..."
ssh "${USUARIO}@${IP_REMOTA}" bash << 'REMOTE_SCRIPT'
    set -e
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

    if ! command -v python3 &> /dev/null; then
        echo "ERROR: Python 3 no está instalado en la VM (sudo pacman -S python)"
        exit 1
    fi
    echo "  ✓ Python: $(python3 --version)"

    if ! command -v uv &> /dev/null; then
        echo "  → Instalando uv..."
        if command -v curl &> /dev/null; then
            curl -LsSf https://astral.sh/uv/install.sh | sh
        else
            python3 -c "import urllib.request; print(urllib.request.urlopen('https://astral.sh/uv/install.sh').read().decode())" | sh
        fi
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi
    echo "  ✓ uv: $(uv --version)"

    cd ~/Desktop/IADistribuida/emnist
    echo "  → Preparando entorno ligero (solo numpy)..."
    uv run lanzar_p2p.py --help > /dev/null
    echo "  ✓ Entorno uv listo."
REMOTE_SCRIPT

echo ""
echo "[3/3] Verificando importaciones y carga rápida de EMNIST en la VM..."
ssh "${USUARIO}@${IP_REMOTA}" bash << 'VERIFY_SCRIPT'
    set -e
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    cd ~/Desktop/IADistribuida/emnist
    uv run --with numpy python -c "
import os
os.environ['OMP_NUM_THREADS'] = '1'
from emnistSecuencial import init_params
from nodo_p2p import cargar_emnist_completo
p = init_params()
X_tr, Y_tr, X_te, Y_te = cargar_emnist_completo(solo_n=1024)
print('  ✓ Módulos OK, tensores:', len(p), '| Muestra test:', X_tr.shape)
"
VERIFY_SCRIPT

REMOTA_TS="$(ssh "${USUARIO}@${IP_REMOTA}" 'tailscale ip -4 2>/dev/null | head -n1' || true)"
IP_CLUSTER_VM="${REMOTA_TS:-$IP_REMOTA}"

echo ""
echo "======================================================================"
echo "  ✓ VM ARCH LISTA PARA ENTRAR Y SALIR LIBREMENTE DE LA RED P2P"
echo ""
echo "  En tu PC principal:"
echo "    cd ${RUTA_LOCAL}"
echo "    uv run lanzar_p2p.py --procesos 2 --semillas ${IP_CLUSTER_VM}:5001 --epochs 3"
echo ""
echo "  En la VM (puedes arrancarla y cerrarla cuando quieras con Ctrl+C):"
echo "    cd ~/Desktop/IADistribuida/emnist"
echo "    ~/.local/bin/uv run lanzar_p2p.py --procesos 2 --semillas ${MI_IP_TS}:5001 --epochs 3"
echo ""
echo "======================================================================"
