#!/bin/bash
# Isolated Python 3.12 environment setup for local Meta SAM 3 / SAM 3.1 (facebook/sam3.1).
# Keeps the main MuseLiDAR .venv (Python 3.10 + torch 2.4.1+cu121) 100% untouched.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

unset SSL_CERT_FILE NODE_EXTRA_CA_CERTS
export UV_CACHE_DIR="/tmp/uv-cache-$USER"
export PIP_CACHE_DIR="/tmp/pip-cache-$USER"
export UV_LINK_MODE=copy

if ! command -v uv >/dev/null 2>&1; then
    if [ -x "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi

# Detect max CUDA wheel version supported by node's NVIDIA driver (fallback cu126 on login node).
CUDA_TAG="cu126"
TORCH_SPEC="torch>=2.7.0"
TV_SPEC="torchvision>=0.22.0"
if command -v nvidia-smi >/dev/null 2>&1; then
    DRIVER_INFO=$(nvidia-smi | head -n 4 || true)
    echo "[SAM3 Env] Detected GPU driver:"
    echo "$DRIVER_INFO"
    CUDA_VER=$(echo "$DRIVER_INFO" | sed -n 's/.*CUDA Version: \([0-9]\+\.[0-9]\+\).*/\1/p' | head -n1)
    if [ -n "$CUDA_VER" ]; then
        CUDA_TAG=$(python3 -c "
v = tuple(int(x) for x in '$CUDA_VER'.split('.'))
if v >= (12, 8): print('cu128')
elif v >= (12, 6): print('cu126')
elif v >= (12, 4): print('cu124')
else: print('cu121')
")
        if [ "$CUDA_TAG" = "cu124" ]; then
            TORCH_SPEC="torch==2.6.0"
            TV_SPEC="torchvision==0.21.0"
        elif [ "$CUDA_TAG" = "cu121" ]; then
            TORCH_SPEC="torch==2.5.1"
            TV_SPEC="torchvision==0.20.1"
        fi
    fi
fi

VENV_DIR="$REPO_ROOT/.venv_sam3"
echo "[SAM3 Env] Building isolated $VENV_DIR (Python 3.12, PyTorch index=$CUDA_TAG)..."
uv python install 3.12
uv venv --python 3.12 "$VENV_DIR"

PY="$VENV_DIR/bin/python"
uv pip install --python "$PY" --index-url "https://download.pytorch.org/whl/$CUDA_TAG" "$TORCH_SPEC" "$TV_SPEC"
uv pip install --python "$PY" \
    "setuptools<75" "numpy==1.26.4" "timm>=1.0.17" "ftfy==6.1.1" "regex" \
    "iopath>=0.1.10" "typing_extensions" "huggingface_hub>=0.26.0" "einops" \
    "opencv-python-headless==4.11.0.86" "scikit-image==0.25.2" "scipy==1.15.3" \
    "matplotlib==3.10.9" "pillow>=11.0.0" "pyyaml==6.0.4" "tqdm" "pyquaternion==0.9.9"

uv pip install --python "$PY" --no-deps "nuscenes-devkit==1.2.0" "git+https://github.com/facebookresearch/sam3.git"

# Verify numpy stayed <2.0 and sam3 + torch work cleanly
"$PY" -c "
import sys, numpy, torch, sam3, cv2, skimage
print('[SAM3 Env OK] Python:', sys.version.split()[0], '| numpy:', numpy.__version__, '| torch:', torch.__version__, '| cuda_avail:', torch.cuda.is_available())
assert numpy.__version__.startswith('1.'), f'Expected numpy 1.x, got {numpy.__version__}'
if torch.cuda.is_available():
    print('[SAM3 Env GPU]', torch.cuda.get_device_name(0), 'cap=', torch.cuda.get_device_capability(0))
"
