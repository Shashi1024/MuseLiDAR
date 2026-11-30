#!/bin/bash
# One-command Python 3.10 + CUDA 12.1 virtual environment setup for Ada HPC (ada-gw1).
# Keeps download caches in /tmp to protect your 50 GB /home2 quota.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export UV_CACHE_DIR="/tmp/uv-cache-$USER"
export PIP_CACHE_DIR="/tmp/pip-cache-$USER"
export UV_LINK_MODE=copy

if ! command -v uv >/dev/null 2>&1; then
    if [ -x "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        echo "[Setup] Installing uv into ~/.local/bin ..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi

echo "[Setup] Ensuring Python 3.10 is available via uv ..."
uv python install 3.10

echo "[Setup] Creating .venv (Python 3.10) in $REPO_ROOT/.venv ..."
uv venv --python 3.10 "$REPO_ROOT/.venv"

echo "[Setup] Installing PyTorch 2.4.1+cu121 and MuseLiDAR requirements ..."
uv pip install --python "$REPO_ROOT/.venv/bin/python" -r "$REPO_ROOT/requirements.txt"

echo "[Setup] Verifying imports ..."
"$REPO_ROOT/.venv/bin/python" -c "
import sys, torch, torchvision, numpy, scipy, nuscenes, wandb, matplotlib, sklearn, yaml, psutil
print('Python:', sys.version.split()[0], '| torch:', torch.__version__, '| numpy:', numpy.__version__, '| wandb:', wandb.__version__)
"
echo "[Setup] Done! Activate anytime with: source $REPO_ROOT/.venv/bin/activate"
