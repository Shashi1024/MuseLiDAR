#!/bin/bash
#SBATCH --job-name=muselidar_smoke
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --exclude=gnode066,gnode069,gnode076,gnode092
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:15:00
#SBATCH --output=/home2/%u/MuseLiDAR/logs/smoke_%j.out
#SBATCH --error=/home2/%u/MuseLiDAR/logs/smoke_%j.err

set -euo pipefail

# Unset RHEL CA cert paths inherited from ada-gw1 so Ubuntu compute nodes can reach api.wandb.ai & nuscenes.org
unset SSL_CERT_FILE NODE_EXTRA_CA_CERTS

# 3-Tier Ada Caches (never bloat /home2)
export UV_CACHE_DIR="/tmp/uv-cache-$USER"
export PIP_CACHE_DIR="/tmp/pip-cache-$USER"
export TORCH_HOME="/scratch/$USER/.cache/torch"
export HF_HOME="/scratch/$USER/.cache/huggingface"
export WANDB_DIR="/scratch/$USER/.cache/wandb"
export WANDB_CACHE_DIR="/scratch/$USER/.cache/wandb_cache"
export MPLCONFIGDIR="/scratch/$USER/.cache/matplotlib"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$MPLCONFIGDIR"

REPO_ROOT="/home2/$USER/MuseLiDAR"
mkdir -p "$REPO_ROOT/logs"
cd "$REPO_ROOT"
source "$REPO_ROOT/.venv/bin/activate"

if ! python -c "from utils.distributed import cli_cuda_preflight; cli_cuda_preflight()"; then
    nvidia-smi 2>&1 || true
    exit 1
fi

# Stage nuScenes-mini + lidarseg-mini onto fast node-local /ssd_scratch (or /scratch fallback)
if [ -d "/ssd_scratch" ] && [ -w "/ssd_scratch" ]; then
    SCRATCH_BASE="/ssd_scratch/$USER"
else
    SCRATCH_BASE="/scratch/$USER"
fi
DATA_DIR="$SCRATCH_BASE/datasets/nuscenes"
mkdir -p "$DATA_DIR"

if [ ! -f "$DATA_DIR/v1.0-mini/scene.json" ]; then
    echo "[Stage] Downloading v1.0-mini.tgz to $SCRATCH_BASE ..."
    curl -fL --progress-bar https://www.nuscenes.org/data/v1.0-mini.tgz -o "$SCRATCH_BASE/v1.0-mini.tgz"
    tar -xzf "$SCRATCH_BASE/v1.0-mini.tgz" -C "$DATA_DIR"
    rm -f "$SCRATCH_BASE/v1.0-mini.tgz"
fi

if [ ! -d "$DATA_DIR/lidarseg/v1.0-mini" ] || [ ! -f "$DATA_DIR/v1.0-mini/lidarseg.json" ] || ! grep -q '"index"' "$DATA_DIR/v1.0-mini/category.json" 2>/dev/null; then
    echo "[Stage] Downloading nuScenes-lidarseg-mini-v1.0.tar.bz2 to $SCRATCH_BASE ..."
    curl -fL --progress-bar https://www.nuscenes.org/data/nuScenes-lidarseg-mini-v1.0.tar.bz2 -o "$SCRATCH_BASE/lidarseg-mini.tar.bz2"
    tar -xjf "$SCRATCH_BASE/lidarseg-mini.tar.bz2" -C "$DATA_DIR"
    rm -f "$SCRATCH_BASE/lidarseg-mini.tar.bz2"
fi

export MUSELIDAR_DATA_ROOT="$DATA_DIR"
echo "[Run] Executing scripts/smoke_test.py on $(hostname) with dataroot=$DATA_DIR"
python -u scripts/smoke_test.py --dataroot "$DATA_DIR" "$@"
