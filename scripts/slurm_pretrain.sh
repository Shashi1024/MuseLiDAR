#!/bin/bash
#SBATCH --job-name=muselidar_pretrain
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --exclude=gnode001,gnode002,gnode003,gnode004,gnode005,gnode006,gnode007,gnode008,gnode011,gnode012,gnode017,gnode020,gnode021,gnode022,gnode023,gnode025,gnode026,gnode027,gnode028,gnode029,gnode031,gnode033,gnode034,gnode035,gnode036,gnode038,gnode040,gnode041,gnode042,gnode069,gnode076
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=3-00:00:00
#SBATCH --output=/home2/%u/MuseLiDAR/logs/pretrain_%j.out
#SBATCH --error=/home2/%u/MuseLiDAR/logs/pretrain_%j.err

set -euo pipefail

# Usage: sbatch scripts/slurm_pretrain.sh configs/pretrain_bevcontrast.yaml [--exp_name bevcontrast_wi48_pretrain]
CONFIG_PATH="${1:-configs/pretrain_bevcontrast.yaml}"
shift || true

unset SSL_CERT_FILE NODE_EXTRA_CA_CERTS

export UV_CACHE_DIR="/tmp/uv-cache-$USER"
export PIP_CACHE_DIR="/tmp/pip-cache-$USER"
export UV_LINK_MODE=copy
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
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
NPROC=$(python -c "import torch; print(torch.cuda.device_count())")

if [ -d "/ssd_scratch" ] && [ -w "/ssd_scratch" ]; then
    SCRATCH_BASE="/ssd_scratch/$USER"
else
    SCRATCH_BASE="/scratch/$USER"
fi
DATA_DIR="$SCRATCH_BASE/datasets/nuscenes"
bash "$REPO_ROOT/scripts/stage_nuscenes.sh" "$DATA_DIR"

export MUSELIDAR_DATA_ROOT="$DATA_DIR"
echo "[Run] Pretraining config=$CONFIG_PATH on $(hostname) (GPUs=$NPROC) with dataroot=$DATA_DIR"
if [ "$NPROC" -gt 1 ]; then
    torchrun --standalone --nproc_per_node="$NPROC" scripts/pretrain_3d.py --method bevcontrast --config "$CONFIG_PATH" --dataroot "$DATA_DIR" "$@"
else
    python -u scripts/pretrain_3d.py --method bevcontrast --config "$CONFIG_PATH" --dataroot "$DATA_DIR" "$@"
fi
