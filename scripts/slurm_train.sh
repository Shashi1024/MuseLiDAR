#!/bin/bash
#SBATCH --job-name=muselidar_train
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --exclude=gnode001,gnode002,gnode003,gnode004,gnode005,gnode006,gnode007,gnode008,gnode011,gnode012,gnode017,gnode020,gnode021,gnode022,gnode023,gnode025,gnode026,gnode027,gnode028,gnode029,gnode031,gnode033,gnode034,gnode035,gnode036,gnode038,gnode040,gnode041,gnode042,gnode069
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=2-00:00:00
#SBATCH --output=/home2/%u/MuseLiDAR/logs/train_%j.out
#SBATCH --error=/home2/%u/MuseLiDAR/logs/train_%j.err

set -euo pipefail

# Usage: sbatch scripts/slurm_train.sh configs/1pct.yaml [--exp_name my_run ...]
CONFIG_PATH="${1:-configs/1pct.yaml}"
shift || true

unset SSL_CERT_FILE NODE_EXTRA_CA_CERTS

export UV_CACHE_DIR="/tmp/uv-cache-$USER"
export PIP_CACHE_DIR="/tmp/pip-cache-$USER"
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

if [ -d "/ssd_scratch" ] && [ -w "/ssd_scratch" ]; then
    SCRATCH_BASE="/ssd_scratch/$USER"
else
    SCRATCH_BASE="/scratch/$USER"
fi
DATA_DIR="$SCRATCH_BASE/datasets/nuscenes"
mkdir -p "$DATA_DIR"

# Stage full nuScenes keyframes from /share7 (uncompressed POSIX tar!) onto node-local SSD
SHARE7_TAR="/share7/dataset_backups/nuscenes_v1.0.tar.gz"
if [ ! -f "$DATA_DIR/v1.0-trainval/scene.json" ]; then
    if [ ! -f "$SHARE7_TAR" ]; then
        echo "ERROR: $SHARE7_TAR not found on $(hostname)!" >&2
        exit 1
    fi
    echo "[Stage] Extracting $SHARE7_TAR into $DATA_DIR (strip top v1.0-trainval/ dir)..."
    tar -xf "$SHARE7_TAR" --strip-components=1 -C "$DATA_DIR"
fi

# Patch the 3,337 missing trainval01 LIDAR_TOP keyframes (84 scenes from scene-0001..0102)
TRAINVAL01_LIDAR_PATCH="$REPO_ROOT/.cache_archives/nuscenes_trainval01_lidar_samples.tar"
if [ ! -f "$DATA_DIR/.trainval01_lidar_staged" ]; then
    if [ -f "$TRAINVAL01_LIDAR_PATCH" ]; then
        echo "[Stage] Patching missing trainval01 LIDAR_TOP keyframes from $TRAINVAL01_LIDAR_PATCH ..."
        tar -xf "$TRAINVAL01_LIDAR_PATCH" -C "$DATA_DIR"
        touch "$DATA_DIR/.trainval01_lidar_staged"
    else
        echo "ERROR: $TRAINVAL01_LIDAR_PATCH missing! 3,337 trainval01 scans would fail." >&2
        exit 1
    fi
fi

# Note: nuScenes-lidarseg-all-v1.0.tar.bz2 MUST be applied AFTER nuscenes_v1.0.tar.gz so lidarseg's category.json ("index") overwrites the base one.
LIDARSEG_ARCHIVE="$REPO_ROOT/.cache_archives/nuScenes-lidarseg-all-v1.0.tar.bz2"
if [ ! -d "$DATA_DIR/lidarseg/v1.0-trainval" ] || [ ! -f "$DATA_DIR/v1.0-trainval/lidarseg.json" ] || ! grep -q '"index"' "$DATA_DIR/v1.0-trainval/category.json" 2>/dev/null; then
    if [ -f "$LIDARSEG_ARCHIVE" ]; then
        echo "[Stage] Extracting $LIDARSEG_ARCHIVE into $DATA_DIR ..."
        tar -xjf "$LIDARSEG_ARCHIVE" -C "$DATA_DIR"
    else
        echo "ERROR: $DATA_DIR/lidarseg/v1.0-trainval not found and $LIDARSEG_ARCHIVE missing!" >&2
        echo "Place nuScenes-lidarseg-all-v1.0.tar.bz2 into $REPO_ROOT/.cache_archives/ from /share1." >&2
        exit 1
    fi
fi

export MUSELIDAR_DATA_ROOT="$DATA_DIR"
NPROC=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
echo "[Run] Downstream config=$CONFIG_PATH on $(hostname) (GPUs=$NPROC) with dataroot=$DATA_DIR"
if [ "$NPROC" -gt 1 ]; then
    torchrun --standalone --nproc_per_node="$NPROC" scripts/train_downstream.py --config "$CONFIG_PATH" --dataroot "$DATA_DIR" "$@"
else
    python -u scripts/train_downstream.py --config "$CONFIG_PATH" --dataroot "$DATA_DIR" "$@"
fi
