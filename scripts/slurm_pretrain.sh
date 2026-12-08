#!/bin/bash
#SBATCH --job-name=muselidar_pretrain
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --exclude=gnode001,gnode002,gnode003,gnode004,gnode005,gnode006,gnode007,gnode008,gnode011,gnode012,gnode017,gnode020,gnode021,gnode022,gnode023,gnode025,gnode026,gnode027,gnode028,gnode029,gnode031,gnode033,gnode034,gnode035,gnode036,gnode038,gnode040,gnode041,gnode042,gnode066,gnode069,gnode076,gnode092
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
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_HOME="/scratch/$USER/.cache/torch"
export HF_HOME="/scratch/$USER/.cache/huggingface"
export WANDB_DIR="/scratch/$USER/.cache/wandb"
export WANDB_CACHE_DIR="/scratch/$USER/.cache/wandb_cache"
export MPLCONFIGDIR="/scratch/$USER/.cache/matplotlib"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$MPLCONFIGDIR"

REPO_ROOT="/home2/$USER/MuseLiDAR"
mkdir -p "$REPO_ROOT/logs"
cd "$REPO_ROOT"
VENV_DIR="${MUSELIDAR_VENV:-$REPO_ROOT/.venv}"
source "$VENV_DIR/bin/activate"

if ! python -c "from utils.distributed import cli_cuda_preflight; cli_cuda_preflight()"; then
    nvidia-smi 2>&1 || true
    exit 1
fi
NPROC=$(python -c "import torch; print(torch.cuda.device_count())")

SCRATCH_BASE=$(bash "$REPO_ROOT/scripts/resolve_scratch_dir.sh")
DATA_DIR="$SCRATCH_BASE/datasets/nuscenes"
bash "$REPO_ROOT/scripts/stage_nuscenes.sh" "$DATA_DIR"

# Auto-stage precomputed SAM mask shards (144,654 .npz) if present in cache_parts/
shopt -s nullglob
SHARD_TARS=("$REPO_ROOT"/cache_parts/sam31_shard_*.tar)
shopt -u nullglob
if [ "${#SHARD_TARS[@]}" -gt 0 ]; then
    SAM31_CACHE_DIR="$SCRATCH_BASE/datasets/sam31_cache"
    if [ ! -f "$SAM31_CACHE_DIR/.sam31_cache_staged" ]; then
        # Verify >=165k free inodes & >=6 GiB free on SCRATCH_BASE, else use /scratch/$USER
        FREE_INODES=$(df -i -P "$SCRATCH_BASE" | awk 'NR==2 {print $4}')
        TOTAL_INODES=$(df -i -P "$SCRATCH_BASE" | awk 'NR==2 {print $2}')
        FREE_KB=$(df -k -P "$SCRATCH_BASE" | awk 'NR==2 {print $4}')
        if [ "$FREE_KB" -lt 6291456 ] || { [ "${TOTAL_INODES:-0}" -gt 0 ] 2>/dev/null && [ "${FREE_INODES:-0}" -lt 165000 ]; }; then
            if [ -d "/scratch/$USER" ] || mkdir -p "/scratch/$USER" 2>/dev/null; then
                echo "[SAM31 Stage] $SCRATCH_BASE low on space/inodes for 145k .npz; staging sam31_cache to /scratch/$USER/datasets/sam31_cache"
                SAM31_CACHE_DIR="/scratch/$USER/datasets/sam31_cache"
            fi
        fi
    fi
    mkdir -p "$SAM31_CACHE_DIR"
    exec 9>"$SAM31_CACHE_DIR/.stage.lock"
    flock 9
    if [ ! -f "$SAM31_CACHE_DIR/.sam31_cache_staged" ]; then
        echo "[SAM31 Stage] Extracting ${#SHARD_TARS[@]} mask shards into $SAM31_CACHE_DIR ..."
        for tarf in "${SHARD_TARS[@]}"; do
            tar -xf "$tarf" -C "$SAM31_CACHE_DIR"
        done
        NPZ_COUNT=$(find "$SAM31_CACHE_DIR" -maxdepth 1 -name '*.npz' | wc -l)
        echo "[SAM31 Stage] Extracted $NPZ_COUNT .npz mask files into $SAM31_CACHE_DIR"
        touch "$SAM31_CACHE_DIR/.sam31_cache_staged"
    else
        echo "[SAM31 Stage] Reusing staged $SAM31_CACHE_DIR"
    fi
    flock -u 9
    exec 9>&-
    export MUSELIDAR_SAM31_CACHE="$SAM31_CACHE_DIR"
fi

export MUSELIDAR_DATA_ROOT="$DATA_DIR"
echo "[Run] Pretraining config=$CONFIG_PATH on $(hostname) (GPUs=$NPROC, venv=$VENV_DIR) with dataroot=$DATA_DIR"
if [ "$NPROC" -gt 1 ]; then
    torchrun --standalone --nproc_per_node="$NPROC" scripts/pretrain_3d.py --config "$CONFIG_PATH" --dataroot "$DATA_DIR" "$@"
else
    python -u scripts/pretrain_3d.py --config "$CONFIG_PATH" --dataroot "$DATA_DIR" "$@"
fi
