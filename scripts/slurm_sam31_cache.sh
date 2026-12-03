#!/bin/bash
#SBATCH --job-name=sam31_cache
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --exclude=gnode001,gnode002,gnode003,gnode004,gnode005,gnode006,gnode007,gnode008,gnode011,gnode012,gnode017,gnode020,gnode021,gnode022,gnode023,gnode025,gnode026,gnode027,gnode028,gnode029,gnode031,gnode033,gnode034,gnode035,gnode036,gnode038,gnode040,gnode041,gnode042,gnode066,gnode069,gnode076,gnode092
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=40
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=1-12:00:00
#SBATCH --output=/home2/%u/MuseLiDAR/logs/sam31_cache_%j.out
#SBATCH --error=/home2/%u/MuseLiDAR/logs/sam31_cache_%j.err

set -euo pipefail

# Full-dataset 4-GPU + 38-CPU sharded SAM 3.1/SAM 3 caching (winner config from 115265 benchmark).
# Usage:
#   Friend account (`warlu`): sbatch scripts/slurm_sam31_cache.sh half_a   # shards 0..3 of 8 (300 scenes)
#   Your account (`samanvith`): sbatch scripts/slurm_sam31_cache.sh half_b # shards 4..7 of 8 (300 scenes)
#   Single-account full run:   sbatch scripts/slurm_sam31_cache.sh all    # shards 0..3 of 4 (600 scenes)

MODE="${1:-half_a}"
case "$MODE" in
    half_a) SHARD_OFFSET=0; TOTAL_SHARDS=8 ;;
    half_b) SHARD_OFFSET=4; TOTAL_SHARDS=8 ;;
    all)    SHARD_OFFSET=0; TOTAL_SHARDS=4 ;;
    *)
        echo "ERROR: Invalid mode '$MODE'. Expected: half_a | half_b | all" >&2
        exit 1
        ;;
esac

unset SSL_CERT_FILE NODE_EXTRA_CA_CERTS
export UV_CACHE_DIR="/tmp/uv-cache-$USER"
export PIP_CACHE_DIR="/tmp/pip-cache-$USER"
export UV_LINK_MODE=copy
export PYTHONUNBUFFERED=1
# Prevent OpenMP/MKL thread oversubscription across 4 GPU procs + 32 CPU SLIC workers
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_HOME="/scratch/$USER/.cache/torch"
export HF_HOME="/scratch/$USER/.cache/huggingface"
export WANDB_DIR="/scratch/$USER/.cache/wandb"
export WANDB_CACHE_DIR="/scratch/$USER/.cache/wandb_cache"
export MPLCONFIGDIR="/scratch/$USER/.cache/matplotlib"
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$MPLCONFIGDIR"

REPO_ROOT="/home2/$USER/MuseLiDAR"
mkdir -p "$REPO_ROOT/logs" "$REPO_ROOT/cache_parts" "$REPO_ROOT/.cache_archives/sam3_hf"
cd "$REPO_ROOT"

# HF token sync (needed only if local shared sam3.pt wasn't staged yet)
if [ -s "$HOME/.hf_token" ]; then
    tr -d ' \t\r\n' < "$HOME/.hf_token" > "$HF_HOME/token"
    chmod 600 "$HF_HOME/token"
    export HF_TOKEN="$(cat "$HF_HOME/token")"
    export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
elif [ -s "$HOME/.cache/huggingface/token" ]; then
    tr -d ' \t\r\n' < "$HOME/.cache/huggingface/token" > "$HF_HOME/token"
    chmod 600 "$HF_HOME/token"
    export HF_TOKEN="$(cat "$HF_HOME/token")"
    export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi

# Verify GPU allocation & main .venv
source "$REPO_ROOT/.venv/bin/activate"
if ! python -c "from utils.distributed import cli_cuda_preflight; cli_cuda_preflight()"; then
    nvidia-smi 2>&1 || true
    exit 1
fi
NPROC=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$NPROC" -lt 4 ]; then
    echo "ERROR: Expected 4 GPUs, got NPROC=$NPROC" >&2
    exit 1
fi
echo "[Node] host=$(hostname) | mode=$MODE (offset=$SHARD_OFFSET total_shards=$TOTAL_SHARDS) | GPUs=$NPROC | CPUs=${SLURM_CPUS_PER_TASK:-38}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || nvidia-smi -L || true

# Stage v1.0-trainval on node-local NVMe scratch
SCRATCH_BASE=$(bash "$REPO_ROOT/scripts/resolve_scratch_dir.sh")
DATA_DIR="$SCRATCH_BASE/datasets/nuscenes"
bash "$REPO_ROOT/scripts/stage_nuscenes.sh" "$DATA_DIR"

# Persistent shared sam3.pt on /home2 (never re-fetched on restarts or node switches)
SHARED_CKPT="$REPO_ROOT/.cache_archives/sam3_hf/sam3.pt"
EXPECTED_BYTES=3450062241
if [ ! -s "$SHARED_CKPT" ] || [ "$(stat -c%s "$SHARED_CKPT")" -ne "$EXPECTED_BYTES" ]; then
    if [ -z "${HF_TOKEN:-}" ]; then
        echo "ERROR: $SHARED_CKPT missing/incomplete and no HF_TOKEN found!" >&2
        exit 1
    fi
    echo "[Ckpt] Downloading facebook/sam3/sam3.pt once to shared $SHARED_CKPT ..."
    curl -fL -H "Authorization: Bearer $HF_TOKEN" \
        "https://huggingface.co/facebook/sam3/resolve/main/sam3.pt" \
        -o "$SHARED_CKPT.tmp"
    mv -f "$SHARED_CKPT.tmp" "$SHARED_CKPT"
    chmod 644 "$SHARED_CKPT"
fi
NODE_CKPT="$SCRATCH_BASE/sam3.pt"
cp -f "$SHARED_CKPT" "$NODE_CKPT"
echo "[Ckpt] Staged local NVMe checkpoint: $NODE_CKPT ($(du -h "$NODE_CKPT" | cut -f1))"

# Ensure isolated Python 3.12 SAM3 env (.venv_sam3) is healthy & CUDA-enabled
if [ ! -x "$REPO_ROOT/.venv_sam3/bin/python" ] || ! "$REPO_ROOT/.venv_sam3/bin/python" -c "
import torch, numpy, pycocotools, psutil, pandas, sklearn, hydra, omegaconf, cachetools
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
assert numpy.__version__.startswith('1.') and torch.cuda.is_available()
" 2>/dev/null; then
    bash "$REPO_ROOT/scripts/setup_sam3_env.sh"
fi

# Split available SLURM CPUs cleanly: leave 6 CPUs for GPU/OS drivers -> 8 post-workers per GPU on 38-CPU nodes
TOTAL_CPUS="${SLURM_CPUS_PER_TASK:-38}"
POST_WORKERS=$(( (TOTAL_CPUS - 6) / NPROC ))
if [ "$POST_WORKERS" -lt 4 ]; then POST_WORKERS=4; fi
echo "[Pool] Launching $NPROC parallel GPU shards with --post_workers=$POST_WORKERS CPU SLIC workers each"

IFS=',' read -ra GPU_TOKENS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
SCRATCH_CACHE_ROOT="$SCRATCH_BASE/sam31_full_cache"
mkdir -p "$SCRATCH_CACHE_ROOT"

PIDS=()
SHARD_IDS=()
for LOCAL_GPU in 0 1 2 3; do
    S_ID=$((SHARD_OFFSET + LOCAL_GPU))
    GPU_DEV="${GPU_TOKENS[$LOCAL_GPU]:-$LOCAL_GPU}"
    SHARD_OUT="$SCRATCH_CACHE_ROOT/shard_${S_ID}"
    CKPT_TAR="$REPO_ROOT/cache_parts/sam31_shard_${S_ID}.tar"
    SHARD_LOG="$REPO_ROOT/logs/sam31_cache_${SLURM_JOB_ID:-local}_shard${S_ID}.log"

    echo "[Launch] GPU=$GPU_DEV -> shard_id=$S_ID/$TOTAL_SHARDS | tar=$CKPT_TAR"
    CUDA_VISIBLE_DEVICES="$GPU_DEV" \
        "$REPO_ROOT/.venv_sam3/bin/python" -u "$REPO_ROOT/scripts/cache_sam31_local.py" \
        --version v1.0-trainval \
        --split pretrain \
        --dataroot "$DATA_DIR" \
        --out_dir "$SHARD_OUT" \
        --backend sam3_image \
        --checkpoint_path "$NODE_CKPT" \
        --dtype float16 \
        --score_thresh 0.35 \
        --compile \
        --post_workers "$POST_WORKERS" \
        --torch_threads 1 \
        --num_shards "$TOTAL_SHARDS" \
        --shard_id "$S_ID" \
        --checkpoint_tar "$CKPT_TAR" \
        --checkpoint_every_clips 24 \
        > "$SHARD_LOG" 2>&1 &
    PIDS+=($!)
    SHARD_IDS+=("$S_ID")
done

FAILED=0
for i in "${!PIDS[@]}"; do
    PID="${PIDS[$i]}"
    S_ID="${SHARD_IDS[$i]}"
    if wait "$PID"; then
        echo "[Shard $S_ID DONE] Completed cleanly."
    else
        echo "[Shard $S_ID FAILED] Check logs/sam31_cache_${SLURM_JOB_ID:-local}_shard${S_ID}.log!" >&2
        tail -n 30 "$REPO_ROOT/logs/sam31_cache_${SLURM_JOB_ID:-local}_shard${S_ID}.log" >&2 || true
        FAILED=1
    fi
done

if [ "$FAILED" -ne 0 ]; then
    echo "ERROR: One or more shards failed! Partial checkpoints saved safely in cache_parts/ for resume." >&2
    exit 1
fi

echo "=================================================================="
echo "[COMPLETE] All shards finished for mode=$MODE!"
ls -lh "$REPO_ROOT/cache_parts/"sam31_shard_*.tar
echo "=================================================================="
