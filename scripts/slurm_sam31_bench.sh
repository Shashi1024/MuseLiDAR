#!/bin/bash
#SBATCH --job-name=sam31_bench
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --exclude=gnode001,gnode002,gnode003,gnode004,gnode005,gnode006,gnode007,gnode008,gnode011,gnode012,gnode017,gnode020,gnode021,gnode022,gnode023,gnode025,gnode026,gnode027,gnode028,gnode029,gnode031,gnode033,gnode034,gnode035,gnode036,gnode038,gnode040,gnode041,gnode042,gnode066,gnode069,gnode076,gnode092
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=02:00:00
#SBATCH --output=/home2/%u/MuseLiDAR/logs/sam31_bench_%j.out
#SBATCH --error=/home2/%u/MuseLiDAR/logs/sam31_bench_%j.err

set -euo pipefail

# 1. Clean RHEL cert vars inherited from ada-gw1 so Ubuntu compute nodes have HTTPS access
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
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$MPLCONFIGDIR"

REPO_ROOT="/home2/$USER/MuseLiDAR"
mkdir -p "$REPO_ROOT/logs"
cd "$REPO_ROOT"

# 2. Fail-fast HF token sync (HF_HOME overrides ~/.cache/huggingface on compute nodes)
if [ -s "$HOME/.hf_token" ]; then
    tr -d ' \t\r\n' < "$HOME/.hf_token" > "$HF_HOME/token"
elif [ -s "$HOME/.cache/huggingface/token" ]; then
    tr -d ' \t\r\n' < "$HOME/.cache/huggingface/token" > "$HF_HOME/token"
elif [ -s "$HF_HOME/token" ]; then
    true
else
    echo "ERROR: Missing HuggingFace token for gated facebook/sam3.1!" >&2
    echo "Fix on login node: chmod 600 ~/.hf_token ~/.cache/huggingface/token before submitting." >&2
    exit 1
fi
chmod 600 "$HF_HOME/token"
export HF_TOKEN="$(cat "$HF_HOME/token")"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"

# 3. Verify GPU allocation & main training .venv (never modified)
source "$REPO_ROOT/.venv/bin/activate"
if ! python -c "from utils.distributed import cli_cuda_preflight; cli_cuda_preflight()"; then
    nvidia-smi 2>&1 || true
    exit 1
fi
NPROC=$(python -c "import torch; print(torch.cuda.device_count())")
echo "[Node] host=$(hostname) | GPUs=$NPROC | job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv || nvidia-smi -L || true

# 4. Stage v1.0-trainval + v1.0-mini on node-local /ssd_scratch
SCRATCH_BASE=$(bash "$REPO_ROOT/scripts/resolve_scratch_dir.sh")
DATA_DIR="$SCRATCH_BASE/datasets/nuscenes"
bash "$REPO_ROOT/scripts/stage_nuscenes.sh" "$DATA_DIR"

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

echo "=================================================================="
echo "[1/5] GPU Verification: MuseLiDAR Smoke Test & Step 8 Math Parity"
echo "=================================================================="
python -u scripts/smoke_test.py --dataroot "$DATA_DIR" --wandb_mode disabled
python -u scripts/test_muselidar_parity.py --dataroot "$DATA_DIR"

echo "=================================================================="
echo "[2/5] Setup Isolated Python 3.12 SAM 3.1 Env (.venv_sam3)"
echo "=================================================================="
if [ ! -x "$REPO_ROOT/.venv_sam3/bin/python" ] || ! "$REPO_ROOT/.venv_sam3/bin/python" -c "
import torch, numpy, pycocotools, psutil, pandas, sklearn, hydra, omegaconf, cachetools
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_multiplex_video_predictor, download_ckpt_from_hf
assert numpy.__version__.startswith('1.') and torch.cuda.is_available()
" 2>/dev/null; then
    bash "$REPO_ROOT/scripts/setup_sam3_env.sh"
else
    echo "[SAM3 Env] Reusing healthy CUDA .venv_sam3 (all SAM 3.1 imports verified)"
fi

echo "=================================================================="
echo "[3/5] 4-GPU Multi-Aspect Local SAM 3.1 Caching Benchmark"
echo "=================================================================="
BENCH_CACHE_DIR="$SCRATCH_BASE/sam31_bench_cache"
REPORT_DIR="outputs/sam31_benchmark_report"
rm -rf "$REPORT_DIR"
mkdir -p "$REPORT_DIR"

"$REPO_ROOT/.venv_sam3/bin/python" -u scripts/benchmark_sam31_local.py \
    --dataroot "$DATA_DIR" \
    --cache_out_dir "$BENCH_CACHE_DIR" \
    --report_dir "$REPORT_DIR" \
    --num_gpus "$NPROC" \
    --shard_scenes 4

echo "=================================================================="
echo "[4/5] Real SAM 3.1 .npz -> MuseLiDAR Pretrain + LP/FT E2E Handoff"
echo "=================================================================="
source "$REPO_ROOT/.venv/bin/activate"
python -u - "$DATA_DIR" "$BENCH_CACHE_DIR" <<'PYEOF'
import os, sys
from nuscenes.nuscenes import NuScenes
from data.splits import get_split_sample_indices
from data.dataset import CAM_NAMES

dataroot, cache_dir = sys.argv[1], sys.argv[2]
nusc = NuScenes(version="v1.0-trainval", dataroot=dataroot, verbose=False)
idx = get_split_sample_indices(nusc, "pretrain", return_metadata=True)["train_indices"][:2]
hits = sum(
    1 for s_i in idx for cam in CAM_NAMES
    if os.path.isfile(os.path.join(cache_dir, f"{nusc.sample[s_i]['token']}_{cam}.npz"))
)
print(f"[Cache Verify] Real SAM 3.1 .npz hits on train_idx[:2]: {hits}/{len(idx) * len(CAM_NAMES)}")
assert hits == len(idx) * len(CAM_NAMES), "Expected 100% SAM 3.1 cache hits on sample 0..1!"
PYEOF

python -u scripts/pretrain_3d.py \
    --method muselidar \
    --config configs/pretrain_muselidar.yaml \
    --version v1.0-trainval \
    --split pretrain \
    --dataroot "$DATA_DIR" \
    --smoke_test \
    --mask_type sam31 \
    --mask_cache_dir "$BENCH_CACHE_DIR" \
    --exp_name sam31_e2e_smoke \
    --wandb_mode disabled

test -f outputs/sam31_e2e_smoke/ckpts/pretrained_backbone.pth
test -f outputs/sam31_e2e_smoke/plots/weights_visualization.png

python -u scripts/train_downstream.py \
    --config configs/mini_smoke.yaml \
    --dataroot "$DATA_DIR" \
    --mode linear_probe \
    --pretrained_ckpt outputs/sam31_e2e_smoke/ckpts/pretrained_backbone.pth \
    --exp_name sam31_e2e_lp_smoke \
    --smoke_test \
    --wandb_mode disabled \
    --no_plots

python -u scripts/train_downstream.py \
    --config configs/mini_smoke.yaml \
    --dataroot "$DATA_DIR" \
    --mode finetune \
    --pretrained_ckpt outputs/sam31_e2e_smoke/ckpts/pretrained_backbone.pth \
    --exp_name sam31_e2e_ft_smoke \
    --smoke_test \
    --wandb_mode disabled \
    --no_plots

echo "=================================================================="
echo "[5/5] Final Cleanup & Report Ready"
echo "=================================================================="
if [ -f "$REPORT_DIR/sam31_comparison_grid.png" ]; then
    rm -rf "$REPORT_DIR/_previews"
fi
ls -lh "$REPORT_DIR" outputs/sam31_e2e_smoke/plots outputs/sam31_e2e_smoke/ckpts
echo "[DONE] SAM 3.1 4-GPU benchmark & MuseLiDAR E2E suite completed successfully!"
