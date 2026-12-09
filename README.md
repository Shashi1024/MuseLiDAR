# MuseLiDAR: Unified 3D Contrastive & 2D-to-3D Distillation for nuScenes LiDAR Segmentation

Official implementation and controlled benchmark repository for **MuseLiDAR**, evaluating label-efficient 3D semantic segmentation on **nuScenes-lidarseg** (16 semantic classes) across a locked **WaffleIron-48-256** (`6,839,844` parameters) backbone, paired with sparse-convolution baselines in the companion repository [Eureka200oK/MR-Project (`team-baseline`)](https://github.com/Eureka200oK/MR-Project).

- **Weights & Biases Logs:** https://wandb.ai/shashi-org1-iiith/MuseLiDAR
- **Companion Sparse-Conv Repository (`SR-UNet SLidR` & `MinkUNet34 BEVContrast`):** https://github.com/Eureka200oK/MR-Project

---

## 1. Key Results on nuScenes Validation (6,019 Scans)

All controlled **WaffleIron-48-256** SSL pretraining tracks share the identical 600-scene unlabeled split (`24,109` scans, SHA-256 prefix `af1c6d42b8ed9a15`) and a matched **15-epoch** pretraining budget on 4 GPUs (effective batch size 4).

| Track | Backbone | Pretraining | Linear Probe (20 ep) | 1% FT (45 ep) | 10% FT (45 ep) | 100% FT (20 ep) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Random Init | WaffleIron-48-256 (`ln=False`) | None | 11.94% *(11.84)* | 30.00% *(28.61)* | 57.43% *(57.43)* | 74.16% *(74.16)* |
| BEVContrast | WaffleIron-48-256 (`ln=False`) | 15 ep (3D InfoNCE) | 30.30% *(30.30)* | 30.98% *(29.94)* | 57.08% *(57.08)* | 74.46% *(74.46)* |
| ScaLR | WaffleIron-48-256 (`ln=True`) | 15 ep (DINOv2 ViT-B/14) | 62.54% *(62.51)* | 45.36% *(44.51)* | 61.14% *(60.76)* | 73.95% *(73.95)* |
| **MuseLiDAR** | WaffleIron-48-256 (`ln=True`) | 15 ep (SAM 3 + DINOv2) | **64.40%** *(64.34)* | **46.15%** *(44.23)* | **61.95%** *(61.95)* | **75.71%** *(75.71)* |

*Notes:* Entries report best validation checkpoint mIoU (`val_every=5`) with final-epoch mIoU in parentheses (`seed=42`). `1%` fine-tuning peaks around Epoch 5 before overfitting 7 scenes. `MuseLiDAR` prompts `SAM 3` with 13 driving concepts aligned to nuScenes categories alongside depth/edge trust weighting and region InfoNCE. Live curves are logged on [Weights & Biases](https://wandb.ai/shashi-org1-iiith/MuseLiDAR).

---

## 2. Repository Structure

```text
MuseLiDAR/
├── configs/                  # Locked YAML configs (linprob, 1pct, 10pct, 100pct, pretrain_*)
├── data/
│   ├── dataset.py            # nuScenes + nuScenes-lidarseg loader + cached SAM3/SLIC mask loader
│   └── splits.py             # Deterministic split lists & SHA-256 verification (LOCKED_SPLIT_HASHES)
├── geometry/
│   ├── projection.py         # Exact 5-step LiDAR -> ego_tl -> global -> ego_tc -> cam -> pixel
│   └── parallax_bleed.py     # Local P15 radial depth consistency & edge margin weights
├── losses/
│   ├── supervised_loss.py    # Weighted Cross-Entropy + Lovász-Softmax
│   ├── bevcontrast_loss.py   # 3D BEV contrastive InfoNCE loss
│   ├── scalr_loss.py         # Point-to-pixel DINOv2 cosine distillation
│   └── muselidar_loss.py     # Frustum-weighted point distillation + SAM3/SLIC region InfoNCE
├── models/
│   ├── waffleiron.py         # Canonical WaffleIron-48-256 (6,839,844 params)
│   └── teachers_2d.py        # Frozen DINOv2 and SAM 3 image-backbone feature extractors
└── scripts/
    ├── setup_env.sh          # One-command Python 3.10 + PyTorch 2.4.1+cu121 setup via uv
    ├── setup_sam3_env.sh     # Isolated Python 3.12 env for SAM 3 feature training and mask caching
    ├── smoke_test.py         # End-to-end projection, parity, and training smoke gate
    ├── pretrain_3d.py        # SSL pretraining CLI (bevcontrast, scalr, muselidar)
    ├── train_downstream.py   # Downstream fine-tuning & linear probing CLI
    ├── cache_sam31_local.py  # Distributed offline SAM 3 + SLIC (.npz) mask cache generator
    ├── benchmark_sam31_local.py # Local SAM 3 vs SAM 3.1 speed/VRAM/coverage benchmark
    └── plot_run.py           # High-DPI mIoU, per-class IoU, and BEV error visualization
```

---

## 3. Environment Setup

Requires Linux with an NVIDIA GPU (CUDA 12.1+ driver, $\ge 11\text{ GB}$ VRAM) and Python 3.10+.

```bash
git clone https://github.com/Shashi1024/MuseLiDAR.git
cd MuseLiDAR
bash scripts/setup_env.sh
source .venv/bin/activate
```

Optional Weights & Biases logging:
```bash
wandb login
# Or run any script offline with: --wandb_mode offline (or disabled)
```

---

## 4. Dataset Preparation (`nuScenes` + `nuScenes-lidarseg`)

1. Download **nuScenes** (`v1.0-mini` for fast smoke verification, or full `v1.0-trainval` for full training) and **nuScenes-lidarseg** from https://www.nuscenes.org/download.
2. Extract them into a common dataroot (e.g., `/path/to/datasets/nuscenes`) so that the directory contains `samples/`, `sweeps/`, `maps/`, `v1.0-trainval/` (or `v1.0-mini/`), and `lidarseg/`.
3. Verify that `category.json` inside `v1.0-trainval/` (or `v1.0-mini/`) includes the `"index"` field written by extracting `nuScenes-lidarseg` tables.

---

## 5. Verification & Smoke Tests

Always validate projection parity (`< 1e-4 px` vs `nuscenes-devkit`), `MuseLiDAR` loss equivalence/bleed suppression, and an end-to-end mini run before launching full training:

```bash
# Quick end-to-end verification on v1.0-mini
python scripts/smoke_test.py --config configs/mini_smoke.yaml --dataroot /path/to/datasets/nuscenes --wandb_mode disabled

# Dedicated MuseLiDAR GPU verification checks (Check A equivalence + Check B bleed suppression)
python scripts/test_muselidar_parity.py --dataroot /path/to/datasets/nuscenes
```

---

## 6. Reproducing Training & Evaluation

All commands below assume `--dataroot /path/to/datasets/nuscenes` (or `export MUSELIDAR_DATA_ROOT=/path/to/datasets/nuscenes`). When running `configs/10pct.yaml`, `configs/100pct.yaml`, or `configs/linprob.yaml` with 4-GPU `torchrun`, pass `--batch_size 1 --grad_accum_steps 1` to keep effective batch size `4`.

### A. Track 1: Supervised Random Init Baselines
```bash
# 1% Fine-Tuning (7 scenes / 283 scans, 45 epochs)
python scripts/train_downstream.py --config configs/1pct.yaml --exp_name wi48_random_1pct

# 10% Fine-Tuning (70 scenes / 2,817 scans, 45 epochs)
python scripts/train_downstream.py --config configs/10pct.yaml --exp_name wi48_random_10pct

# 100% Fine-Tuning (700 scenes / 28,130 scans, 20 epochs)
torchrun --standalone --nproc_per_node=4 scripts/train_downstream.py \
  --config configs/100pct.yaml --batch_size 1 --grad_accum_steps 1 --exp_name wi48_random_100pct

# Frozen Linear Probe (100% labels, 20 epochs)
torchrun --standalone --nproc_per_node=4 scripts/train_downstream.py \
  --config configs/linprob.yaml --batch_size 1 --grad_accum_steps 1 --exp_name wi48_random_linprob
```

### B. Track 2: BEVContrast (3D-Only SSL Pretraining)
```bash
# 1. Pretrain 15 epochs on the 600-scene SSL split
torchrun --standalone --nproc_per_node=4 scripts/pretrain_3d.py \
  --config configs/pretrain_bevcontrast.yaml --exp_name bevcontrast_wi48_pretrain

# 2. Downstream evaluation (add --batch_size 1 --grad_accum_steps 1 if running 4-GPU DDP)
torchrun --standalone --nproc_per_node=4 scripts/train_downstream.py \
  --config configs/1pct.yaml --batch_size 1 --grad_accum_steps 1 \
  --pretrained_ckpt outputs/bevcontrast_wi48_pretrain/ckpts/pretrained_backbone.pth \
  --exp_name wi48_bevcontrast_1pct
```

### C. Track 3: ScaLR (2D DINOv2 -> 3D Distillation)
*Note: ScaLR uses `--layer_norm` (`layer_norm: true` in `configs/pretrain_scalr.yaml`); pass `--layer_norm` during downstream runs to match the pretrained backbone.*

```bash
# 1. Pretrain 15 epochs with frozen DINOv2 ViT-B/14 teacher
torchrun --standalone --nproc_per_node=4 scripts/pretrain_3d.py \
  --config configs/pretrain_scalr.yaml --exp_name scalr_wi48_pretrain

# 2. Downstream evaluation (repeat for 1pct.yaml, 10pct.yaml, 100pct.yaml, linprob.yaml)
torchrun --standalone --nproc_per_node=4 scripts/train_downstream.py \
  --config configs/1pct.yaml --batch_size 1 --grad_accum_steps 1 \
  --layer_norm \
  --pretrained_ckpt outputs/scalr_wi48_pretrain/ckpts/pretrained_backbone.pth \
  --exp_name wi48_scalr_1pct
```

### D. Track 4: MuseLiDAR (SAM 3 Features + Parallax-Bleed-Aware Distillation)
1. **Optional Offline SAM 3 + SLIC Mask Caching** (caches all `144,654` training camera frames into `.npz` files; requires Meta `sam3.pt` checkpoint):
   ```bash
   bash scripts/setup_sam3_env.sh
   .venv_sam3/bin/python scripts/cache_sam31_local.py \
     --backend sam3_image --dataroot /path/to/datasets/nuscenes \
     --checkpoint_path /path/to/sam3.pt --out_dir /path/to/sam31_cache \
     --dtype float16 --compile --score_thresh 0.35
   ```
2. **Pretrain MuseLiDAR using frozen SAM 3 image features** (`configs/pretrain_muselidar.yaml` selects `teacher_type: sam3`; the 3D WaffleIron student is trained, while SAM 3 is frozen). SAM 3 features are extracted online, so use the isolated SAM3 environment and a GPU job. On ADA, from the repository root:
   ```bash
   bash scripts/setup_sam3_env.sh
   # Authenticate once after accepting the SAM 3 model terms on Hugging Face:
   .venv_sam3/bin/hf auth login
   # Authenticate W&B as well if online dashboard logging is desired:
   .venv_sam3/bin/wandb login
   # The ADA gateway may not mount node-local scratch; keep this checkpoint on shared /home2.
   CHECKPOINT_DIR="/home2/$USER/checkpoints"
   mkdir -p "$CHECKPOINT_DIR"
   .venv_sam3/bin/hf download facebook/sam3 sam3.pt \
     --local-dir "$CHECKPOINT_DIR"
   export SAM3_CHECKPOINT="$CHECKPOINT_DIR/sam3.pt"
   sbatch --export=ALL,MUSELIDAR_VENV=/home2/$USER/MuseLiDAR/.venv_sam3 \
     scripts/slurm_pretrain.sh configs/pretrain_muselidar.yaml \
     --sam3_checkpoint "$SAM3_CHECKPOINT" \
     --mask_cache_dir /path/to/sam31_cache \
     --exp_name muselidar_sam3_only_wi48_pretrain
   ```
   `--sam3_checkpoint` is optional if the job has Hugging Face access and authentication; in that case, omit it and the configured model download is used. SAM masks remain useful for MuseLiDAR's region loss and confidence weighting, but no DINOv2 features are loaded or used. The existing results table above is from the earlier SAM-mask + DINOv2-feature setup; this SAM3-feature-only run is a new experiment.
3. **Evaluate Downstream (`LP`, `1%`, `10%`, `100%`):**
   ```bash
   torchrun --standalone --nproc_per_node=4 scripts/train_downstream.py \
     --config configs/1pct.yaml --batch_size 1 --grad_accum_steps 1 \
     --layer_norm \
     --pretrained_ckpt outputs/muselidar_wi48_pretrain/ckpts/pretrained_backbone.pth \
     --exp_name wi48_muselidar_1pct
   ```

---

## 7. Plotting & Cross-Method Comparison

```bash
python scripts/plot_run.py \
  --exp_dirs outputs/wi48_random_100pct outputs/wi48_bevcontrast_100pct outputs/wi48_scalr_100pct outputs/wi48_muselidar_100pct \
  --compare_out outputs/comparison_miou.png
```
