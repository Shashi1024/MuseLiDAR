# MuseLiDAR — HPC & Engineering Bible (`AGENTS.md`)

> **Single Source of Truth for all future agent & developer sessions.**  
> **Rule 1:** Read this entire file before running any command, editing code, or submitting SLURM jobs. Never waste time re-probing Ada HPC limits, paths, or mounts.

---

## 1. Project Overview & 5-Track Architecture

**MuseLiDAR** is the unified IIIT-H Mobile Robotics & Meta Global AI Hackathon codebase for self-supervised 2D-to-3D LiDAR representation learning on **nuScenes** (`v1.0-mini` & `v1.0-trainval` + `nuScenes-lidarseg`, 16 official semantic classes).

All **5 experimental tracks** share the exact same 5-step LiDAR-to-camera projection geometry (`geometry/`), parallax bleed handling (`geometry/parallax_bleed.py`), and `WaffleIron` 3D point-cloud backbone (`models/waffleiron.py`):

| Track | Phase | Description | Status |
| :--- | :--- | :--- | :--- |
| **1. Random Init** | Supervised Baseline (Steps 1–5) | Train `WaffleIron` end-to-end from scratch with CE + Lovász-Softmax | **Implemented** |
| **2. BEVContrast** | 3D Pretraining (Step 6) | BEV spatial contrastive pretraining on point features (`losses/bevcontrast_loss.py`, `scripts/pretrain_3d.py`) | **Implemented (Step 6)** |
| **3. SLidR** | 2D→3D Pretraining (Steps 6–8) | Superpixel-driven LiDAR-to-camera contrastive distillation | Placeholder (`losses/slidr_loss.py`) |
| **4. ScaLR** | 2D→3D Pretraining (Steps 6–8) | Scalable DINOv2 foundation-model distillation into WaffleIron | Placeholder (`losses/scalr_loss.py`) |
| **5. MuseLiDAR** | 2D→3D Pretraining (Steps 6–8) | Parallax-bleed-aware & frustum-weighted 2D→3D distillation | Placeholder (`losses/muselidar_loss.py`) |

---

## 2. Ada HPC Infrastructure & 3-Tier Storage Layout

### Verified Storage Tiers (Do NOT Violate Quotas or Visibility Rules)

| Tier | Path | Quota / Capacity | Visibility | Retention / Backup | What Goes Here |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Workspace & Active Outputs** | `/home2/$USER/MuseLiDAR` | **50 GB** (~5–7 GB used) | Login (`ada-gw1`) + Compute nodes *(broken on `gnode069`)* | Daily backup, **never deleted** | Git repo, `.venv`, configs, SLURM scripts, `.cache_archives/` (`lidarseg-all` + `trainval01` LiDAR patch), **active** `outputs/` (~160 MB/run). **NO unpacked raw datasets or download caches!** |
| **Tier 2: Long-Term Vault** | `/share1/$USER/` | **100 GB** (**3,000 file limit!**) | **Login node (`ada-gw1`) ONLY** *(NOT mounted on `gnodeXX`!)* | Never deleted | Dataset archives (`datasets/*.tgz`, `*.tar*`) & archived finished runs (`MuseLiDAR_storage/outputs/*.tar.gz`). **Never unpack raw datasets here (3k inode limit)!** |
| **Tier 3: Shared Cluster Backups** | `/share7/dataset_backups/` & `/share3/dataset/nuscenes` | Read-Only NFS | `/share7` on Login + **All compute nodes**; `/share3` **Login only** | Permanent | `/share7/dataset_backups/nuscenes_v1.0.tar.gz` (**55.14 GB uncompressed POSIX tar** — extract with `tar -xf`, missing 84 scenes / `3,337` `LIDAR_TOP` keyframes from `trainval01`). Patched using `/share3/dataset/nuscenes/v1.0-trainval01_blobs.tar` -> `.cache_archives/nuscenes_trainval01_lidar_samples.tar`. |
| **Tier 4: Ephemeral Node-Local Scratch** | `/ssd_scratch/$USER` (preferred) & `/scratch/$USER` | **880 GB** SSD / **1.8 TB** HDD | **Local to each individual `gnodeXX`** *(does NOT exist on `ada-gw1`!)* | **Purged 7 days after `ctime`** | Unpacked active `nuscenes` datasets & all runtime caches (`TORCH_HOME`, `HF_HOME`, `WANDB_DIR`, `MPLCONFIGDIR`). |

> **CRITICAL MOUNT WARNING:** `/share1` and `/share3` are **NOT mounted** on compute nodes (`gnodeXX`), and compute nodes have **no SSH private key** (`~/.ssh` only contains `authorized_keys`) for non-interactive `scp` back to `ada-gw1`.  
> Therefore:
> 1. **Never** symlink `MuseLiDAR/outputs` to `/share1/...` (compute jobs would crash with `FileNotFoundError`). Instead, keep active `outputs/` in `/home2/$USER/MuseLiDAR/outputs/` and periodically archive finished runs on `ada-gw1` to `/share1/$USER/MuseLiDAR_storage/outputs/` using `scripts/archive_to_share1.sh`.
> 2. **Trainval data staging (All 34,149 Scans Complete):** Every compute job (`scripts/slurm_train.sh` and `scripts/slurm_pretrain.sh`) stages `v1.0-trainval` onto node-local `/ssd_scratch/$USER/datasets/nuscenes` in **3 layers**:
>    - Layer A: `tar -xf /share7/dataset_backups/nuscenes_v1.0.tar.gz --strip-components=1` (2 Hz cameras + 30,774 LiDAR scans + maps + JSON tables).
>    - Layer B: `tar -xf .cache_archives/nuscenes_trainval01_lidar_samples.tar` (adds the missing `3,337` `samples/LIDAR_TOP` keyframes from `v1.0-trainval01_blobs.tar`, completing **34,149 / 34,149** scans).
>    - Layer C: `tar -xjf .cache_archives/nuScenes-lidarseg-all-v1.0.tar.bz2` (adds all **34,149** `lidarseg/v1.0-trainval/*.bin` labels & overwrites `v1.0-trainval/category.json` with `"index"`; required for downstream evaluation/training).

### Verified Environment & Cache Variables

- **Activate Python environment** (works on `ada-gw1` and all compute nodes):
  ```bash
  cd /home2/$USER/MuseLiDAR
  source .venv/bin/activate
  ```
- **Installed versions:** Python `3.10.22`, `torch==2.4.1+cu121`, `torchvision==0.19.1+cu121`, `nuscenes-devkit==1.2.0`, `numpy==1.26.4`, `scipy==1.15.3`, `wandb==0.31.2`, `pyyaml==6.0.4`.
- **CRITICAL TLS / Network Fix for Compute Nodes:**
  `ada-gw1` (RHEL) exports `SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt` and `NODE_EXTRA_CA_CERTS=/etc/pki/tls/certs/ca-bundle.crt`. SLURM propagates these to Ubuntu 22.04 compute nodes where that path does not exist, breaking HTTPS (`curl: (77)`). Compute nodes **DO** have full outbound internet (including `api.wandb.ai` and `pypi.org`) once unset!
  Always include in every `srun`/`sbatch` script:
  ```bash
  unset SSL_CERT_FILE NODE_EXTRA_CA_CERTS
  ```
- **Mandatory Cache Exports (Zero `/home2` Bloat):**
  ```bash
  export UV_CACHE_DIR="/tmp/uv-cache-$USER"
  export PIP_CACHE_DIR="/tmp/pip-cache-$USER"
  export UV_LINK_MODE=copy
  export TORCH_HOME="/scratch/$USER/.cache/torch"
  export HF_HOME="/scratch/$USER/.cache/huggingface"
  export WANDB_DIR="/scratch/$USER/.cache/wandb"
  export WANDB_CACHE_DIR="/scratch/$USER/.cache/wandb_cache"
  export MPLCONFIGDIR="/scratch/$USER/.cache/matplotlib"
  mkdir -p "$TORCH_HOME" "$HF_HOME" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$MPLCONFIGDIR"
  ```
- **W&B Authentication:** Logged in via `~/.netrc` (visible on login + compute nodes; project name: `MuseLiDAR`). Never write API keys into git-tracked files.

---

## 3. SLURM Hardware, Limits & Exact Templates

### Cluster & Account Limits (`sacctmgr show qos medium`)
- **Account:** `-A research`
- **QoS:** `--qos=medium` (Priority 20)
- **Partition:** `--partition=u22` *(Default. **NEVER** use `u22-cpu` — restricted to `devalab`!)*
- **Node Exclusion (MANDATORY):** Always exclude `gnode069` (`/home2` mount broken). `slurm_train.sh` and `slurm_pretrain.sh` also explicitly exclude the older `gnode001..gnode042` nodes (note SLURM does not allow non-existent gaps in range brackets like `gnode[001-040]`) so training targets **`RTX 2080 Ti` (`gnode[043-092]`)**.
- **GPU Split on `u22`:**
  - `gnode[001-040]`: `4x NVIDIA GeForce GTX 1080 Ti` (11 GB VRAM each, Pascal `sm_61`) — requires PyTorch `<= cu121` (`2.4.1+cu121` installed).
  - `gnode[043-092]`: `4x NVIDIA GeForce RTX 2080 Ti` (11 GB VRAM each, Turing `sm_75`, FP16 Tensor Cores).
- **Resource Ceilings:**
  - `MaxTRESPU`: `cpu=40`, `gres/gpu=4`, `mem=125000M` (~122 GB RAM across all active jobs)
  - Recommended ratio: `-c 10 --mem-per-cpu=3000M` (30 GB RAM) per GPU (`MaxMemPerCPU=3000`); `NuScenes(v1.0-trainval)` JSON metadata alone takes **~8.4 GB RSS** at startup before `del nusc; gc.collect()` frees it to `~2.6 GB`, so never use `<16 GB` total RAM on single-GPU `trainval` runs (`4 * 30 GB = 120 GB <= 125,000M` allows 4 concurrent 1-GPU jobs or 1× 4-GPU DDP job).
  - Max walltime: `4-00:00:00` (`sbatch`), `06:00:00` (`srun --pty`), default `01:00:00` if `--time` omitted
  - Concurrency guidance: max 4 running / 8 submitted jobs (QoS hard cap 20)

### Quick Interactive GPU Test (`srun`)
```bash
srun --pty --partition=u22 -A research --qos=medium --exclude=gnode069 \
  --gres=gpu:1 -c 10 --mem-per-cpu=3000M --time=02:00:00 bash -l
```
Inside the interactive shell:
```bash
unset SSL_CERT_FILE NODE_EXTRA_CA_CERTS
cd /home2/$USER/MuseLiDAR && source .venv/bin/activate
```

### Batch Job Submission (`sbatch`)
Use [scripts/slurm_train.sh](scripts/slurm_train.sh), [scripts/slurm_pretrain.sh](scripts/slurm_pretrain.sh), or [scripts/slurm_smoke.sh](scripts/slurm_smoke.sh) (both `slurm_train.sh` and `slurm_pretrain.sh` auto-detect multi-GPU allocations and switch to `torchrun` DDP cleanly):
```bash
# Single-GPU RTX 2080 Ti downstream run (e.g., 1% / 10% / Linear Probe):
sbatch scripts/slurm_train.sh configs/1pct.yaml --exp_name wi48_random_1pct

# 4-GPU RTX 2080 Ti DDP downstream or pretraining run (e.g., 100% / Pretrain):
sbatch --gres=gpu:4 -c 40 --mem-per-cpu=3000M scripts/slurm_pretrain.sh configs/pretrain_bevcontrast.yaml --exp_name bevcontrast_wi48_pretrain
```

---

## 4. Strict Operational Rules for All Agents

1. **Read `AGENTS.md` first:** Never waste turns re-discovering cluster paths, quotas, or SLURM flags already documented above.
2. **Protect Verified Math:** **NEVER** modify verified mathematical formulas in `geometry/projection.py`, `geometry/parallax_bleed.py`, `models/waffleiron.py`, or `losses/supervised_loss.py` without explicit user approval.
3. **Mandatory Smoke Test Gate:** **NEVER** submit a multi-hour SLURM training run (`1%`, `10%`, `100%`) before `python scripts/smoke_test.py` passes on a GPU compute node (< 60s end-to-end check).
4. **No Heavy Compute on `ada-gw1`:** Never run PyTorch training, heavy preprocessing, or multi-GB archive extraction on the login node (`ada-gw1`). Always use `srun` or `sbatch` on `u22`.
5. **Keep `/home2` & `/share1` Clean:** Store unpacked datasets only in `/ssd_scratch/$USER` or `/scratch/$USER`, caches in `/scratch/$USER/.cache`, and never store secrets/API keys inside the repository.
6. **NuScenes-lidarseg Parity Note:** `models/waffleiron.py` defaults (`layer_norm=False, mask_out_of_fov=False`) match the verified Kaggle notebook 1:1. Toggle `layer_norm=True` / `mask_out_of_fov=True` only via YAML config or explicit CLI flags.

---

## 5. Strict Scientific Invariants & Benchmark Reference

Every controlled experiment across all **5 tracks** (`Random Init`, `BEVContrast`, `SLidR`, `ScaLR`, `MuseLiDAR`) **MUST** obey these two non-negotiable scientific invariants (enforced via runtime assertions in code):

### Invariant 1 — 100% Identical Locked Dataset Splits (`data/splits.py`)
All methods MUST pre-train, fine-tune, linear-probe, and evaluate on the exact same deterministic scene lists (`LOCKED_SPLIT_HASHES` in `data/splits.py`). `get_split_sample_indices(..., return_metadata=True)` verifies `split_hash` at startup and writes `"split_hash"` into every run's `summary.json`:

| Version | Split | Train Scenes (Scans) | Val Scenes (Scans) | Locked `split_hash` (`sha256[:16]`) |
| :--- | :--- | :---: | :---: | :---: |
| `v1.0-mini` | `mini` | `8` (`323`) | `2` (`81`) | `f6a69fce0e427821` |
| `v1.0-trainval` | `pretrain` | `600` (`24,109`) | `100` (`4,021`, SLidR custom val) | `af1c6d42b8ed9a15` |
| `v1.0-trainval` | `1pct` | `7` (`283`, `skip_step=100`) | `150` (`6,019`) | `54d1917031452c5c` |
| `v1.0-trainval` | `10pct` | `70` (`2,817`, `skip_step=10`) | `150` (`6,019`) | `9664a4010cd5b979` |
| `v1.0-trainval` | `100pct` | `700` (`28,130`) | `150` (`6,019`) | `666ea76166c681cc` |

### Invariant 2 — Locked Canonical `WaffleIron-48-256` Backbone (`scripts/train_downstream.py`, `scripts/pretrain_3d.py`)
- Every real `v1.0-trainval` run (`1%`, `10%`, `100%`, `linear_probe`, and SSL pre-training) **MUST** use `WaffleIron(depth=48, channels=256)` (**`6,839,844` parameters**, `fov_min=(-50, -50, -5)`, `fov_max=(50, 50, 5)`, `resolution=0.6`, `k_neighbors=16`).
- Enforced by `assert_canonical_backbone(model)` on all `v1.0-trainval` runs unless `--smoke_test` or `--allow_non_canonical_backbone` is explicitly passed for debugging.

### Benchmark & Reporting Tools
- **Official Literature Numbers & Hyperparameters:** See `BENCHMARKS_AND_CONFIGS.md` (`Random Init`, `BEVContrast`, `SLidR`, `ScaLR` across `LP / 1% / 10% / 100%`).
- **Pre-training (Step 6 BEVContrast):** `scripts/pretrain_3d.py --method bevcontrast --config configs/pretrain_bevcontrast.yaml` (`15` epochs matched parity budget, `max_points=20000`) saves `ckpts/pretrained_backbone.pth` & `plots/bevcontrast_ssl_report.png`.
- **Report & PPT Plotting:** Both `train_downstream.py` and `pretrain_3d.py` auto-generate high-DPI plots in `outputs/<exp_name>/plots/`. Re-plot or build cross-method bar charts anytime via:
  ```bash
  python scripts/plot_run.py --exp_dirs outputs/<run1> outputs/<run2> --compare_out outputs/comparison_miou.png
  ```
