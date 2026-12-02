# MuseLiDAR — Teammate Execution Runbook (`FRIEND_RUNBOOK.md`)

> **Zero-assumption step-by-step instructions for Ada HPC (`ada-gw1`).**  
> Follow these commands **in exact order**. Do not edit `data/splits.py`, `models/waffleiron.py`, `geometry/`, or training epoch budgets without coordinating first — every method must match `split_hash` and `WaffleIron-48-256` (`6,839,844` params).

---

## Strict Cluster Rules (Read First)
1. **NEVER run training or heavy `tar` extraction on `ada-gw1` (login node).** All compute runs via `sbatch` or `srun` on partition `u22`.
2. **Do NOT manually pass `--nodelist` / pick a `gnode` (and do NOT try `gnode093+`):** Nodes `gnode093–gnode118` (`~251 GB` RAM) are restricted to private partitions (`ihub`, `plafnet2`, `rrc`) that our `research` account cannot access. Every accessible GPU node on `u22` (`gnode001–gnode092`) has the exact same `128,600 MB` (~125.6 GB) node RAM, and `slurm_train.sh` / `slurm_pretrain.sh` already automatically target healthy `RTX 2080 Ti` nodes (`gnode[043-091]`, excluding slow/mislabeled `1080 Ti` `gnode001–042`, `gnode092` and broken `gnode066`, `gnode069`, `gnode076`). Do not override `#SBATCH --exclude` or `--mem-per-cpu`.
3. **Ada Account Ceiling (`-A research --qos=medium`):** Max **`4` GPUs**, **`40` CPUs**, **`125,000M` (~122 GB) RAM** total across all your running jobs (`30,000M` per 1-GPU job — verified peak RAM is `~10.2 GiB` for `1%`, so up to `4×` 1-GPU jobs fit simultaneously, or `1×` 4-GPU DDP job, or `2×` 2-GPU jobs).
4. **Never commit secrets or data:** `.gitignore` already excludes `.venv/`, `.cache_archives/`, `outputs/`, `logs/`, `.netrc`, and checkpoints.
5. **Always `git pull` before launching new jobs** if your teammate pushed bugfixes, and always check `tail -n 20 logs/train_<JOBID>.out` after staging completes to confirm the banner prints `GPUs=1 (NVIDIA GeForce RTX 2080 Ti)` (NEVER `(CPU)`).

---

## Active Assignment — Verify Completed Runs + Launch `ScaLR` (`1%`, `10%`, `LP`, `100%`)

*(Your environment, `.cache_archives/`, W&B team login, and smoke test are already set up — **follow Sections A–F strictly in order**. Keep your `1`-GPU and `4`-GPU runs consistent at `eff_bs=4`: pass `--batch_size 1 --grad_accum_steps 1` whenever launching `configs/linprob.yaml` or `configs/100pct.yaml` on `4`-GPU DDP!)*

### A. Verify All Finished `Random Init` & `BEVContrast` Runs (Step 7 Integrity Check)
```bash
cd /home2/$USER/MuseLiDAR
.venv/bin/python -c "
import json, os
expected = [
    ('wi48_random_1pct', 45, '54d1917031452c5c'),
    ('wi48_random_10pct', 45, '9664a4010cd5b979'),
    ('wi48_bevcontrast_1pct', 45, '54d1917031452c5c'),
    ('wi48_bevcontrast_10pct', 45, '9664a4010cd5b979'),
]
for exp, ep, h in expected:
    d = os.path.join('outputs', exp)
    s = json.load(open(os.path.join(d, 'summary.json')))
    assert s.get('last_epoch') == ep, f'{exp}: last_epoch={s.get(\"last_epoch\")} != {ep}'
    assert s['metadata'].get('split_hash') == h, f'{exp}: hash={s[\"metadata\"].get(\"split_hash\")} != {h}'
    assert s['metadata'].get('total_params') == 6839844, f'{exp}: params={s[\"metadata\"].get(\"total_params\")}'
    print(f'OK {exp:24s} | ep={s[\"last_epoch\"]} | best_ep={s[\"best_epoch\"]} | best_mIoU={s[\"best_miou\"]:.2f}%')
print('ALL 4 BASELINE RUNS VERIFIED!')
"
```
*(Report the printed `best_mIoU` lines back to your teammate! Do NOT delete any `outputs/` folders.)*

### B. Pull Latest Code & Check Queue State
```bash
cd /home2/$USER/MuseLiDAR
git pull --ff-only
git log -1 --oneline
echo "WANDB_ENTITY=$WANDB_ENTITY"
squeue -u $USER -o "%.8i %.12P %.10T %.8M %.8l %.12N %R"
```
- **Confirm:** `WANDB_ENTITY` is non-empty, and `squeue` shows `0` running jobs (all 4 GPUs / 40 CPUs / 125,000M free).

### C. Copy & Verify the Shared `ScaLR` Pretrained Backbone (`ada-gw1`)
Wait until your teammate confirms `/tmp/muselidar_ckpt_scalr.pth` is staged on `ada-gw1`, then run:
```bash
cd /home2/$USER/MuseLiDAR
mkdir -p ckpts_shared
cp /tmp/muselidar_ckpt_scalr.pth ckpts_shared/scalr_pretrained_backbone.pth
sha256sum ckpts_shared/scalr_pretrained_backbone.pth
ls -lh ckpts_shared/scalr_pretrained_backbone.pth
```
- **Expected SHA-256 (MUST match identically):**
  `04fb46cc05648880c8a9ce657ada36bd7319ebf991984711947e6b6df32ddb89`
- **Important:** `ScaLR` uses `layer_norm=True` (`6,839,844` params); `scripts/train_downstream.py` automatically detects `layer_norm=True` from `ckpts_shared/scalr_pretrained_backbone.pth`. Do NOT pass conflicting flags.
- Tell your teammate once `sha256sum` matches so they can remove `/tmp/muselidar_ckpt_scalr.pth`.

### D. Launch `ScaLR` Downstream Matrix (`1%`, `10%`, `100% LP` Now + `100% FT` Queued Behind)
Run these **exact** commands from `/home2/$USER/MuseLiDAR` (NO `--nodelist`, NO memory overrides):
```bash
cd /home2/$USER/MuseLiDAR

# 1. Start 1%, 10%, and 100% Linear Probe in parallel (3x 1-GPU jobs = 30 CPUs, 90,000M <= quota)
J1=$(sbatch --parsable scripts/slurm_train.sh configs/1pct.yaml --exp_name wi48_scalr_1pct --pretrained_ckpt ckpts_shared/scalr_pretrained_backbone.pth)
J2=$(sbatch --parsable scripts/slurm_train.sh configs/10pct.yaml --exp_name wi48_scalr_10pct --pretrained_ckpt ckpts_shared/scalr_pretrained_backbone.pth --val_every 5)
J3=$(sbatch --parsable scripts/slurm_train.sh configs/linprob.yaml --exp_name wi48_scalr_linprob --pretrained_ckpt ckpts_shared/scalr_pretrained_backbone.pth)

# 2. Queue 4-GPU DDP 100% FT cleanly behind J1, J2, J3 (auto-starts only after all 3 finish!)
# --batch_size 1 --grad_accum_steps 1 keeps effective_batch_size=4 identical to 1%/10%/LP
J4=$(sbatch --parsable --dependency=afterany:$J1:$J2:$J3 --gres=gpu:4 -c 40 --mem-per-cpu=3000M \
  scripts/slurm_train.sh configs/100pct.yaml --exp_name wi48_scalr_100pct \
  --pretrained_ckpt ckpts_shared/scalr_pretrained_backbone.pth --batch_size 1 --grad_accum_steps 1)

echo "Submitted: 1pct=$J1 | 10pct=$J2 | linprob=$J3 | 100pct(4GPU queued)=$J4"
squeue -u $USER -o "%.8i %.12P %.10T %.8M %.10C %.10m %.12N %R"
```

### E. Mandatory Post-Launch Verification (~5–15 Min After Start)
Check logs of `J1`, `J2`, `J3` (note `[Scratch]` fallback notice in `.err` is normal if `/ssd_scratch` was full):
```bash
head -n 40 logs/train_${J1}.out logs/train_${J2}.out logs/train_${J3}.out
tail -n 20 logs/train_${J1}.err logs/train_${J2}.err logs/train_${J3}.err
```
**Every running job's `.out` MUST show ALL 4 items:**
1. `[CUDA Check] host=gnode... available=True count=1 gpu=NVIDIA GeForce RTX ...` *(never `NONE`)*
2. `[Pretrained] Auto-matched model.layer_norm=True from ckpts_shared/scalr_pretrained_backbone.pth`
3. `[Pretrained] Loaded from ckpts_shared/scalr_pretrained_backbone.pth | missing=['classif.weight', 'classif.bias'] | unexpected=[]`
4. `GPUs=1 (NVIDIA GeForce RTX ...)` *(never `(CPU)`)* and `Epoch [01/...]` progress.

*(If any job ever fails `[CUDA Check]` or crashes with a Python traceback, cancel ONLY that failed job, release/update `$J4`'s dependency if needed (`scontrol update job $J4 Dependency=""` or `afterany:...`), and resubmit ONLY that job.)*

### F. Final Verify & Return Completed Runs (After Completion)
Once `J1`–`J4` finish, verify every output with **Step 7** (`last_epoch`: `45` for `1pct`/`10pct`, `20` for `linprob`/`100pct`; `total_params: 6839844`; `layer_norm: true`) and send all completed folders (`wi48_random_1pct`, `wi48_random_10pct`, `wi48_bevcontrast_1pct`, `wi48_bevcontrast_10pct`, `wi48_scalr_1pct`, `wi48_scalr_10pct`, `wi48_scalr_linprob`, `wi48_scalr_100pct`) via **Step 8**.

---

## Step 1 — Clone Repository & Build Python 3.10 Environment (`ada-gw1`)

```bash
cd /home2/$USER
git clone <PASTE_GIT_REPO_URL> MuseLiDAR
cd /home2/$USER/MuseLiDAR

# Installs uv (if needed), Python 3.10, .venv, and PyTorch 2.4.1+cu121
# Uses /tmp for caches so /home2 stays clean (~3 GB for .venv)
bash scripts/setup_env.sh
source .venv/bin/activate
```

Verify the environment printed `ENV OK` / `Python: 3.10.x | torch: 2.4.1+cu121` before continuing.

---

## Step 2 — Copy & Verify Dataset Patch Archives (`ada-gw1`)

Before running this step, ask your teammate to stage the dataset patch folder in `/tmp/muselidar_share` on `ada-gw1`. Once they confirm it is ready, run:

```bash
cd /home2/$USER/MuseLiDAR
mkdir -p .cache_archives
cp /tmp/muselidar_share/nuScenes-lidarseg-all-v1.0.tar.bz2 .cache_archives/
cp /tmp/muselidar_share/nuscenes_trainval01_lidar_samples.tar .cache_archives/
cp /tmp/muselidar_share/SHA256SUMS.txt .cache_archives/

(cd .cache_archives && sha256sum -c SHA256SUMS.txt)
```

**Expected output (MUST show `OK` for both files):**
```text
nuScenes-lidarseg-all-v1.0.tar.bz2: OK
nuscenes_trainval01_lidar_samples.tar: OK
```
*(Tell your teammate once `sha256sum -c` passes so they can remove `/tmp/muselidar_share`.)*  
**DO NOT** extract these archives in `/home2` or `/share1` — every `sbatch` script unpacks them automatically onto fast node-local `/ssd_scratch/$USER`.

---

## Step 3 — Connect Weights & Biases (`wandb`) to the Shared Team Dashboard

1. Accept the W&B Team invite sent to you by your teammate.
2. Open <https://wandb.ai/authorize> (logged in as **your own** W&B account) and copy **your personal API key** (never share keys).
3. On `ada-gw1`, log in and persist the shared team entity name (ask your teammate for `<PASTE_TEAM_NAME>`):

```bash
cd /home2/$USER/MuseLiDAR
source .venv/bin/activate
wandb login
# Paste your personal W&B API key when prompted

# Persist shared W&B Team entity so all runs log to ONE unified dashboard:
echo 'export WANDB_ENTITY="<PASTE_TEAM_NAME>"' >> ~/.bashrc
source ~/.bashrc
```

Verify your environment variable is set:
```bash
echo "WANDB_ENTITY=$WANDB_ENTITY"
```

---

## Step 4 — Mandatory GPU Smoke Test (< 2 min, First Time Only)

Verify CUDA, `u22` node staging, and W&B team logging before launching multi-hour jobs:

```bash
cd /home2/$USER/MuseLiDAR
sbatch scripts/slurm_smoke.sh --wandb_mode online
squeue -u $USER
```

Check the output once `JOBID` starts:
```bash
tail -f logs/smoke_<JOBID>.out
```
Wait until you see: **`ALL SMOKE TEST GATES PASSED IN ...s!`**. Check W&B in your browser to confirm `_smoke_test_run` appeared under `<PASTE_TEAM_NAME>/MuseLiDAR`. (Clean up any error logs before continuing.)

---

## Step 5 — Receive Any Pretrained Checkpoint (Only If Assigned a Downstream Run)

If your teammate shares a pretrained backbone (`pretrained_backbone.pth`) via `/tmp/muselidar_ckpt_<NAME>.pth`, copy it locally first so compute nodes can read it (compute nodes cannot read `/tmp` on `ada-gw1`):

```bash
cd /home2/$USER/MuseLiDAR
mkdir -p ckpts_shared
cp /tmp/muselidar_ckpt_<NAME>.pth ckpts_shared/<NAME>_pretrained_backbone.pth
ls -lh ckpts_shared/
```

---

## Step 6 — Exact `sbatch` Commands for Assigned Runs

Always stay inside `/home2/$USER/MuseLiDAR` and confirm `WANDB_ENTITY` is exported (`echo $WANDB_ENTITY`) before calling `sbatch`.

### Option A: Single-GPU `RTX 2080 Ti` Downstream Jobs (Up to 4 simultaneously)
Use 1 GPU for `1%` (`~3h`), `10%` (`~9–11h`), or `Linear Probe` (`~13h`):
```bash
# Random Init (no --pretrained_ckpt)
sbatch scripts/slurm_train.sh configs/1pct.yaml --exp_name wi48_random_1pct
sbatch scripts/slurm_train.sh configs/10pct.yaml --exp_name wi48_random_10pct

# With a Pretrained Backbone (e.g., BEVContrast, ScaLR, or MuseLiDAR)
sbatch scripts/slurm_train.sh configs/1pct.yaml --exp_name wi48_<METHOD>_1pct --pretrained_ckpt ckpts_shared/<CKPT>.pth
sbatch scripts/slurm_train.sh configs/10pct.yaml --exp_name wi48_<METHOD>_10pct --pretrained_ckpt ckpts_shared/<CKPT>.pth
sbatch scripts/slurm_train.sh configs/linprob.yaml --exp_name wi48_<METHOD>_linprob --pretrained_ckpt ckpts_shared/<CKPT>.pth
```

### Option B: 4-GPU `RTX 2080 Ti` DDP Jobs (1 at a time — 4× faster!)
Use `4`-GPU DDP for heavy runs: **`100%` FT** (`~9–10h`), **fast `Linear Probe`** (`~4h`), **fast `10%`** (`~3h`), or **Pretraining** (`~5–7h`):
```bash
# 4-GPU DDP Downstream (e.g., 100% FT or Linear Probe)
sbatch --gres=gpu:4 -c 40 --mem-per-cpu=3000M scripts/slurm_train.sh configs/100pct.yaml --exp_name wi48_<METHOD>_100pct --pretrained_ckpt ckpts_shared/<CKPT>.pth

# 4-GPU DDP BEVContrast Pretraining
sbatch --gres=gpu:4 -c 40 --mem-per-cpu=3000M scripts/slurm_pretrain.sh configs/pretrain_bevcontrast.yaml --exp_name bevcontrast_wi48_pretrain
```

> **If `--gres=gpu:4` waits `PENDING (Resources)` for > 20 min:**  
> Cancel it (`scancel <JOBID>`) and run `2`-GPU DDP (`--gres=gpu:2 -c 20 --mem-per-cpu=3000M`), which fits on partially occupied `RTX 2080 Ti` nodes (`mix`) much faster while still giving ~2× speedup.

### Monitoring & Safe Resume
```bash
squeue -u $USER -o "%.8i %.12P %.10T %.8M %.8l %.12N %R"
tail -n 40 logs/train_<JOBID>.out
tail -n 40 logs/train_<JOBID>.err
```
> **Sanity check after `[Stage]` finishes (~2–3 min on a fresh node):** `logs/train_<JOBID>.out` **MUST** show:
> `[CUDA Check] host=gnode... available=True count=1` AND `GPUs=1 (NVIDIA GeForce RTX 2080 Ti)` and print `Epoch [01/...]` within a few minutes. If a job ever stalls or fails `[CUDA Check]`, cancel it (`scancel <JOBID>`) and notify your teammate.

If a job is interrupted or hits walltime, **resume seamlessly from the last epoch** with the **exact same `--exp_name`** and `--resume auto`:
```bash
sbatch scripts/slurm_train.sh configs/10pct.yaml --exp_name wi48_<METHOD>_10pct --resume auto
```

---

## Step 7 — Verify Finished Runs Before Packing

For **every** finished experiment `<EXP_NAME>` (wait until `squeue` shows the job is no longer running and `logs/*.err` has no traceback), verify integrity on `ada-gw1`:

```bash
cd /home2/$USER/MuseLiDAR
.venv/bin/python -c "
import json, os, sys
exp = sys.argv[1]
d = os.path.join('outputs', exp)
s = json.load(open(os.path.join(d, 'summary.json')))
print('exp_name:', s.get('exp_name'))
print('last_epoch:', s.get('last_epoch'), '| best_epoch:', s.get('best_epoch'), '| best_miou:', s.get('best_miou'))
print('split_hash:', s['metadata'].get('split_hash'), '| backbone_params:', s['metadata'].get('total_params'))
print('plots:', sorted(os.listdir(os.path.join(d, 'plots'))) if os.path.isdir(os.path.join(d, 'plots')) else 'NONE')
print('ckpts:', sorted(os.listdir(os.path.join(d, 'ckpts'))) if os.path.isdir(os.path.join(d, 'ckpts')) else 'NONE')
" <EXP_NAME>
```

**Verify:**
- `total_params` is **`6839844`** (`WaffleIron-48-256`).
- `split_hash` matches the locked split (`54d1917031452c5c` for `1pct`, `9664a4010cd5b979` for `10pct`, `666ea76166c681cc` for `100pct`, `af1c6d42b8ed9a15` for `pretrain`).
- `last_epoch` equals the target config epochs (`45` for `1pct`/`10pct`, `20` for `100pct`/`linprob`, `15` for `pretrain`).

---

## Step 8 — Package & Send Finished Outputs Back (`ada-gw1`)

Bundle your finished experiment directories into a world-readable `.tar.gz` in `/tmp` (replace `<TAG>` with a short label like `batch1`, and list every completed `<EXP_NAME>`):

```bash
cd /home2/$USER/MuseLiDAR
OUT_TAR="/tmp/muselidar_return_${USER}_<TAG>.tar.gz"
tar -czf "$OUT_TAR" -C outputs <EXP_NAME_1> <EXP_NAME_2>
chmod 644 "$OUT_TAR"
sha256sum "$OUT_TAR"
ls -lh "$OUT_TAR"
```

Send the exact `OUT_TAR` path and `sha256sum` line to your teammate so they can unpack it directly into their `~/MuseLiDAR/outputs/`. Once they confirm receipt, clean up `/tmp` and archive to your `/share1` vault if needed:
```bash
rm -f "$OUT_TAR"
# Optional backup to /share1 if /home2 gets full:
# bash scripts/archive_to_share1.sh <EXP_NAME_1> --remove-local
```
