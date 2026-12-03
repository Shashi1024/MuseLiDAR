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

## Active Assignment — 4-GPU `SAM 3.1` Benchmark & Step 8 `MuseLiDAR` Verification (+ Return Completed Runs)

*(Your 4 GPUs are currently idle and ready! Follow **Sections A–E in exact order**. Do **Section B** right away so the 4-GPU benchmark starts running immediately on `u22`, then do **Section C** to bundle your finished `Random Init` / `BEVContrast` / `ScaLR` outputs while the 4-GPU benchmark runs! Never modify `.venv` — the benchmark creates a separate `.venv_sam3` Python 3.12 env automatically.)*

### What `scripts/slurm_sam31_bench.sh` Tests on 4 GPUs (~15–25 min total)
1. **`[1/5]` Step 8 `MuseLiDAR` GPU Verification (`.venv`):** Runs `smoke_test.py` + `test_muselidar_parity.py` on GPU (`Check A` exact `W=1.0, lambda=0` `ScaLR` gradient parity `< 1e-6`, `Check B` depth-bleed suppression `< 1e-4`, `Check C` end-to-end pretrain -> `linear_probe` / `finetune` handoff).
2. **`[2/5]` Isolated `.venv_sam3` Env:** Auto-builds `.venv_sam3` (`Python 3.12` + driver-matched PyTorch CUDA + `facebookresearch/sam3`, `"setuptools<75"`, `"numpy==1.26.4"`, leaving your main `.venv` 100% untouched).
3. **`[3/5]` 4-GPU Parallel SAM 3.1 Caching Ablation + Multi-Shard Throughput (`benchmark_sam31_local.py`):**
   - **GPU 0:** `SAM 3.1 Video` Default (`bfloat16`, `hotstart=15`, `recond=16`, `score=0.40`) on `K=13` driving concepts vs `K=6` foreground concepts (measures frame `0..14` hotstart drop!).
   - **GPU 1:** `SAM 3.1 Video` Tuned (`hotstart=0`, `recond=4`, `score=0.40`) in **`bfloat16`** vs **`float16`** on RTX 2080 Ti (`sm_75`).
   - **GPU 2:** `SAM 3 Image` (`Sam3Processor`, single-pass ViT cache per frame + 13 prompts) at **`score=0.50`** vs **`score=0.35`** (`bf16` & `fp16`) — compares tiny-object recall (`pedestrian`, `bicycle`, `motorcycle`, `traffic cone`).
   - **GPU 3:** `SAM 3 Image` **`torch.compile=True` (`fp16`)** (`sam3_img_comp_fp16`) + `SAM 3.1 Video` aggressive **`recond=2, score=0.35`** (`v31_recond2_s035`). *(Skipped compiling `SAM 3.1 Video` since it OOMs 11 GB 2080 Ti.)*
   - **All 4 GPUs Concurrent (Phase 2):** Automatically takes the best practical Phase 1 winner (`SAM 3.1 Video` if `<=30h` on 4 GPUs, else fastest high-recall `fp16` config) and shards `scripts/cache_sam31_local.py --num_shards 4` across 4 scenes × 6 cameras (`~960` images) to measure real 4-GPU throughput (`img/s`), `.npz` disk size (`KB/img` -> total GB for `144,654` images), and 6-camera cache schema validity.
   - **Visual Plots:** Generates `outputs/sam31_benchmark_report/sam31_comparison_grid.png` (SLIC vs Default SAM 3.1 vs Tuned SAM 3.1 vs SAM 3 Image) and `sam31_benchmark_charts.png`.
4. **`[4/5]` Real `SAM 3.1` `.npz` -> `MuseLiDAR` E2E Handoff:** Verifies 100% `.npz` cache hits from Phase 2, runs 2-epoch `pretrain_3d.py --method muselidar --mask_type sam31`, exports `weights_visualization.png`, and tests downstream `linear_probe` + `finetune` loading.

---

### A. Save HuggingFace Token (Once) & Pull Latest Code (`ada-gw1`)

1. Ask your teammate in chat for the HuggingFace read token (`hf_...`) for gated `facebook/sam3.1`, and save it **outside git** with strict `chmod 600` permissions (NEVER commit tokens or paste them into repo files):
```bash
# Paste the hf_... token in place of <PASTE_HF_TOKEN>
printf '%s\n' '<PASTE_HF_TOKEN>' > ~/.hf_token
mkdir -p ~/.cache/huggingface
cp ~/.hf_token ~/.cache/huggingface/token
chmod 600 ~/.hf_token ~/.cache/huggingface/token
```

2. Pull the latest repository updates and verify your queue is free + `.cache_archives/` exists:
```bash
cd /home2/$USER/MuseLiDAR
git pull --ff-only
git log -1 --oneline
ls -lh .cache_archives/
squeue -u $USER -o "%.8i %.12P %.10T %.8M %.8l %.12N %R"
```
- **Confirm:** `squeue` shows `0` running jobs (all `4` GPUs / `40` CPUs / `125,000M` free), `.cache_archives/` has `nuscenes_trainval01_lidar_samples.tar` and `nuScenes-lidarseg-all-v1.0.tar.bz2`, and `test -s ~/.hf_token` succeeds.

---

### B. Submit the 4-GPU SAM 3.1 Benchmark Suite IMMEDIATELY (`ada-gw1`)

Run this **exact** command (requests `--gres=gpu:4 -c 16 --mem-per-cpu=3000M --time=02:00:00` via `#SBATCH` headers for faster scheduling under Ada's shared `research` CPU cap — do NOT add `--nodelist` or memory overrides):
```bash
cd /home2/$USER/MuseLiDAR
J_BENCH=$(sbatch --parsable scripts/slurm_sam31_bench.sh)
echo "Submitted 4-GPU benchmark job: J_BENCH=$J_BENCH"
squeue -u $USER -o "%.8i %.12P %.10T %.8M %.10C %.10m %.12N %R"
```

---

### C. While `J_BENCH` Runs (~15–25 min): Verify & Bundle Completed Runs

Verify your finished `Random Init`, `BEVContrast`, and `ScaLR` runs (`outputs/wi48_*`) and pack them for your teammate:
```bash
cd /home2/$USER/MuseLiDAR
.venv/bin/python -c "
import json, os
runs = [
    ('wi48_random_1pct', 45, '54d1917031452c5c'),
    ('wi48_random_10pct', 45, '9664a4010cd5b979'),
    ('wi48_bevcontrast_1pct', 45, '54d1917031452c5c'),
    ('wi48_bevcontrast_10pct', 45, '9664a4010cd5b979'),
    ('wi48_scalr_1pct', 45, '54d1917031452c5c'),
    ('wi48_scalr_10pct', 45, '9664a4010cd5b979'),
    ('wi48_scalr_linprob', 20, '666ea76166c681cc'),
    ('wi48_scalr_100pct', 20, '666ea76166c681cc'),
]
present = []
for exp, ep, h in runs:
    sp = os.path.join('outputs', exp, 'summary.json')
    if not os.path.isfile(sp):
        print(f'MISSING {exp}')
        continue
    s = json.load(open(sp))
    sh = s['metadata'].get('split_hash')
    tp = s['metadata'].get('total_params')
    ok = (s.get('last_epoch') == ep and sh == h and tp == 6839844)
    print(f'{\"OK\" if ok else \"WARN\":4s} {exp:24s} | ep={s.get(\"last_epoch\")}/{ep} | best_ep={s.get(\"best_epoch\")} | best_mIoU={s.get(\"best_miou\", 0.0):.2f}% | hash={sh} | params={tp}')
    if ok:
        present.append(exp)
print('Verified runs ready to tar:', ' '.join(present))
"
```

Bundle all verified `outputs/wi48_*` folders into `/tmp` so your teammate can collect all completed baselines/ScaLR runs:
```bash
cd /home2/$USER/MuseLiDAR
OUT_RUNS="/tmp/muselidar_return_${USER}_completed_runs.tar.gz"
tar -czf "$OUT_RUNS" -C outputs $(ls -d outputs/wi48_* | xargs -n1 basename)
chmod 644 "$OUT_RUNS"
sha256sum "$OUT_RUNS"
ls -lh "$OUT_RUNS"
```
*(Wait until `J_BENCH` completes, or send the `OUT_RUNS` path + `sha256sum` immediately so your teammate can start unpacking right away!)*

---

### D. Monitor `J_BENCH` Live (`ada-gw1`)

```bash
cd /home2/$USER/MuseLiDAR
squeue -u $USER -o "%.8i %.12P %.10T %.8M %.10C %.10m %.12N %R"
tail -n 35 logs/sam31_bench_${J_BENCH}.out
tail -n 25 logs/sam31_bench_${J_BENCH}.err
```
**What to expect during `J_BENCH`:**
1. Stage `[1/5]` takes ~1 min (`smoke_test.py` + `test_muselidar_parity.py`).
2. Stage `[2/5]` takes ~2–4 min first time (installs Python 3.12 + CUDA PyTorch + `sam3` into `.venv_sam3`).
3. Stage `[3/5]` downloads `sam3.1_multiplex.pt` (`3.50 GB`) & `sam3.pt` (`3.45 GB`) once to `/scratch/$USER/.cache/huggingface`, then runs all 4 GPUs concurrently (Phase 1 ablations + Phase 2 4-GPU sharded caching on 4 scenes). Expect ~8–18 min total.
4. Stage `[4/5]` takes ~1 min (verifies 100% `.npz` hits -> runs `pretrain_3d.py --method muselidar` -> runs `linear_probe` & `finetune` handoff).
5. Look for `[DONE] SAM 3.1 4-GPU benchmark & MuseLiDAR E2E suite completed successfully!` at the bottom of `logs/sam31_bench_${J_BENCH}.out` and `COMPLETED` (`0:0`) in `sacct -j ${J_BENCH} -o JobID,State,ExitCode,Elapsed`.

---

### E. Inspect & Package SAM 3.1 Benchmark Results Back (`ada-gw1`)

Once `J_BENCH` finishes, print the full summary table + JSON and bundle the benchmark report, plots, E2E outputs, and logs into `/tmp`:
```bash
cd /home2/$USER/MuseLiDAR
.venv/bin/python -c "
import json
d = json.load(open('outputs/sam31_benchmark_report/benchmark_summary.json'))
print('GPUs:', d['gpus'])
print('Recommended Top-3:', d['recommended_top3'])
print('\n--- Phase 1 Ablations ---')
for r in d['phase1_ablations']:
    if r.get('status') != 'ok':
        print(r['tag'], 'ERROR:', r.get('error'))
    else:
        print(f\"{r['tag']:22s} | {r['img_per_s']:5.2f} img/s | VRAM={r['peak_vram_mb']:6.0f}MB | masks/img={r['mean_masks_per_frame']:5.2f} | f0-14={r['early_masks_f0_14']:4d} | tinyFG={r['tiny_fg_masks']:4d} | cov={r['sam_coverage_pct']:5.1f}% | est4GPU={r['est_full_144k_hours_4gpu']:5.1f}h\")
print('\n--- Phase 2 Sharded Caching ---')
print(json.dumps(d['phase2_sharded_caching'], indent=2))
"

OUT_BENCH="/tmp/muselidar_return_${USER}_sam31_bench.tar.gz"
tar -czf "$OUT_BENCH" \
    outputs/sam31_benchmark_report \
    outputs/sam31_e2e_smoke \
    outputs/sam31_e2e_lp_smoke \
    outputs/sam31_e2e_ft_smoke \
    "logs/sam31_bench_${J_BENCH}.out" \
    "logs/sam31_bench_${J_BENCH}.err"
chmod 644 "$OUT_BENCH"
sha256sum "$OUT_BENCH"
ls -lh "$OUT_BENCH"
```

**Send to your teammate in chat:**
1. Both `/tmp/...tar.gz` paths (`OUT_RUNS` + `OUT_BENCH`) and their `sha256sum` strings.
2. The pasted stdout of `benchmark_summary.json` above (so we can pick the exact optimal config before launching full `144,654`-image SAM 3.1 caching across 4–8 GPUs!).
3. Once your teammate confirms receipt, delete the `/tmp/*.tar.gz` tarballs (`rm -f "$OUT_RUNS" "$OUT_BENCH"`).

---

## Archive Reference — Initial Setup Steps (Already Completed on Your Account)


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
