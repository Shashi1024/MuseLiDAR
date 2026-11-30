# MuseLiDAR: Official Published Benchmarks & Training Protocols

> Reference specification extracted directly from the published papers and official `valeoai` repositories (`WaffleIron`, `SLidR`, `BEVContrast`, `ScaLR`).  
> All controlled MuseLiDAR experiments use **nuScenes-lidarseg (`v1.0-trainval`)** evaluated on the **official 150-scene validation split (6,019 keyframes, 16 semantic classes)** with the locked **WaffleIron-48-256 (6,839,844 params)** backbone.

---

## 1. Official Published Validation mIoU (%) Benchmarks on nuScenes-lidarseg

### A. Cross-Method Overview (Linear Probing & 1% / 10% / 100% Fine-Tuning)

| Method | Paper / Venue | 3D Backbone | 2D Teacher / SSL Signal | Lin. Prob. (100%) | 1% FT | 10% FT | 100% FT |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Random Init** *(SLidR/ScaLR Tab. 10)* | — | MinkUNet-34 | None (Scratch) | 8.1 | 30.3 | 56.2 | 74.7 |
| **Random Init** *(BEVContrast Tab. 2)* | — | MinkUNet-34 (TorchSparse) | None (Scratch) | — | 35.0 ± 0.3 | 57.3 ± 0.4 | 71.2 ± 0.2 |
| **Random Init** *(WaffleIron ICCV'23 Tab. 4)* | ICCV 2023 | WaffleIron-48-384 | None (Scratch) | — | — | — | 77.6 *(79.1 TTA)* |
| **Random Init** *(ScaLR Tab. 6 / 10)* | CVPR 2024 | WaffleIron-48-768 | None (Scratch) | — | 35.2 | 62.2 | 78.7 |
| **BEVContrast** *(Tab. 2 & 13)* | 3DV 2024 | MinkUNet-34 (TorchSparse) | LiDAR-only BEV InfoNCE | — | 37.9 ± 0.4 | 59.0 ± 0.6 | 72.2 ± 0.1 |
| **SLidR** *(ScaLR Tab. 10 / SLidR README)* | CVPR 2022 | MinkUNet-34 | SLIC + MoCo-v2 ResNet-50 | 38.8 | 38.3 *(39.0)* | 59.8 *(58.8)* | 74.8 *(74.6)* |
| **SLidR + ViT-S/8** *(ScaLR Tab. 3)* | — | MinkUNet-34 | SLIC + DINO ViT-S/8 | 39.3 | 39.0 | — | — |
| **ScaLR (`WI-256`)** *(Tab. 3 / 4)* | CVPR 2024 | **WaffleIron-48-256** | DINO ViT-S/8 (nuScenes) | 54.2–54.4 | 41.4 | — | — |
| **ScaLR (`WI-256`)** *(Tab. 4)* | CVPR 2024 | **WaffleIron-48-256** | **DINOv2 ViT-L/14** (nuScenes) | **61.6** | — | — | — |
| **ScaLR (`WI-384`)** *(Tab. 4)* | CVPR 2024 | WaffleIron-48-384 | DINOv2 ViT-L/14 (nuScenes) | 63.9 | — | — | — |
| **ScaLR (`WI-768`)** *(Tab. 5 / 6)* | CVPR 2024 | WaffleIron-48-768 | DINOv2 ViT-L/14 (nuScenes) | 67.8 | 51.0 | 70.5 | 77.9 |
| **ScaLR (`WI-768`, Multi-DS)** *(Tab. 6 / 10)* | CVPR 2024 | WaffleIron-48-768 | DINOv2 ViT-L/14 (NS+KI+PD) | 67.8 | 50.7 | 69.2 | 78.4 |

> **Notes:**
> - BEVContrast also reports `0.1%` (`26.6 ± 0.5` vs `21.6 ± 0.5` scratch) and `50%` (`70.5 ± 0.2` vs `69.0 ± 0.2` scratch).
> - SLidR README additionally reports `5%` (`52.2` vs `47.7`) and `25%` (`66.2` vs `64.8`).
> - In ScaLR Table 4 (`WI-256`), switching 2D teacher from `ViT-S/14` (`57.7` LP) -> `ViT-B/14` (`60.2` LP) -> `ViT-L/14` (`61.6` LP) demonstrates consistent scaling on the exact `WI-48-256` backbone we run on Ada.

### B. Official Published 16-Class Per-Class IoU (%) Breakdown on nuScenes-lidarseg `val`

| Class ID & Name | BEVContrast `1%` *(MinkUNet-34, Tab. 11)* | WaffleIron-48-384 `100%` *(Single-Scan, Tab. 4)* | WaffleIron-48-384 `100%` *(10-Vote TTA, Tab. 4)* |
| :--- | :---: | :---: | :---: |
| **mIoU (%)** | **37.9** | **77.6** | **79.1** |
| 0: `barrier` | 0.0 | 78.7 | 79.8 |
| 1: `bicycle` | 1.3 | 51.3 | 53.8 |
| 2: `bus` | 32.6 | 93.6 | 94.3 |
| 3: `car` | 74.3 | 88.2 | 87.6 |
| 4: `construction_vehicle` | 1.1 | 47.2 | 49.6 |
| 5: `motorcycle` | 0.9 | 86.5 | 89.1 |
| 6: `pedestrian` | 41.3 | 81.7 | 83.8 |
| 7: `traffic_cone` | 8.1 | 68.9 | 70.6 |
| 8: `trailer` | 24.1 | 69.3 | 72.7 |
| 9: `truck` | 40.9 | 83.1 | 84.9 |
| 10: `driveable_surface` | 89.8 | 96.9 | 97.1 |
| 11: `other_flat` | 36.2 | 74.3 | 75.8 |
| 12: `sidewalk` | 44.0 | 75.6 | 76.5 |
| 13: `terrain` | 52.1 | 74.2 | 75.9 |
| 14: `manmade` | 79.9 | 87.2 | 87.8 |
| 15: `vegetation` | 79.7 | 85.2 | 86.3 |

---

## 2. Official Training Configurations & Hyperparameters

### A. Pre-Training Protocols (Steps 6–8)

| Hyperparameter | **BEVContrast** (`3DV 2024`, official + MuseLiDAR) | **SLidR** (`CVPR 2022`, `slidr_minkunet.yaml`) | **ScaLR** (`CVPR 2024`, `WI_768_pretrain.yaml`) |
| :--- | :--- | :--- | :--- |
| **Pretrain Split** | 600 scenes (`parametrizing` = 700 train \ 100 custom val) | 600 scenes (`parametrizing`) | 700 nuScenes train scenes (or NS+KI+PD) |
| **2D Teacher / Views** | None (LiDAR-only 2 views; official uses `Δt=1s` / 2 views; MuseLiDAR uses single-scan dual views: 70° wedge drop + 15% point drop + Z-rot + X/Y flip + 1cm jitter) | Frozen ResNet-50 (MoCo-v2) + trainable dilation decoder + 150 SLIC superpixels | Frozen DINOv2 ViT-L/14 (`x_pre_norm`, `1024-d`, 1 random camera/scan resized to `224x448`) |
| **Loss Function** | Symmetric BEV cell InfoNCE (`τ = 0.07`), L2-normalized mean-pooled BEV tile features | Superpixel-averaged InfoNCE (`τ = 0.07`, up to `4096` matches) | Point-to-pixel L2-normalized cosine/Euclidean distance `||f_tilde - g||_2` |
| **BEV Grid / Cap** | Official: `b = 30 cm`, `M ≤ 256` (`N ≤ 4096`); MuseLiDAR `WI-48-256`: `res = 0.6 m`, `FOV [-50, 50]^2`, `M ≤ 1024` | Cylindrical voxels (`0.1 m`, `1°`), `crop [224, 416]` | `FOV [-64, 64]x[-64, 64]x[-8, 8]` (or `[-50,50,-5..5]` for WI-256), `20k` pts |
| **Projection Head** | Official: none / linear `128-d`; MuseLiDAR: 2-layer MLP (`C -> C -> 64` w/ LayerNorm + ReLU) | Linear projection (`64-d`) | Linear head (`C -> 1024`) |
| **Epochs & Batch** | Official: `50` epochs, `batch=24` (`1x A100`); MuseLiDAR (`11 GB GPU`): `50` epochs (`10–50`), `micro_batch=1`, `grad_accum=4` | `50` epochs, `batch=4` | `25` epochs, `batch=8` (`3500` warmup iters) |
| **Optimizer & LR** | `AdamW(lr=1e-3, wd=1e-3 or 1e-4)` + Cosine decay to `1e-5` | `SGD(lr=0.5, momentum=0.9, dampening=0.1, wd=1e-4)` + Cosine | `AdamW(lr=2e-3, wd=0.03)` + WarmupCosine to `1e-5` |
| **Augmentations** | Z-rot `[0, 2π)`, X/Y flip, scale `[0.95, 1.05]` or `[0.9, 1.1]`, intensity/XYZ jitter | `Rotation`, `FlipAxis`, `DropCuboids`, `ResizedCrop`, `FlipHorizontal` | `Rotation`, `FlipXY (p=2/3)`, `Scale ±0.1`, `LimitNumPoints(20000)` |

---

### B. Downstream Semantic Segmentation Protocols (WaffleIron / ScaLR / SLidR)

| Parameter | **MuseLiDAR `1%` (`configs/1pct.yaml`)** | **MuseLiDAR `10%` (`configs/10pct.yaml`)** | **MuseLiDAR `100%` (`configs/100pct.yaml`)** | **Linear Probe (`configs/linprob.yaml`)** | **Official Reference (`WaffleIron` / `ScaLR`)** |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Backbone** | `WaffleIron-48-256` | `WaffleIron-48-256` | `WaffleIron-48-256` | `WaffleIron-48-256` | `WI-48-384` (WI) / `WI-48-768` (ScaLR) |
| **Train Split** | 7 scenes (`skip=100`, `283` scans, `54d1917031452c5c`) | 70 scenes (`skip=10`, `2,817` scans, `9664a4010cd5b979`) | 700 scenes (`28,130` scans, `666ea76166c681cc`) | 700 scenes (`28,130` scans, `666ea76166c681cc`) | Exact SLidR `1% / 10% / 100%` splits |
| **Val Split** | 150 scenes (`6,019` scans) | 150 scenes (`6,019` scans) | 150 scenes (`6,019` scans) | 150 scenes (`6,019` scans) | Official 150 `val` scenes (`6,019` scans) |
| **FOV & Grid Res** | `[-50,50]^2 x [-5,5]`, `0.6m` | `[-50,50]^2 x [-5,5]`, `0.6m` | `[-50,50]^2 x [-5,5]`, `0.6m` | `[-50,50]^2 x [-5,5]`, `0.6m` | Exact match to `WaffleIron-48-384__nuscenes.yaml` |
| **Point Sampling** | Full scan (`null`) | `20,000` pts (train) / Full (val) | `20,000` pts (train) / Full (val) | `20,000` pts (train) / Full (val) | `20,000` pts (train) / Full scan (val) |
| **Loss Function** | `CE + Lovász-Softmax` | `CE + Lovász-Softmax` | `CE + Lovász-Softmax` | `CE + Lovász-Softmax` | `CE + 1.0 * Lovász-Softmax` |
| **Optimizer** | `AdamW(lr=1e-3, wd=3e-3)` | `AdamW(lr=1e-3, wd=3e-3)` | `AdamW(lr=1e-3, wd=3e-3)` | `AdamW(lr=1e-3, wd=3e-3)` | `AdamW(lr=1e-3, wd=3e-3)` (WI & ScaLR LP) |
| **LR Schedule** | 4-ep Warmup + Cosine to `1e-5` | 4-ep Warmup + Cosine to `1e-5` | 4-ep Warmup + Cosine to `1e-5` | 2-ep Warmup + Cosine to `1e-5` | 4-ep warmup / 45 ep FT (2 / 20 ep LP) |
| **Effective Batch** | `1 x 4 = 4` (grad accum) | `2 x 2 = 4` (grad accum) | `2 x 2 = 4` (grad accum) | `2 x 2 = 4` (grad accum) | `batch=4` (WI) / `batch=8` (ScaLR) |
| **DropPath** | `0.2` | `0.2` | `0.2` | `0.0` | `0.2` FT / `0.0` LP |
| **Frozen Backbone** | `False` | `False` | `False` | `True` (BN `.eval()` locked) | `True` (`linear_probing=True`) |

> **Note on SLidR / BEVContrast Downstream Baselines:**  
> Original `SLidR` used `SGD(lr=0.02, lr_head=2.0, wd=1e-4)` for 100 epochs on MinkUNet-34 (`lr=0.05` for LP). Original `BEVContrast` used `AdamW(lr=1e-3)` + `CosineAnnealingLR` for `500 / 100 / 30` epochs on `1% / 10% / 100%` MinkUNet-34. In **MuseLiDAR**, all pretrained backbones (`BEVContrast`, `SLidR`, `ScaLR`, `MuseLiDAR`) are evaluated downstream with the **exact same locked `WaffleIron-48-256` protocol above** so every gain is strictly attributable to the pretraining method.
