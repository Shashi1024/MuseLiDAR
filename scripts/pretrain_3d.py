"""3D & 2D->3D Self-Supervised Pretraining CLI (Step 6: BEVContrast, Step 7: ScaLR)."""

import argparse
import contextlib
import csv
import gc
import math
import os
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nuscenes.nuscenes import NuScenes

from data.dataset import (
    CAM_NAMES,
    augment_point_cloud_np,
    compute_knn_neighbors,
    load_lidar_5d_from_path,
    load_lidar_5d_unlabeled,
)
from data.splits import get_split_sample_indices
from geometry.projection import apply_transform, get_lidar_to_cam_transform, project_cam_to_img
from losses.bevcontrast_loss import (
    BEVContrastLoss,
    ProjectionHead as BEVProjectionHead,
    generate_bevcontrast_views,
)
from losses.scalr_loss import ScaLRLoss, ScaLRProjectionHead
from models.teachers_2d import DINOv2Teacher, round_to_stride, sample_2d_features
from scripts.train_downstream import (
    assert_canonical_backbone,
    build_model,
    build_warmup_cosine_scheduler,
    load_config,
    resolve_dataroot,
    set_seed,
)
from utils.distributed import (
    barrier,
    cleanup_distributed,
    init_distributed,
    reduce_sum_tensors,
    require_cuda_device,
)
from utils.logger import _atomic_torch_save, _atomic_write_json, _sanitize_tls_env_for_compute_node
from utils.visualize import plot_ssl_pretrain_report


class _BackboneWithHead(nn.Module):
    """Wraps WaffleIron + SSL projection head cleanly for DDP (with classif frozen)."""

    def __init__(self, backbone_net: nn.Module, proj_head: nn.Module):
        super().__init__()
        self.backbone_net = backbone_net
        self.proj_head = proj_head

    def forward(self, pts: torch.Tensor, neighbors: torch.Tensor):
        _, pf_raw, _ = self.backbone_net(pts, neighbors=neighbors)
        N = pts.shape[2]
        if pf_raw.ndim == 3:
            pf_raw = pf_raw[0]
        if pf_raw.shape[0] != N and pf_raw.shape[1] == N:
            pf_raw = pf_raw.transpose(0, 1).contiguous()
        return self.proj_head(pf_raw)


class BEVContrastPretrainDataset(Dataset):
    """Generates dual BEVContrast views + cKDTree k=16 neighbor graphs in DataLoader workers."""

    def __init__(self, nusc, indices, bev_cfg: dict, k_neighbors: int = 16):
        self.indices = list(indices)
        # Pre-resolve lightweight paths so forked DataLoader workers never touch 8.4 GB nusc tables.
        self._lidar_paths = [
            os.path.join(
                nusc.dataroot,
                nusc.get("sample_data", nusc.sample[s_idx]["data"]["LIDAR_TOP"])["filename"],
            )
            for s_idx in self.indices
        ]
        self.fov_min = tuple(bev_cfg.get("fov_min", (-50.0, -50.0)))
        self.fov_max = tuple(bev_cfg.get("fov_max", (50.0, 50.0)))
        self.bev_res = float(bev_cfg.get("bev_res", 0.6))
        self.drop_rate = float(bev_cfg.get("drop_rate", 0.15))
        self.wedge_deg = float(bev_cfg.get("wedge_deg", 70.0))
        self.jitter_std = float(bev_cfg.get("jitter_std", 0.01))
        self.max_points = bev_cfg.get("max_points", None)
        self.k_neighbors = int(k_neighbors)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        raw_pts = load_lidar_5d_from_path(self._lidar_paths[idx])
        if self.max_points is not None and len(raw_pts) > int(self.max_points):
            choice = np.random.choice(len(raw_pts), size=int(self.max_points), replace=False)
            raw_pts = raw_pts[choice]
        v1_pts, v1_cids, v2_pts, v2_cids = generate_bevcontrast_views(
            raw_pts,
            fov_min=self.fov_min,
            fov_max=self.fov_max,
            bev_res=self.bev_res,
            drop_rate=self.drop_rate,
            wedge_deg=self.wedge_deg,
            jitter_std=self.jitter_std,
        )
        n1 = compute_knn_neighbors(v1_pts[:, :3], k=self.k_neighbors).squeeze(0)
        n2 = compute_knn_neighbors(v2_pts[:, :3], k=self.k_neighbors).squeeze(0)
        return {
            "pts1": torch.from_numpy(v1_pts.T.copy()).float(),  # (5, N1)
            "cid1": torch.from_numpy(v1_cids).long(),            # (N1,)
            "neigh1": n1,                                        # (k+1, N1)
            "pts2": torch.from_numpy(v2_pts.T.copy()).float(),  # (5, N2)
            "cid2": torch.from_numpy(v2_cids).long(),            # (N2,)
            "neigh2": n2,                                        # (k+1, N2)
        }


class ScaLRPretrainDataset(Dataset):
    """
    Loads synchronized LiDAR scans + 6 surround camera images with pre-resolved SE(3)
    projections for ScaLR 2D->3D distillation. Pre-resolves calibration & paths in `__init__`
    so DataLoader workers stay completely free of 8.4 GB `NuScenes` JSON tables.
    """

    def __init__(self, nusc, indices, scalr_cfg: dict, k_neighbors: int = 16):
        self.indices = list(indices)
        self.cam_names = tuple(scalr_cfg.get("cam_names", CAM_NAMES))
        raw_h, raw_w = scalr_cfg.get("img_size", (448, 798))
        self.img_size = (round_to_stride(int(raw_h), 14), round_to_stride(int(raw_w), 14))
        self.max_points = scalr_cfg.get("max_points", 20000)
        self.augment_3d = bool(scalr_cfg.get("augment_3d", True))
        self.min_dist = float(scalr_cfg.get("min_dist", 1.0))
        self.margin = int(scalr_cfg.get("margin", 1))
        self.k_neighbors = int(k_neighbors)

        self._entries = []
        for s_idx in self.indices:
            sample = nusc.sample[s_idx]
            lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            lidar_cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
            lidar_ego = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
            lidar_path = os.path.join(nusc.dataroot, lidar_sd["filename"])

            cams = []
            for cam_name in self.cam_names:
                cam_sd = nusc.get("sample_data", sample["data"][cam_name])
                cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
                cam_ego = nusc.get("ego_pose", cam_sd["ego_pose_token"])
                cam_path = os.path.join(nusc.dataroot, cam_sd["filename"])
                K = np.asarray(cam_cs["camera_intrinsic"], dtype=np.float64)
                T_l2c = get_lidar_to_cam_transform(lidar_cs, lidar_ego, cam_cs, cam_ego)
                orig_hw = (int(cam_sd["height"]), int(cam_sd["width"]))
                cams.append((cam_path, K, T_l2c, orig_hw))

            self._entries.append({"lidar_path": lidar_path, "cams": cams})

    def __len__(self):
        return len(self._entries)

    def __getitem__(self, idx):
        entry = self._entries[idx]
        raw_pts = load_lidar_5d_from_path(entry["lidar_path"])
        if self.max_points is not None and len(raw_pts) > int(self.max_points):
            choice = np.random.choice(len(raw_pts), size=int(self.max_points), replace=False)
            pts_base = raw_pts[choice]
        else:
            pts_base = raw_pts

        xyz_base = pts_base[:, :3]
        h_in, w_in = self.img_size

        cam_tensors = []
        cam_orig_hws = []
        pt_idx_parts = []
        uv_parts = []
        cam_idx_parts = []

        for cam_i, (cam_path, K, T_l2c, orig_hw) in enumerate(entry["cams"]):
            pts_cam = apply_transform(xyz_base, T_l2c)
            uv, _, mask = project_cam_to_img(
                pts_cam,
                K,
                img_hw=orig_hw,
                min_dist=self.min_dist,
                margin=self.margin,
            )
            vidx = np.flatnonzero(mask).astype(np.int64)
            if len(vidx) > 0:
                pt_idx_parts.append(vidx)
                uv_parts.append(uv.astype(np.float32))
                cam_idx_parts.append(np.full(len(vidx), cam_i, dtype=np.int64))

            with Image.open(cam_path) as im:
                if im.mode != "RGB":
                    im = im.convert("RGB")
                im_resized = im.resize((w_in, h_in), Image.BILINEAR)
                arr = np.asarray(im_resized, dtype=np.uint8)
            cam_tensors.append(torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))))
            cam_orig_hws.append(orig_hw)

        # Apply 3D geometric augmentations AFTER projecting un-augmented xyz so student
        # remains equivariant while supervision pairs stay locked to true camera pixels.
        if self.augment_3d:
            pts_student = augment_point_cloud_np(pts_base, is_train=True, max_points=None)
        else:
            pts_student = pts_base.astype(np.float32, copy=False)

        neigh = compute_knn_neighbors(pts_student[:, :3], k=self.k_neighbors).squeeze(0)

        if pt_idx_parts:
            pair_pt_idx = np.concatenate(pt_idx_parts, axis=0)
            pair_uv = np.concatenate(uv_parts, axis=0)
            pair_cam_idx = np.concatenate(cam_idx_parts, axis=0)
        else:
            pair_pt_idx = np.zeros((0,), dtype=np.int64)
            pair_uv = np.zeros((0, 2), dtype=np.float32)
            pair_cam_idx = np.zeros((0,), dtype=np.int64)

        return {
            "pts": torch.from_numpy(pts_student.T.copy()).float(),  # (5, N)
            "neigh": neigh,                                          # (k+1, N)
            "cam_imgs": torch.stack(cam_tensors, dim=0),             # (Cams, 3, H_in, W_in)
            "cam_orig_hw": torch.tensor(cam_orig_hws, dtype=torch.int64),
            "pair_pt_idx": torch.from_numpy(pair_pt_idx).long(),     # (M,)
            "pair_uv": torch.from_numpy(pair_uv).float(),            # (M, 2)
            "pair_cam_idx": torch.from_numpy(pair_cam_idx).long(),   # (M,)
        }


def _collate_single_scan(batch):
    assert len(batch) == 1, "BEVContrast dual views have variable point counts; use batch_size=1 + grad_accum."
    b = batch[0]
    return {
        "pts1": b["pts1"].unsqueeze(0),
        "cid1": b["cid1"],
        "neigh1": b["neigh1"].unsqueeze(0),
        "pts2": b["pts2"].unsqueeze(0),
        "cid2": b["cid2"],
        "neigh2": b["neigh2"].unsqueeze(0),
    }


def _collate_scalr_scan(batch):
    assert len(batch) == 1, "ScaLR variable-pair scans require batch_size=1 + grad_accum."
    b = batch[0]
    return {
        "pts": b["pts"].unsqueeze(0),
        "neigh": b["neigh"].unsqueeze(0),
        "cam_imgs": b["cam_imgs"],
        "cam_orig_hw": b["cam_orig_hw"],
        "pair_pt_idx": b["pair_pt_idx"],
        "pair_uv": b["pair_uv"],
        "pair_cam_idx": b["pair_cam_idx"],
    }


def _to_N_by_C(pfeats: torch.Tensor, N: int) -> torch.Tensor:
    if pfeats.ndim == 3:
        pfeats = pfeats[0]
    if pfeats.shape[0] != N and pfeats.shape[1] == N:
        pfeats = pfeats.transpose(0, 1).contiguous()
    return pfeats


def _init_wandb_safe(project: str, exp_name: str, metadata: dict, mode: str, entity: str | None = None):
    if mode == "disabled":
        return None, "disabled"
    _sanitize_tls_env_for_compute_node()
    try:
        import wandb
    except ImportError:
        return None, "disabled"

    wandb_dir = os.environ.get("WANDB_DIR") or os.path.join("outputs", exp_name, "wandb_cache")
    os.makedirs(wandb_dir, exist_ok=True)
    for cand in ([mode] if mode == "offline" else [mode, "offline"]):
        try:
            run = wandb.init(
                project=project,
                entity=entity,
                name=exp_name,
                config=metadata,
                dir=wandb_dir,
                mode=cand,
                resume="allow",
                reinit="finish_previous",
                settings=wandb.Settings(init_timeout=30),
            )
            return run, cand
        except Exception as exc:
            print(f"[Warn] wandb.init(mode={cand}) failed: {exc}", flush=True)
    return None, "disabled"


def _compute_scalr_targets(
    teacher: DINOv2Teacher,
    batch: dict,
    device: torch.device,
    use_amp: bool,
):
    """Runs frozen DINOv2 across all scan cameras and samples pixel-aligned teacher targets."""
    cam_imgs = batch["cam_imgs"].to(device, non_blocking=True)
    cam_orig_hw = batch["cam_orig_hw"]
    pair_uv = batch["pair_uv"].to(device, non_blocking=True)
    pair_cam_idx = batch["pair_cam_idx"].to(device, non_blocking=True)
    pair_pt_idx = batch["pair_pt_idx"].to(device, non_blocking=True)

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=use_amp):
            feat_maps = teacher(cam_imgs)

        q_parts = []
        pt_parts = []
        for cam_i in range(feat_maps.shape[0]):
            cmask = pair_cam_idx == cam_i
            if not torch.any(cmask):
                continue
            orig_hw = (int(cam_orig_hw[cam_i, 0].item()), int(cam_orig_hw[cam_i, 1].item()))
            q_c = sample_2d_features(feat_maps[cam_i : cam_i + 1], pair_uv[cmask], orig_hw)
            q_parts.append(q_c)
            pt_parts.append(pair_pt_idx[cmask])

    if not q_parts:
        return None, None
    return torch.cat(pt_parts, dim=0), torch.cat(q_parts, dim=0)


def parse_args():
    p = argparse.ArgumentParser(description="MuseLiDAR SSL Pretraining (BEVContrast & ScaLR)")
    p.add_argument("--method", type=str, default=None, choices=["bevcontrast", "scalr"])
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--dataroot", type=str, default=None)
    p.add_argument("--version", type=str, default=None, choices=["v1.0-mini", "v1.0-trainval"])
    p.add_argument("--split", type=str, default=None, choices=["mini", "pretrain", "100pct"])
    p.add_argument("--exp_name", type=str, default=None)
    p.add_argument("--output_root", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--grad_accum_steps", type=int, default=None)
    p.add_argument("--max_points", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--layer_norm", action="store_true", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--allow_non_canonical_backbone", action="store_true")
    p.add_argument("--allow_cpu", action="store_true", help="Allow CPU execution when CUDA is unavailable")
    p.add_argument("--wandb_project", type=str, default=None)
    p.add_argument("--wandb_entity", type=str, default=None, help="Shared W&B team/entity (or set WANDB_ENTITY)")
    p.add_argument("--wandb_mode", type=str, default=None, choices=["online", "offline", "disabled"])
    return p.parse_args()


def main():
    args = parse_args()
    default_cfg = "configs/pretrain_scalr.yaml" if args.method == "scalr" else "configs/pretrain_bevcontrast.yaml"
    cfg = load_config(args.config or default_cfg)
    method = args.method or cfg.get("method") or ("scalr" if "scalr" in cfg else "bevcontrast")

    dist_info = init_distributed()
    is_dist = dist_info["is_distributed"]
    rank = dist_info["rank"]
    local_rank = dist_info["local_rank"]
    world_size = dist_info["world_size"]
    device = dist_info["device"]
    is_main = rank == 0
    require_cuda_device(device, allow_cpu=args.allow_cpu)

    wandb_run = None
    try:
        d_cfg = cfg["dataset"]
        m_cfg = cfg["model"]
        t_cfg = cfg["train"]
        l_cfg = cfg.get("logging", {})
        b_cfg = cfg.get("bevcontrast", {})
        s_cfg = cfg.get("scalr", {})

        split = args.split or ("mini" if args.smoke_test else d_cfg.get("split", "pretrain"))
        default_version = "v1.0-mini" if split == "mini" else "v1.0-trainval"
        version = args.version or ("v1.0-mini" if split == "mini" else d_cfg.get("version", default_version))

        if args.layer_norm is not None:
            m_cfg["layer_norm"] = args.layer_norm
        if args.smoke_test:
            m_cfg["depth"] = 12
            m_cfg["channels"] = 64
            m_cfg["drop_path_prob"] = 0.0

        epochs = args.epochs if args.epochs is not None else (2 if args.smoke_test else int(t_cfg["epochs"]))
        lr = args.lr if args.lr is not None else float(t_cfg["lr"])
        lr_min = float(t_cfg.get("lr_min", 1e-5))
        warmup_epochs = 0 if args.smoke_test else int(t_cfg.get("warmup_epochs", 2))
        weight_decay = float(t_cfg.get("weight_decay", 1e-4))
        grad_accum = (
            args.grad_accum_steps
            if args.grad_accum_steps is not None
            else (1 if args.smoke_test else int(t_cfg.get("grad_accum_steps", 4)))
        )
        if is_dist and args.grad_accum_steps is None:
            grad_accum = max(1, math.ceil(grad_accum / world_size))

        method_cfg = s_cfg if method == "scalr" else b_cfg
        max_points = args.max_points if args.max_points is not None else method_cfg.get("max_points", 20000)
        seed = args.seed if args.seed is not None else int(t_cfg.get("seed", 42))
        amp_enabled = bool(t_cfg.get("amp", True))
        grad_clip = float(t_cfg.get("grad_clip", 5.0))

        set_seed(seed + rank)

        exp_name = args.exp_name or (
            f"ssl_{method}_wi{m_cfg['depth']}_{m_cfg['channels']}_{split}"
            + ("_smoke" if args.smoke_test else "")
        )
        output_root = args.output_root or l_cfg.get("output_root", "outputs")
        exp_dir = os.path.join(output_root, exp_name)
        ckpt_dir = os.path.join(exp_dir, "ckpts")
        plot_dir = os.path.join(exp_dir, "plots")
        if is_main:
            os.makedirs(ckpt_dir, exist_ok=True)
            os.makedirs(plot_dir, exist_ok=True)

        dataroot = resolve_dataroot(args.dataroot or d_cfg.get("dataroot"), version, require_lidarseg=False)
        nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
        split_info = get_split_sample_indices(nusc, split, return_metadata=True)
        train_idx = split_info["train_indices"]
        val_idx = split_info["val_indices"]
        if args.smoke_test:
            train_idx = train_idx[:4] if is_dist and world_size > 2 else train_idx[:2]
            val_idx = val_idx[:1]

        raw_model = build_model(m_cfg).to(device)
        if version == "v1.0-trainval" and not args.smoke_test:
            assert_canonical_backbone(raw_model, allow_override=args.allow_non_canonical_backbone)
        # Freeze unused supervised head during SSL pretraining so DDP has 0 unused trainable params.
        for p in raw_model.classif.parameters():
            p.requires_grad = False

        teacher = None
        if method == "scalr":
            teacher_name = s_cfg.get("teacher_name", "dinov2_vitb14")
            img_size = tuple(s_cfg.get("img_size", (448, 798)))
            # Download/load on rank 0 first so multi-GPU ranks never race on $TORCH_HOME hub cache.
            if is_main:
                teacher = DINOv2Teacher(model_name=teacher_name, img_size=img_size).to(device)
            barrier(is_dist)
            if not is_main:
                teacher = DINOv2Teacher(model_name=teacher_name, img_size=img_size).to(device)
            proj_head = ScaLRProjectionHead(
                in_channels=int(m_cfg["channels"]),
                out_channels=teacher.out_dim,
            ).to(device)
            criterion = ScaLRLoss().to(device)
        else:
            proj_head = BEVProjectionHead(
                in_dim=int(m_cfg["channels"]),
                proj_dim=int(b_cfg.get("proj_dim", 64)),
            ).to(device)
            criterion = BEVContrastLoss(
                tau=float(b_cfg.get("tau", 0.07)),
                max_cells=int(b_cfg.get("max_cells", 1024)),
            ).to(device)

        # Snapshot validation point_feats BEFORE pretraining for PCA visualization (rank 0 only)
        val_pts_np = val_pts_t = val_neigh_t = feats_before = None
        if is_main:
            val_raw = load_lidar_5d_unlabeled(nusc, val_idx[0])
            fov_min, fov_max = m_cfg["fov_min"], m_cfg["fov_max"]
            in_fov_val = (
                (val_raw[:, 0] >= fov_min[0]) & (val_raw[:, 0] < fov_max[0])
                & (val_raw[:, 1] >= fov_min[1]) & (val_raw[:, 1] < fov_max[1])
            )
            val_pts_np = val_raw[in_fov_val]
            val_pts_t = torch.from_numpy(val_pts_np.T.copy()).float().unsqueeze(0).to(device)
            val_neigh_t = compute_knn_neighbors(val_pts_np[:, :3], k=int(m_cfg.get("k_neighbors", 16))).to(device)
            raw_model.eval()
            with torch.no_grad():
                _, feats_before_raw, _ = raw_model(val_pts_t, neighbors=val_neigh_t)
            feats_before = _to_N_by_C(feats_before_raw, len(val_pts_np)).cpu().numpy()

        num_workers = 0 if args.smoke_test else args.num_workers
        if method == "scalr":
            dataset = ScaLRPretrainDataset(
                nusc,
                train_idx,
                scalr_cfg={**dict(s_cfg), "max_points": max_points},
                k_neighbors=int(m_cfg.get("k_neighbors", 16)),
            )
            collate_fn = _collate_scalr_scan
        else:
            dataset = BEVContrastPretrainDataset(
                nusc,
                train_idx,
                bev_cfg={
                    "fov_min": m_cfg["fov_min"][:2],
                    "fov_max": m_cfg["fov_max"][:2],
                    "bev_res": b_cfg.get("bev_res", 0.6),
                    "drop_rate": b_cfg.get("drop_rate", 0.15),
                    "wedge_deg": b_cfg.get("wedge_deg", 70.0),
                    "jitter_std": b_cfg.get("jitter_std", 0.01),
                    "max_points": max_points,
                },
                k_neighbors=int(m_cfg.get("k_neighbors", 16)),
            )
            collate_fn = _collate_single_scan
        del nusc
        gc.collect()

        sampler = (
            DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
            if is_dist
            else None
        )
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_fn,
        )

        net = _BackboneWithHead(raw_model, proj_head)
        if is_dist:
            net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
        all_params = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(all_params, lr=lr, weight_decay=weight_decay)

        steps_per_epoch = max(1, (len(loader) + grad_accum - 1) // grad_accum)
        scheduler = build_warmup_cosine_scheduler(
            optimizer, epochs * steps_per_epoch, warmup_epochs * steps_per_epoch, lr, lr_min
        )
        scaler = torch.amp.GradScaler("cuda", enabled=bool(amp_enabled and device.type == "cuda"))

        start_epoch = 1
        metric_hist_key = "cos_sim" if method == "scalr" else "top1_acc"
        history = {"loss": [], metric_hist_key: []}
        if args.resume:
            r_path = os.path.join(ckpt_dir, "latest.pth") if args.resume == "auto" else args.resume
            ckpt = torch.load(r_path, map_location="cpu", weights_only=False)
            raw_model.load_state_dict(ckpt["model_state_dict"])
            proj_head.load_state_dict(ckpt["proj_head_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if ckpt.get("scheduler_state_dict"):
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if ckpt.get("scaler_state_dict"):
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            history = ckpt.get("history", history)
            history.setdefault("loss", [])
            history.setdefault(metric_hist_key, [])
            start_epoch = int(ckpt["epoch"]) + 1
            if is_main:
                print(f"[Resume] Restored {method} epoch {ckpt['epoch']} from {r_path}", flush=True)

        ddp_net = (
            nn.parallel.DistributedDataParallel(
                net,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )
            if is_dist
            else net
        )

        wandb_entity = args.wandb_entity or l_cfg.get("wandb_entity") or os.environ.get("WANDB_ENTITY") or None
        metadata = {
            "method": method,
            "dataset_version": version,
            "split": split,
            "split_hash": split_info["split_hash"],
            "train_scans": len(train_idx),
            "val_scans": len(val_idx),
            "backbone": dict(m_cfg),
            "total_params": sum(p.numel() for p in raw_model.parameters()),
            method: {**dict(method_cfg), "max_points": max_points},
            "epochs": epochs,
            "lr": lr,
            "grad_accum_steps": grad_accum,
            "world_size": world_size,
            "effective_batch_size": grad_accum * world_size,
            "seed": seed,
            "gpu_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "CPU",
        }

        eff_wandb_mode = "disabled"
        if is_main:
            wandb_run, eff_wandb_mode = _init_wandb_safe(
                args.wandb_project or l_cfg.get("wandb_project", "MuseLiDAR"),
                exp_name,
                metadata,
                args.wandb_mode or l_cfg.get("wandb_mode", "online"),
                entity=wandb_entity,
            )
            print("=" * 80, flush=True)
            print(
                f"MuseLiDAR Pretrain [{exp_name}] | {method.upper()} | {version} ({split}, "
                f"hash={split_info['split_hash']}) | WI-{m_cfg['depth']}-{m_cfg['channels']} "
                f"(ln={bool(m_cfg.get('layer_norm', False))}) | GPUs={world_size} "
                f"| eff_bs={grad_accum * world_size} | max_pts={max_points}",
                flush=True,
            )
            print("=" * 80, flush=True)

        csv_path = os.path.join(exp_dir, "metrics.csv")
        best_loss = min(history["loss"]) if history["loss"] else float("inf")
        use_amp = bool(amp_enabled and device.type == "cuda")

        for epoch in range(start_epoch, epochs + 1):
            t0 = time.time()
            if sampler is not None:
                sampler.set_epoch(epoch)
            ddp_net.train()
            if teacher is not None:
                teacher.eval()
            epoch_loss, epoch_metric, valid_steps = 0.0, 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            total_batches = len(loader)

            for step_idx, batch in enumerate(loader):
                window_start = (step_idx // grad_accum) * grad_accum
                window_size = min(grad_accum, total_batches - window_start)
                is_step_boundary = ((step_idx + 1) % grad_accum == 0) or ((step_idx + 1) == total_batches)
                sync_ctx = (
                    ddp_net.no_sync()
                    if (is_dist and not is_step_boundary and hasattr(ddp_net, "no_sync"))
                    else contextlib.nullcontext()
                )

                if method == "scalr":
                    pts = batch["pts"].to(device, non_blocking=True)
                    neigh = batch["neigh"].to(device, non_blocking=True)
                    p_idx, q_teacher = _compute_scalr_targets(teacher, batch, device, use_amp=use_amp)

                    with sync_ctx:
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            k_all = ddp_net(pts, neigh)
                            if p_idx is not None:
                                loss, metric_val = criterion(k_all[p_idx], q_teacher, return_stats=True)
                                step_valid = True
                            else:
                                loss = k_all.sum() * 0.0
                                metric_val = 0.0
                                step_valid = False

                        scaled = loss / float(window_size)
                        if scaler.is_enabled():
                            scaler.scale(scaled).backward()
                        else:
                            scaled.backward()
                else:
                    pts1 = batch["pts1"].to(device, non_blocking=True)
                    cid1 = batch["cid1"].to(device, non_blocking=True)
                    neigh1 = batch["neigh1"].to(device, non_blocking=True)
                    pts2 = batch["pts2"].to(device, non_blocking=True)
                    cid2 = batch["cid2"].to(device, non_blocking=True)
                    neigh2 = batch["neigh2"].to(device, non_blocking=True)

                    with sync_ctx:
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            z1 = ddp_net(pts1, neigh1)
                            z2 = ddp_net(pts2, neigh2)
                            loss, metric_val, M = criterion(z1, cid1, z2, cid2)
                        step_valid = M >= 2

                        scaled = loss / float(window_size)
                        if scaler.is_enabled():
                            scaler.scale(scaled).backward()
                        else:
                            scaled.backward()

                if step_valid:
                    epoch_loss += float(loss.item())
                    epoch_metric += float(metric_val)
                    valid_steps += 1

                if is_step_boundary:
                    if scaler.is_enabled():
                        if grad_clip > 0:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(all_params, max_norm=grad_clip)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        if grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(all_params, max_norm=grad_clip)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            tot_loss, tot_metric, tot_steps = reduce_sum_tensors(
                [epoch_loss, epoch_metric, float(valid_steps)], device=device, is_distributed=is_dist
            )
            avg_loss = tot_loss / max(1.0, tot_steps)
            avg_metric = tot_metric / max(1.0, tot_steps)
            lr_now = optimizer.param_groups[0]["lr"]
            dt = time.time() - t0

            if is_main:
                history["loss"].append(avg_loss)
                history[metric_hist_key].append(avg_metric)

                write_hdr = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
                with open(csv_path, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if method == "scalr":
                        if write_hdr:
                            w.writerow(["epoch", "lr", "scalr_loss", "mean_cos_sim"])
                        w.writerow([epoch, f"{lr_now:.8e}", f"{avg_loss:.6f}", f"{avg_metric:.6f}"])
                    else:
                        if write_hdr:
                            w.writerow(["epoch", "lr", "infonce_loss", "top1_tile_acc"])
                        w.writerow([epoch, f"{lr_now:.8e}", f"{avg_loss:.6f}", f"{avg_metric * 100.0:.4f}"])

                backbone_payload = {
                    "epoch": epoch,
                    "method": method,
                    "split_hash": split_info["split_hash"],
                    "model_state_dict": raw_model.state_dict(),
                    "config": cfg,
                }
                full_payload = {
                    **backbone_payload,
                    "proj_head_state_dict": proj_head.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "history": history,
                }
                _atomic_torch_save(full_payload, os.path.join(ckpt_dir, "latest.pth"))
                _atomic_torch_save(backbone_payload, os.path.join(ckpt_dir, "pretrained_backbone.pth"))
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    _atomic_torch_save(backbone_payload, os.path.join(ckpt_dir, "best_backbone.pth"))

                if wandb_run is not None:
                    log_payload = (
                        {"epoch": epoch, "lr": lr_now, "ssl/scalr_loss": avg_loss, "ssl/cos_sim": avg_metric}
                        if method == "scalr"
                        else {
                            "epoch": epoch,
                            "lr": lr_now,
                            "ssl/infonce_loss": avg_loss,
                            "ssl/top1_tile_acc": avg_metric * 100.0,
                        }
                    )
                    wandb_run.log(log_payload, step=epoch)

                if method == "scalr":
                    print(
                        f"Epoch [{epoch:02d}/{epochs:02d}] ({dt:.1f}s) | LR: {lr_now:.6f} | "
                        f"ScaLR Loss: {avg_loss:.4f} | Mean Cos Sim: {avg_metric:.4f}",
                        flush=True,
                    )
                else:
                    print(
                        f"Epoch [{epoch:02d}/{epochs:02d}] ({dt:.1f}s) | LR: {lr_now:.6f} | "
                        f"InfoNCE: {avg_loss:.4f} | Top-1 Tile Acc: {avg_metric * 100:5.2f}%",
                        flush=True,
                    )

        barrier(is_dist)

        if is_main:
            raw_model.eval()
            with torch.no_grad():
                _, feats_after_raw, _ = raw_model(val_pts_t, neighbors=val_neigh_t)
            feats_after = _to_N_by_C(feats_after_raw, len(val_pts_np)).cpu().numpy()

            if method == "scalr":
                plot_name = "scalr_ssl_report.png"
                plot_path = plot_ssl_pretrain_report(
                    history=history,
                    val_xyz=val_pts_np[:, :3],
                    feats_before=feats_before,
                    feats_after=feats_after,
                    save_path=os.path.join(plot_dir, plot_name),
                    title=f"{exp_name} — ScaLR 2D->3D Distillation (split_hash={split_info['split_hash']})",
                    loss_label="ScaLR Cosine Loss",
                    metric_key="cos_sim",
                    metric_label="Mean Cosine Similarity (%)",
                    metric_legend="Mean Cos Sim (%)",
                    after_label="After ScaLR SSL",
                )
                summary_metrics = {
                    "best_scalr_loss": round(float(best_loss), 6),
                    "final_mean_cos_sim": round(float(history["cos_sim"][-1]), 6) if history["cos_sim"] else None,
                }
            else:
                plot_name = "bevcontrast_ssl_report.png"
                plot_path = plot_ssl_pretrain_report(
                    history=history,
                    val_xyz=val_pts_np[:, :3],
                    feats_before=feats_before,
                    feats_after=feats_after,
                    save_path=os.path.join(plot_dir, plot_name),
                    title=f"{exp_name} — BEVContrast SSL Pretraining (split_hash={split_info['split_hash']})",
                )
                summary_metrics = {
                    "best_infonce_loss": round(float(best_loss), 6),
                    "final_top1_tile_acc": (
                        round(float(history["top1_acc"][-1] * 100.0), 4) if history["top1_acc"] else None
                    ),
                }

            _atomic_write_json(
                os.path.join(exp_dir, "summary.json"),
                {
                    "exp_name": exp_name,
                    "metadata": metadata,
                    "wandb_mode": eff_wandb_mode,
                    "wandb_run_id": getattr(wandb_run, "id", None),
                    "last_epoch": epochs,
                    **summary_metrics,
                    "pretrained_backbone_ckpt": os.path.join(ckpt_dir, "pretrained_backbone.pth"),
                    "plot_path": plot_path,
                },
            )
            if wandb_run is not None:
                try:
                    import wandb

                    wandb_run.log({f"plots/{method}_ssl_report": wandb.Image(plot_path)})
                except Exception:
                    pass
                wandb_run.finish()
            print(f"Pretraining complete! Backbone saved to {ckpt_dir}/pretrained_backbone.pth", flush=True)
    finally:
        cleanup_distributed(is_dist)


if __name__ == "__main__":
    main()
