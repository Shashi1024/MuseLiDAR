"""Downstream nuScenes-lidarseg training & evaluation CLI for WaffleIron."""

import argparse
import contextlib
import gc
import getpass
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nuscenes.nuscenes import NuScenes

from data.dataset import NUSCENES_16_NAMES, NuScenesLidarSegDataset, collate_lidar_batch
from data.splits import get_split_sample_indices
from losses.supervised_loss import WaffleIronLoss
from models.waffleiron import WaffleIron
from utils.distributed import (
    barrier,
    cleanup_distributed,
    init_distributed,
    reduce_sum_tensors,
    require_cuda_device,
    unwrap_model,
)
from utils.logger import ExperimentLogger
from utils.metrics import ConfusionMatrix16
from utils.visualize import plot_bev_prediction_panel, plot_downstream_report


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_dataroot(
    explicit_dataroot: str | None, version: str, require_lidarseg: bool = True
) -> str:
    """Resolves nuScenes dataroot across node-local scratch and env overrides."""
    user = getpass.getuser()
    candidates = []
    if explicit_dataroot:
        candidates.append(explicit_dataroot)
    if os.environ.get("MUSELIDAR_DATA_ROOT"):
        candidates.append(os.environ["MUSELIDAR_DATA_ROOT"])
    candidates.extend(
        [
            f"/ssd_scratch/{user}/datasets/nuscenes",
            f"/scratch/{user}/datasets/nuscenes",
            f"/ssd_scratch/{user}/nuscenes",
            f"/scratch/{user}/nuscenes",
            "/tmp/nuscenes",
        ]
    )
    for path in candidates:
        has_version = os.path.isdir(os.path.join(path, version))
        if not has_version:
            continue
        if not require_lidarseg or os.path.isdir(os.path.join(path, "lidarseg")):
            return path
    req_msg = " with 'lidarseg/'" if require_lidarseg else ""
    raise FileNotFoundError(
        f"Could not find nuScenes '{version}'{req_msg} in any candidate dataroot: {candidates}. "
        "Pass --dataroot or stage the dataset via scripts/slurm_smoke.sh / scripts/slurm_train.sh."
    )


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(model_cfg: dict) -> WaffleIron:
    return WaffleIron(
        in_channels=int(model_cfg.get("in_channels", 5)),
        channels=int(model_cfg.get("channels", 256)),
        depth=int(model_cfg.get("depth", 48)),
        num_classes=int(model_cfg.get("num_classes", 16)),
        fov_min=tuple(model_cfg.get("fov_min", (-50.0, -50.0, -5.0))),
        fov_max=tuple(model_cfg.get("fov_max", (50.0, 50.0, 5.0))),
        resolution=float(model_cfg.get("resolution", 0.6)),
        drop_path_prob=float(model_cfg.get("drop_path_prob", 0.2)),
        layer_norm=bool(model_cfg.get("layer_norm", False)),
        mask_out_of_fov=bool(model_cfg.get("mask_out_of_fov", False)),
        k_neighbors=int(model_cfg.get("k_neighbors", 16)),
    )


CANONICAL_BACKBONE_DEPTH = 48
CANONICAL_BACKBONE_CHANNELS = 256
CANONICAL_BACKBONE_PARAMS = 6_839_844


def assert_canonical_backbone(model: WaffleIron, allow_override: bool = False):
    """Enforces Invariant 2: all controlled benchmark tracks share WI-48-256 (6,839,844 params)."""
    if allow_override:
        return
    total_params = sum(p.numel() for p in model.parameters())
    if (
        int(model.depth) != CANONICAL_BACKBONE_DEPTH
        or int(model.channels) != CANONICAL_BACKBONE_CHANNELS
        or int(total_params) != CANONICAL_BACKBONE_PARAMS
    ):
        raise AssertionError(
            "Invariant 2 violation: Controlled benchmark runs MUST use locked "
            f"WaffleIron(depth={CANONICAL_BACKBONE_DEPTH}, channels={CANONICAL_BACKBONE_CHANNELS}) "
            f"with {CANONICAL_BACKBONE_PARAMS:,} parameters, got "
            f"WaffleIron(depth={model.depth}, channels={model.channels}) ({total_params:,} params). "
            "Pass --allow_non_canonical_backbone or --smoke_test only for non-benchmark debugging."
        )


def configure_training_mode(
    model: WaffleIron,
    mode: str = "finetune",
    lr: float = 1e-3,
    weight_decay: float = 3e-3,
) -> torch.optim.AdamW:
    """
    Configures optimizer & parameter trainability:
      - 'finetune':     trains embed + backbone + classif end-to-end.
      - 'linear_probe': freezes embed + backbone (locks BN running stats via .eval()),
                        trains only model.classif.
    """
    if mode not in ("finetune", "linear_probe"):
        raise ValueError(f"Unknown mode '{mode}'. Expected 'finetune' or 'linear_probe'.")

    if mode == "finetune":
        model.train()
        for param in model.parameters():
            param.requires_grad = True
        trainable_params = [p for p in model.parameters() if p.requires_grad]
    else:
        model.embed.eval()
        model.backbone.eval()
        for param in model.embed.parameters():
            param.requires_grad = False
        for param in model.backbone.parameters():
            param.requires_grad = False

        model.classif.train()
        for param in model.classif.parameters():
            param.requires_grad = True
        trainable_params = [p for p in model.classif.parameters() if p.requires_grad]

    return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    lr_max: float,
    lr_min: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to lr_min."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, int(warmup_steps))
    min_ratio = float(lr_min) / max(float(lr_max), 1e-12)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = min(max((step - warmup_steps) / float(denom), 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        return (
            ckpt.get("model_state_dict")
            or ckpt.get("state_dict")
            or ckpt.get("model")
            or ckpt
        )
    return ckpt


def inspect_pretrained_layer_norm(ckpt_path: str):
    """Detects whether a pretrained WaffleIron checkpoint was built with layer_norm=True."""
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        cfg_ln = ckpt.get("config", {}).get("model", {}).get("layer_norm")
        if cfg_ln is not None:
            return bool(cfg_ln)
    state_dict = _extract_state_dict(ckpt)
    keys = list(state_dict.keys())
    if any(".norm.ln." in k for k in keys):
        return True
    if any(".norm.running_mean" in k for k in keys):
        return False
    return None


def load_pretrained_backbone(model: WaffleIron, ckpt_path: str, load_head: bool = False):
    """Loads pretrained embed/backbone weights into WaffleIron (supports SLidR/ScaLR/BEVContrast ckpts)."""
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = _extract_state_dict(ckpt)

    cleaned = {}
    for k, v in state_dict.items():
        key = k.removeprefix("module.")
        if key.startswith(("proj_head.", "head.")):
            continue
        if not load_head and key.startswith("classif."):
            continue
        cleaned[key] = v

    incompatible = model.load_state_dict(cleaned, strict=False)
    missing = [k for k in incompatible.missing_keys if (load_head or not k.startswith("classif."))]
    unexpected = list(incompatible.unexpected_keys)
    print(
        f"[Pretrained] Loaded from {ckpt_path} | "
        f"missing={list(incompatible.missing_keys)} | unexpected={unexpected}",
        flush=True,
    )
    if missing or unexpected:
        raise RuntimeError(
            f"Backbone state_dict mismatch loading {ckpt_path}: "
            f"missing={missing[:8]} (total {len(missing)}), "
            f"unexpected={unexpected[:8]} (total {len(unexpected)})"
        )
    return incompatible


def resume_from_checkpoint(
    ckpt_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler=None,
    scaler=None,
):
    """Restores model, optimizer, scheduler, scaler, and epoch counters from latest.pth."""
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return {
        "last_epoch": int(ckpt.get("epoch", 0)),
        "best_miou": float(ckpt.get("best_miou", -1.0)),
        "best_acc": float(ckpt.get("best_acc", 0.0)),
        "best_epoch": int(ckpt.get("best_epoch", 0)),
    }


def _set_train_eval_state(model: nn.Module, mode: str):
    raw_model = unwrap_model(model)
    if mode == "finetune":
        model.train()
    else:
        raw_model.embed.eval()
        raw_model.backbone.eval()
        raw_model.classif.train()


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    device: torch.device,
    mode: str = "finetune",
    grad_accum_steps: int = 1,
    amp_enabled: bool = True,
    grad_clip: float = 1.0,
    is_distributed: bool = False,
) -> float:
    _set_train_eval_state(model, mode)
    grad_accum_steps = max(1, int(grad_accum_steps))
    use_amp = bool(amp_enabled and device.type == "cuda")

    running_loss = 0.0
    num_batches = 0
    total_loader_batches = len(train_loader)
    optimizer.zero_grad(set_to_none=True)

    for step_idx, batch in enumerate(train_loader):
        points_5d = batch["points_5d"].to(device, non_blocking=True)
        labels_16 = batch["labels_16"].to(device, non_blocking=True)
        neighbors = (
            batch["neighbors"].to(device, non_blocking=True)
            if "neighbors" in batch
            else None
        )

        # Compute exact window size so tail batches are scaled properly during grad accum.
        window_start = (step_idx // grad_accum_steps) * grad_accum_steps
        window_size = min(grad_accum_steps, total_loader_batches - window_start)
        is_step_boundary = ((step_idx + 1) % grad_accum_steps == 0) or (
            (step_idx + 1) == total_loader_batches
        )
        sync_ctx = (
            model.no_sync()
            if (is_distributed and not is_step_boundary and hasattr(model, "no_sync"))
            else contextlib.nullcontext()
        )

        with sync_ctx:
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, _, _ = model(points_5d, neighbors=neighbors)
                loss = criterion(logits, labels_16)
                scaled_loss = loss / float(window_size)

            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        running_loss += float(loss.item())
        num_batches += 1

        if is_step_boundary:
            if scaler is not None and scaler.is_enabled():
                if grad_clip and grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=float(grad_clip),
                    )
                scaler.step(optimizer)
                scaler.update()
            else:
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=float(grad_clip),
                    )
                optimizer.step()

            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

    total_loss, total_cnt = reduce_sum_tensors(
        [running_loss, float(num_batches)], device=device, is_distributed=is_distributed
    )
    return total_loss / max(1.0, total_cnt)


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool = True,
    is_distributed: bool = False,
):
    model.eval()
    cm = ConfusionMatrix16(num_classes=16, ignore_index=255)
    use_amp = bool(amp_enabled and device.type == "cuda")
    running_loss = 0.0
    num_batches = 0

    for batch in val_loader:
        points_5d = batch["points_5d"].to(device, non_blocking=True)
        labels_16 = batch["labels_16"].to(device, non_blocking=True)
        neighbors = (
            batch["neighbors"].to(device, non_blocking=True)
            if "neighbors" in batch
            else None
        )

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits, _, _ = model(points_5d, neighbors=neighbors)
            loss = criterion(logits, labels_16)

        running_loss += float(loss.item())
        num_batches += 1

        preds = logits.argmax(dim=1)  # (B, N)
        cm.update(preds, labels_16)

    total_loss, total_cnt = reduce_sum_tensors(
        [running_loss, float(num_batches)], device=device, is_distributed=is_distributed
    )
    if is_distributed and dist.is_initialized():
        mat_t = torch.from_numpy(cm.mat).to(device=device, dtype=torch.int64)
        dist.all_reduce(mat_t, op=dist.ReduceOp.SUM)
        cm.mat = mat_t.cpu().numpy()

    val_loss = total_loss / max(1.0, total_cnt)
    metrics = cm.compute_metrics()
    return val_loss, metrics


def format_per_class_iou_table(metrics: dict, class_names=NUSCENES_16_NAMES) -> str:
    per_class = metrics["per_class_iou"]
    present = metrics["present_mask"]
    lines = [
        "-" * 68,
        f"{'ID':<4} | {'Class Name':<22} | {'IoU (%)':>10} | {'Status'}",
        "-" * 68,
    ]
    for c, name in enumerate(class_names):
        if present[c] and not np.isnan(per_class[c]):
            lines.append(f"{c:<4d} | {name:<22s} | {per_class[c]:9.2f}% | Present")
        else:
            lines.append(f"{c:<4d} | {name:<22s} | {'N/A':>10s} | Absent (0 GT pts)")
    lines.append("-" * 68)
    lines.append(
        f"Overall Point Acc: {metrics['acc']:.2f}% | Mean IoU (mIoU): {metrics['miou']:.2f}%"
    )
    lines.append("-" * 68)
    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(description="MuseLiDAR Downstream nuScenes-lidarseg Training")
    p.add_argument("--config", type=str, default="configs/mini_smoke.yaml")
    p.add_argument("--dataroot", type=str, default=None)
    p.add_argument("--version", type=str, default=None, choices=["v1.0-mini", "v1.0-trainval"])
    p.add_argument("--split", type=str, default=None, choices=["mini", "1pct", "10pct", "100pct"])
    p.add_argument("--mode", type=str, default=None, choices=["finetune", "linear_probe"])
    p.add_argument("--pretrained_ckpt", type=str, default=None)
    p.add_argument("--resume", type=str, default=None, help="Path to latest.pth or 'auto'")
    p.add_argument("--smoke_test", action="store_true", help="Run 2 train / 2 val scans for 2 epochs")
    p.add_argument("--exp_name", type=str, default=None)
    p.add_argument("--output_root", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--val_every", type=int, default=None, help="Run validation every N epochs (always runs final epoch)")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--grad_accum_steps", type=int, default=None)
    p.add_argument("--max_points", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--layer_norm", action="store_true", default=None)
    p.add_argument("--mask_out_of_fov", action="store_true", default=None)
    p.add_argument(
        "--no_amp",
        action="store_true",
        help="Disable CUDA AMP autocast/GradScaler and run in FP32",
    )
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--wandb_project", type=str, default=None)
    p.add_argument("--wandb_entity", type=str, default=None, help="Shared W&B team/entity (or set WANDB_ENTITY)")
    p.add_argument("--wandb_mode", type=str, default=None, choices=["online", "offline", "disabled"])
    p.add_argument(
        "--allow_non_canonical_backbone",
        action="store_true",
        help="Allow non-WI-48-256 backbone sizes for debugging only",
    )
    p.add_argument(
        "--allow_cpu",
        action="store_true",
        help="Allow CPU execution when CUDA is unavailable (for debugging only)",
    )
    p.add_argument(
        "--no_plots",
        action="store_true",
        help="Disable automatic report/PPT plot generation at end of training",
    )
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    dist_info = init_distributed()
    is_dist = dist_info["is_distributed"]
    rank = dist_info["rank"]
    local_rank = dist_info["local_rank"]
    world_size = dist_info["world_size"]
    device = dist_info["device"]
    is_main = (rank == 0)
    require_cuda_device(device, allow_cpu=args.allow_cpu)

    logger = None
    try:
        d_cfg = cfg["dataset"]
        m_cfg = cfg["model"]
        t_cfg = cfg["train"]
        l_cfg = cfg.get("logging", {})

        split = args.split or d_cfg["split"]
        default_version = "v1.0-mini" if split == "mini" else "v1.0-trainval"
        version = args.version or d_cfg.get("version") or default_version
        mode = args.mode or t_cfg.get("mode", "finetune")

        if args.layer_norm is not None:
            m_cfg["layer_norm"] = args.layer_norm
        if args.mask_out_of_fov is not None:
            m_cfg["mask_out_of_fov"] = args.mask_out_of_fov

        epochs = args.epochs if args.epochs is not None else (2 if args.smoke_test else int(t_cfg["epochs"]))
        val_every = max(
            1,
            int(args.val_every if args.val_every is not None else (1 if args.smoke_test else t_cfg.get("val_every", 1))),
        )
        lr = args.lr if args.lr is not None else float(t_cfg["lr"])
        lr_min = float(t_cfg.get("lr_min", 1e-5))
        warmup_epochs = 0 if args.smoke_test else int(t_cfg.get("warmup_epochs", 4))
        weight_decay = float(t_cfg.get("weight_decay", 3e-3))
        batch_size = args.batch_size if args.batch_size is not None else int(t_cfg.get("batch_size", 1))
        grad_accum = (
            args.grad_accum_steps
            if args.grad_accum_steps is not None
            else int(t_cfg.get("grad_accum_steps", 4))
        )
        if is_dist and args.grad_accum_steps is None:
            grad_accum = max(1, math.ceil(grad_accum / world_size))

        max_points = args.max_points if args.max_points is not None else t_cfg.get("max_points", None)
        num_workers = args.num_workers if args.num_workers is not None else int(t_cfg.get("num_workers", 2))
        seed = args.seed if args.seed is not None else int(t_cfg.get("seed", 42))
        amp_enabled = False if args.no_amp else bool(t_cfg.get("amp", True))
        grad_clip = float(t_cfg.get("grad_clip", 1.0))

        if max_points is None and batch_size > 1:
            if is_main:
                print(
                    f"[Warn] max_points=None requires batch_size=1; clamping batch_size {batch_size}->1 "
                    f"and scaling grad_accum_steps -> {grad_accum * batch_size}.",
                    flush=True,
                )
            grad_accum *= batch_size
            batch_size = 1

        set_seed(seed + rank)

        exp_name = args.exp_name or (
            f"wi{m_cfg['depth']}_{m_cfg['channels']}_{split}_{mode}"
            + ("_smoke" if args.smoke_test else "")
        )
        output_root = args.output_root or l_cfg.get("output_root", "outputs")
        wandb_project = args.wandb_project or l_cfg.get("wandb_project", "MuseLiDAR")
        wandb_entity = args.wandb_entity or l_cfg.get("wandb_entity") or os.environ.get("WANDB_ENTITY") or None
        wandb_mode = args.wandb_mode or l_cfg.get("wandb_mode", "online")

        dataroot = resolve_dataroot(args.dataroot or d_cfg.get("dataroot"), version)
        if is_main:
            print(f"Loading NuScenes(version='{version}', dataroot='{dataroot}')...", flush=True)
        nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)

        split_info = get_split_sample_indices(nusc, split, return_metadata=True)
        train_idx = split_info["train_indices"]
        val_idx = split_info["val_indices"]
        train_scenes = split_info["train_scenes"]
        val_scenes = split_info["val_scenes"]
        split_hash = split_info["split_hash"]
        if args.smoke_test:
            train_idx = train_idx[:2]
            val_idx = val_idx[:2]

        train_cache_in_ram = bool(t_cfg.get("cache_in_ram", False)) or args.smoke_test
        # Never cache 6,019 full validation scans + kNN matrices in RAM unless explicitly requested.
        val_cache_in_ram = bool(t_cfg.get("val_cache_in_ram", False)) or args.smoke_test
        precompute_knn = bool(t_cfg.get("precompute_knn", True))
        use_dist_val = is_dist and (len(val_idx) >= world_size)
        val_indices_rank = val_idx[rank::world_size] if use_dist_val else val_idx

        train_ds = NuScenesLidarSegDataset(
            nusc,
            indices=train_idx,
            is_train=True,
            max_points=max_points,
            k_neighbors=int(m_cfg.get("k_neighbors", 16)),
            load_cameras=False,
            cache_in_ram=train_cache_in_ram,
            precompute_knn=precompute_knn,
        )
        val_ds = NuScenesLidarSegDataset(
            nusc,
            indices=val_indices_rank,
            is_train=False,
            max_points=None,
            k_neighbors=int(m_cfg.get("k_neighbors", 16)),
            load_cameras=False,
            cache_in_ram=val_cache_in_ram,
            precompute_knn=precompute_knn,
        )
        del nusc
        gc.collect()

        train_sampler = (
            DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
            if is_dist
            else None
        )
        dl_workers = 0 if args.smoke_test else num_workers
        val_workers = 0 if args.smoke_test else min(max(1, num_workers), 4)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=dl_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_lidar_batch,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=val_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_lidar_batch,
        )

        if args.pretrained_ckpt:
            ckpt_ln = inspect_pretrained_layer_norm(args.pretrained_ckpt)
            cfg_ln = bool(m_cfg.get("layer_norm", False))
            if ckpt_ln is not None and ckpt_ln != cfg_ln:
                if args.layer_norm is None:
                    m_cfg["layer_norm"] = ckpt_ln
                    if is_main:
                        print(
                            f"[Pretrained] Auto-matched model.layer_norm={ckpt_ln} from {args.pretrained_ckpt}",
                            flush=True,
                        )
                else:
                    raise ValueError(
                        f"Checkpoint {args.pretrained_ckpt} uses layer_norm={ckpt_ln}, "
                        f"conflicting with explicit --layer_norm ({cfg_ln})."
                    )

        raw_model = build_model(m_cfg).to(device)
        if version == "v1.0-trainval" and not args.smoke_test:
            assert_canonical_backbone(raw_model, allow_override=args.allow_non_canonical_backbone)
        if args.pretrained_ckpt:
            load_pretrained_backbone(raw_model, args.pretrained_ckpt, load_head=False)
        if is_dist:
            raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)

        total_params = sum(p.numel() for p in raw_model.parameters())
        optimizer = configure_training_mode(raw_model, mode=mode, lr=lr, weight_decay=weight_decay)
        trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)

        steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
        scheduler = build_warmup_cosine_scheduler(
            optimizer=optimizer,
            total_steps=epochs * steps_per_epoch,
            warmup_steps=warmup_epochs * steps_per_epoch,
            lr_max=lr,
            lr_min=lr_min,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=bool(amp_enabled and device.type == "cuda"))
        criterion = WaffleIronLoss(ignore_index=255).to(device)

        start_epoch = 1
        resume_state = None
        if args.resume:
            resume_path = (
                os.path.join(output_root, exp_name, "ckpts", "latest.pth")
                if args.resume == "auto"
                else args.resume
            )
            resume_state = resume_from_checkpoint(resume_path, raw_model, optimizer, scheduler, scaler)
            start_epoch = resume_state["last_epoch"] + 1
            if is_main:
                print(
                    f"[Resume] Restored epoch {resume_state['last_epoch']} from {resume_path} "
                    f"(best_miou={resume_state['best_miou']:.2f}%)",
                    flush=True,
                )

        model = (
            nn.parallel.DistributedDataParallel(
                raw_model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )
            if is_dist
            else raw_model
        )

        gpu_name = torch.cuda.get_device_name(device) if torch.cuda.is_available() else "CPU"
        eff_batch = batch_size * grad_accum * world_size
        metadata = {
            "dataset_version": version,
            "split": split,
            "split_hash": split_hash,
            "train_scans": len(train_idx),
            "val_scans": len(val_idx),
            "train_scenes": len(train_scenes),
            "val_scenes": len(val_scenes),
            "mode": mode,
            "seed": seed,
            "epochs": epochs,
            "val_every": val_every,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum,
            "world_size": world_size,
            "effective_batch_size": eff_batch,
            "max_points": max_points,
            "backbone": dict(m_cfg),
            "total_params": total_params,
            "trainable_params": trainable_params,
            "pretrained_ckpt": args.pretrained_ckpt,
            "hardware": {
                "device": str(device),
                "gpu_name": gpu_name,
                "gpu_count": world_size if is_dist else (torch.cuda.device_count() if torch.cuda.is_available() else 0),
            },
        }

        if is_main:
            logger = ExperimentLogger(
                exp_name=exp_name,
                output_root=output_root,
                metadata=metadata,
                wandb_project=wandb_project,
                wandb_mode=wandb_mode,
                wandb_entity=wandb_entity,
            )
            if resume_state is not None:
                logger.set_best_state(
                    best_miou=resume_state["best_miou"],
                    best_epoch=resume_state["best_epoch"],
                    best_acc=resume_state["best_acc"],
                )

            print("=" * 80, flush=True)
            print(
                f"MuseLiDAR [{exp_name}] | {version} ({split}, hash={split_hash}) | {mode.upper()} | "
                f"WI-{m_cfg['depth']}-{m_cfg['channels']} ({total_params:,} params, "
                f"{trainable_params:,} trainable) | GPUs={world_size} ({gpu_name}) | eff_bs={eff_batch} | val_every={val_every}",
                flush=True,
            )
            print("=" * 80, flush=True)

        last_metrics = None
        for epoch in range(start_epoch, epochs + 1):
            t0 = time.time()
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            train_loss = train_one_epoch(
                model=model,
                train_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
                mode=mode,
                grad_accum_steps=grad_accum,
                amp_enabled=amp_enabled,
                grad_clip=grad_clip,
                is_distributed=is_dist,
            )
            if not math.isfinite(train_loss):
                raise RuntimeError(
                    f"Non-finite train_loss={train_loss} at epoch {epoch}; aborting run."
                )

            run_val = (epoch % val_every == 0) or (epoch == epochs)
            lr_now = optimizer.param_groups[0]["lr"]

            if run_val:
                val_loss, metrics = evaluate_val(
                    model=model,
                    val_loader=val_loader,
                    criterion=criterion,
                    device=device,
                    amp_enabled=amp_enabled,
                    is_distributed=use_dist_val,
                )
                last_metrics = metrics
                if is_main:
                    is_best = logger.log_epoch(
                        epoch=epoch,
                        lr=lr_now,
                        train_loss=train_loss,
                        val_loss=val_loss,
                        val_acc=metrics["acc"],
                        val_miou=metrics["miou"],
                        per_class_iou=metrics["per_class_iou"],
                        confusion_matrix=metrics["confusion_matrix"],
                        model=raw_model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        extra_config=cfg,
                    )
                    dt = time.time() - t0
                    mark = " *BEST*" if is_best else ""
                    print(
                        f"Epoch [{epoch:02d}/{epochs:02d}] ({dt:.1f}s) | LR: {lr_now:.6f} | "
                        f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                        f"Val Acc: {metrics['acc']:5.2f}% | Val mIoU: {metrics['miou']:5.2f}%{mark}",
                        flush=True,
                    )
            else:
                if is_main:
                    logger.log_train_only(
                        epoch=epoch,
                        lr=lr_now,
                        train_loss=train_loss,
                        model=raw_model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        extra_config=cfg,
                    )
                    dt = time.time() - t0
                    print(
                        f"Epoch [{epoch:02d}/{epochs:02d}] ({dt:.1f}s) | LR: {lr_now:.6f} | "
                        f"Train Loss: {train_loss:.4f} | (val skipped, val_every={val_every})",
                        flush=True,
                    )

        barrier(is_dist)

        if is_main:
            if last_metrics is not None:
                print("\n" + format_per_class_iou_table(last_metrics), flush=True)

            if not args.no_plots and os.path.isfile(logger.csv_path):
                plots = plot_downstream_report(logger.exp_dir)
                bev_plot_path = None
                if os.path.isfile(logger.best_ckpt_path) and len(val_ds) > 0:
                    best_ckpt = torch.load(logger.best_ckpt_path, map_location=device, weights_only=False)
                    raw_model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
                    raw_model.eval()
                    sample0 = val_ds[0]
                    pts_s0 = sample0["points_5d"].to(device)
                    neigh_s0 = (
                        sample0["neighbors"].unsqueeze(0).to(device)
                        if "neighbors" in sample0
                        else None
                    )
                    use_amp_plot = bool(amp_enabled and device.type == "cuda")
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp_plot):
                        logits_s0, _, _ = raw_model(pts_s0, neighbors=neigh_s0)
                    preds_s0 = logits_s0.argmax(dim=1).cpu().numpy()
                    bev_plot_path = plot_bev_prediction_panel(
                        xyz=sample0["points_5d"][:, :3].numpy(),
                        gt_labels=sample0["labels_16"].numpy(),
                        pred_labels=preds_s0,
                        save_path=os.path.join(logger.exp_dir, "plots", "bev_val_sample0.png"),
                        title=f"{exp_name} — Best Epoch {logger.best_epoch} BEV Prediction (hash={split_hash})",
                    )
                if logger.wandb_run is not None:
                    try:
                        import wandb

                        wb_imgs = {}
                        for k, p in [
                            ("plots/dashboard", plots.get("dashboard")),
                            ("plots/confusion_matrix", plots.get("confusion_matrix")),
                            ("plots/bev_val_sample0", bev_plot_path),
                        ]:
                            if p and os.path.isfile(p):
                                wb_imgs[k] = wandb.Image(p)
                        if wb_imgs:
                            logger.wandb_run.log(wb_imgs)
                    except Exception as exc:
                        print(f"[Warn] W&B plot image upload skipped: {exc}", flush=True)
                print(
                    f"[Plots] Saved dashboard={plots.get('dashboard')} | "
                    f"cm={plots.get('confusion_matrix')} | bev={bev_plot_path}",
                    flush=True,
                )

            logger.finish()
            print(f"Artifacts saved under: {logger.exp_dir}", flush=True)
    finally:
        cleanup_distributed(is_dist)


if __name__ == "__main__":
    main()
