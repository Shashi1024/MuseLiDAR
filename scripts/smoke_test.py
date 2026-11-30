"""Mandatory <60s End-to-End GPU Smoke Test for MuseLiDAR (Phase 4 Gate)."""

import argparse
import csv
import json
import os
import shutil
import sys
import time
import numpy as np
from pyquaternion import Quaternion
import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import (
    transform_matrix as nusc_transform_matrix,
    view_points,
)

from data.dataset import (
    CAM_NAMES,
    LUT,
    NuScenesLidarSegDataset,
    collate_lidar_batch,
    get_frame_data,
    load_lidar_points,
)
from data.splits import get_split_sample_indices
from geometry.parallax_bleed import compute_frustum_weights, detect_parallax_bleed
from geometry.projection import (
    apply_transform,
    get_lidar_to_cam_transform,
    project_cam_to_img,
)
from losses.supervised_loss import WaffleIronLoss
from models.waffleiron import WaffleIron
from scripts.train_downstream import (
    build_model,
    build_warmup_cosine_scheduler,
    configure_training_mode,
    evaluate_val,
    format_per_class_iou_table,
    load_config,
    resolve_dataroot,
    resume_from_checkpoint,
    set_seed,
    train_one_epoch,
)
from utils.logger import ExperimentLogger


def check_projection_all_6_cameras(nusc):
    """Gate Check 1: Verify 5-step projection < 1e-4 px vs devkit float64 across all 6 cameras."""
    sample = nusc.sample[0]
    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar_sd = nusc.get("sample_data", lidar_token)
    lidar_cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
    lidar_ego = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
    pts_lidar = load_lidar_points(nusc, lidar_sd)

    print("=" * 88, flush=True)
    print("CHECK 1: 5-Step Projection Verification Across All 6 Cameras (< 1e-4 px)", flush=True)
    print("=" * 88, flush=True)

    for cam_name in CAM_NAMES:
        cam_token = sample["data"][cam_name]
        cam_sd = nusc.get("sample_data", cam_token)
        cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
        cam_ego = nusc.get("ego_pose", cam_sd["ego_pose_token"])
        K = np.asarray(cam_cs["camera_intrinsic"], dtype=np.float64)
        img_hw = (cam_sd["height"], cam_sd["width"])

        T_l2c = get_lidar_to_cam_transform(lidar_cs, lidar_ego, cam_cs, cam_ego)
        pts_cam = apply_transform(pts_lidar, T_l2c)
        uv_man, depths_man, mask_man = project_cam_to_img(
            pts_cam, K, img_hw=img_hw, min_dist=1.0, margin=1
        )

        # Official devkit transform_matrix chain + view_points in float64
        T1 = nusc_transform_matrix(lidar_cs["translation"], Quaternion(lidar_cs["rotation"]), False)
        T2 = nusc_transform_matrix(lidar_ego["translation"], Quaternion(lidar_ego["rotation"]), False)
        T3 = nusc_transform_matrix(cam_ego["translation"], Quaternion(cam_ego["rotation"]), True)
        T4 = nusc_transform_matrix(cam_cs["translation"], Quaternion(cam_cs["rotation"]), True)
        T_devkit = T4 @ T3 @ T2 @ T1
        pts_cam_ref = (T_devkit @ np.hstack([pts_lidar, np.ones((len(pts_lidar), 1))]).T)[:3, :]
        uv_ref = view_points(pts_cam_ref[:, mask_man], K, normalize=True)[:2, :].T

        max_err = float(np.max(np.abs(uv_man - uv_ref)))
        assert max_err < 1e-4, f"Projection error {max_err} >= 1e-4 px on {cam_name}"

        # Also check explorer float32 pipeline count & tolerance (< 0.05 px)
        pts_dev, _, _ = nusc.explorer.map_pointcloud_to_image(lidar_token, cam_token, min_dist=1.0)
        assert len(uv_man) == pts_dev.shape[1], f"Count mismatch on {cam_name}"
        f32_diff = float(np.max(np.abs(uv_man - pts_dev[:2, :].T)))
        assert f32_diff < 0.05, f"Explorer float32 diff {f32_diff} >= 0.05 px on {cam_name}"

        is_bleed, _ = detect_parallax_bleed(uv_man, depths_man, img_hw=img_hw, patch_radius=7)
        w_frust = compute_frustum_weights(depths_man)
        assert w_frust.shape == depths_man.shape and np.all((w_frust >= 0.0) & (w_frust <= 1.0))
        print(
            f"  {cam_name:<16s} | pts={len(depths_man):4d} | devkit_f64_err={max_err:.2e} px "
            f"| explorer_f32_diff={f32_diff:.4f} px | bleed={is_bleed.sum():3d}",
            flush=True,
        )

    frame0 = get_frame_data(nusc, 0, lut=LUT, load_cameras=True)
    assert frame0["points_5d"].shape[1] == 5 and len(frame0["cam_projections"]) == 6
    print("CHECK 1 PASSED!", flush=True)


def check_model_architectures():
    """Verify parameter counts and configurable layer_norm / mask_out_of_fov toggles."""
    m_12_64 = WaffleIron(in_channels=5, channels=64, depth=12, num_classes=16, resolution=0.6)
    p_12_64 = sum(p.numel() for p in m_12_64.parameters())
    assert p_12_64 == 134052, f"Expected WI-12-64 == 134,052 params, got {p_12_64}"

    m_48_256 = WaffleIron(in_channels=5, channels=256, depth=48, num_classes=16, resolution=0.6)
    p_48_256 = sum(p.numel() for p in m_48_256.parameters())
    assert p_48_256 == 6839844, f"Expected WI-48-256 == 6,839,844 params, got {p_48_256}"
    del m_12_64, m_48_256

    # Smoke-check optional ScaLR LayerNorm + FOV masking forward shapes
    m_opt = WaffleIron(
        in_channels=5, channels=64, depth=6, num_classes=16, layer_norm=True, mask_out_of_fov=True
    )
    x = torch.randn(2, 5, 128)
    logits, pfeats, bev = m_opt(x)
    assert logits.shape == (2, 16, 128) and pfeats.shape == (2, 64, 128) and bev.shape[:2] == (2, 64)
    print("MODEL ARCHITECTURE CHECKS PASSED (WI-12-64=134,052 | WI-48-256=6,839,844)!", flush=True)


def assert_state_dicts_equal(sd_a: dict, sd_b: dict, name: str):
    assert sd_a.keys() == sd_b.keys(), f"{name} keys mismatch"
    for k in sd_a:
        va, vb = sd_a[k], sd_b[k]
        if isinstance(va, torch.Tensor):
            assert torch.equal(va.cpu(), vb.cpu()), f"{name}[{k}] tensor mismatch"
        else:
            assert va == vb, f"{name}[{k}] value mismatch: {va} vs {vb}"


def assert_optimizers_equal(opt_a: torch.optim.Optimizer, opt_b: torch.optim.Optimizer):
    sa, sb = opt_a.state_dict(), opt_b.state_dict()
    assert sa["param_groups"] == sb["param_groups"], "Optimizer param_groups mismatch"
    assert sa["state"].keys() == sb["state"].keys(), "Optimizer state keys mismatch"
    for pid in sa["state"]:
        for k in sa["state"][pid]:
            va, vb = sa["state"][pid][k], sb["state"][pid][k]
            if isinstance(va, torch.Tensor):
                assert torch.equal(va.cpu(), vb.cpu()), f"Optimizer state[{pid}][{k}] mismatch"
            else:
                assert va == vb, f"Optimizer state[{pid}][{k}] mismatch"


def run_smoke_test(args):
    t_global = time.time()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda" or args.allow_cpu, "Smoke test must run on a GPU node!"

    cfg = load_config(args.config)
    dataroot = resolve_dataroot(args.dataroot, "v1.0-mini")
    print(f"Running smoke test on device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    print(f"Using dataroot={dataroot}", flush=True)

    nusc = NuScenes(version="v1.0-mini", dataroot=dataroot, verbose=False)

    # 1. Verify 5-step projection + parallax bleed
    check_projection_all_6_cameras(nusc)
    check_model_architectures()

    # Prepare 2 train scans + 2 val scans
    train_idx, val_idx, _, _ = get_split_sample_indices(nusc, "mini")
    train_ds = NuScenesLidarSegDataset(
        nusc, indices=train_idx[:2], is_train=True, max_points=None, cache_in_ram=True
    )
    val_ds = NuScenesLidarSegDataset(
        nusc, indices=val_idx[:2], is_train=False, max_points=None, cache_in_ram=True
    )
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=collate_lidar_batch)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_lidar_batch)

    # Clean previous smoke outputs for idempotency
    smoke_exp = "_smoke_test_run"
    smoke_dir = os.path.join(args.output_root, smoke_exp)
    if os.path.isdir(smoke_dir):
        shutil.rmtree(smoke_dir)

    # 2 & 3 & 4. Finetune for 2 epochs + Validation + ExperimentLogger
    print("\n" + "=" * 88, flush=True)
    print("CHECK 2-4: 2-Epoch Finetune + Validation + ExperimentLogger (W&B/CSV/JSON/Ckpts)", flush=True)
    print("=" * 88, flush=True)

    model = build_model(cfg["model"]).to(device)
    optimizer = configure_training_mode(model, mode="finetune", lr=1e-3, weight_decay=3e-3)
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_steps=4, warmup_steps=1, lr_max=1e-3, lr_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    criterion = WaffleIronLoss(ignore_index=255).to(device)

    logger = ExperimentLogger(
        exp_name=smoke_exp,
        output_root=args.output_root,
        metadata={
            "dataset_version": "v1.0-mini",
            "split": "mini_smoke_2x2",
            "mode": "finetune",
            "seed": 42,
            "backbone": cfg["model"],
            "total_params": sum(p.numel() for p in model.parameters()),
            "hardware": {
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            },
        },
        wandb_project=args.wandb_project,
        wandb_mode=args.wandb_mode,
    )

    last_metrics = None
    for epoch in range(1, 3):
        tr_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device,
            mode="finetune", grad_accum_steps=1, amp_enabled=(device.type == "cuda"), grad_clip=1.0,
        )
        va_loss, metrics = evaluate_val(
            model, val_loader, criterion, device, amp_enabled=(device.type == "cuda")
        )
        last_metrics = metrics
        lr_now = optimizer.param_groups[0]["lr"]
        is_best = logger.log_epoch(
            epoch=epoch, lr=lr_now, train_loss=tr_loss, val_loss=va_loss,
            val_acc=metrics["acc"], val_miou=metrics["miou"],
            per_class_iou=metrics["per_class_iou"], confusion_matrix=metrics["confusion_matrix"],
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, extra_config=cfg,
        )
        print(
            f"  [Finetune] Epoch {epoch}/2 | TrainLoss={tr_loss:.4f} | ValLoss={va_loss:.4f} "
            f"| Acc={metrics['acc']:.2f}% | mIoU={metrics['miou']:.2f}% | best={is_best}",
            flush=True,
        )

    print("\n" + format_per_class_iou_table(last_metrics), flush=True)

    # Verify logger artifacts
    assert os.path.isfile(logger.csv_path), "Missing metrics.csv"
    assert os.path.isfile(logger.summary_path), "Missing summary.json"
    assert os.path.isfile(logger.latest_ckpt_path), "Missing latest.pth"
    assert os.path.isfile(logger.best_ckpt_path), "Missing best_miou.pth"
    with open(logger.csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 3 and len(rows[0]) == 22, f"Unexpected metrics.csv shape: {len(rows)}x{len(rows[0])}"
    with open(logger.summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["last_epoch"] == 2 and len(summary["confusion_matrix"]) == 16
    assert logger.effective_wandb_mode in ("online", "offline", "disabled")
    print(f"  Logger verified (wandb_mode={logger.effective_wandb_mode}, run_id={summary['wandb_run_id']})", flush=True)

    # 5. Test --resume into fresh model/optimizer/scheduler/scaler
    print("\n" + "=" * 88, flush=True)
    print("CHECK 5: --resume Bit-for-Bit Checkpoint State Restoration + Resumed Epoch", flush=True)
    print("=" * 88, flush=True)
    fresh_model = build_model(cfg["model"]).to(device)
    fresh_opt = configure_training_mode(fresh_model, mode="finetune", lr=1e-3, weight_decay=3e-3)
    fresh_sched = build_warmup_cosine_scheduler(
        fresh_opt, total_steps=4, warmup_steps=1, lr_max=1e-3, lr_min=1e-5
    )
    fresh_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    restored = resume_from_checkpoint(
        logger.latest_ckpt_path, fresh_model, fresh_opt, fresh_sched, fresh_scaler
    )
    assert restored["last_epoch"] == 2
    assert_state_dicts_equal(model.state_dict(), fresh_model.state_dict(), "model")
    assert_optimizers_equal(optimizer, fresh_opt)
    assert fresh_sched.state_dict() == scheduler.state_dict(), "Scheduler state mismatch"
    assert fresh_scaler.state_dict() == scaler.state_dict(), "Scaler state mismatch"

    resumed_loss = train_one_epoch(
        fresh_model, train_loader, criterion, fresh_opt, fresh_sched, fresh_scaler, device,
        mode="finetune", grad_accum_steps=1, amp_enabled=(device.type == "cuda"), grad_clip=1.0,
    )
    print(f"  Resume restoration exact match! Resumed epoch 3 loss={resumed_loss:.4f}", flush=True)
    logger.finish()

    # 2b. Test 1 epoch linear_probe (verify frozen backbone + frozen BN running stats)
    print("\n" + "=" * 88, flush=True)
    print("CHECK 2B: 1-Epoch Linear Probe (Verify Frozen Backbone & BN Running Stats)", flush=True)
    print("=" * 88, flush=True)
    lp_model = build_model(cfg["model"]).to(device)
    lp_opt = configure_training_mode(lp_model, mode="linear_probe", lr=1e-2, weight_decay=0.0)
    assert not any(p.requires_grad for p in lp_model.embed.parameters())
    assert not any(p.requires_grad for p in lp_model.backbone.parameters())
    assert all(p.requires_grad for p in lp_model.classif.parameters())

    embed_w_before = lp_model.embed.conv1.weight.detach().clone()
    bn_mean_before = lp_model.embed.norm.running_mean.detach().clone()
    head_w_before = lp_model.classif.weight.detach().clone()

    lp_loss = train_one_epoch(
        lp_model, train_loader, criterion, lp_opt, None, None, device,
        mode="linear_probe", grad_accum_steps=1, amp_enabled=False, grad_clip=1.0,
    )
    assert torch.equal(embed_w_before, lp_model.embed.conv1.weight), "Frozen embed weights changed!"
    assert torch.equal(bn_mean_before, lp_model.embed.norm.running_mean), "Frozen BN stats drifted!"
    assert not torch.equal(head_w_before, lp_model.classif.weight), "Linear probe head did not update!"
    print(f"  [Linear Probe] Epoch 1/1 | TrainLoss={lp_loss:.4f} | Backbone & BN strictly frozen!", flush=True)

    elapsed = time.time() - t_global
    print("\n" + "=" * 88, flush=True)
    print(f"ALL SMOKE TEST GATES PASSED IN {elapsed:.2f}s!", flush=True)
    print("=" * 88, flush=True)
    assert elapsed < 60.0, f"Smoke test took {elapsed:.2f}s (>= 60s target)"


def main():
    p = argparse.ArgumentParser(description="MuseLiDAR <60s End-to-End Smoke Test")
    p.add_argument("--config", type=str, default="configs/mini_smoke.yaml")
    p.add_argument("--dataroot", type=str, default=None)
    p.add_argument("--output_root", type=str, default="outputs")
    p.add_argument("--wandb_project", type=str, default="MuseLiDAR")
    p.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    p.add_argument("--allow_cpu", action="store_true")
    args = p.parse_args()
    run_smoke_test(args)


if __name__ == "__main__":
    main()
