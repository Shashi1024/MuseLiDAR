"""Mandatory <60s End-to-End GPU Smoke Test for MuseLiDAR (Phase 4 Gate)."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
from pyquaternion import Quaternion
import torch
import torch.nn.functional as F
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
from geometry.parallax_bleed import (
    compute_frustum_weights,
    compute_mask_frustum_weights,
    detect_parallax_bleed,
)
from geometry.projection import (
    apply_transform,
    get_lidar_to_cam_transform,
    project_cam_to_img,
)
from losses.muselidar_loss import MuseLiDARLoss
from losses.scalr_loss import ScaLRLoss, ScaLRProjectionHead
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

    check_muselidar_parity(device)
    if getattr(args, "muselidar_e2e", False):
        check_muselidar_handoff_e2e(dataroot, allow_cpu=args.allow_cpu)

    elapsed = time.time() - t_global
    print("\n" + "=" * 88, flush=True)
    print(f"ALL SMOKE TEST GATES PASSED IN {elapsed:.2f}s!", flush=True)
    print("=" * 88, flush=True)
    if not getattr(args, "muselidar_e2e", False):
        assert elapsed < 60.0, f"Smoke test took {elapsed:.2f}s (>= 60s target)"


def check_muselidar_parity(device: torch.device):
    """Checks A & B: Exact ScaLR special-case reduction (<1e-6) and bleed suppression invariant."""
    print("\n" + "=" * 88, flush=True)
    print("CHECK A/B: MuseLiDAR ScaLR-Reduction Parity & Parallax Bleed Suppression", flush=True)
    print("=" * 88, flush=True)

    # Check A: Exact Reduction to ScaLR (forward value & backward gradients < 1e-6)
    torch.manual_seed(123)
    head_s = ScaLRProjectionHead(in_channels=64, out_channels=128).to(device)
    head_m = ScaLRProjectionHead(in_channels=64, out_channels=128).to(device)
    head_m.load_state_dict(head_s.state_dict())

    feats = torch.randn(512, 64, device=device)
    teacher = torch.randn(512, 128, device=device)
    ones_w = torch.ones(512, device=device)
    dummy_mids = torch.zeros(512, dtype=torch.long, device=device)

    loss_s = ScaLRLoss()(head_s(feats), teacher)
    loss_m = MuseLiDARLoss(lambda_region=0.0)(head_m(feats), teacher, w_i=ones_w, point_mask_ids=dummy_mids)
    val_diff = float((loss_s - loss_m).abs().item())
    assert val_diff < 1e-6, f"Forward loss mismatch vs ScaLRLoss: {val_diff}"

    loss_s.backward()
    loss_m.backward()
    grad_w_diff = float((head_s.proj.weight.grad - head_m.proj.weight.grad).abs().max().item())
    grad_b_diff = float((head_s.proj.bias.grad - head_m.proj.bias.grad).abs().max().item())
    assert grad_w_diff < 1e-6 and grad_b_diff < 1e-6, f"Grad mismatch: w={grad_w_diff}, b={grad_b_diff}"
    print(f"  Check A PASSED | loss_diff={val_diff:.2e} | grad_w_diff={grad_w_diff:.2e} (<1e-6)", flush=True)

    # Check B: Parallax Bleed Suppression Invariant (4 FG @ 8m + 2 bleed @ 25m, sigma_z=0.6m)
    m_map = np.zeros((100, 100), dtype=np.int16)
    m_map[20:80, 20:80] = 1
    uv_pts = np.array([[50, 50], [52, 50], [50, 52], [52, 52], [48, 50], [54, 52]], dtype=np.float32)
    z_pts = np.array([7.95, 8.00, 8.05, 8.10, 25.00, 25.20], dtype=np.float64)
    fw = compute_mask_frustum_weights(
        m_map, uv_pts, z_pts, sigma_z=0.6, sigma_e=4.0, fg_percentile=15.0, use_edge_weight=False
    )
    z_m_fg = float(fw["z_m"][0])
    assert abs(z_m_fg - 8.0) < 0.2, f"Expected P15 depth anchor ~8.0m, got {z_m_fg}"
    assert np.all(fw["w_depth"][:4] > 0.90), f"Expected FG w_depth > 0.90, got {fw['w_depth'][:4]}"
    assert np.all(fw["w_depth"][4:] < 1e-4), f"Expected bleed w_depth < 1e-4, got {fw['w_depth'][4:]}"

    # Prototype purity check: bleeding points contribute virtually zero to k_bar_m^(w) & L_point
    w_t = torch.from_numpy(fw["w_depth"]).float().to(device)
    k_pts = torch.tensor([[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 2, device=device)
    q_pts = torch.tensor([[1.0, 0.0]] * 6, device=device)
    m_ids = torch.cat([torch.zeros(6, dtype=torch.long), torch.ones(2, dtype=torch.long)]).to(device)
    k_ext = torch.cat([k_pts, torch.tensor([[0.0, 1.0], [0.0, 1.0]], device=device)], dim=0)
    q_ext = torch.cat([q_pts, torch.tensor([[0.0, 1.0], [0.0, 1.0]], device=device)], dim=0)
    w_ext = torch.cat([w_t, torch.ones(2, device=device)], dim=0)
    out_bleed = MuseLiDARLoss(lambda_region=0.1)(k_ext, q_ext, w_i=w_ext, point_mask_ids=m_ids, return_stats=True)[1]
    assert out_bleed["l_point"] < 1e-4, f"Bleeding point contaminated L_point: {out_bleed['l_point']}"
    k_bar_m0 = F.normalize((w_t.unsqueeze(1) * k_pts).sum(dim=0, keepdim=True), dim=-1)
    assert float(k_bar_m0[0, 0].item()) > 0.9999, f"Expected clean FG prototype ~[1,0], got {k_bar_m0.tolist()}"
    print(
        f"  Check B PASSED | z_m={z_m_fg:.3f}m | min_fg_w={fw['w_depth'][:4].min():.4f} | "
        f"max_bleed_w={fw['w_depth'][4:].max():.2e} | l_point={out_bleed['l_point']:.2e}",
        flush=True,
    )


def check_muselidar_handoff_e2e(dataroot: str, allow_cpu: bool = False):
    """Check C: 2-epoch pretrain_3d.py --method muselidar --smoke_test -> downstream LP & FT handoff."""
    print("\n" + "=" * 88, flush=True)
    print("CHECK C: End-to-End MuseLiDAR Pretrain (--smoke_test) -> Downstream LP & FT", flush=True)
    print("=" * 88, flush=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        base_pre = [
            sys.executable,
            "scripts/pretrain_3d.py",
            "--method", "muselidar",
            "--config", "configs/pretrain_muselidar.yaml",
            "--dataroot", dataroot,
            "--output_root", tmpdir,
            "--exp_name", "e2e_muse_pretrain",
            "--smoke_test",
            "--mask_type", "slic",
            "--wandb_mode", "disabled",
        ]
        if allow_cpu:
            base_pre.append("--allow_cpu")
        subprocess.run(base_pre, check=True)

        ckpt_path = os.path.join(tmpdir, "e2e_muse_pretrain", "ckpts", "pretrained_backbone.pth")
        vis_path = os.path.join(tmpdir, "e2e_muse_pretrain", "plots", "weights_visualization.png")
        assert os.path.isfile(ckpt_path), f"Missing checkpoint: {ckpt_path}"
        assert os.path.isfile(vis_path), f"Missing weights visualization: {vis_path}"

        for mode in ("linear_probe", "finetune"):
            cmd = [
                sys.executable,
                "scripts/train_downstream.py",
                "--config", "configs/mini_smoke.yaml",
                "--dataroot", dataroot,
                "--mode", mode,
                "--pretrained_ckpt", ckpt_path,
                "--output_root", tmpdir,
                "--exp_name", f"e2e_muse_{mode}",
                "--smoke_test",
                "--wandb_mode", "disabled",
                "--no_plots",
            ]
            if allow_cpu:
                cmd.append("--allow_cpu")
            subprocess.run(cmd, check=True)
    print("  Check C PASSED | checkpoint + weights_visualization.png + LP/FT handoffs verified!", flush=True)


def main():
    p = argparse.ArgumentParser(description="MuseLiDAR <60s End-to-End Smoke Test")
    p.add_argument("--config", type=str, default="configs/mini_smoke.yaml")
    p.add_argument("--dataroot", type=str, default=None)
    p.add_argument("--output_root", type=str, default="outputs")
    p.add_argument("--wandb_project", type=str, default="MuseLiDAR")
    p.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    p.add_argument("--allow_cpu", action="store_true")
    p.add_argument("--muselidar_e2e", action="store_true", help="Also run slow Check C subprocess E2E handoff")
    args = p.parse_args()
    run_smoke_test(args)


if __name__ == "__main__":
    main()
