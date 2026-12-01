"""Mathematical parity & architectural handoff verification for ScaLR 2D->3D distillation."""

import argparse
import os
import sys
import tempfile
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nuscenes.nuscenes import NuScenes

from data.dataset import compute_knn_neighbors, get_frame_data
from losses.scalr_loss import ScaLRLoss, ScaLRProjectionHead
from models.teachers_2d import DINOv2Teacher, prepare_camera_tensor, sample_2d_features
from models.waffleiron import WaffleIron
from scripts.train_downstream import (
    assert_canonical_backbone,
    configure_training_mode,
    inspect_pretrained_layer_norm,
    load_pretrained_backbone,
    resolve_dataroot,
)


def check_a_grid_sample_convention(device: torch.device):
    """Check A: Proves (u, v) alignment on 1:1 synthetic grid and stride-14 feature map."""
    print("=" * 84, flush=True)
    print("CHECK A: grid_sample Coordinate Convention & Stride-14 Alignment", flush=True)
    print("=" * 84, flush=True)

    H_img, W_img = 900, 1600
    ys = torch.arange(H_img, device=device, dtype=torch.float64).view(1, 1, H_img, 1).expand(1, 1, H_img, W_img)
    xs = torch.arange(W_img, device=device, dtype=torch.float64).view(1, 1, 1, W_img).expand(1, 1, H_img, W_img)
    synth_map = torch.cat([xs, ys], dim=1)  # pixel [row=v, col=u] stores [u, v]

    uv_test = torch.tensor(
        [
            [0.0, 0.0],
            [123.45, 678.9],
            [1400.25, 112.75],
            [1598.0, 898.0],
            [800.0, 450.0],
        ],
        device=device,
        dtype=torch.float64,
    )
    sampled = sample_2d_features(synth_map, uv_test, img_hw=(H_img, W_img))
    max_err_full = float((sampled - uv_test).abs().max().item())
    assert max_err_full < 1e-5, f"Full-res grid_sample error {max_err_full} >= 1e-5"

    # Also test stride-14 DINOv2 grid (448x798 -> 32x57) encoding patch center (u, v) in (900, 1600)
    H_f, W_f = 448 // 14, 798 // 14
    fy = (torch.arange(H_f, device=device, dtype=torch.float64) + 0.5) * (H_img / float(H_f)) - 0.5
    fx = (torch.arange(W_f, device=device, dtype=torch.float64) + 0.5) * (W_img / float(W_f)) - 0.5
    stride14_map = torch.cat(
        [
            fx.view(1, 1, 1, W_f).expand(1, 1, H_f, W_f),
            fy.view(1, 1, H_f, 1).expand(1, 1, H_f, W_f),
        ],
        dim=1,
    )
    # Interior points well within patch-center convex hull [0.5 * stride, S - 0.5 * stride]
    uv_interior = torch.tensor(
        [[123.45, 678.9], [1400.25, 112.75], [800.0, 450.0], [312.5, 222.25]],
        device=device,
        dtype=torch.float64,
    )
    sampled_s14 = sample_2d_features(stride14_map, uv_interior, img_hw=(H_img, W_img))
    max_err_s14 = float((sampled_s14 - uv_interior).abs().max().item())
    assert max_err_s14 < 1e-5, f"Stride-14 grid_sample error {max_err_s14} >= 1e-5"

    # Verify swapping u and v fails immediately (sanity guard against false positive tests)
    swapped_diff = float((sampled - uv_test[:, [1, 0]]).abs().max().item())
    assert swapped_diff > 100.0, "Swapped axis sanity guard failed!"

    print(
        f"  PASSED | full_res_err={max_err_full:.3e} (<1e-5) | "
        f"stride14_err={max_err_s14:.3e} (<1e-5) | swapped_guard={swapped_diff:.1f}",
        flush=True,
    )


def check_b_loss_identity_and_grads(nusc, device: torch.device):
    """Check B: ScaLRLoss identity, teacher freeze, student grads, and monotonic decay."""
    print("=" * 84, flush=True)
    print("CHECK B: ScaLR Cosine Loss Identity, Teacher Freeze & Single-Scan Overfit", flush=True)
    print("=" * 84, flush=True)

    criterion = ScaLRLoss().to(device)
    torch.manual_seed(42)
    k_rand = torch.randn(2048, 768, device=device, requires_grad=True)
    q_rand = torch.randn(2048, 768, device=device, requires_grad=True)

    loss_val, cos_val = criterion(k_rand, q_rand, return_stats=True)
    ref_cos = 1.0 - F.cosine_similarity(k_rand, q_rand.detach(), dim=-1).mean()
    ref_l2 = 0.5 * ((F.normalize(k_rand, dim=-1) - F.normalize(q_rand.detach(), dim=-1)) ** 2).sum(dim=-1).mean()

    err_cos = float((loss_val - ref_cos).abs().item())
    err_l2 = float((loss_val - ref_l2).abs().item())
    assert err_cos < 1e-6, f"Cosine identity diff {err_cos} >= 1e-6"
    assert err_l2 < 1e-6, f"L2 identity diff {err_l2} >= 1e-6"

    loss_val.backward()
    assert k_rand.grad is not None and torch.isfinite(k_rand.grad).all()
    assert q_rand.grad is None, "Teacher tensor must be strictly detached inside ScaLRLoss!"

    # Real DINOv2Teacher + WaffleIron forward on nuScenes-mini sample[0] CAM_FRONT
    teacher = DINOv2Teacher(model_name="dinov2_vitb14", img_size=(448, 798)).to(device)
    assert not teacher.training and all(not p.requires_grad for p in teacher.parameters())
    teacher.train(True)  # verify calling .train() cannot unfreeze or switch out of eval mode
    assert not teacher.training and not teacher.backbone.training
    assert all(not p.requires_grad for p in teacher.parameters())

    frame = get_frame_data(nusc, 0, load_cameras=True)
    pts_5d = torch.from_numpy(frame["points_5d"].T.copy()).float().unsqueeze(0).to(device)
    neigh = compute_knn_neighbors(frame["points_5d"][:, :3], k=16).to(device)
    cam = frame["cam_projections"]["CAM_FRONT"]
    img_t = prepare_camera_tensor(cam["image"]).unsqueeze(0).to(device)
    uv_t = torch.from_numpy(cam["uv"]).float().to(device)
    vidx_t = torch.from_numpy(cam["valid_idx"]).long().to(device)
    img_hw = cam["image"].shape[:2]

    with torch.no_grad():
        f_map = teacher(img_t)
        q_real = sample_2d_features(f_map, uv_t, img_hw=img_hw)
    assert f_map.shape == (1, 768, 32, 57), f"Unexpected DINOv2 feature map shape: {tuple(f_map.shape)}"
    assert q_real.shape == (len(vidx_t), 768)

    student = WaffleIron(depth=12, channels=64, layer_norm=True, k_neighbors=16).to(device)
    head = ScaLRProjectionHead(in_channels=64, out_channels=768).to(device)
    opt = torch.optim.AdamW(list(student.parameters()) + list(head.parameters()), lr=2e-3)

    losses = []
    student.train()
    for step in range(10):
        opt.zero_grad(set_to_none=True)
        _, pfeats, _ = student(pts_5d, neighbors=neigh)  # (1, 64, N)
        k_proj = head(pfeats).squeeze(0).transpose(0, 1)[vidx_t]
        l_step = criterion(k_proj, q_real)
        ref_real = 1.0 - F.cosine_similarity(k_proj.float(), q_real.float(), dim=-1).mean()
        assert float((l_step - ref_real).abs().item()) < 1e-6
        l_step.backward()
        if step == 0:
            assert all(p.grad is None for p in teacher.parameters()), "Teacher received gradients!"
            assert head.proj.weight.grad is not None and head.proj.weight.grad.abs().sum() > 0
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.backbone.parameters())
        opt.step()
        losses.append(float(l_step.item()))

    assert losses[-1] < losses[0], f"Expected single-scan loss decrease, got {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(
        f"  PASSED | rand_cos_err={err_cos:.2e} | rand_l2_err={err_l2:.2e} | "
        f"DINOv2={tuple(f_map.shape)} | 10-step loss: {losses[0]:.4f} -> {losses[-1]:.4f}",
        flush=True,
    )


def check_d_canonical_layernorm_and_handoff(nusc, device: torch.device):
    """Check D: WI-48-256 (layer_norm=True) + ScaLR step + handoff to finetune & linear_probe."""
    print("=" * 84, flush=True)
    print("CHECK D: Canonical WI-48-256 (layer_norm=True) + Downstream Handoff", flush=True)
    print("=" * 84, flush=True)

    model = WaffleIron(depth=48, channels=256, layer_norm=True, k_neighbors=16).to(device)
    assert_canonical_backbone(model)
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 6_839_844

    for p in model.classif.parameters():
        p.requires_grad = False
    head = ScaLRProjectionHead(in_channels=256, out_channels=768).to(device)
    criterion = ScaLRLoss().to(device)

    frame = get_frame_data(nusc, 0, load_cameras=False)
    pts_np = frame["points_5d"][:10000]
    lbl_np = frame["labels_16"][:10000]
    pts_t = torch.from_numpy(pts_np.T.copy()).float().unsqueeze(0).to(device)
    neigh_t = compute_knn_neighbors(pts_np[:, :3], k=16).to(device)
    lbl_t = torch.from_numpy(lbl_np).long().unsqueeze(0).to(device)

    teacher_target = torch.randn(10000, 768, device=device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        _, pfeats, _ = model(pts_t, neighbors=neigh_t)
        k_proj = head(pfeats).squeeze(0).transpose(0, 1)
        loss, cos_sim = criterion(k_proj, teacher_target, return_stats=True)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.backbone.parameters())

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "pretrained_backbone.pth")
        torch.save(
            {
                "epoch": 1,
                "method": "scalr",
                "model_state_dict": model.state_dict(),
                "config": {"model": {"layer_norm": True, "depth": 48, "channels": 256}},
            },
            ckpt_path,
        )
        detected_ln = inspect_pretrained_layer_norm(ckpt_path)
        assert detected_ln is True, f"Expected inspect_pretrained_layer_norm=True, got {detected_ln}"

        # Handoff 1: Linear Probe
        lp_model = WaffleIron(depth=48, channels=256, layer_norm=detected_ln, k_neighbors=16).to(device)
        load_pretrained_backbone(lp_model, ckpt_path, load_head=False)
        lp_opt = configure_training_mode(lp_model, mode="linear_probe", lr=1e-3, weight_decay=3e-3)
        ln0_before = lp_model.backbone.spatial_mix[0].norm.ln.weight.detach().clone()
        cls_before = lp_model.classif.weight.detach().clone()
        lp_model.embed.eval()
        lp_model.backbone.eval()
        lp_model.classif.train()
        lp_logits, _, _ = lp_model(pts_t, neighbors=neigh_t)
        lp_loss = F.cross_entropy(lp_logits, lbl_t, ignore_index=255)
        lp_opt.zero_grad()
        lp_loss.backward()
        lp_opt.step()
        assert torch.equal(ln0_before, lp_model.backbone.spatial_mix[0].norm.ln.weight)
        assert not torch.equal(cls_before, lp_model.classif.weight)

        # Handoff 2: Full Finetune
        ft_model = WaffleIron(depth=48, channels=256, layer_norm=detected_ln, k_neighbors=16).to(device)
        load_pretrained_backbone(ft_model, ckpt_path, load_head=False)
        ft_opt = configure_training_mode(ft_model, mode="finetune", lr=1e-3, weight_decay=3e-3)
        ft_ln0_before = ft_model.backbone.spatial_mix[0].norm.ln.weight.detach().clone()
        ft_model.train()
        ft_logits, _, _ = ft_model(pts_t, neighbors=neigh_t)
        ft_loss = F.cross_entropy(ft_logits, lbl_t, ignore_index=255)
        ft_opt.zero_grad()
        ft_loss.backward()
        ft_opt.step()
        assert not torch.equal(ft_ln0_before, ft_model.backbone.spatial_mix[0].norm.ln.weight)

    print(
        f"  PASSED | params={total_params:,} | amp_loss={loss.item():.4f} (cos={cos_sim:.4f}) | "
        "linear_probe & finetune handoffs verified (0 missing/unexpected keys)!",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description="ScaLR 2D->3D Distillation Parity Verification")
    p.add_argument("--dataroot", type=str, default=None)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for distillation parity verification!")
    device = torch.device("cuda")
    print(f"Running ScaLR parity verification on {torch.cuda.get_device_name(0)}", flush=True)

    dataroot = resolve_dataroot(args.dataroot, "v1.0-mini")
    nusc = NuScenes(version="v1.0-mini", dataroot=dataroot, verbose=False)

    check_a_grid_sample_convention(device)
    check_b_loss_identity_and_grads(nusc, device)
    check_d_canonical_layernorm_and_handoff(nusc, device)
    print("=" * 84, flush=True)
    print("ALL ScaLR MATHEMATICAL PARITY & HANDOFF CHECKS (A, B, D) PASSED!", flush=True)
    print("=" * 84, flush=True)


if __name__ == "__main__":
    main()
