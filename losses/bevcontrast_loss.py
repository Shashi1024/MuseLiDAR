"""BEVContrast 3D self-supervised pretraining views, projection head, and InfoNCE loss."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.supervised_loss import cross_entropy_loss


def generate_bevcontrast_views(
    points_5d: np.ndarray,
    fov_min=(-50.0, -50.0),
    fov_max=(50.0, 50.0),
    bev_res: float = 0.6,
    drop_rate: float = 0.15,
    wedge_deg: float = 70.0,
    jitter_std: float = 0.01,
):
    """
    Creates two differently rotated, flipped, and cropped 3D views of one LiDAR scan,
    preserving each point's canonical (pre-rotation) physical BEV floor tile ID.
    """
    pts = np.asarray(points_5d, dtype=np.float32)
    H = int(np.ceil((fov_max[1] - fov_min[1]) / bev_res))

    in_fov = (
        (pts[:, 0] >= fov_min[0])
        & (pts[:, 0] < fov_max[0])
        & (pts[:, 1] >= fov_min[1])
        & (pts[:, 1] < fov_max[1])
    )
    pts = pts[in_fov].copy()
    if len(pts) == 0:
        empty_pts = np.zeros((0, pts.shape[1]), dtype=np.float32)
        empty_cids = np.zeros((0,), dtype=np.int64)
        return empty_pts, empty_cids, empty_pts, empty_cids

    gx = np.floor((pts[:, 0] - fov_min[0]) / bev_res).astype(np.int64)
    gy = np.floor((pts[:, 1] - fov_min[1]) / bev_res).astype(np.int64)
    cell_ids = gx * H + gy

    def _augment_one_view(pts_in, cids_in):
        angles = np.degrees(np.arctan2(pts_in[:, 1], pts_in[:, 0]))
        wedge_center = np.random.uniform(-180.0, 180.0)
        diff = ((angles - wedge_center + 180.0) % 360.0) - 180.0
        keep_spatial = np.abs(diff) > (wedge_deg * 0.5)
        keep_random = np.random.rand(len(pts_in)) > drop_rate
        mask = keep_spatial & keep_random
        if mask.sum() < 100:
            mask = keep_random
        if mask.sum() < 2:
            mask = np.ones(len(pts_in), dtype=bool)

        v_pts = pts_in[mask].copy()
        v_cids = cids_in[mask].copy()

        theta = np.random.uniform(0.0, 2.0 * np.pi)
        c, s = np.cos(theta), np.sin(theta)
        x_rot = v_pts[:, 0] * c - v_pts[:, 1] * s
        y_rot = v_pts[:, 0] * s + v_pts[:, 1] * c
        v_pts[:, 0], v_pts[:, 1] = x_rot, y_rot

        if np.random.rand() < 0.5:
            v_pts[:, 0] = -v_pts[:, 0]
        if np.random.rand() < 0.5:
            v_pts[:, 1] = -v_pts[:, 1]

        if jitter_std > 0:
            v_pts[:, :3] += np.random.normal(
                0.0, jitter_std, size=(len(v_pts), 3)
            ).astype(np.float32)

        return v_pts, v_cids

    v1_pts, v1_cids = _augment_one_view(pts, cell_ids)
    v2_pts, v2_cids = _augment_one_view(pts, cell_ids)
    return v1_pts, v1_cids, v2_pts, v2_cids


class ProjectionHead(nn.Module):
    """2-layer MLP attached to WaffleIron point_feats during BEVContrast SSL pretraining."""

    def __init__(self, in_dim: int = 256, proj_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.LayerNorm(in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, proj_dim),
        )

    def forward(self, point_feats: torch.Tensor) -> torch.Tensor:
        return self.mlp(point_feats)


def compute_bevcontrast_loss(
    z1: torch.Tensor,
    cell_id1: torch.Tensor,
    z2: torch.Tensor,
    cell_id2: torch.Tensor,
    tau: float = 0.07,
    max_cells: int = 1024,
):
    """
    Vectorized Pillar Pooling + L2 Norm + Symmetric InfoNCE Loss + Top-1 Tile Matching Acc.
    """
    device = z1.device
    D = z1.shape[1]

    u1 = torch.unique(cell_id1)
    u2 = torch.unique(cell_id2)
    shared = u1[torch.isin(u1, u2)]

    if shared.numel() < 2:
        return (z1.sum() + z2.sum()) * 0.0, 0.0, int(shared.numel())

    if shared.numel() > max_cells:
        perm = torch.randperm(shared.numel(), device=device)[:max_cells]
        shared, _ = torch.sort(shared[perm])
    M = int(shared.numel())

    mask1 = torch.isin(cell_id1, shared)
    mask2 = torch.isin(cell_id2, shared)
    z1_s, inv1 = z1[mask1], torch.searchsorted(shared, cell_id1[mask1])
    z2_s, inv2 = z2[mask2], torch.searchsorted(shared, cell_id2[mask2])

    ones1 = torch.ones((z1_s.shape[0], 1), device=device, dtype=z1.dtype)
    U_sum = torch.zeros((M, D), device=device, dtype=z1.dtype).scatter_add(
        0, inv1.unsqueeze(1).expand(-1, D), z1_s
    )
    U_cnt = torch.zeros((M, 1), device=device, dtype=z1.dtype).scatter_add(
        0, inv1.unsqueeze(1), ones1
    )
    U = U_sum / U_cnt.clamp(min=1.0)

    ones2 = torch.ones((z2_s.shape[0], 1), device=device, dtype=z2.dtype)
    V_sum = torch.zeros((M, D), device=device, dtype=z2.dtype).scatter_add(
        0, inv2.unsqueeze(1).expand(-1, D), z2_s
    )
    V_cnt = torch.zeros((M, 1), device=device, dtype=z2.dtype).scatter_add(
        0, inv2.unsqueeze(1), ones2
    )
    V = V_sum / V_cnt.clamp(min=1.0)

    U_hat = F.normalize(U, p=2, dim=1)
    V_hat = F.normalize(V, p=2, dim=1)

    S = (U_hat @ V_hat.T) / tau
    targets = torch.arange(M, device=device, dtype=torch.long)

    loss_12 = cross_entropy_loss(S, targets)
    loss_21 = cross_entropy_loss(S.T, targets)
    loss = 0.5 * (loss_12 + loss_21)

    with torch.no_grad():
        acc_12 = (S.argmax(dim=1) == targets).float().mean().item()
        acc_21 = (S.T.argmax(dim=1) == targets).float().mean().item()
        top1_acc = 0.5 * (acc_12 + acc_21)

    return loss, top1_acc, M


class BEVContrastLoss(nn.Module):
    """nn.Module wrapper for BEVContrast symmetric InfoNCE loss."""

    def __init__(self, tau: float = 0.07, max_cells: int = 1024):
        super().__init__()
        self.tau = float(tau)
        self.max_cells = int(max_cells)

    def forward(self, z1, cell_id1, z2, cell_id2):
        return compute_bevcontrast_loss(
            z1, cell_id1, z2, cell_id2, tau=self.tau, max_cells=self.max_cells
        )
