"""Official WaffleIron 3D Semantic Segmentation Backbone (Puy et al., ICCV 2023 / ScaLR)."""

import numpy as np
import torch
import torch.nn as nn

from data.dataset import compute_knn_neighbors


class LayerNorm1d(nn.Module):
    """Channel-wise LayerNorm for (B, C, N) point tokens (used when layer_norm=True in ScaLR)."""

    def __init__(self, channels: int):
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2).contiguous()


def build_norm1d(channels: int, layer_norm: bool = False) -> nn.Module:
    return LayerNorm1d(channels) if layer_norm else nn.BatchNorm1d(channels)


class DropPath(nn.Module):
    """Per-point Stochastic Depth on (B, C, N) tokens."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0], 1, x.shape[2])
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Embedding(nn.Module):
    """
    WaffleIron Token Embedding (Sec. 3.2, Eq. 3):
      - Branch 1: Center point linear projection Conv1d(C_in, C_out, 1)
      - Branch 2: 2-layer MLP on k=16 neighbor differences (h_j - h_i) + MaxPool over k=16
      - Merge: Concat([Branch 1, Branch 2]) -> Conv1d(2*C_out, C_out, 1)
    """

    def __init__(self, channels_in: int = 5, channels_out: int = 256):
        super().__init__()
        self.norm = nn.BatchNorm1d(channels_in)
        self.conv1 = nn.Conv1d(channels_in, channels_out, kernel_size=1, bias=True)
        self.conv2 = nn.Sequential(
            nn.BatchNorm2d(channels_in),
            nn.Conv2d(channels_in, channels_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels_out, channels_out, kernel_size=1, bias=False),
        )
        self.final = nn.Conv1d(2 * channels_out, channels_out, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        B, C_in, N = x.shape
        x = self.norm(x)

        point_emb = self.conv1(x)

        neigh_idx = neighbors[:, 1:, :]  # (B, K, N)
        K = neigh_idx.shape[1]
        batch_offset = torch.arange(B, device=x.device).view(B, 1, 1) * N
        flat_neigh_idx = (neigh_idx + batch_offset).reshape(-1)

        x_perm = x.permute(0, 2, 1).reshape(B * N, C_in)
        neigh_feats = (
            x_perm[flat_neigh_idx].view(B, K, N, C_in).permute(0, 3, 2, 1).contiguous()
        )

        diff = neigh_feats - x.unsqueeze(-1)
        neigh_emb = self.conv2(diff).max(dim=-1)[0]

        return self.final(torch.cat([point_emb, neigh_emb], dim=1))


def project_3d_to_2d(
    tokens: torch.Tensor,
    cell_ind: torch.Tensor,
    inv_counts: torch.Tensor,
    H: int,
    W: int,
) -> torch.Tensor:
    """Vectorized 3D-to-2D cell averaging via scatter_add_."""
    B, F_dim, N = tokens.shape
    grid_flat = torch.zeros((B, F_dim, H * W), dtype=tokens.dtype, device=tokens.device)
    idx_expand = cell_ind.unsqueeze(1).expand(B, F_dim, N)
    grid_flat.scatter_add_(2, idx_expand, tokens)
    grid_flat = grid_flat * inv_counts
    return grid_flat.view(B, F_dim, H, W)


class SpatialMix(nn.Module):
    """
    WaffleIron SpatialMix:
      Norm -> 3D-to-2D average -> two 3x3 depthwise Conv2d -> 2D-to-3D gather -> scale -> residual
    """

    def __init__(
        self,
        channels: int,
        grid_shape,
        drop_path_prob: float = 0.0,
        layer_norm: bool = False,
    ):
        super().__init__()
        self.H, self.W = grid_shape
        self.norm = build_norm1d(channels, layer_norm=layer_norm)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=True),
        )
        self.scale = nn.Conv1d(channels, channels, kernel_size=1, bias=False, groups=channels)
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, tokens: torch.Tensor, sp_mat, point_mask=None) -> torch.Tensor:
        B, F_dim, N = tokens.shape
        cell_ind, inv_counts, H, W, plane_mask = sp_mat

        active_mask = point_mask
        if plane_mask is not None:
            active_mask = plane_mask if active_mask is None else (active_mask * plane_mask)

        norm_tokens = self.norm(tokens)
        if active_mask is not None:
            norm_tokens = norm_tokens * active_mask

        grid_2d = project_3d_to_2d(norm_tokens, cell_ind, inv_counts, H, W)
        grid_conv = self.ffn(grid_2d)

        grid_flat = grid_conv.view(B, F_dim, H * W)
        idx_expand = cell_ind.unsqueeze(1).expand(B, F_dim, N)
        inflated = torch.gather(grid_flat, 2, idx_expand)
        if active_mask is not None:
            inflated = inflated * active_mask

        return tokens + self.drop_path(self.scale(inflated))


class ChannelMix(nn.Module):
    """
    WaffleIron ChannelMix:
      Norm -> 1x1 Conv1d -> ReLU -> 1x1 Conv1d -> scale -> residual
    """

    def __init__(
        self,
        channels: int,
        drop_path_prob: float = 0.0,
        layer_norm: bool = False,
    ):
        super().__init__()
        self.norm = build_norm1d(channels, layer_norm=layer_norm)
        self.mlp = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=1, bias=True),
        )
        self.scale = nn.Conv1d(channels, channels, kernel_size=1, bias=False, groups=channels)
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.drop_path(self.scale(self.mlp(self.norm(tokens))))


class WaffleIronBackbone(nn.Module):
    """Cycles SpatialMix (XY -> XZ -> YZ) and ChannelMix across L layers."""

    def __init__(
        self,
        channels: int = 256,
        depth: int = 48,
        fov_xyz=((-50.0, -50.0, -5.0), (50.0, 50.0, 5.0)),
        resolution: float = 0.6,
        drop_path_prob: float = 0.2,
        layer_norm: bool = False,
        mask_out_of_fov: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.depth = depth
        self.resolution = float(resolution)
        self.mask_out_of_fov = bool(mask_out_of_fov)
        self.register_buffer("fov_min", torch.tensor(fov_xyz[0], dtype=torch.float32))
        self.register_buffer("fov_max", torch.tensor(fov_xyz[1], dtype=torch.float32))

        self.plane_axes = [(0, 1), (0, 2), (1, 2)]
        self.grids_shape = []
        for ax_u, ax_v in self.plane_axes:
            H = int(np.ceil((fov_xyz[1][ax_u] - fov_xyz[0][ax_u]) / resolution))
            W = int(np.ceil((fov_xyz[1][ax_v] - fov_xyz[0][ax_v]) / resolution))
            self.grids_shape.append((H, W))

        self.spatial_mix = nn.ModuleList(
            [
                SpatialMix(
                    channels,
                    self.grids_shape[l % len(self.grids_shape)],
                    drop_path_prob=drop_path_prob,
                    layer_norm=layer_norm,
                )
                for l in range(depth)
            ]
        )
        self.channel_mix = nn.ModuleList(
            [
                ChannelMix(channels, drop_path_prob=drop_path_prob, layer_norm=layer_norm)
                for _ in range(depth)
            ]
        )

    @torch.no_grad()
    def get_projections(self, xyz: torch.Tensor, point_mask=None):
        B, _, N = xyz.shape
        sp_mat = []
        base_ones = (
            point_mask
            if point_mask is not None
            else torch.ones((B, 1, N), dtype=xyz.dtype, device=xyz.device)
        )

        for (ax_u, ax_v), (H, W) in zip(self.plane_axes, self.grids_shape):
            u_coords = xyz[:, ax_u, :]
            v_coords = xyz[:, ax_v, :]
            u_min, v_min = self.fov_min[ax_u], self.fov_min[ax_v]
            u_max, v_max = self.fov_max[ax_u], self.fov_max[ax_v]

            step_u = (u_max - u_min) / H
            step_v = (v_max - v_min) / W

            gu = torch.floor((u_coords - u_min) / step_u).long().clamp_(0, H - 1)
            gv = torch.floor((v_coords - v_min) / step_v).long().clamp_(0, W - 1)
            cell_ind = gu * W + gv  # (B, N)

            if self.mask_out_of_fov:
                in_fov = (
                    (u_coords >= u_min)
                    & (u_coords < u_max)
                    & (v_coords >= v_min)
                    & (v_coords < v_max)
                )
                plane_mask = in_fov.unsqueeze(1).to(xyz.dtype)
                scatter_weights = base_ones * plane_mask
            else:
                plane_mask = None
                scatter_weights = base_ones

            counts = torch.zeros((B, 1, H * W), dtype=xyz.dtype, device=xyz.device)
            counts.scatter_add_(2, cell_ind.unsqueeze(1), scatter_weights)
            inv_counts = torch.where(
                counts > 0, counts.clamp(min=1.0).reciprocal(), torch.zeros_like(counts)
            )

            sp_mat.append((cell_ind, inv_counts, H, W, plane_mask))
        return sp_mat

    def forward(self, tokens: torch.Tensor, xyz: torch.Tensor, point_mask=None):
        sp_mat = self.get_projections(xyz, point_mask=point_mask)
        for l, (smix, cmix) in enumerate(zip(self.spatial_mix, self.channel_mix)):
            tokens = smix(tokens, sp_mat[l % len(sp_mat)], point_mask=point_mask)
            tokens = cmix(tokens)
            if point_mask is not None:
                tokens = tokens * point_mask
        return tokens, sp_mat


class WaffleIron(nn.Module):
    """
    Full WaffleIron Segmenter returning:
      1. logits:      (N, num_classes) or (B, num_classes, N)
      2. point_feats: (N, C)           or (B, C, N)
      3. bev_feats:   (C, H_xy, W_xy)  or (B, C, H_xy, W_xy)
    """

    def __init__(
        self,
        in_channels: int = 5,
        channels: int = 256,
        depth: int = 48,
        num_classes: int = 16,
        fov_min=(-50.0, -50.0, -5.0),
        fov_max=(50.0, 50.0, 5.0),
        resolution: float = 0.6,
        drop_path_prob: float = 0.2,
        layer_norm: bool = False,
        mask_out_of_fov: bool = False,
        k_neighbors: int = 16,
    ):
        super().__init__()
        self.channels = channels
        self.depth = depth
        self.num_classes = num_classes
        self.k_neighbors = k_neighbors
        self.layer_norm = bool(layer_norm)
        self.mask_out_of_fov = bool(mask_out_of_fov)

        self.embed = Embedding(channels_in=in_channels, channels_out=channels)
        self.backbone = WaffleIronBackbone(
            channels=channels,
            depth=depth,
            fov_xyz=(fov_min, fov_max),
            resolution=resolution,
            drop_path_prob=drop_path_prob,
            layer_norm=layer_norm,
            mask_out_of_fov=mask_out_of_fov,
        )
        self.classif = nn.Conv1d(channels, num_classes, kernel_size=1, bias=True)

    def forward(self, points_5d: torch.Tensor, neighbors=None, point_mask=None):
        unbatched = points_5d.dim() == 2
        if unbatched:
            feats = points_5d.transpose(0, 1).unsqueeze(0).contiguous()  # (N, 5) -> (1, 5, N)
        else:
            feats = points_5d

        xyz = feats[:, :3, :]  # (B, 3, N)
        if neighbors is None:
            neighbors = compute_knn_neighbors(xyz, k=self.k_neighbors)

        tokens = self.embed(feats, neighbors)
        point_feats, sp_mat = self.backbone(tokens, xyz, point_mask=point_mask)
        logits = self.classif(point_feats)

        cell_ind_xy, inv_counts_xy, H_xy, W_xy, plane_mask_xy = sp_mat[0]
        bev_tokens = point_feats * plane_mask_xy if plane_mask_xy is not None else point_feats
        if point_mask is not None:
            bev_tokens = bev_tokens * point_mask
        bev_feats = project_3d_to_2d(bev_tokens, cell_ind_xy, inv_counts_xy, H_xy, W_xy)

        if unbatched:
            return (
                logits.squeeze(0).transpose(0, 1).contiguous(),       # (N, 16)
                point_feats.squeeze(0).transpose(0, 1).contiguous(),  # (N, C)
                bev_feats.squeeze(0),                                 # (C, H_xy, W_xy)
            )
        return logits, point_feats, bev_feats
