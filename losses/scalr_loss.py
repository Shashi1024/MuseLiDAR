"""Official ScaLR point-to-pixel cosine similarity loss and linear 3D->2D projection head."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaLRProjectionHead(nn.Module):
    """
    Linear 1x1 projection head (`Conv1d(C_3d, D_2d, 1)`) mapping WaffleIron point features
    to the frozen 2D foundation model embedding dimension (e.g. 256 -> 768 for DINOv2-B/14).
    Supports both `(B, C_3d, N)` tensors and gathered `(M, C_3d)` point tensors.
    """

    def __init__(self, in_channels: int = 256, out_channels: int = 768):
        super().__init__()
        self.proj = nn.Conv1d(int(in_channels), int(out_channels), kernel_size=1, bias=True)

    def forward(self, point_feats: torch.Tensor) -> torch.Tensor:
        if point_feats.ndim == 3:
            return self.proj(point_feats)
        if point_feats.ndim == 2:
            out = self.proj(point_feats.transpose(0, 1).unsqueeze(0))
            return out.squeeze(0).transpose(0, 1).contiguous()
        raise ValueError(f"Expected 2D (M, C) or 3D (B, C, N) features, got {tuple(point_feats.shape)}")


class ScaLRLoss(nn.Module):
    """
    Official ScaLR point-to-pixel cosine distance objective (Puy et al., CVPR 2024):
        L_ScaLR = mean_i (1 - sum_d (k_hat_{i, d} * q_hat_{i, d}))
    where `k_hat_i` and `q_hat_i` are L2-normalized projected 3D and detached 2D vectors.
    """

    def __init__(self, eps: float = 1e-12):
        super().__init__()
        self.eps = float(eps)

    def forward(
        self,
        k_proj: torch.Tensor,
        q_teacher: torch.Tensor,
        return_stats: bool = False,
    ):
        if k_proj.ndim != 2 or q_teacher.ndim != 2 or k_proj.shape != q_teacher.shape:
            raise ValueError(
                f"Expected matching 2D tensors (M, D), got k_proj={tuple(k_proj.shape)} "
                f"and q_teacher={tuple(q_teacher.shape)}"
            )
        if k_proj.shape[0] == 0:
            zero = k_proj.sum() * 0.0
            return (zero, 0.0) if return_stats else zero

        k_hat = F.normalize(k_proj.float(), p=2, dim=-1, eps=self.eps)
        q_hat = F.normalize(q_teacher.detach().float(), p=2, dim=-1, eps=self.eps)

        cos_sim = (k_hat * q_hat).sum(dim=-1)
        loss = (1.0 - cos_sim).mean()
        if return_stats:
            return loss, float(cos_sim.detach().mean().item())
        return loss


# Public aliases for compatibility across scripts
ProjectionHead = ScaLRProjectionHead
