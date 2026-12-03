"""MuseLiDAR confidence-weighted hybrid point-to-pixel & region-prototype distillation loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.scalr_loss import ScaLRProjectionHead


def compute_muselidar_loss(
    student_pts_feat: torch.Tensor,
    teacher_pix_feat: torch.Tensor,
    w_i: torch.Tensor | None = None,
    point_mask_ids: torch.Tensor | None = None,
    num_masks: int | None = None,
    lambda_region: float = 0.1,
    temperature: float = 0.07,
    eps: float = 1e-12,
    min_region_weight: float = 1e-3,
) -> dict:
    """
    Confidence-weighted hybrid 2D->3D distillation objective:
        L_total = L_point + lambda_region * L_region
    When w_i = 1 everywhere and lambda_region = 0.0, L_total reduces identically to ScaLRLoss.
    """
    if (
        student_pts_feat.ndim != 2
        or teacher_pix_feat.ndim != 2
        or student_pts_feat.shape != teacher_pix_feat.shape
    ):
        raise ValueError(
            f"Expected matching 2D tensors (M, D), got student={tuple(student_pts_feat.shape)} "
            f"and teacher={tuple(teacher_pix_feat.shape)}"
        )

    M_pts, C = student_pts_feat.shape
    if M_pts == 0:
        zero = student_pts_feat.sum() * 0.0
        return {
            "loss": zero,
            "l_point": zero.detach(),
            "l_region": zero.detach(),
            "cos_sim": 0.0,
            "num_valid_masks": 0,
        }

    k_hat = F.normalize(student_pts_feat.float(), p=2, dim=-1, eps=eps)
    q_hat = F.normalize(teacher_pix_feat.detach().float(), p=2, dim=-1, eps=eps)

    if w_i is None:
        w = torch.ones((M_pts,), device=k_hat.device, dtype=torch.float32)
    else:
        if w_i.shape != (M_pts,):
            raise ValueError(f"Expected w_i shape ({M_pts},), got {tuple(w_i.shape)}")
        w = w_i.to(device=k_hat.device, dtype=torch.float32).clamp(min=0.0, max=1.0)

    cos_sim = (k_hat * q_hat).sum(dim=-1)
    l_point = (w * (1.0 - cos_sim)).sum() / (w.sum() + eps)

    num_valid_masks = 0
    if float(lambda_region) > 0.0:
        if point_mask_ids is None:
            raise ValueError("point_mask_ids must be provided when lambda_region > 0")
        m_ids = point_mask_ids.to(device=k_hat.device, dtype=torch.long).reshape(-1)
        if m_ids.shape[0] != M_pts:
            raise ValueError(f"Expected {M_pts} point_mask_ids, got {m_ids.shape[0]}")

        G = int(m_ids.max().item() + 1) if num_masks is None else int(num_masks)
        if G > 0:
            w_col = w.unsqueeze(1)
            idx_expand = m_ids.unsqueeze(1).expand(-1, C)

            k_num = torch.zeros((G, C), device=k_hat.device, dtype=k_hat.dtype)
            q_num = torch.zeros((G, C), device=q_hat.device, dtype=q_hat.dtype)
            w_sum = torch.zeros((G, 1), device=k_hat.device, dtype=k_hat.dtype)

            k_num.scatter_add_(0, idx_expand, w_col * k_hat)
            q_num.scatter_add_(0, idx_expand, w_col * q_hat)
            w_sum.scatter_add_(0, m_ids.unsqueeze(1), w_col)

            valid_m = w_sum.squeeze(1) > float(min_region_weight)
            num_valid_masks = int(valid_m.sum().item())
            if num_valid_masks >= 2:
                k_bar = F.normalize(k_num[valid_m] / (w_sum[valid_m] + eps), p=2, dim=-1, eps=eps)
                q_bar = F.normalize(q_num[valid_m] / (w_sum[valid_m] + eps), p=2, dim=-1, eps=eps)
                logits = (k_bar @ q_bar.T) / float(temperature)
                targets = torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
                l_region = F.cross_entropy(logits, targets)
            else:
                l_region = torch.zeros((), device=k_hat.device, dtype=k_hat.dtype)
        else:
            l_region = torch.zeros((), device=k_hat.device, dtype=k_hat.dtype)
    else:
        l_region = torch.zeros((), device=k_hat.device, dtype=k_hat.dtype)

    total_loss = l_point + float(lambda_region) * l_region
    return {
        "loss": total_loss,
        "l_point": l_point.detach(),
        "l_region": l_region.detach(),
        "cos_sim": float(cos_sim.detach().mean().item()),
        "num_valid_masks": num_valid_masks,
    }


class MuseLiDARLoss(nn.Module):
    """Stateful nn.Module wrapper for MuseLiDAR confidence-weighted hybrid distillation loss."""

    def __init__(
        self,
        lambda_region: float = 0.1,
        tau: float = 0.07,
        eps: float = 1e-12,
        min_region_weight: float = 1e-3,
    ):
        super().__init__()
        self.lambda_region = float(lambda_region)
        self.tau = float(tau)
        self.eps = float(eps)
        self.min_region_weight = float(min_region_weight)

    def forward(
        self,
        k_proj: torch.Tensor,
        q_teacher: torch.Tensor,
        w_i: torch.Tensor | None = None,
        point_mask_ids: torch.Tensor | None = None,
        num_masks: int | None = None,
        return_stats: bool = False,
    ):
        out = compute_muselidar_loss(
            student_pts_feat=k_proj,
            teacher_pix_feat=q_teacher,
            w_i=w_i,
            point_mask_ids=point_mask_ids,
            num_masks=num_masks,
            lambda_region=self.lambda_region,
            temperature=self.tau,
            eps=self.eps,
            min_region_weight=self.min_region_weight,
        )
        if return_stats:
            return out["loss"], {
                "cos_sim": out["cos_sim"],
                "l_point": float(out["l_point"].item()),
                "l_region": float(out["l_region"].item()),
                "num_valid_masks": int(out["num_valid_masks"]),
            }
        return out["loss"]


MuseLiDARProjectionHead = ScaLRProjectionHead
