"""Verified from-scratch Cross-Entropy + Lovasz-Softmax segmentation loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def cross_entropy_loss(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = 255
) -> torch.Tensor:
    """Numerically stable from-scratch Cross-Entropy loss matching F.cross_entropy."""
    valid_mask = labels != ignore_index
    valid_logits = logits[valid_mask]
    valid_labels = labels[valid_mask]
    if valid_logits.shape[0] == 0:
        return logits.sum() * 0.0

    shifted_logits = valid_logits - valid_logits.max(dim=1, keepdim=True).values
    log_sum_exp = torch.log(torch.exp(shifted_logits).sum(dim=1))
    valid_shifted_true = shifted_logits[
        torch.arange(valid_logits.shape[0], device=logits.device), valid_labels
    ]
    return (-valid_shifted_true + log_sum_exp).mean()


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Gradient of the Lovasz extension w.r.t. sorted errors (Berman et al., CVPR 2018)."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted.float()).cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax_flat(
    probas: torch.Tensor, labels: torch.Tensor, classes: str = "present"
) -> torch.Tensor:
    """Multi-class Lovasz-Softmax loss on flattened valid points (P, C) and labels (P,)."""
    if probas.numel() == 0:
        return probas.sum() * 0.0
    C = probas.size(1)
    losses = []
    class_to_sum = list(range(C)) if classes in ["all", "present"] else classes
    for c in class_to_sum:
        fg = (labels == c).float()
        if classes == "present" and fg.sum() == 0:
            continue
        class_pred = probas[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg_sorted)))
    return torch.stack(losses).mean() if len(losses) > 0 else (probas.sum() * 0.0)


class WaffleIronLoss(nn.Module):
    """Official WaffleIron Loss: Cross-Entropy + Lovasz-Softmax Loss."""

    def __init__(self, ignore_index: int = 255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if logits.dim() == 3:
            logits = logits.permute(0, 2, 1).reshape(-1, logits.shape[1])
            labels = labels.reshape(-1)

        ce_loss = cross_entropy_loss(logits, labels, ignore_index=self.ignore_index)
        valid_mask = labels != self.ignore_index
        probas = F.softmax(logits[valid_mask], dim=1)
        lovasz_loss = lovasz_softmax_flat(probas, labels[valid_mask], classes="present")
        return ce_loss + lovasz_loss
