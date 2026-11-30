"""Vectorized global 16x16 confusion matrix and nuScenes-lidarseg metrics."""

import numpy as np
import torch

from data.dataset import NUSCENES_16_NAMES


class ConfusionMatrix16:
    """
    Accumulates predictions across an evaluation split into a global 16x16 matrix
    (row = ground truth class, col = predicted class) and computes mIoU, per-class IoU,
    and overall point accuracy.
    """

    def __init__(
        self,
        num_classes: int = 16,
        ignore_index: int = 255,
        class_names=None,
    ):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = list(class_names) if class_names is not None else list(NUSCENES_16_NAMES)
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self):
        self.mat.fill(0)

    def update(self, preds, labels):
        if isinstance(preds, torch.Tensor):
            preds_np = preds.detach().cpu().numpy().reshape(-1)
        else:
            preds_np = np.asarray(preds).reshape(-1)

        if isinstance(labels, torch.Tensor):
            labels_np = labels.detach().cpu().numpy().reshape(-1)
        else:
            labels_np = np.asarray(labels).reshape(-1)

        valid = labels_np != self.ignore_index
        if not np.any(valid):
            return
        valid_trues = labels_np[valid].astype(np.int64, copy=False)
        valid_preds = preds_np[valid].astype(np.int64, copy=False)

        flat_idx = self.num_classes * valid_trues + valid_preds
        counts = np.bincount(flat_idx, minlength=self.num_classes ** 2)
        self.mat += counts.reshape(self.num_classes, self.num_classes)

    def compute_miou(self):
        tp = np.diag(self.mat).astype(np.float64)
        fp = self.mat.sum(axis=0).astype(np.float64) - tp
        fn = self.mat.sum(axis=1).astype(np.float64) - tp
        denom = tp + fp + fn

        present_mask = self.mat.sum(axis=1) > 0
        per_class_iou = np.full(self.num_classes, np.nan, dtype=np.float64)
        valid_eval = present_mask & (denom > 0)
        per_class_iou[valid_eval] = (tp[valid_eval] / denom[valid_eval]) * 100.0

        miou = float(np.nanmean(per_class_iou)) if np.any(present_mask) else 0.0
        return miou, per_class_iou

    def compute_metrics(self):
        miou, per_class_iou = self.compute_miou()
        tp = np.diag(self.mat).astype(np.float64)
        total_valid = float(self.mat.sum())
        acc = float(100.0 * tp.sum() / total_valid) if total_valid > 0 else 0.0
        present_mask = self.mat.sum(axis=1) > 0
        return {
            "miou": miou,
            "acc": acc,
            "per_class_iou": per_class_iou,
            "present_mask": present_mask,
            "confusion_matrix": self.mat.copy(),
        }
