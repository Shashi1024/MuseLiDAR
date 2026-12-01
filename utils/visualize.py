"""Report & presentation visualization utilities for downstream & SSL pretraining runs."""

import csv
import json
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from data.dataset import NUSCENES_16_COLORS, NUSCENES_16_NAMES


def plot_downstream_report(
    exp_dir: str,
    save_dir: str | None = None,
    published_refs: dict | None = None,
):
    """
    Generates publication/PPT-ready figures from a completed downstream run directory:
      1. `dashboard.png`: Train/Val Loss, Val mIoU & Accuracy curves, Per-Class IoU bar chart.
      2. `confusion_matrix.png`: Row-normalized 16x16 Confusion Matrix heatmap.
    """
    csv_path = os.path.join(exp_dir, "metrics.csv")
    summary_path = os.path.join(exp_dir, "summary.json")
    out_dir = save_dir or os.path.join(exp_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isfile(csv_path) or not os.path.isfile(summary_path):
        raise FileNotFoundError(f"Expected metrics.csv and summary.json in {exp_dir}")

    epochs, train_loss = [], []
    val_epochs, val_loss, val_acc, val_miou = [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep = int(row["epoch"])
            epochs.append(ep)
            train_loss.append(float(row["train_loss"]))
            if row.get("val_loss") not in (None, ""):
                val_epochs.append(ep)
                val_loss.append(float(row["val_loss"]))
                val_acc.append(float(row["val_acc"]))
                val_miou.append(float(row["val_miou"]))

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    exp_name = summary.get("exp_name", os.path.basename(exp_dir))
    best_miou = summary.get("best_miou", 0.0) or 0.0
    best_epoch = summary.get("best_epoch", 0)
    per_class = summary.get("per_class_iou", {})

    # --- 1. 3-Panel Downstream Dashboard ---
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.2), dpi=150, constrained_layout=True)
    fig.suptitle(
        f"{exp_name} | Best Val mIoU: {best_miou:.2f}% @ Epoch {best_epoch}",
        fontsize=14,
        fontweight="bold",
    )

    axes[0].plot(epochs, train_loss, marker="o", ms=3.5, lw=2, color="#2563eb", label="Train Loss")
    if val_epochs:
        axes[0].plot(val_epochs, val_loss, marker="s", ms=4.5, lw=2, color="#ea580c", linestyle="--", label="Val Loss")
    axes[0].set_title("Training & Validation Loss (CE + Lovász)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    ax1_twin = axes[1].twinx()
    lines = []
    if val_epochs:
        l1, = axes[1].plot(val_epochs, val_miou, marker="o", ms=4.5, lw=2.4, color="#0d9488", label=f"Val mIoU (Best {best_miou:.2f}%)")
        l2, = ax1_twin.plot(val_epochs, val_acc, lw=1.8, linestyle=":", color="#6366f1", label="Point Acc (%)")
        lines.extend([l1, l2])
    if published_refs:
        for lbl, val in published_refs.items():
            lines.append(axes[1].axhline(val, linestyle="--", lw=1.5, label=f"{lbl} ({val:.1f}%)"))
    axes[1].set_title("Validation mIoU & Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mIoU (%)", color="#0d9488")
    ax1_twin.set_ylabel("Overall Acc (%)", color="#6366f1")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=8.5)

    present_names = [n for n in NUSCENES_16_NAMES if per_class.get(n) is not None]
    present_vals = [float(per_class[n]) for n in present_names]
    present_colors = [NUSCENES_16_COLORS[NUSCENES_16_NAMES.index(n)] for n in present_names]
    y_pos = np.arange(len(present_names))
    bars = axes[2].barh(y_pos, present_vals, color=present_colors, edgecolor="#222222", height=0.72)
    axes[2].axvline(best_miou, color="#dc2626", linestyle="--", lw=2, label=f"mIoU={best_miou:.2f}%")
    for bar, v in zip(bars, present_vals):
        axes[2].text(min(v + 1.2, 98.0), bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=8)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(present_names, fontsize=9)
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 105)
    axes[2].set_xlabel("Class IoU (%)")
    axes[2].set_title("Per-Class Validation IoU (Best Epoch)", fontweight="bold")
    axes[2].grid(True, axis="x", alpha=0.3)
    axes[2].legend(loc="lower right")

    dash_path = os.path.join(out_dir, "dashboard.png")
    fig.savefig(dash_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- 2. Row-Normalized 16x16 Confusion Matrix ---
    cm_list = summary.get("confusion_matrix")
    cm_path = None
    if cm_list is not None:
        cm = np.asarray(cm_list, dtype=np.float64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        cm_norm = 100.0 * cm / row_sums

        fig_cm, ax_cm = plt.subplots(figsize=(11, 9.5), dpi=150, constrained_layout=True)
        im = ax_cm.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=100.0)
        ax_cm.set_xticks(range(16))
        ax_cm.set_yticks(range(16))
        ax_cm.set_xticklabels(NUSCENES_16_NAMES, rotation=45, ha="right", fontsize=8.5)
        ax_cm.set_yticklabels(NUSCENES_16_NAMES, fontsize=8.5)
        for i in range(16):
            if cm[i].sum() == 0:
                continue
            for j in range(16):
                val = cm_norm[i, j]
                if val >= 1.0:
                    ax_cm.text(
                        j, i, f"{val:.0f}",
                        ha="center", va="center",
                        color="white" if val > 55 else "black",
                        fontsize=7,
                    )
        fig_cm.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04, label="Recall (%)")
        ax_cm.set_xlabel("Predicted Class", fontweight="bold")
        ax_cm.set_ylabel("Ground-Truth Class", fontweight="bold")
        ax_cm.set_title(f"{exp_name} — Normalized 16x16 Confusion Matrix", fontweight="bold")

        cm_path = os.path.join(out_dir, "confusion_matrix.png")
        fig_cm.savefig(cm_path, dpi=150, bbox_inches="tight")
        plt.close(fig_cm)

    return {"dashboard": dash_path, "confusion_matrix": cm_path}


def plot_bev_prediction_panel(
    xyz: np.ndarray,
    gt_labels: np.ndarray,
    pred_labels: np.ndarray,
    save_path: str,
    title: str = "BEV Semantic Segmentation Comparison",
    lim: float = 45.0,
):
    """Saves side-by-side BEV ground-truth vs predicted semantic scan for PPT/report."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    valid = (gt_labels != 255) & (np.abs(xyz[:, 0]) <= lim) & (np.abs(xyz[:, 1]) <= lim)
    xyz_v = xyz[valid]
    gt_v = gt_labels[valid]
    pr_v = pred_labels[valid]
    order = np.argsort(xyz_v[:, 2])
    xyz_v, gt_v, pr_v = xyz_v[order], gt_v[order], pr_v[order]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), dpi=150, constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, lbls, sub in [
        (axes[0], gt_v, f"Ground Truth (N={len(xyz_v):,})"),
        (axes[1], pr_v, "WaffleIron Prediction"),
    ]:
        ax.set_facecolor("#111111")
        ax.scatter(xyz_v[:, 0], xyz_v[:, 1], c=NUSCENES_16_COLORS[lbls], s=1.1, alpha=0.9, linewidths=0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title(sub, fontweight="bold")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def feats_to_pca_rgb(feats: np.ndarray):
    """Projects (N, C) point features to (N, 3) normalized RGB colors via 3-component PCA."""
    pca = PCA(n_components=3, random_state=42)
    rgb = pca.fit_transform(feats)
    for c in range(3):
        lo, hi = np.percentile(rgb[:, c], [2, 98])
        rgb[:, c] = np.clip((rgb[:, c] - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    return rgb, float(pca.explained_variance_ratio_.sum())


def plot_ssl_pretrain_report(
    history: dict,
    val_xyz: np.ndarray,
    feats_before: np.ndarray,
    feats_after: np.ndarray,
    save_path: str,
    title: str = "BEVContrast Self-Supervised Pre-Training",
    lim: float = 35.0,
    loss_label: str = "InfoNCE Loss",
    metric_key: str = "top1_acc",
    metric_label: str = "Top-1 BEV Tile Match Acc (%)",
    metric_legend: str = "Top-1 Tile Acc (%)",
    after_label: str = "After BEVContrast SSL",
):
    """Plots SSL pre-training loss/metric curve alongside Before vs After PCA BEV features."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    rgb_before, var_before = feats_to_pca_rgb(feats_before)
    rgb_after, var_after = feats_to_pca_rgb(feats_after)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6), dpi=140, constrained_layout=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    epochs = np.arange(1, len(history["loss"]) + 1)
    ax1 = axes[0]
    ax1.plot(epochs, history["loss"], marker="o", color="#e63946", lw=2.2, label=loss_label)
    ax1.set_xlabel("Pre-Training Epoch")
    ax1.set_ylabel(loss_label, color="#e63946")
    ax1.grid(alpha=0.3)

    ax1_twin = ax1.twinx()
    metric_vals = history.get(metric_key, history.get("top1_acc", []))
    acc_pct = [a * 100.0 for a in metric_vals]
    ax1_twin.plot(epochs, acc_pct, marker="s", color="#2a9d8f", lw=2.2, label=metric_legend)
    ax1_twin.set_ylabel(metric_label, color="#2a9d8f")
    ax1_twin.set_ylim(0, 105)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=9)
    ax1.set_title("SSL Pre-Training Progress (0 Labels)", fontweight="bold")

    for ax, rgb, sub in [
        (axes[1], rgb_before, f"Before Pre-Training (PCA Var: {var_before*100:.1f}%)"),
        (axes[2], rgb_after, f"{after_label} (PCA Var: {var_after*100:.1f}%)"),
    ]:
        ax.set_facecolor("#0d1117")
        ax.scatter(val_xyz[:, 0], val_xyz[:, 1], c=rgb, s=1.2, alpha=0.9)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title(sub, fontweight="bold")

    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return save_path
