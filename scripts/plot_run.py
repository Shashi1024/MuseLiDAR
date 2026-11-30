"""Generate report & PPT visualizations from completed training runs."""

import argparse
import json
import os
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.visualize import plot_downstream_report


def plot_multi_run_comparison(exp_dirs: list[str], save_path: str):
    """Creates a clean multi-track mIoU comparison bar chart for report/PPT."""
    names, mious, splits = [], [], []
    for d in exp_dirs:
        s_path = os.path.join(d, "summary.json")
        if not os.path.isfile(s_path):
            raise FileNotFoundError(f"Missing summary.json in {d}")
        with open(s_path, "r", encoding="utf-8") as f:
            s = json.load(f)
        names.append(s.get("exp_name", os.path.basename(d)))
        mious.append(float(s.get("best_miou") or 0.0))
        splits.append(s.get("metadata", {}).get("split", "?"))

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.6), 5.5), dpi=150, constrained_layout=True)
    x = np.arange(len(names))
    bars = ax.bar(x, mious, color="#0d9488", edgecolor="#111827", width=0.55)
    for b, v in zip(bars, mious):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n({sp})" for n, sp in zip(names, splits)], rotation=15, ha="right")
    ax.set_ylabel("Best Validation mIoU (%)")
    ax.set_ylim(0, max(mious + [10.0]) * 1.18)
    ax.set_title("MuseLiDAR Controlled Benchmark Comparison (WaffleIron-48-256)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved multi-run comparison plot -> {save_path}")


def main():
    p = argparse.ArgumentParser(description="Generate report/PPT figures for MuseLiDAR runs")
    p.add_argument("--exp_dirs", nargs="+", required=True, help="One or more outputs/<exp_name> directories")
    p.add_argument("--compare_out", type=str, default="outputs/comparison_miou.png")
    args = p.parse_args()

    for d in args.exp_dirs:
        if os.path.isfile(os.path.join(d, "metrics.csv")):
            with open(os.path.join(d, "summary.json"), "r", encoding="utf-8") as f:
                s = json.load(f)
            if "best_miou" in s:
                res = plot_downstream_report(d)
                print(f"Generated plots for {d}: {res}")

    if len(args.exp_dirs) > 1:
        plot_multi_run_comparison(args.exp_dirs, args.compare_out)


if __name__ == "__main__":
    main()
