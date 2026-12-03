"""Standalone GPU/CPU parity & handoff verification suite for Step 8 MuseLiDAR (Checks A, B, C)."""

import argparse
import os
import sys
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.smoke_test import check_muselidar_handoff_e2e, check_muselidar_parity
from scripts.train_downstream import resolve_dataroot


def main():
    p = argparse.ArgumentParser(description="MuseLiDAR Step 8 Verification Suite (Checks A, B, C)")
    p.add_argument("--dataroot", type=str, default=None)
    p.add_argument("--allow_cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA GPU required (or pass --allow_cpu for offline math verification).")

    print(f"Running MuseLiDAR Step 8 Verification on device={device}", flush=True)
    check_muselidar_parity(device)
    dataroot = resolve_dataroot(args.dataroot, "v1.0-mini", require_lidarseg=True)
    check_muselidar_handoff_e2e(dataroot, allow_cpu=args.allow_cpu)
    print("\nALL MUSELIDAR STEP 8 CHECKS (A, B, C) PASSED!", flush=True)


if __name__ == "__main__":
    main()
