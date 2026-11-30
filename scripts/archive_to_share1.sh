#!/bin/bash
# Run on ada-gw1 (login node ONLY, where /share1 is mounted) to archive completed experiments
# into /share1/$USER/MuseLiDAR_storage/outputs/ as single .tar.gz bundles (respecting 3,000-file quota).

set -euo pipefail

if [ ! -d "/share1/$USER" ]; then
    echo "ERROR: /share1/$USER is only visible on the login node (ada-gw1)." >&2
    exit 1
fi

EXP_NAME="${1:-}"
if [ -z "$EXP_NAME" ]; then
    echo "Usage: bash scripts/archive_to_share1.sh <exp_name> [--remove-local]"
    exit 1
fi

SRC_DIR="/home2/$USER/MuseLiDAR/outputs/$EXP_NAME"
DST_DIR="/share1/$USER/MuseLiDAR_storage/outputs"
mkdir -p "$DST_DIR"

if [ ! -d "$SRC_DIR" ]; then
    echo "ERROR: Output directory not found: $SRC_DIR" >&2
    exit 1
fi

ARCHIVE_PATH="$DST_DIR/${EXP_NAME}.tar.gz"
tar -czf "$ARCHIVE_PATH" -C "/home2/$USER/MuseLiDAR/outputs" "$EXP_NAME"
echo "Archived $SRC_DIR -> $ARCHIVE_PATH ($(du -h "$ARCHIVE_PATH" | cut -f1))"

if [ "${2:-}" = "--remove-local" ]; then
    rm -rf "$SRC_DIR"
    echo "Removed local copy: $SRC_DIR"
fi
