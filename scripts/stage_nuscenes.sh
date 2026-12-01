#!/bin/bash
# Shared Ada node-local dataset staging helper for nuScenes v1.0-trainval (all 34,149 scans + lidarseg).
# Ensures Layer C (lidarseg-all) always overwrites Layer A's old category.json with the "index" version.

set -euo pipefail

DATA_DIR="${1:?Usage: stage_nuscenes.sh <DATA_DIR>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$(dirname "$DATA_DIR")" "$DATA_DIR"

# Serialize multi-job staging on the same node so concurrent sbatch jobs never untar over each other.
LOCK_FILE="${DATA_DIR}.stage.lock"
exec 9>"$LOCK_FILE"
flock 9

SHARE7_TAR="/share7/dataset_backups/nuscenes_v1.0.tar.gz"
if [ ! -f "$DATA_DIR/.layer_a_staged" ] && { [ ! -f "$DATA_DIR/v1.0-trainval/scene.json" ] || [ ! -f "$DATA_DIR/.trainval01_lidar_staged" ]; }; then
    if [ ! -f "$SHARE7_TAR" ]; then
        echo "ERROR: $SHARE7_TAR not found on $(hostname)!" >&2
        exit 1
    fi
    echo "[Stage] Layer A: Extracting $SHARE7_TAR into $DATA_DIR (strip top v1.0-trainval/ dir)..."
    tar -xf "$SHARE7_TAR" --strip-components=1 -C "$DATA_DIR"
    touch "$DATA_DIR/.layer_a_staged"
elif [ -f "$DATA_DIR/v1.0-trainval/scene.json" ] && [ -f "$DATA_DIR/.trainval01_lidar_staged" ] && [ ! -f "$DATA_DIR/.layer_a_staged" ]; then
    touch "$DATA_DIR/.layer_a_staged"
fi

TRAINVAL01_LIDAR_PATCH="$REPO_ROOT/.cache_archives/nuscenes_trainval01_lidar_samples.tar"
if [ ! -f "$DATA_DIR/.trainval01_lidar_staged" ]; then
    if [ -f "$TRAINVAL01_LIDAR_PATCH" ]; then
        echo "[Stage] Layer B: Patching missing trainval01 LIDAR_TOP keyframes from $TRAINVAL01_LIDAR_PATCH ..."
        tar -xf "$TRAINVAL01_LIDAR_PATCH" -C "$DATA_DIR"
        touch "$DATA_DIR/.trainval01_lidar_staged"
    else
        echo "ERROR: $TRAINVAL01_LIDAR_PATCH missing! 3,337 trainval01 scans would fail." >&2
        exit 1
    fi
fi

LIDARSEG_ARCHIVE="$REPO_ROOT/.cache_archives/nuScenes-lidarseg-all-v1.0.tar.bz2"
if [ ! -d "$DATA_DIR/lidarseg/v1.0-trainval" ] || [ ! -f "$DATA_DIR/v1.0-trainval/lidarseg.json" ] || ! grep -q '"index"' "$DATA_DIR/v1.0-trainval/category.json" 2>/dev/null; then
    if [ -f "$LIDARSEG_ARCHIVE" ]; then
        echo "[Stage] Layer C: Extracting $LIDARSEG_ARCHIVE into $DATA_DIR ..."
        tar -xjf "$LIDARSEG_ARCHIVE" -C "$DATA_DIR"
    else
        echo "ERROR: $DATA_DIR/lidarseg/v1.0-trainval or lidarseg category.json missing and $LIDARSEG_ARCHIVE not found!" >&2
        exit 1
    fi
fi
