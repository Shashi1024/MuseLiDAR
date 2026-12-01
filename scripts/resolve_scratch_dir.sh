#!/bin/bash
# Resolves a writable node-local scratch root (/ssd_scratch/$USER preferred, /scratch/$USER fallback)
# with >= MIN_FREE_KB free space and >= MIN_FREE_INODES free inodes (unless dataset is already staged).

set -euo pipefail

MIN_FREE_KB="${1:-78643200}"       # 75 GiB in KiB
MIN_FREE_INODES="${2:-300000}"    # ~240k extracted nuScenes files + margin
TARGET_USER="${USER:-$(whoami)}"

has_staged_dataset() {
    local d="$1/datasets/nuscenes"
    [ -f "$d/.layer_a_staged" ] && [ -f "$d/.trainval01_lidar_staged" ] && [ -d "$d/lidarseg/v1.0-trainval" ]
}

has_capacity() {
    local base="$1"
    [ -d "$base" ] || return 1
    { [ -w "$base" ] || { [ -d "$base/$TARGET_USER" ] && [ -w "$base/$TARGET_USER" ]; }; } || return 1

    local avail_kb avail_inodes total_inodes
    avail_kb=$(df -k -P "$base" | awk 'NR==2 {print $4}')
    [ -n "$avail_kb" ] && [ "$avail_kb" -ge "$MIN_FREE_KB" ] || return 1

    total_inodes=$(df -i -P "$base" | awk 'NR==2 {print $2}')
    avail_inodes=$(df -i -P "$base" | awk 'NR==2 {print $4}')
    if [ -n "$total_inodes" ] && [ "$total_inodes" -gt 0 ] 2>/dev/null; then
        [ -n "$avail_inodes" ] && [ "$avail_inodes" -ge "$MIN_FREE_INODES" ] || return 1
    fi
    return 0
}

if has_staged_dataset "/ssd_scratch/$TARGET_USER" || has_capacity "/ssd_scratch"; then
    echo "/ssd_scratch/$TARGET_USER"
elif has_staged_dataset "/scratch/$TARGET_USER" || has_capacity "/scratch"; then
    echo "[Scratch] /ssd_scratch unavailable or full (<75 GiB / <300k inodes free) on $(hostname); using /scratch/$TARGET_USER" >&2
    echo "/scratch/$TARGET_USER"
else
    df -h /ssd_scratch /scratch >&2 || true
    df -ih /ssd_scratch /scratch >&2 || true
    echo "ERROR: Neither /ssd_scratch nor /scratch has enough space/inodes on $(hostname)!" >&2
    exit 1
fi
