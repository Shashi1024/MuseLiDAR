"""Parallax boundary bleed detection and frustum confidence weighting."""

import numpy as np
from scipy.ndimage import minimum_filter


def detect_parallax_bleed(uv, z, img_hw=(900, 1600), patch_radius=7, depth_jump_thresh=2.5):
    """Detects background parallax bleed points via a local 2D minimum-depth filter."""
    H, W = img_hw
    uv = np.asarray(uv)
    z = np.asarray(z, dtype=np.float64)

    if patch_radius < 0:
        raise ValueError(f"Patch radius cannot be less than 0, received {patch_radius}")

    if len(z) == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)

    u_int = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
    v_int = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)

    depth_grid = np.full((H, W), np.inf, dtype=np.float64)
    np.minimum.at(depth_grid, (v_int, u_int), z)

    window_size = 2 * patch_radius + 1
    local_min_grid = minimum_filter(depth_grid, size=window_size, mode="constant", cval=np.inf)

    z_min = local_min_grid[v_int, u_int]
    delta_z = z - z_min
    is_bleed = delta_z > depth_jump_thresh

    return is_bleed, delta_z


def compute_frustum_weight_components(
    depths,
    d_edge=None,
    sigma_z=2.0,
    sigma_e=4.0,
    percentile=15.0,
):
    """Computes robust frustum confidence weights w_i = w_i^depth * w_i^edge inside a 2D mask."""
    z_arr = np.asarray(depths, dtype=np.float64)
    if len(z_arr) == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, float("nan")

    if sigma_z <= 0 or sigma_e <= 0:
        raise ValueError(f"sigma_z and sigma_e must be > 0, got {sigma_z}, {sigma_e}")

    z_m = float(np.percentile(z_arr, percentile))
    w_depth = np.exp(-((np.maximum(0.0, z_arr - z_m)) / sigma_z) ** 2)

    if d_edge is None:
        w_edge = np.ones_like(w_depth)
    else:
        d_edge_arr = np.asarray(d_edge, dtype=np.float64)
        if d_edge_arr.shape != z_arr.shape:
            raise ValueError(
                f"Shape mismatch between depths {z_arr.shape} and d_edge {d_edge_arr.shape}"
            )
        w_edge = 1.0 - np.exp(-((np.maximum(0.0, d_edge_arr) / sigma_e) ** 2))

    w = w_depth * w_edge
    return w, w_depth, w_edge, z_m


def compute_frustum_weights(
    depths,
    d_edge=None,
    sigma_z=2.0,
    sigma_e=4.0,
    percentile=15.0,
):
    """Returns combined frustum trust weights w_i in [0, 1]."""
    w, _, _, _ = compute_frustum_weight_components(
        depths=depths,
        d_edge=d_edge,
        sigma_z=sigma_z,
        sigma_e=sigma_e,
        percentile=percentile,
    )
    return w
