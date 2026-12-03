"""Parallax boundary bleed detection and frustum confidence weighting."""

import numpy as np
from scipy.ndimage import distance_transform_edt, minimum_filter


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
    w_min=0.0,
    use_depth_weight=True,
    use_edge_weight=True,
):
    """Computes robust frustum confidence weights w_i = clamp(w_i^depth * w_i^edge, w_min, 1.0) inside a 2D mask."""
    z_arr = np.asarray(depths, dtype=np.float64)
    if len(z_arr) == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, float("nan")

    if sigma_z <= 0 or sigma_e <= 0:
        raise ValueError(f"sigma_z and sigma_e must be > 0, got {sigma_z}, {sigma_e}")
    if not (0.0 <= float(w_min) <= 1.0):
        raise ValueError(f"w_min must be in [0, 1], got {w_min}")

    z_m = float(np.percentile(z_arr, percentile))
    if use_depth_weight:
        w_depth = np.exp(-((np.maximum(0.0, z_arr - z_m)) / sigma_z) ** 2)
    else:
        w_depth = np.ones_like(z_arr)

    if d_edge is None or not use_edge_weight:
        w_edge = np.ones_like(w_depth)
    else:
        d_edge_arr = np.asarray(d_edge, dtype=np.float64)
        if d_edge_arr.shape != z_arr.shape:
            raise ValueError(
                f"Shape mismatch between depths {z_arr.shape} and d_edge {d_edge_arr.shape}"
            )
        w_edge = 1.0 - np.exp(-((np.maximum(0.0, d_edge_arr) / sigma_e) ** 2))

    w = np.clip(w_depth * w_edge, float(w_min), 1.0)
    return w, w_depth, w_edge, z_m


def compute_frustum_weights(
    depths,
    d_edge=None,
    sigma_z=2.0,
    sigma_e=4.0,
    percentile=15.0,
    w_min=0.0,
    use_depth_weight=True,
    use_edge_weight=True,
):
    """Returns combined frustum trust weights w_i in [w_min, 1]."""
    w, _, _, _ = compute_frustum_weight_components(
        depths=depths,
        d_edge=d_edge,
        sigma_z=sigma_z,
        sigma_e=sigma_e,
        percentile=percentile,
        w_min=w_min,
        use_depth_weight=use_depth_weight,
        use_edge_weight=use_edge_weight,
    )
    return w


def compute_mask_edge_distance(mask_map: np.ndarray) -> np.ndarray:
    """Computes 2D Euclidean pixel distance d_edge(u, v) to the nearest mask boundary transition."""
    m = np.asarray(mask_map)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D mask_map (H, W), got shape {m.shape}")
    H, W = m.shape
    is_boundary = np.zeros((H, W), dtype=bool)
    if H > 1:
        diff_v = m[:-1, :] != m[1:, :]
        is_boundary[:-1, :] |= diff_v
        is_boundary[1:, :] |= diff_v
    if W > 1:
        diff_u = m[:, :-1] != m[:, 1:]
        is_boundary[:, :-1] |= diff_u
        is_boundary[:, 1:] |= diff_u
    if not np.any(is_boundary):
        return np.full((H, W), 1e6, dtype=np.float32)
    return distance_transform_edt(~is_boundary).astype(np.float32)


def compute_mask_frustum_weights(
    mask_map: np.ndarray,
    uv: np.ndarray,
    depths: np.ndarray,
    sigma_z: float = 0.6,
    sigma_e: float = 4.0,
    fg_percentile: float = 15.0,
    w_min: float = 0.0,
    use_depth_weight: bool = True,
    use_edge_weight: bool = True,
    d_edge_map: np.ndarray | None = None,
) -> dict:
    """Computes MuseLiDAR per-point frustum weights w_i = clamp(w_depth * w_edge, w_min, 1.0) over 2D masks."""
    m = np.asarray(mask_map)
    uv_arr = np.asarray(uv)
    z_arr = np.asarray(depths, dtype=np.float64)
    H, W = m.shape

    if d_edge_map is None:
        d_edge_map = compute_mask_edge_distance(m) if use_edge_weight else np.full((H, W), 1e6, dtype=np.float32)

    if len(z_arr) == 0:
        empty_f = np.zeros(0, dtype=np.float32)
        empty_i = np.zeros(0, dtype=np.int64)
        return {
            "w_i": empty_f,
            "w_depth": empty_f,
            "w_edge": empty_f,
            "d_edge_map": d_edge_map,
            "z_m": empty_f,
            "delta_z": empty_f,
            "pt_masks": empty_i,
        }

    u_idx = np.clip(np.round(uv_arr[:, 0]).astype(np.int64), 0, W - 1)
    v_idx = np.clip(np.round(uv_arr[:, 1]).astype(np.int64), 0, H - 1)
    pt_masks = m[v_idx, u_idx].astype(np.int64)
    pt_d_edge = d_edge_map[v_idx, u_idx].astype(np.float64)

    w_i = np.empty(len(z_arr), dtype=np.float32)
    w_depth = np.empty(len(z_arr), dtype=np.float32)
    w_edge = np.empty(len(z_arr), dtype=np.float32)
    z_m_per_point = np.empty(len(z_arr), dtype=np.float32)

    for m_id in np.unique(pt_masks):
        idx_m = pt_masks == m_id
        wm, wdm, wem, zm_val = compute_frustum_weight_components(
            z_arr[idx_m],
            d_edge=pt_d_edge[idx_m],
            sigma_z=sigma_z,
            sigma_e=sigma_e,
            percentile=fg_percentile,
            w_min=w_min,
            use_depth_weight=use_depth_weight,
            use_edge_weight=use_edge_weight,
        )
        w_i[idx_m] = wm.astype(np.float32)
        w_depth[idx_m] = wdm.astype(np.float32)
        w_edge[idx_m] = wem.astype(np.float32)
        z_m_per_point[idx_m] = float(zm_val)

    delta_z = np.maximum(0.0, z_arr - z_m_per_point.astype(np.float64)).astype(np.float32)
    return {
        "w_i": w_i,
        "w_depth": w_depth,
        "w_edge": w_edge,
        "d_edge_map": d_edge_map,
        "z_m": z_m_per_point,
        "delta_z": delta_z,
        "pt_masks": pt_masks,
    }
