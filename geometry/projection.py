"""Verified 5-step LiDAR-to-Camera SE(3) & Pinhole Projection Geometry."""

import numpy as np


def quat_to_rot(q):
    """Converts a nuScenes quaternion [w, x, y, z] to a 3x3 SO(3) rotation matrix."""
    q_64 = np.asarray(q, dtype=np.float64)
    if q_64.shape != (4,):
        raise TypeError(f"Expected quaternion of shape (4,), got {q_64.shape}")
    norm = np.linalg.norm(q_64)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Cannot convert zero-norm quaternion to rotation matrix.")
    w, x, y, z = q_64 / norm

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def get_transform(t, q):
    """Builds a 4x4 SE(3) homogeneous matrix from translation (3,) and quaternion [w,x,y,z]."""
    t_64 = np.asarray(t, dtype=np.float64)
    if t_64.shape != (3,):
        raise TypeError(f"Expected translation of shape (3,), got {t_64.shape}")

    R = quat_to_rot(q)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t_64
    return T


def inv_transform(T):
    """Analytically inverts a 4x4 rigid-body SE(3) transformation matrix."""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise TypeError(f"Expected T of shape (4, 4), got {T.shape}")

    R = T[:3, :3]
    t = T[:3, 3]

    R_t = R.T
    t_inv = -R_t @ t

    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R_t
    T_inv[:3, 3] = t_inv
    return T_inv


def get_lidar_to_cam_transform(lidar_cs, lidar_ego, cam_cs, cam_ego):
    """Computes exact 4-step SE(3) chain from LiDAR frame to Camera frame."""
    T_lid_to_ego = get_transform(lidar_cs["translation"], lidar_cs["rotation"])
    T_ego_to_global = get_transform(lidar_ego["translation"], lidar_ego["rotation"])
    T_global_to_ego_cam = inv_transform(get_transform(cam_ego["translation"], cam_ego["rotation"]))
    T_ego_cam_to_cam = inv_transform(get_transform(cam_cs["translation"], cam_cs["rotation"]))

    return T_ego_cam_to_cam @ T_global_to_ego_cam @ T_ego_to_global @ T_lid_to_ego


def apply_transform(pts, T):
    """Applies a 4x4 SE(3) transform to (N, 3) points in float64 without mutating inputs."""
    pts_64 = np.asarray(pts, dtype=np.float64)
    T_64 = np.asarray(T, dtype=np.float64)
    if pts_64.ndim != 2 or pts_64.shape[1] != 3:
        raise TypeError(f"Expected pts of shape (N, 3), got {pts_64.shape}")
    if T_64.shape != (4, 4):
        raise TypeError(f"Expected T of shape (4, 4), got {T_64.shape}")
    if not (np.all(np.isfinite(pts_64)) and np.all(np.isfinite(T_64))):
        raise ValueError("Input points or transformation matrix contains NaN or Inf.")

    R = T_64[:3, :3]
    t = T_64[:3, 3]
    return pts_64 @ R.T + t


def project_cam_to_img(pts_cam, K, img_hw=(900, 1600), min_dist=1.0, margin=1):
    """Projects 3D camera-frame points onto 2D image pixels with depth & margin filtering."""
    pts_64 = np.asarray(pts_cam, dtype=np.float64)
    K_64 = np.asarray(K, dtype=np.float64)
    if pts_64.ndim != 2 or pts_64.shape[1] != 3:
        raise TypeError(f"Expected pts_cam of shape (N, 3), got {pts_64.shape}")
    if K_64.shape != (3, 3):
        raise TypeError(f"Expected intrinsic matrix K of shape (3, 3), got {K_64.shape}")
    if not (np.all(np.isfinite(pts_64)) and np.all(np.isfinite(K_64))):
        raise ValueError("pts_cam or K contains NaN or Inf.")

    H, W = img_hw
    if H <= 0 or W <= 0:
        raise ValueError(f"Image dimensions must be positive, got H={H}, W={W}")
    if min_dist <= 0:
        raise ValueError(f"min_dist must be > 0 to avoid division by zero, got {min_dist}")
    if margin < 0 or (2 * margin >= H) or (2 * margin >= W):
        raise ValueError(f"Invalid margin={margin} for img_hw={img_hw}")

    fx, fy = K_64[0, 0], K_64[1, 1]
    cx, cy = K_64[0, 2], K_64[1, 2]
    if fx <= 0 or fy <= 0:
        raise ValueError(f"Focal lengths fx and fy must be positive, got fx={fx}, fy={fy}")

    x = pts_64[:, 0]
    y = pts_64[:, 1]
    z = pts_64[:, 2]

    valid_z = z > min_dist

    u = np.zeros_like(z)
    v = np.zeros_like(z)
    u[valid_z] = (fx * x[valid_z]) / z[valid_z] + cx
    v[valid_z] = (fy * y[valid_z]) / z[valid_z] + cy

    mask = (
        valid_z
        & (u > margin)
        & (u < W - margin)
        & (v > margin)
        & (v < H - margin)
    )

    uv = np.column_stack([u[mask], v[mask]])
    depths = z[mask]
    return uv, depths, mask
