"""nuScenes-lidarseg data loading, 32-to-16 LUT, kNN computation, and 3D augmentations."""

import math
import os
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
from torch.utils.data import Dataset, get_worker_info

from geometry.projection import (
    get_lidar_to_cam_transform,
    apply_transform,
    project_cam_to_img,
)
from geometry.parallax_bleed import detect_parallax_bleed


CAM_NAMES = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
]

NUSCENES_16_NAMES = [
    "barrier",
    "bicycle",
    "bus",
    "car",
    "construction_vehicle",
    "motorcycle",
    "pedestrian",
    "traffic_cone",
    "trailer",
    "truck",
    "driveable_surface",
    "other_flat",
    "sidewalk",
    "terrain",
    "manmade",
    "vegetation",
]

NUSCENES_16_COLORS = (
    np.array(
        [
            [112, 128, 144],
            [220, 20, 60],
            [255, 127, 80],
            [0, 150, 255],
            [233, 150, 70],
            [255, 61, 99],
            [255, 220, 0],
            [255, 69, 0],
            [138, 43, 226],
            [0, 207, 191],
            [255, 0, 150],
            [175, 0, 75],
            [135, 60, 190],
            [150, 240, 80],
            [230, 160, 50],
            [0, 175, 0],
        ],
        dtype=np.float32,
    )
    / 255.0
)


def build_lut():
    """Maps 32 raw nuScenes lidarseg classes (0..31) -> 16 official classes (0..15) or 255 (ignore)."""
    lut = np.full(32, 255, dtype=np.uint8)
    raw_to_official = {
        9: 0,
        14: 1,
        15: 2,
        16: 2,
        17: 3,
        18: 4,
        21: 5,
        2: 6,
        3: 6,
        4: 6,
        6: 6,
        12: 7,
        22: 8,
        23: 9,
        24: 10,
        25: 11,
        26: 12,
        27: 13,
        28: 14,
        30: 15,
    }
    for k, v in raw_to_official.items():
        lut[k] = v
    return lut


LUT = build_lut()


def load_lidar_points(nusc, lidar_sd, return_raw=False):
    """Loads a nuScenes .pcd.bin file as (N, 3) float64 XYZ or raw (N, 5) float32."""
    lidar_path = os.path.join(nusc.dataroot, lidar_sd["filename"])
    if not os.path.exists(lidar_path):
        raise FileNotFoundError(f"LiDAR file not found: {lidar_path}")
    scan = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)
    if return_raw:
        return scan
    return np.asarray(scan[:, :3], dtype=np.float64)


def load_camera_image(nusc, cam_sd):
    """Loads a nuScenes .jpg camera image as (H, W, 3) uint8 numpy array."""
    img_path = os.path.join(nusc.dataroot, cam_sd["filename"])
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image file not found: {img_path}")
    with Image.open(img_path) as im:
        return np.asarray(im, dtype=np.uint8)


def load_lidar_5d_from_path(lidar_path: str) -> np.ndarray:
    """Loads a nuScenes .pcd.bin file from disk as (N, 5) float32 [x, y, z, norm_int, range]."""
    if not os.path.exists(lidar_path):
        raise FileNotFoundError(f"LiDAR file not found: {lidar_path}")
    raw_pts = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)
    xyz = raw_pts[:, :3]
    norm_intensity = raw_pts[:, 3:4] / 255.0
    r = np.linalg.norm(xyz, axis=1, keepdims=True)
    return np.hstack([xyz, norm_intensity, r]).astype(np.float32)


def load_lidar_only_from_paths(lidar_path: str, label_path: str, lut=LUT):
    """Loads 5D point cloud and mapped 16-class labels directly from pre-resolved file paths."""
    points_5d = load_lidar_5d_from_path(lidar_path)
    if not os.path.exists(label_path):
        raise FileNotFoundError(f"Lidarseg file not found: {label_path}")
    raw_labels = np.fromfile(label_path, dtype=np.uint8)
    labels_16 = lut[raw_labels].astype(np.int64)
    return points_5d, labels_16


def load_lidar_5d_unlabeled(nusc, sample_idx):
    """Fast unlabeled 5D point cloud loader [x, y, z, norm_int, range] without camera/label I/O."""
    if not isinstance(sample_idx, (int, np.integer)):
        raise TypeError(f"Expected integer sample_idx, got {type(sample_idx).__name__}")
    sample = nusc.sample[sample_idx]
    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar_sd = nusc.get("sample_data", lidar_token)
    return load_lidar_5d_from_path(os.path.join(nusc.dataroot, lidar_sd["filename"]))


def load_lidar_only_fast(nusc, sample_idx, lut=LUT):
    """Fast LiDAR-only loader returning 5D point cloud [x,y,z,norm_int,range] and 16-class labels."""
    sample = nusc.sample[sample_idx]
    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar_sd = nusc.get("sample_data", lidar_token)
    lidarseg_rec = nusc.get("lidarseg", lidar_token)
    lidar_path = os.path.join(nusc.dataroot, lidar_sd["filename"])
    label_path = os.path.join(nusc.dataroot, lidarseg_rec["filename"])
    return load_lidar_only_from_paths(lidar_path, label_path, lut=lut)


def get_frame_data(
    nusc,
    sample_idx,
    lut=LUT,
    load_cameras=True,
    patch_radius=12,
    depth_jump_thresh=2.5,
):
    """Loads 5D points, 16-class labels, and optionally 6-camera projections + parallax bleed."""
    points_5d, labels_16 = load_lidar_only_fast(nusc, sample_idx, lut=lut)
    if not load_cameras:
        return {"points_5d": points_5d, "labels_16": labels_16}

    sample = nusc.sample[sample_idx]
    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar_sd = nusc.get("sample_data", lidar_token)
    lidar_cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
    lidar_ego = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
    xyz = points_5d[:, :3]

    cam_projections = {}
    for cam_name in CAM_NAMES:
        cam_token = sample["data"][cam_name]
        cam_sd = nusc.get("sample_data", cam_token)
        cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
        cam_ego = nusc.get("ego_pose", cam_sd["ego_pose_token"])

        image = load_camera_image(nusc, cam_sd)
        img_hw = image.shape[:2]
        K = np.array(cam_cs["camera_intrinsic"], dtype=np.float64)

        T_lidar_to_cam = get_lidar_to_cam_transform(lidar_cs, lidar_ego, cam_cs, cam_ego)
        pts_cam = apply_transform(xyz, T_lidar_to_cam)
        uv, depths, mask = project_cam_to_img(
            pts_cam, K, img_hw=img_hw, min_dist=1.0, margin=1
        )
        valid_idx = np.flatnonzero(mask).astype(np.int64)
        is_bleed, delta_z = detect_parallax_bleed(
            uv,
            depths,
            img_hw=img_hw,
            patch_radius=patch_radius,
            depth_jump_thresh=depth_jump_thresh,
        )

        cam_projections[cam_name] = {
            "image": image,
            "uv": uv.astype(np.float32),
            "depths": depths.astype(np.float32),
            "valid_idx": valid_idx,
            "is_bleed": is_bleed,
            "delta_z": delta_z.astype(np.float32),
        }

    return {
        "points_5d": points_5d,
        "labels_16": labels_16,
        "cam_projections": cam_projections,
    }


@torch.no_grad()
def compute_knn_neighbors(xyz, k=16, workers=None):
    """
    Finds k=16 nearest 3D neighbors using cKDTree.
    Returns (B, k + 1, N) int64 tensor where col 0 is self and cols 1..k are neighbors.
    """
    if isinstance(xyz, np.ndarray):
        xyz_t = torch.from_numpy(xyz)
    else:
        xyz_t = xyz

    if xyz_t.dim() == 2:
        xyz_t = xyz_t.unsqueeze(0).transpose(1, 2)  # (N, 3) -> (1, 3, N)

    if workers is None:
        workers = 1 if get_worker_info() is not None else -1

    B = xyz_t.shape[0]
    neighbors_list = []
    xyz_cpu = xyz_t.detach().cpu().numpy()
    for b in range(B):
        pts = xyz_cpu[b].T  # (N, 3)
        tree = cKDTree(pts)
        _, idx = tree.query(pts, k=k + 1, workers=workers)
        neighbors_list.append(torch.from_numpy(idx.T).long())
    return torch.stack(neighbors_list, dim=0).to(xyz_t.device)


def augment_point_cloud_np(points_5d, labels_16=None, is_train=True, max_points=None, rng=None):
    """
    Official WaffleIron / ScaLR 3D geometric augmentations (NumPy, CPU DataLoader friendly):
      1. Optional fixed-N point sampling (`max_points`) during training; validation keeps all points.
      2. Random X and Y axis flips (p=0.5 each).
      3. Random rotation around Z-axis in [-pi, pi).
      4. Random isotropic scale in [0.9, 1.1] (applied to xyz and recomputes range r).
    """
    pts = points_5d.astype(np.float32, copy=True)
    lbls = labels_16.astype(np.int64, copy=True) if labels_16 is not None else None
    rand = rng if rng is not None else np.random

    if is_train:
        if max_points is not None:
            N = len(pts)
            choice = rand.choice(N, size=int(max_points), replace=(N < int(max_points)))
            pts = pts[choice]
            if lbls is not None:
                lbls = lbls[choice]

        if rand.rand() < 0.5:
            pts[:, 0] = -pts[:, 0]
        if rand.rand() < 0.5:
            pts[:, 1] = -pts[:, 1]

        theta = float(rand.uniform(-np.pi, np.pi))
        c, s = math.cos(theta), math.sin(theta)
        x_new = c * pts[:, 0] - s * pts[:, 1]
        y_new = s * pts[:, 0] + c * pts[:, 1]
        pts[:, 0] = x_new
        pts[:, 1] = y_new

        scale = float(rand.uniform(0.9, 1.1))
        pts[:, :3] *= scale
        pts[:, 4] = np.linalg.norm(pts[:, :3], axis=1)

    return (pts, lbls) if lbls is not None else pts


@torch.no_grad()
def augment_point_cloud_gpu(points_5d):
    """GPU-accelerated WaffleIron / ScaLR 3D augmentations on an (N, 5) tensor."""
    pts = points_5d.clone()
    xyz = pts[:, :3]

    if torch.rand(1, device=pts.device) < 0.5:
        xyz[:, 0] = -xyz[:, 0]
    if torch.rand(1, device=pts.device) < 0.5:
        xyz[:, 1] = -xyz[:, 1]

    theta = torch.rand(1, device=pts.device) * (2.0 * math.pi)
    c, s = torch.cos(theta), torch.sin(theta)
    x_new = c * xyz[:, 0] - s * xyz[:, 1]
    y_new = s * xyz[:, 0] + c * xyz[:, 1]
    xyz[:, 0], xyz[:, 1] = x_new, y_new

    scale = 0.9 + 0.2 * torch.rand(1, device=pts.device)
    xyz *= scale
    pts[:, :3] = xyz
    pts[:, 4] *= scale
    return pts


class NuScenesLidarSegDataset(Dataset):
    """
    Unified nuScenes-lidarseg dataset supporting:
      - Downstream LiDAR training/eval (`load_cameras=False`) with optional RAM cache,
        3D geometric augmentations, fixed-N point sampling, and kNN computation.
      - Full multi-modal frame loading (`load_cameras=True`) returning camera projections + bleed.
    """

    def __init__(
        self,
        nusc,
        indices=None,
        lut=LUT,
        is_train=False,
        max_points=None,
        k_neighbors=16,
        load_cameras=False,
        cache_in_ram=False,
        precompute_knn=True,
        patch_radius=12,
        depth_jump_thresh=2.5,
    ):
        self.nusc = nusc if load_cameras else None
        self.indices = list(range(len(nusc.sample))) if indices is None else list(indices)
        self.lut = lut
        self.is_train = is_train
        self.max_points = max_points
        self.k_neighbors = k_neighbors
        self.load_cameras = load_cameras
        self.precompute_knn = precompute_knn
        self.patch_radius = patch_radius
        self.depth_jump_thresh = depth_jump_thresh

        self._paths = {}
        self._cache = {}
        if not load_cameras:
            # Pre-resolve lightweight file paths so forked DataLoader workers never touch 8.4 GB nusc tables.
            for s_idx in self.indices:
                sample = nusc.sample[s_idx]
                lidar_token = sample["data"]["LIDAR_TOP"]
                lidar_path = os.path.join(nusc.dataroot, nusc.get("sample_data", lidar_token)["filename"])
                label_path = os.path.join(nusc.dataroot, nusc.get("lidarseg", lidar_token)["filename"])
                self._paths[s_idx] = (lidar_path, label_path)

        if cache_in_ram and not load_cameras:
            # Caching raw scans + kNN (when full-scan) avoids repeating cKDTree every epoch.
            can_cache_knn = precompute_knn and (not is_train or max_points is None)
            for s_idx in self.indices:
                pts_5d, lbl_16 = load_lidar_only_from_paths(*self._paths[s_idx], lut=self.lut)
                neigh = (
                    compute_knn_neighbors(pts_5d[:, :3], k=self.k_neighbors, workers=-1)
                    .squeeze(0)
                    .numpy()
                    if can_cache_knn
                    else None
                )
                self._cache[s_idx] = (pts_5d, lbl_16, neigh)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        if not isinstance(idx, (int, np.integer)):
            raise TypeError(f"Expected integer index, got {type(idx).__name__}")

        sample_idx = self.indices[idx]
        if self.load_cameras:
            return get_frame_data(
                self.nusc,
                sample_idx,
                lut=self.lut,
                load_cameras=True,
                patch_radius=self.patch_radius,
                depth_jump_thresh=self.depth_jump_thresh,
            )

        if sample_idx in self._cache:
            pts_5d, lbl_16, neigh_cached = self._cache[sample_idx]
        else:
            pts_5d, lbl_16 = load_lidar_only_from_paths(*self._paths[sample_idx], lut=self.lut)
            neigh_cached = None

        if self.is_train:
            pts_out, lbl_out = augment_point_cloud_np(
                pts_5d, lbl_16, is_train=True, max_points=self.max_points
            )
        else:
            pts_out = pts_5d
            lbl_out = lbl_16

        if neigh_cached is not None:
            neighbors = torch.from_numpy(neigh_cached).long()
        elif self.precompute_knn:
            neighbors = compute_knn_neighbors(
                pts_out[:, :3], k=self.k_neighbors
            ).squeeze(0)
        else:
            neighbors = None

        item = {
            "points_5d": torch.from_numpy(pts_out).float(),  # (N, 5)
            "labels_16": torch.from_numpy(lbl_out).long(),   # (N,)
            "sample_idx": int(sample_idx),
        }
        if neighbors is not None:
            item["neighbors"] = neighbors  # (k + 1, N)
        return item


def collate_lidar_batch(batch):
    """Collates fixed-N or B=1 full scans into (B, 5, N), (B, N), and (B, k+1, N) tensors."""
    n_points = [item["points_5d"].shape[0] for item in batch]
    if len(set(n_points)) != 1:
        raise ValueError(
            f"Cannot stack variable-length full scans {n_points} in batch_size={len(batch)}. "
            "Use batch_size=1 (with grad_accum_steps) for full scans, or set max_points (e.g. 20000)."
        )

    # Stack to (B, 5, N) channels-first for batched WaffleIron forward.
    points_5d = torch.stack([item["points_5d"].transpose(0, 1) for item in batch], dim=0).contiguous()
    labels_16 = torch.stack([item["labels_16"] for item in batch], dim=0).contiguous()
    out = {
        "points_5d": points_5d,
        "labels_16": labels_16,
        "sample_idx": [item["sample_idx"] for item in batch],
    }
    if "neighbors" in batch[0]:
        out["neighbors"] = torch.stack([item["neighbors"] for item in batch], dim=0).contiguous()
    return out
