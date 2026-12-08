"""Frozen 2D Vision Foundation Model teachers and pixel-aligned grid sampling for 2D->3D distillation."""

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sample_2d_features(
    feat_map: torch.Tensor,
    uv: torch.Tensor,
    img_hw: Tuple[int, int],
) -> torch.Tensor:
    """
    Samples 2D feature maps at continuous LiDAR projection coordinates `(u, v)`.

    Args:
        feat_map: (1, C, H_feat, W_feat) or (B, C, H_feat, W_feat) float tensor.
        uv: (M, 2) tensor containing (u=col in [0, W_img), v=row in [0, H_img)).
        img_hw: Original camera image size (H_img, W_img) before stride-14 downsampling.

    Returns:
        Sampled features of shape (M, C) aligned with `uv`.
    """
    if feat_map.ndim != 4 or feat_map.shape[0] != 1:
        raise ValueError(f"Expected feat_map shape (1, C, H_f, W_f), got {tuple(feat_map.shape)}")
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError(f"Expected uv shape (M, 2), got {tuple(uv.shape)}")

    H_img, W_img = int(img_hw[0]), int(img_hw[1])
    if uv.numel() == 0:
        return feat_map.new_zeros((0, feat_map.shape[1]))

    # Compute grid coordinates in float64 (if feat_map is float64) or float32 (avoid float16 ULP loss at W=1600).
    work_dtype = torch.float64 if feat_map.dtype == torch.float64 else torch.float32
    fmap_work = feat_map if feat_map.dtype == work_dtype else feat_map.to(dtype=work_dtype)
    uv_t = uv.to(device=feat_map.device, dtype=work_dtype)
    # align_corners=False maps pixel center index c in [0, S) to (c + 0.5) / S in [0, 1],
    # matching both 1:1 synthetic grids and stride-14 downsampled DINOv2 patch centers.
    x_norm = 2.0 * ((uv_t[:, 0] + 0.5) / float(W_img)) - 1.0
    y_norm = 2.0 * ((uv_t[:, 1] + 0.5) / float(H_img)) - 1.0
    grid = torch.stack([x_norm, y_norm], dim=-1).view(1, 1, -1, 2)

    sampled = F.grid_sample(
        fmap_work,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return sampled.squeeze(0).squeeze(1).transpose(0, 1).contiguous()


def round_to_stride(size: int, stride: int = 14) -> int:
    """Rounds a spatial dimension to the nearest positive multiple of patch stride."""
    return max(stride, int(round(size / float(stride))) * stride)


class DINOv2Teacher(nn.Module):
    """
    Strictly frozen DINOv2 Vision Transformer teacher (`dinov2_vitb14`, D_2d=768).
    Resizes/aligns camera images to exact multiples of patch stride 14, applies ImageNet
    normalization, and extracts dense patch token grids `(B, D_2d, H_in//14, W_in//14)`.
    """

    PATCH_SIZE = 14
    MODEL_DIMS = {
        "dinov2_vits14": 384,
        "dinov2_vitb14": 768,
        "dinov2_vitl14": 1024,
        "dinov2_vitg14": 1536,
    }

    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        img_size: Tuple[int, int] = (448, 798),
        hub_repo: str = "facebookresearch/dinov2",
        pretrained: bool = True,
    ):
        super().__init__()
        if model_name not in self.MODEL_DIMS:
            raise ValueError(f"Unsupported DINOv2 model '{model_name}'; choose from {sorted(self.MODEL_DIMS)}")

        h_in, w_in = int(img_size[0]), int(img_size[1])
        self.img_size = (
            round_to_stride(h_in, self.PATCH_SIZE),
            round_to_stride(w_in, self.PATCH_SIZE),
        )
        self.model_name = model_name
        self.out_dim = self.MODEL_DIMS[model_name]

        self.backbone = torch.hub.load(
            hub_repo,
            model_name,
            pretrained=pretrained,
            verbose=False,
        )
        self.register_buffer(
            "pixel_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.eval()

    def _freeze(self):
        self.backbone.training = False
        for p in self.backbone.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        """Permanently enforces eval mode on the frozen 2D teacher."""
        super().train(False)
        self._freeze()
        return self

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        """
        Converts `(B, 3, H, W)` uint8 [0, 255] or float [0, 1] RGB images to
        stride-14-aligned ImageNet-normalized tensors `(B, 3, H_in, W_in)`.
        """
        if images.dtype == torch.uint8:
            x = images.float() / 255.0
        else:
            x = images.float()
            if x.max() > 1.5:
                x = x / 255.0

        if x.shape[-2:] != self.img_size:
            x = F.interpolate(x, size=self.img_size, mode="bilinear", align_corners=False)

        mean = self.pixel_mean.to(device=x.device, dtype=x.dtype)
        std = self.pixel_std.to(device=x.device, dtype=x.dtype)
        return (x - mean) / std

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Returns dense 2D patch feature maps of shape `(B, D_2d, H_in // 14, W_in // 14)`."""
        x = self.preprocess(images)
        H_in, W_in = x.shape[-2:]
        H_feat, W_feat = H_in // self.PATCH_SIZE, W_in // self.PATCH_SIZE

        out = self.backbone.forward_features(x)
        patch_tokens = out["x_norm_patchtokens"]  # (B, H_feat * W_feat, D_2d)
        B = patch_tokens.shape[0]
        feat_map = (
            patch_tokens.reshape(B, H_feat, W_feat, self.out_dim)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        return feat_map


class SAM3Teacher(nn.Module):
    """Frozen SAM 3 image-backbone teacher returning its final 256-channel FPN map."""

    def __init__(
        self,
        checkpoint_path: str | None = None,
        resolution: int = 1008,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        model = build_sam3_image_model(
            checkpoint_path=checkpoint_path,
            load_from_HF=checkpoint_path is None,
            device=device,
        )
        processor = Sam3Processor(model, resolution=int(resolution), device=str(device))
        self.backbone = model.backbone
        self.backbone.language_backbone = None
        self.image_transform = processor.transform
        self.out_dim = 256
        self.eval()
        self._freeze()

    def _freeze(self):
        self.backbone.eval()
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def train(self, mode: bool = True):
        """Permanently enforces eval mode on the frozen SAM 3 image backbone."""
        super().train(False)
        self._freeze()
        return self

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Returns dense SAM 3 image features shaped `(B, 256, H_feat, W_feat)`."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected images shaped (B, 3, H, W), got {tuple(images.shape)}")

        device = next(self.backbone.parameters()).device
        feat_maps = []
        for image in images:
            processed = self.image_transform(image.to(device)).unsqueeze(0)
            backbone_out = self.backbone.forward_image(processed)
            feat_map = backbone_out["backbone_fpn"][-1]
            if hasattr(feat_map, "tensors"):
                feat_map = feat_map.tensors
            if feat_map.ndim != 4 or feat_map.shape[1] != self.out_dim:
                raise ValueError(
                    "Expected SAM 3 final FPN features shaped (1, 256, H, W), "
                    f"got {tuple(feat_map.shape)}"
                )
            feat_maps.append(feat_map)
        return torch.cat(feat_maps, dim=0)


def prepare_camera_tensor(image_np: np.ndarray) -> torch.Tensor:
    """Converts `(H, W, 3)` uint8 image array cleanly to `(3, H, W)` uint8 tensor."""
    arr = np.ascontiguousarray(image_np.transpose(2, 0, 1))
    return torch.from_numpy(arr)
