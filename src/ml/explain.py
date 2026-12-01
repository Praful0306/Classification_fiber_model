"""CPU-fast Grad-CAM visual explanation generator for ViT and CNN fiber models."""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn

from src.ml.common import DEFAULT_IMAGE_SIZE, SquareCenterCrop


def vit_reshape_transform(
    tensor: torch.Tensor,
    height: int = 14,
    width: int = 14,
) -> torch.Tensor:
    """Reshape ViT token activations (B, 1+H*W, C) into (B, C, H, W) for Grad-CAM."""
    # Exclude CLS token (and any extra prefix tokens if present)
    num_spatial = height * width
    spatial_tokens = tensor[:, -num_spatial:, :]
    result = spatial_tokens.reshape(tensor.size(0), height, width, tensor.size(2))
    return result.permute(0, 3, 1, 2).contiguous()


def _resolve_target_layer_and_reshape(
    model: nn.Module,
) -> tuple[list[nn.Module], Callable[[torch.Tensor], torch.Tensor] | None]:
    """Select the optimal Grad-CAM target layer and reshape transform for a backbone."""
    backbone = getattr(model, "backbone", model)
    backbone_name = getattr(model, "backbone_name", "").lower()

    if hasattr(backbone, "conv_head"):
        return [backbone.conv_head], None

    if "vit" in backbone_name or hasattr(backbone, "blocks"):
        blocks = getattr(backbone, "blocks", None)
        if blocks is not None and len(blocks) > 0 and hasattr(blocks[-1], "norm1"):
            return [blocks[-1].norm1], vit_reshape_transform

    if hasattr(backbone, "stages"):
        # ConvNeXt-style
        return [backbone.stages[-1]], None

    if hasattr(backbone, "features"):
        return [backbone.features[-1]], None

    # Generic fallback: last Conv2d layer
    last_conv = None
    for module in backbone.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is not None:
        return [last_conv], None

    raise ValueError(f"Unable to infer Grad-CAM target layer for backbone: {backbone_name}")


def prepare_display_rgb(img: Image.Image, image_size: int = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """Square center-crop and resize PIL image to float32 [0, 1] RGB array."""
    cropped = SquareCenterCrop()(img).resize((image_size, image_size), Image.Resampling.BICUBIC)
    return np.asarray(cropped, dtype=np.float32) / 255.0


class FiberGradCAMExplainer:
    """Reusable CPU-friendly Grad-CAM explainer for FiberClassifierNet."""

    def __init__(self, model: nn.Module, image_size: int = DEFAULT_IMAGE_SIZE) -> None:
        self.model = model
        self.model.eval()
        self.image_size = image_size
        self.target_layers, self.reshape_transform = _resolve_target_layer_and_reshape(model)

    def explain(
        self,
        input_tensor: torch.Tensor,
        rgb_image: Image.Image | np.ndarray,
        target_class_idx: int | None = None,
        colormap_weight: float = 0.45,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate (grayscale_cam [H,W] float32, overlay_rgb [H,W,3] uint8).

        Sets ``requires_grad_(True)`` on the input tensor so gradients flow even if
        earlier backbone blocks are frozen.
        """
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)
        x = input_tensor.clone().detach().requires_grad_(True)

        targets = (
            [ClassifierOutputTarget(int(target_class_idx))]
            if target_class_idx is not None
            else None
        )
        with (
            torch.enable_grad(),
            GradCAM(
                model=self.model,
                target_layers=self.target_layers,
                reshape_transform=self.reshape_transform,
            ) as cam,
        ):
            grayscale_cam = cam(input_tensor=x, targets=targets)[0]
        grayscale_cam = np.clip(grayscale_cam, 0.0, 1.0).astype(np.float32)

        if isinstance(rgb_image, Image.Image):
            rgb_float = prepare_display_rgb(rgb_image, image_size=self.image_size)
        else:
            arr = np.asarray(rgb_image, dtype=np.float32)
            if arr.max() > 1.0:
                arr = arr / 255.0
            rgb_float = np.clip(arr, 0.0, 1.0)

        overlay_rgb = show_cam_on_image(
            rgb_float,
            grayscale_cam,
            use_rgb=True,
            image_weight=1.0 - colormap_weight,
        )
        return grayscale_cam, overlay_rgb


def save_overlay_png(overlay_rgb: np.ndarray, out_path: Path) -> Path:
    """Save an RGB uint8 overlay array as PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay_rgb).save(out_path, format="PNG")
    return out_path


def overlay_to_png_bytes(overlay_rgb: np.ndarray) -> bytes:
    """Encode an RGB uint8 overlay array to in-memory PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(overlay_rgb).save(buf, format="PNG")
    return buf.getvalue()
