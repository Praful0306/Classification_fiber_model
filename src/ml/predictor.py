"""Production inference wrapper for primary ViT-B/16 and backup EfficientNet-B0 models."""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from src.ml.architectures import FiberClassifierNet
from src.ml.common import (
    CLASSES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    MODELS_DIR,
    build_eval_transform,
    load_json,
    load_rgb_image,
)
from src.ml.explain import FiberGradCAMExplainer


def load_saved_classifier(
    checkpoint_path: Path,
    device: str | torch.device = "cpu",
) -> tuple[FiberClassifierNet, dict[str, Any]]:
    """Load a full FiberClassifierNet checkpoint or head-only cloud checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["model_config"]
    is_head_only = "head_state_dict" in ckpt and "state_dict" not in ckpt
    model = FiberClassifierNet(
        backbone_name=cfg["backbone_name"],
        num_classes=int(cfg["num_classes"]),
        head_type=cfg["head_type"],
        hidden_dim=int(cfg["hidden_dim"]),
        dropout=float(cfg["dropout"]),
        pretrained=is_head_only,
    )
    if is_head_only:
        head_sd = ckpt["head_state_dict"]
        missing, unexpected = model.load_state_dict(head_sd, strict=False)
        missing_head = [k for k in missing if k.startswith("head.")]
        if missing_head or unexpected:
            raise RuntimeError(
                f"Head checkpoint mismatch: missing={missing_head}, unexpected={unexpected}"
            )
    else:
        model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


class FiberPredictor:
    """Unified CPU inference and Grad-CAM explanation interface for 4-class textile fibers."""

    def __init__(
        self,
        models_dir: Path | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        device: str = "cpu",
    ) -> None:
        self.models_dir = models_dir or MODELS_DIR
        self.confidence_threshold = float(confidence_threshold)
        self.device = torch.device(device)

        class_map_path = self.models_dir / "class_map.json"
        preprocess_path = self.models_dir / "preprocess_config.json"
        if not class_map_path.exists():
            raise FileNotFoundError(f"Missing class_map.json at {class_map_path}")
        if not preprocess_path.exists():
            raise FileNotFoundError(f"Missing preprocess_config.json at {preprocess_path}")

        class_map_data = load_json(class_map_path)
        self.classes: list[str] = list(class_map_data["classes"])
        self.class_to_idx: dict[str, int] = dict(class_map_data["class_to_idx"])
        self.preprocess_config: dict[str, Any] = load_json(preprocess_path)

        registry_path = self.models_dir / "model_registry.json"
        if registry_path.exists():
            self.registry: dict[str, Any] = load_json(registry_path)
        else:
            self.registry = {
                "primary": {"checkpoint": "primary_vit_b16.pt"},
                "backup": {"checkpoint": "backup_efficientnet_b0.pt"},
            }

        self.models: dict[str, FiberClassifierNet] = {}
        self.transforms: dict[str, Any] = {}
        self.explainers: dict[str, FiberGradCAMExplainer] = {}

        for key in ("primary", "backup"):
            if key not in self.registry:
                continue
            ckpt_name = self.registry[key]["checkpoint"]
            ckpt_path = self.models_dir / ckpt_name
            if not ckpt_path.exists():
                head_candidate = self.models_dir / ckpt_name.replace(".pt", "_head.pt")
                if head_candidate.exists():
                    ckpt_path = head_candidate
            if not ckpt_path.exists():
                hf_repo = os.environ.get("HF_MODEL_REPO", "")
                if hf_repo:
                    try:
                        from huggingface_hub import hf_hub_download

                        downloaded = hf_hub_download(
                            repo_id=hf_repo,
                            filename=ckpt_name,
                            local_dir=str(self.models_dir),
                        )
                        ckpt_path = Path(downloaded)
                    except (OSError, ValueError, RuntimeError):
                        pass
            if ckpt_path.exists():
                try:
                    model, ckpt = load_saved_classifier(ckpt_path, device=self.device)
                except (MemoryError, OSError, RuntimeError):
                    if key == "primary":
                        gc.collect()
                        continue
                    raise
                self.models[key] = model
                pp = self.preprocess_config.get(key) or ckpt.get("preprocess")
                self.transforms[key] = build_eval_transform(
                    mean=pp["mean"],
                    std=pp["std"],
                    image_size=int(pp.get("image_size", DEFAULT_IMAGE_SIZE)),
                )
                gc.collect()

        if not self.models:
            raise FileNotFoundError(f"No trained model checkpoints found in {self.models_dir}")

    def _to_pil(self, image_or_path: str | Path | Image.Image) -> Image.Image:
        if isinstance(image_or_path, Image.Image):
            return ImageOps.exif_transpose(image_or_path).convert("RGB")
        return load_rgb_image(image_or_path)

    def _get_explainer(self, model_key: str) -> FiberGradCAMExplainer:
        if model_key not in self.explainers:
            pp = self.preprocess_config.get(model_key, {})
            img_size = int(pp.get("image_size", DEFAULT_IMAGE_SIZE))
            self.explainers[model_key] = FiberGradCAMExplainer(
                self.models[model_key], image_size=img_size
            )
        return self.explainers[model_key]

    def update_primary_head_state(self, head_state_dict: dict[str, torch.Tensor]) -> None:
        """Hot-swap Primary ViT-B/16 MLP head weights in memory after active-learning retraining."""
        if "primary" not in self.models:
            return
        model = self.models["primary"]
        cleaned = {
            k.removeprefix("head."): v.to(self.device)
            for k, v in head_state_dict.items()
        }
        model.head.load_state_dict(cleaned, strict=True)
        model.eval()
        self.explainers.pop("primary", None)

    @torch.no_grad()
    def predict_proba_tensor(
        self,
        tensor_batch: torch.Tensor,
        model_key: str = "primary",
    ) -> np.ndarray:
        """Run forward pass on preprocessed batch (B, 3, H, W) and return probabilities."""
        if model_key not in self.models:
            raise KeyError(f"Model '{model_key}' is not loaded. Available: {list(self.models)}")
        logits = self.models[model_key](tensor_batch.to(self.device))
        probs = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()

    def predict_image(
        self,
        image_or_path: str | Path | Image.Image,
        model_key: str = "primary",
        threshold: float | None = None,
        return_explain: bool = False,
    ) -> dict[str, Any]:
        """Predict 4-class fiber type, Wool vs Not-Wool probability, and optional Grad-CAM."""
        if model_key == "primary" and "primary" not in self.models and "backup" in self.models:
            model_key = "backup"
        if model_key not in self.models:
            raise KeyError(f"Model '{model_key}' is not loaded. Available: {list(self.models)}")
        thresh = self.confidence_threshold if threshold is None else float(threshold)

        t0 = time.perf_counter()
        pil_img = self._to_pil(image_or_path)
        tensor = self.transforms[model_key](pil_img).unsqueeze(0)
        probs = self.predict_proba_tensor(tensor, model_key=model_key)[0]
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        top_idx = int(np.argmax(probs))
        raw_class = self.classes[top_idx]
        confidence = float(probs[top_idx])
        is_uncertain = bool(confidence < thresh)
        predicted_label = "Not Sure / Low Confidence" if is_uncertain else raw_class

        wool_idx = self.class_to_idx.get("wool", CLASSES.index("wool"))
        wool_prob = float(probs[wool_idx])
        not_wool_prob = float(1.0 - wool_prob)

        prob_dict = {cls_name: float(probs[i]) for i, cls_name in enumerate(self.classes)}
        result: dict[str, Any] = {
            "model_key": model_key,
            "backbone": self.models[model_key].backbone_name,
            "predicted_label": predicted_label,
            "raw_top_class": raw_class,
            "confidence": confidence,
            "threshold": thresh,
            "is_uncertain": is_uncertain,
            "probabilities": prob_dict,
            "wool_vs_not_wool": {
                "wool_probability": wool_prob,
                "not_wool_probability": not_wool_prob,
                "predicted_binary": (
                    "Uncertain" if is_uncertain else ("Wool" if raw_class == "wool" else "Not-Wool")
                ),
            },
            "inference_ms": infer_ms,
        }

        if return_explain:
            te0 = time.perf_counter()
            explainer = self._get_explainer(model_key)
            heatmap, overlay_rgb = explainer.explain(
                input_tensor=tensor,
                rgb_image=pil_img,
                target_class_idx=top_idx,
            )
            result["explain"] = {
                "heatmap": heatmap,
                "overlay_rgb": overlay_rgb,
                "target_class": raw_class,
                "explain_ms": round((time.perf_counter() - te0) * 1000.0, 2),
            }

        return result
