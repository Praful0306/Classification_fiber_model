"""Shared utilities, constants, preprocessing transforms, and metric helpers."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "manifest.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CLASSES: list[str] = ["cotton", "jute", "synthetic", "wool"]
CLASS_TO_IDX: dict[str, int] = {label: idx for idx, label in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {idx: label for idx, label in enumerate(CLASSES)}

DEFAULT_SEED = 42
DEFAULT_IMAGE_SIZE = 224
DEFAULT_CONFIDENCE_THRESHOLD = 0.70
IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_manifest(manifest_path: Path | None = None) -> pd.DataFrame:
    """Load the processed dataset manifest and attach numeric class indices."""
    path = manifest_path or MANIFEST_PATH
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    df = pd.read_csv(path)
    unknown = set(df["label"].unique()) - set(CLASSES)
    if unknown:
        raise ValueError(f"Unexpected labels in manifest: {unknown}")
    df["label_idx"] = df["label"].map(CLASS_TO_IDX).astype(int)
    return df


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT if not already absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_rgb_image(path: str | Path) -> Image.Image:
    """Load an image as EXIF-oriented RGB PIL Image."""
    resolved = resolve_project_path(path)
    with Image.open(resolved) as im:
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


class SquareCenterCrop:
    """Crop the largest centered square (min(W, H)) to prevent aspect-ratio distortion."""

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        return img.crop((left, top, left + side, top + side))


def build_eval_transform(
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> transforms.Compose:
    """Deterministic evaluation preprocessing: square center crop -> resize -> normalize."""
    return transforms.Compose(
        [
            SquareCenterCrop(),
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def build_train_transform(
    mean: Sequence[float] = IMAGENET_DEFAULT_MEAN,
    std: Sequence[float] = IMAGENET_DEFAULT_STD,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> transforms.Compose:
    """Training augmentation with near-square crops to block aspect-ratio shortcuts."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.65, 1.0),
                ratio=(0.90, 1.10),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.15,
                        contrast=0.15,
                        saturation=0.12,
                        hue=0.03,
                    )
                ],
                p=0.6,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


class FiberImageDataset(Dataset):
    """PyTorch Dataset backed by manifest rows or explicit filepaths/labels."""

    def __init__(
        self,
        filepaths: Sequence[str | Path],
        labels: Sequence[int] | None = None,
        transform: transforms.Compose | None = None,
    ) -> None:
        self.filepaths = [str(p) for p in filepaths]
        self.labels = [int(y) for y in labels] if labels is not None else None
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int] | torch.Tensor:
        img = load_rgb_image(self.filepaths[index])
        tensor = self.transform(img) if self.transform is not None else transforms.ToTensor()(img)
        if self.labels is not None:
            return tensor, self.labels[index]
        return tensor


def compute_balanced_class_weights(
    y: Sequence[int] | np.ndarray,
    num_classes: int = len(CLASSES),
) -> np.ndarray:
    """Compute balanced inverse-frequency class weights ordered by class index."""
    y_arr = np.asarray(y, dtype=int)
    classes_present = np.arange(num_classes)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes_present,
        y=y_arr,
    )
    return weights.astype(np.float32)


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] = CLASSES,
) -> dict[str, Any]:
    """Compute Accuracy, Macro/Weighted Precision/Recall/F1, Per-Class metrics, and CM."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    num_classes = len(class_names)
    labels = list(range(num_classes))

    acc = float(accuracy_score(yt, yp))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        yt, yp, labels=labels, zero_division=0
    )

    present_mask = sup_cls > 0
    macro_p_all = float(np.mean(p_cls))
    macro_r_all = float(np.mean(r_cls))
    macro_f1_all = float(np.mean(f1_cls))

    # When a split (e.g. `valid`) lacks a class, also record macro over present classes
    present_macro_p = float(np.mean(p_cls[present_mask])) if np.any(present_mask) else 0.0
    present_macro_r = float(np.mean(r_cls[present_mask])) if np.any(present_mask) else 0.0
    present_macro_f1 = float(np.mean(f1_cls[present_mask])) if np.any(present_mask) else 0.0

    total_sup = float(np.sum(sup_cls))
    if total_sup > 0:
        weighted_p = float(np.sum(p_cls * sup_cls) / total_sup)
        weighted_r = float(np.sum(r_cls * sup_cls) / total_sup)
        weighted_f1 = float(np.sum(f1_cls * sup_cls) / total_sup)
    else:
        weighted_p = weighted_r = weighted_f1 = 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, cls_name in enumerate(class_names):
        per_class[cls_name] = {
            "precision": float(p_cls[idx]),
            "recall": float(r_cls[idx]),
            "f1": float(f1_cls[idx]),
            "support": int(sup_cls[idx]),
        }

    cm = confusion_matrix(yt, yp, labels=labels).tolist()
    return {
        "n_samples": len(yt),
        "accuracy": acc,
        "macro_precision": macro_p_all,
        "weighted_precision": weighted_p,
        "macro_recall": macro_r_all,
        "weighted_recall": weighted_r,
        "macro_f1": macro_f1_all,
        "weighted_f1": weighted_f1,
        "present_classes_count": int(np.sum(present_mask)),
        "present_macro_precision": present_macro_p,
        "present_macro_recall": present_macro_r,
        "present_macro_f1": present_macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
        "labels": list(class_names),
    }


def save_json(payload: dict[str, Any] | list[Any], path: Path) -> None:
    """Write JSON cleanly with UTF-8 encoding and parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    """Read UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))
