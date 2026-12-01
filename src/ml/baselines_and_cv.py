"""5-fold grouped cross-validation and baseline comparison across handcrafted and timm backbones."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader

from src.ml.common import (
    CLASSES,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    FiberImageDataset,
    SquareCenterCrop,
    build_eval_transform,
    compute_balanced_class_weights,
    compute_classification_metrics,
    load_manifest,
    load_rgb_image,
    save_json,
    set_seed,
)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

CACHE_DIR = PROJECT_ROOT / "data" / "processed"


@dataclass(frozen=True)
class BackboneSpec:
    """Specification for a timm pretrained feature extractor with fallback."""

    key: str
    display_name: str
    candidates: tuple[str, ...]


BACKBONE_SPECS: list[BackboneSpec] = [
    BackboneSpec(
        key="mobilenetv3_large_100",
        display_name="MobileNetV3-Large",
        candidates=("mobilenetv3_large_100",),
    ),
    BackboneSpec(
        key="efficientnet_b0",
        display_name="EfficientNet-B0",
        candidates=("efficientnet_b0",),
    ),
    BackboneSpec(
        key="convnext_tiny",
        display_name="ConvNeXt-Tiny",
        candidates=("convnext_tiny.fb_in22k", "convnext_tiny"),
    ),
    BackboneSpec(
        key="vit_small_patch16_224",
        display_name="ViT-S/16",
        candidates=(
            "vit_small_patch16_224.augreg_in21k_ft_in1k",
            "vit_small_patch16_224.augreg_in21k",
            "vit_small_patch16_224",
        ),
    ),
    BackboneSpec(
        key="vit_base_patch16_224",
        display_name="ViT-B/16",
        candidates=(
            "vit_base_patch16_224.augreg_in21k_ft_in1k",
            "vit_base_patch16_224.augreg_in21k",
            "vit_base_patch16_224",
        ),
    ),
]


def create_timm_backbone(spec: BackboneSpec) -> tuple[nn.Module, str, dict[str, Any]]:
    """Load the first available pretrained timm backbone from candidates."""
    last_err: Exception | None = None
    for model_name in spec.candidates:
        try:
            model = timm.create_model(model_name, pretrained=True, num_classes=0)
            model.eval()
            cfg = timm.data.resolve_model_data_config(model)
            return model, model_name, {
                "mean": tuple(float(x) for x in cfg["mean"]),
                "std": tuple(float(x) for x in cfg["std"]),
                "input_size": tuple(int(x) for x in cfg["input_size"]),
                "num_features": int(model.num_features),
            }
        except (RuntimeError, ValueError, OSError) as exc:  # pragma: no cover - fallback path
            last_err = exc
    raise RuntimeError(f"Failed to load any candidate for {spec.key}: {last_err}")


def _glcm_stats(gray: np.ndarray, levels: int = 8) -> list[float]:
    """Compute fast quantized GLCM contrast, homogeneity, energy, correlation."""
    q = np.clip((gray.astype(np.int32) * levels) // 256, 0, levels - 1)
    shifts = [(0, 1), (1, 0), (1, 1), (1, -1)]
    contrasts, energies, homogeneities = [], [], []
    ii, jj = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    diff_sq = (ii - jj) ** 2
    abs_diff = np.abs(ii - jj)
    for dy, dx in shifts:
        y0, y1 = max(0, -dy), gray.shape[0] - max(0, dy)
        x0, x1 = max(0, -dx), gray.shape[1] - max(0, dx)
        a = q[y0:y1, x0:x1].ravel()
        b = q[y0 + dy : y1 + dy, x0 + dx : x1 + dx].ravel()
        cooc = np.bincount(a * levels + b, minlength=levels * levels).astype(np.float64)
        cooc = (cooc.reshape(levels, levels) + cooc.reshape(levels, levels).T)
        total = cooc.sum()
        if total > 0:
            p = cooc / total
        else:
            p = np.zeros((levels, levels), dtype=np.float64)
        contrasts.append(float(np.sum(p * diff_sq)))
        energies.append(float(np.sum(p * p)))
        homogeneities.append(float(np.sum(p / (1.0 + abs_diff))))
    return [
        float(np.mean(contrasts)),
        float(np.std(contrasts)),
        float(np.mean(energies)),
        float(np.std(energies)),
        float(np.mean(homogeneities)),
        float(np.std(homogeneities)),
    ]


def extract_handcrafted_feature_vector(img: Image.Image, size: int = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """Extract resolution-invariant HSV, edge (Sobel/Laplacian), and GLCM features."""
    crop = SquareCenterCrop()(img).resize((size, size), Image.Resampling.BICUBIC)
    rgb = np.asarray(crop, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    feats: list[float] = []
    # RGB and HSV global stats
    for ch in range(3):
        feats.append(float(np.mean(rgb[:, :, ch]) / 255.0))
        feats.append(float(np.std(rgb[:, :, ch]) / 255.0))
    for ch in range(3):
        scale = 180.0 if ch == 0 else 255.0
        feats.append(float(np.mean(hsv[:, :, ch]) / scale))
        feats.append(float(np.std(hsv[:, :, ch]) / scale))

    # HSV normalized histograms (H=16, S=16, V=16)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel()
    s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).ravel()
    v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).ravel()
    for hist in (h_hist, s_hist, v_hist):
        hist = hist / (hist.sum() + 1e-8)
        feats.extend(hist.astype(float).tolist())

    # Sobel gradient magnitude + orientation histogram
    gray_f = gray.astype(np.float32) / 255.0
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi  # unsigned [0, pi)
    feats.extend(
        [
            float(np.mean(mag)),
            float(np.std(mag)),
            float(np.percentile(mag, 90)),
            float(np.percentile(mag, 99)),
        ]
    )
    ori_hist, _ = np.histogram(ang.ravel(), bins=8, range=(0.0, np.pi), weights=mag.ravel())
    ori_hist = ori_hist / (ori_hist.sum() + 1e-8)
    feats.extend(ori_hist.astype(float).tolist())

    # Laplacian sharpness / micro-fiber edge density
    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
    feats.extend(
        [
            float(np.mean(np.abs(lap))),
            float(np.std(lap)),
            float(np.var(lap)),
        ]
    )

    # Multi-scale GLCM texture stats
    feats.extend(_glcm_stats(gray, levels=8))
    return np.asarray(feats, dtype=np.float32)


def get_or_extract_handcrafted(df: pd.DataFrame, force: bool = False) -> np.ndarray:
    """Extract or load cached handcrafted features aligned to manifest rows."""
    cache_path = CACHE_DIR / "cache_handcrafted.npz"
    if cache_path.exists() and not force:
        npz = np.load(cache_path, allow_pickle=False)
        if np.array_equal(npz["image_id"], df["image_id"].to_numpy(dtype=str)):
            return npz["features"].astype(np.float32)

    t0 = time.perf_counter()
    rows = []
    for fp in df["filepath"]:
        img = load_rgb_image(fp)
        rows.append(extract_handcrafted_feature_vector(img))
    features = np.stack(rows, axis=0).astype(np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        image_id=df["image_id"].to_numpy(dtype=str),
        features=features,
    )
    print(f"[handcrafted] extracted {features.shape} in {time.perf_counter() - t0:.1f}s")
    return features


@torch.no_grad()
def get_or_extract_backbone_embeddings(
    df: pd.DataFrame,
    spec: BackboneSpec,
    batch_size: int = 32,
    force: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract or load cached frozen timm embeddings aligned to manifest rows."""
    cache_path = CACHE_DIR / f"cache_{spec.key}.npz"
    meta_path = CACHE_DIR / f"cache_{spec.key}_meta.json"
    if cache_path.exists() and meta_path.exists() and not force:
        npz = np.load(cache_path, allow_pickle=False)
        if np.array_equal(npz["image_id"], df["image_id"].to_numpy(dtype=str)):
            import json

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return npz["features"].astype(np.float32), meta

    t0 = time.perf_counter()
    model, resolved_name, data_cfg = create_timm_backbone(spec)
    transform = build_eval_transform(
        mean=data_cfg["mean"],
        std=data_cfg["std"],
        image_size=data_cfg["input_size"][-1],
    )
    dataset = FiberImageDataset(df["filepath"].tolist(), labels=None, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    chunks = []
    for batch in loader:
        emb = model(batch)
        chunks.append(emb.cpu().numpy().astype(np.float32))
    features = np.concatenate(chunks, axis=0)

    meta = {
        "key": spec.key,
        "display_name": spec.display_name,
        "timm_name": resolved_name,
        **data_cfg,
        "extraction_seconds": round(time.perf_counter() - t0, 2),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        image_id=df["image_id"].to_numpy(dtype=str),
        features=features,
    )
    save_json(meta, meta_path)
    print(f"[{spec.key}] ({resolved_name}) extracted {features.shape} in {meta['extraction_seconds']:.1f}s")
    return features, meta


class CalibratedPyTorchMLPClassifier:
    """Sklearn-compatible class-weighted PyTorch MLP head with temperature-friendly logits."""

    def __init__(
        self,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        epochs: int = 25,
        batch_size: int = 64,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.scaler = StandardScaler()
        self.net: nn.Module | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> CalibratedPyTorchMLPClassifier:
        set_seed(self.seed)
        Xs = self.scaler.fit_transform(X).astype(np.float32)
        in_dim = Xs.shape[1]
        num_classes = len(CLASSES)
        self.net = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, num_classes),
        )
        cw = torch.tensor(compute_balanced_class_weights(y, num_classes), dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(weight=cw)
        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        X_t = torch.from_numpy(np.array(Xs, copy=True))
        y_t = torch.from_numpy(np.array(y, dtype=np.int64, copy=True))
        ds = torch.utils.data.TensorDataset(X_t, y_t)
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True, num_workers=0)

        self.net.train()
        for _ in range(self.epochs):
            for bx, by in dl:
                optimizer.zero_grad()
                logits = self.net(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
            scheduler.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.net is not None
        Xs = self.scaler.transform(X).astype(np.float32)
        logits = self.net(torch.from_numpy(Xs))
        return torch.softmax(logits, dim=1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


def _evaluate_model_5fold_and_valid(
    model_id: str,
    model_family: str,
    features: np.ndarray,
    df: pd.DataFrame,
    estimator_factory: Any,
    save_full_path: Path | None = None,
) -> dict[str, Any]:
    """Run strict 5-fold grouped CV on train and evaluate full-train fit on valid."""
    train_mask = (df["split"] == "train").to_numpy()
    valid_mask = (df["split"] == "valid").to_numpy()

    X_train = features[train_mask]
    y_train = df.loc[train_mask, "label_idx"].to_numpy()
    folds = df.loc[train_mask, "fold"].to_numpy()
    groups = df.loc[train_mask, "group_id"].to_numpy()

    X_valid = features[valid_mask]
    y_valid = df.loc[valid_mask, "label_idx"].to_numpy()

    oof_preds = np.full(len(y_train), -1, dtype=int)
    fold_metrics: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for fold_idx in range(5):
        va_idx = folds == fold_idx
        tr_idx = ~va_idx
        assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx])), (
            f"Group leakage detected in fold {fold_idx}"
        )
        est = estimator_factory()
        est.fit(X_train[tr_idx], y_train[tr_idx])
        preds = est.predict(X_train[va_idx])
        oof_preds[va_idx] = preds
        m_fold = compute_classification_metrics(y_train[va_idx], preds)
        fold_metrics.append(
            {
                "fold": fold_idx,
                "accuracy": m_fold["accuracy"],
                "macro_precision": m_fold["macro_precision"],
                "macro_recall": m_fold["macro_recall"],
                "macro_f1": m_fold["macro_f1"],
            }
        )

    assert np.all(oof_preds >= 0)
    cv_oof_metrics = compute_classification_metrics(y_train, oof_preds)

    # Fit on full train and score on valid
    full_est = estimator_factory()
    full_est.fit(X_train, y_train)
    valid_preds = full_est.predict(X_valid)
    valid_metrics = compute_classification_metrics(y_valid, valid_preds)
    elapsed = round(time.perf_counter() - t0, 2)

    if save_full_path is not None:
        save_full_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(full_est, save_full_path)

    fold_accs = [f["accuracy"] for f in fold_metrics]
    fold_f1s = [f["macro_f1"] for f in fold_metrics]
    return {
        "model_id": model_id,
        "model_family": model_family,
        "cv_5fold_oof": cv_oof_metrics,
        "cv_5fold_folds": fold_metrics,
        "cv_5fold_mean_std": {
            "accuracy_mean": float(np.mean(fold_accs)),
            "accuracy_std": float(np.std(fold_accs)),
            "macro_f1_mean": float(np.mean(fold_f1s)),
            "macro_f1_std": float(np.std(fold_f1s)),
        },
        "valid": valid_metrics,
        "fit_eval_seconds": elapsed,
    }


def run_baselines_and_cv(force_extract: bool = False) -> dict[str, Any]:
    """Run all handcrafted and frozen-backbone 5-fold CV experiments."""
    set_seed(DEFAULT_SEED)
    df = load_manifest()

    results: list[dict[str, Any]] = []
    backbone_metadata: dict[str, Any] = {}

    # 1-2. Handcrafted features + Random Forest & Logistic Regression
    hc_feats = get_or_extract_handcrafted(df, force=force_extract)
    results.append(
        _evaluate_model_5fold_and_valid(
            model_id="handcrafted_random_forest",
            model_family="Handcrafted + RandomForest",
            features=hc_feats,
            df=df,
            estimator_factory=lambda: RandomForestClassifier(
                n_estimators=400,
                max_depth=None,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=DEFAULT_SEED,
                n_jobs=-1,
            ),
            save_full_path=MODELS_DIR / "baseline_random_forest.joblib",
        )
    )
    results.append(
        _evaluate_model_5fold_and_valid(
            model_id="handcrafted_logreg",
            model_family="Handcrafted + LogisticRegression",
            features=hc_feats,
            df=df,
            estimator_factory=lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000,
                            class_weight="balanced",
                            C=1.0,
                            random_state=DEFAULT_SEED,
                        ),
                    ),
                ]
            ),
        )
    )

    # 3-7. Frozen timm backbones with multiple classifier heads
    for spec in BACKBONE_SPECS:
        emb, meta = get_or_extract_backbone_embeddings(df, spec, force=force_extract)
        backbone_metadata[spec.key] = meta

        # Logistic Regression head (fast linear probe)
        results.append(
            _evaluate_model_5fold_and_valid(
                model_id=f"{spec.key}__logreg",
                model_family=f"{spec.display_name} (Frozen) + LogisticRegression",
                features=emb,
                df=df,
                estimator_factory=lambda: Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            LogisticRegression(
                                max_iter=2000,
                                class_weight="balanced",
                                C=0.25,
                                random_state=DEFAULT_SEED,
                            ),
                        ),
                    ]
                ),
            )
        )

        # RBF-SVM head (calibrated for probability outputs)
        results.append(
            _evaluate_model_5fold_and_valid(
                model_id=f"{spec.key}__rbf_svm",
                model_family=f"{spec.display_name} (Frozen) + RBF-SVM",
                features=emb,
                df=df,
                estimator_factory=lambda: Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            CalibratedClassifierCV(
                                SVC(
                                    kernel="rbf",
                                    C=2.0,
                                    gamma="scale",
                                    class_weight="balanced",
                                    random_state=DEFAULT_SEED,
                                ),
                                cv=3,
                                method="sigmoid",
                            ),
                        ),
                    ]
                ),
            )
        )

        # Calibrated / class-weighted MLP head
        if spec.key == "vit_base_patch16_224":
            results.append(
                _evaluate_model_5fold_and_valid(
                    model_id=f"{spec.key}__pytorch_mlp",
                    model_family=f"{spec.display_name} (Frozen) + PyTorch MLP",
                    features=emb,
                    df=df,
                    estimator_factory=lambda: CalibratedPyTorchMLPClassifier(
                        hidden_dim=256,
                        dropout=0.30,
                        lr=1e-3,
                        weight_decay=1e-2,
                        epochs=25,
                        batch_size=64,
                        seed=DEFAULT_SEED,
                    ),
                )
            )
        else:
            results.append(
                _evaluate_model_5fold_and_valid(
                    model_id=f"{spec.key}__mlp",
                    model_family=f"{spec.display_name} (Frozen) + MLP",
                    features=emb,
                    df=df,
                    estimator_factory=lambda: Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            (
                                "clf",
                                MLPClassifier(
                                    hidden_layer_sizes=(256,),
                                    alpha=1e-2,
                                    max_iter=300,
                                    early_stopping=True,
                                    random_state=DEFAULT_SEED,
                                ),
                            ),
                        ]
                    ),
                )
            )

    summary = {
        "seed": DEFAULT_SEED,
        "classes": CLASSES,
        "backbone_metadata": backbone_metadata,
        "models": results,
    }
    save_json(summary, REPORTS_DIR / "cv_baselines_summary.json")
    print("\n=== 5-Fold Grouped CV Summary ===")
    for item in results:
        cv = item["cv_5fold_oof"]
        val = item["valid"]
        print(
            f"{item['model_id']:32s} | "
            f"CV Acc={cv['accuracy']:.4f} MacP={cv['macro_precision']:.4f} "
            f"MacF1={cv['macro_f1']:.4f} JuteF1={cv['per_class']['jute']['f1']:.4f} | "
            f"Valid(3cls) Acc={val['accuracy']:.4f} PresMacF1={val['present_macro_f1']:.4f}"
        )
    return summary


if __name__ == "__main__":
    run_baselines_and_cv()
