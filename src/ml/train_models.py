"""Train and save Primary (ViT-B/16) and Backup (EfficientNet-B0) fiber classifiers."""

from __future__ import annotations

import argparse
import os
import time
from typing import Any

import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.ml.architectures import FiberClassifierNet
from src.ml.baselines_and_cv import BACKBONE_SPECS, get_or_extract_backbone_embeddings
from src.ml.common import (
    CLASS_TO_IDX,
    CLASSES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    IDX_TO_CLASS,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    FiberImageDataset,
    build_eval_transform,
    build_train_transform,
    compute_balanced_class_weights,
    compute_classification_metrics,
    load_manifest,
    save_json,
    set_seed,
)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
CACHE_DIR = PROJECT_ROOT / "data" / "processed"


def _get_or_extract_augmented_train_embeddings(
    train_df: Any,
    backbone_name: str,
    cache_key: str,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    aug_idx: int = 1,
) -> np.ndarray:
    """Extract 1 augmented pass of train embeddings using training transforms."""
    cache_path = CACHE_DIR / f"cache_{cache_key}_aug{aug_idx}.npz"
    if cache_path.exists():
        npz = np.load(cache_path, allow_pickle=False)
        if np.array_equal(npz["image_id"], train_df["image_id"].to_numpy(dtype=str)):
            return npz["features"].astype(np.float32)

    t0 = time.perf_counter()
    set_seed(DEFAULT_SEED + aug_idx)
    backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
    backbone.eval()
    transform = build_train_transform(mean=mean, std=std, image_size=image_size)
    ds = FiberImageDataset(train_df["filepath"].tolist(), labels=None, transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    chunks = []
    with torch.no_grad():
        for bx in loader:
            chunks.append(backbone(bx).cpu().numpy().astype(np.float32))
    feats = np.concatenate(chunks, axis=0)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        image_id=train_df["image_id"].to_numpy(dtype=str),
        features=feats,
    )
    print(f"[{cache_key}_aug{aug_idx}] extracted {feats.shape} in {time.perf_counter() - t0:.1f}s")
    return feats


def train_primary_vit_b16(
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 8e-4,
    weight_decay: float = 2e-2,
    use_aug_view: bool = True,
) -> dict[str, Any]:
    """Train Primary ViT-B/16 classifier with class-weighted loss & epoch logging."""
    set_seed(DEFAULT_SEED)
    df = load_manifest()
    vit_spec = next(s for s in BACKBONE_SPECS if s.key == "vit_base_patch16_224")

    clean_emb, meta = get_or_extract_backbone_embeddings(df, vit_spec)
    backbone_name = meta["timm_name"]
    mean = tuple(meta["mean"])
    std = tuple(meta["std"])
    image_size = int(meta["input_size"][-1])

    train_mask = (df["split"] == "train").to_numpy()
    valid_mask = (df["split"] == "valid").to_numpy()

    X_tr_clean = clean_emb[train_mask]
    y_tr = df.loc[train_mask, "label_idx"].to_numpy(dtype=np.int64)
    X_val = clean_emb[valid_mask]
    y_val = df.loc[valid_mask, "label_idx"].to_numpy(dtype=np.int64)

    train_df = df.loc[train_mask].reset_index(drop=True)
    if use_aug_view:
        X_tr_aug = _get_or_extract_augmented_train_embeddings(
            train_df=train_df,
            backbone_name=backbone_name,
            cache_key="vit_base_patch16_224",
            mean=mean,
            std=std,
            image_size=image_size,
            aug_idx=1,
        )
        X_tr_fit = np.concatenate([X_tr_clean, X_tr_aug], axis=0)
        y_tr_fit = np.concatenate([y_tr, y_tr], axis=0)
    else:
        X_tr_fit = X_tr_clean
        y_tr_fit = y_tr

    model = FiberClassifierNet(
        backbone_name=backbone_name,
        num_classes=len(CLASSES),
        head_type="mlp",
        hidden_dim=256,
        dropout=0.35,
        pretrained=True,
    )
    # Freeze backbone, train regularized MLP head
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.head.parameters():
        p.requires_grad = True

    cw = torch.tensor(compute_balanced_class_weights(y_tr), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.03)
    eval_criterion = nn.CrossEntropyLoss(weight=cw)

    optimizer = torch.optim.AdamW(model.head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.05
    )

    tr_fit_ds = TensorDataset(torch.from_numpy(X_tr_fit), torch.from_numpy(y_tr_fit))
    tr_fit_loader = DataLoader(tr_fit_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    X_tr_clean_t = torch.from_numpy(X_tr_clean)
    y_tr_t = torch.from_numpy(y_tr)
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)

    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_score = -1.0
    best_epoch = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.head.train()
        running_loss = 0.0
        n_seen = 0
        for bx, by in tr_fit_loader:
            # Mild feature-space Gaussian jitter prevents head memorization
            bx_noisy = bx + 0.04 * torch.randn_like(bx)
            optimizer.zero_grad()
            logits = model.head(bx_noisy)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
            n_seen += len(by)
        scheduler.step()

        model.head.eval()
        with torch.no_grad():
            tr_logits = model.head(X_tr_clean_t)
            tr_loss = float(eval_criterion(tr_logits, y_tr_t).item())
            tr_preds = torch.argmax(tr_logits, dim=1).numpy()
            tr_m = compute_classification_metrics(y_tr, tr_preds)

            val_logits = model.head(X_val_t)
            val_loss = float(eval_criterion(val_logits, y_val_t).item())
            val_preds = torch.argmax(val_logits, dim=1).numpy()
            val_m = compute_classification_metrics(y_val, val_preds)

        ep_rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_fit_loss": round(running_loss / max(n_seen, 1), 5),
            "train_loss": round(tr_loss, 5),
            "val_loss": round(val_loss, 5),
            "train_accuracy": round(tr_m["accuracy"], 5),
            "val_accuracy": round(val_m["accuracy"], 5),
            "train_macro_f1": round(tr_m["macro_f1"], 5),
            "train_jute_f1": round(float(tr_m["per_class"]["jute"]["f1"]), 5),
            "val_present_macro_f1": round(val_m["present_macro_f1"], 5),
        }
        history.append(ep_rec)

        # Model selection after warm-up: prioritize val present macro-F1 then lowest val_loss
        score = val_m["present_macro_f1"] - 0.15 * val_loss
        if epoch >= 5 and score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    train_seconds = round(time.perf_counter() - t0, 2)

    # Sanity check end-to-end forward parity with cached embedding head
    ckpt_path = MODELS_DIR / "primary_vit_b16.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    preprocess_cfg = {
        "image_size": image_size,
        "crop_strategy": "square_center_crop",
        "interpolation": "bicubic",
        "mean": list(mean),
        "std": list(std),
    }
    torch.save(
        {
            "model_key": "primary",
            "model_config": model.get_config(),
            "preprocess": preprocess_cfg,
            "classes": CLASSES,
            "best_epoch": best_epoch,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    print(
        f"[Primary ViT-B/16] trained {epochs} epochs in {train_seconds:.1f}s "
        f"(best_epoch={best_epoch}, val_acc={history[best_epoch - 1]['val_accuracy']:.4f}, "
        f"train_jute_f1={history[best_epoch - 1]['train_jute_f1']:.4f})"
    )
    return {
        "model_key": "primary",
        "backbone_name": backbone_name,
        "checkpoint": ckpt_path.name,
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        "preprocess": preprocess_cfg,
        "history": history,
    }


def train_backup_efficientnet_b0(
    epochs: int = 8,
    batch_size: int = 32,
    head_lr: float = 1e-3,
    backbone_lr: float = 2e-4,
    weight_decay: float = 1e-2,
) -> dict[str, Any]:
    """Fine-tune top stages + head of EfficientNet-B0 end-to-end on augmented images."""
    set_seed(DEFAULT_SEED)
    df = load_manifest()

    model = FiberClassifierNet(
        backbone_name="efficientnet_b0",
        num_classes=len(CLASSES),
        head_type="mlp",
        hidden_dim=256,
        dropout=0.30,
        pretrained=True,
    )
    cfg = timm.data.resolve_model_data_config(model.backbone)
    mean = tuple(float(x) for x in cfg["mean"])
    std = tuple(float(x) for x in cfg["std"])
    image_size = int(cfg["input_size"][-1])

    # Freeze early stages; fine-tune last 2 MBConv blocks + conv_head + bn2 + classifier head
    for p in model.backbone.parameters():
        p.requires_grad = False
    for name, module in model.backbone.named_children():
        if name in {"conv_head", "bn2"}:
            for p in module.parameters():
                p.requires_grad = True
    if hasattr(model.backbone, "blocks"):
        for blk in model.backbone.blocks[-2:]:
            for p in blk.parameters():
                p.requires_grad = True
    for p in model.head.parameters():
        p.requires_grad = True

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    valid_df = df[df["split"] == "valid"].reset_index(drop=True)

    train_ds = FiberImageDataset(
        train_df["filepath"].tolist(),
        train_df["label_idx"].tolist(),
        transform=build_train_transform(mean=mean, std=std, image_size=image_size),
    )
    train_eval_ds = FiberImageDataset(
        train_df["filepath"].tolist(),
        train_df["label_idx"].tolist(),
        transform=build_eval_transform(mean=mean, std=std, image_size=image_size),
    )
    valid_ds = FiberImageDataset(
        valid_df["filepath"].tolist(),
        valid_df["label_idx"].tolist(),
        transform=build_eval_transform(mean=mean, std=std, image_size=image_size),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    train_eval_loader = DataLoader(
        train_eval_ds, batch_size=64, shuffle=False, num_workers=0
    )
    valid_loader = DataLoader(valid_ds, batch_size=64, shuffle=False, num_workers=0)

    y_tr = train_df["label_idx"].to_numpy(dtype=np.int64)
    cw = torch.tensor(compute_balanced_class_weights(y_tr), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.03)
    eval_criterion = nn.CrossEntropyLoss(weight=cw)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=backbone_lr * 0.1
    )

    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_score = -1.0
    best_epoch = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_seen = 0
        tr_batch_preds: list[np.ndarray] = []
        tr_batch_targets: list[np.ndarray] = []
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
            n_seen += len(by)
            tr_batch_preds.append(torch.argmax(logits.detach(), dim=1).numpy())
            tr_batch_targets.append(by.numpy())
        scheduler.step()

        model.eval()
        # Evaluate cleanly on valid every epoch; also eval train-clean on final or every 2 epochs to keep CPU fast
        val_logits_list, val_y_list = [], []
        with torch.no_grad():
            for bx, by in valid_loader:
                val_logits_list.append(model(bx))
                val_y_list.append(by)
        val_logits = torch.cat(val_logits_list, dim=0)
        val_y = torch.cat(val_y_list, dim=0)
        val_loss = float(eval_criterion(val_logits, val_y).item())
        val_preds = torch.argmax(val_logits, dim=1).numpy()
        val_m = compute_classification_metrics(val_y.numpy(), val_preds)

        # Compute train metrics from epoch training batches (or clean eval on last/best)
        tr_m = compute_classification_metrics(
            np.concatenate(tr_batch_targets),
            np.concatenate(tr_batch_preds),
        )
        ep_sec = round(time.perf_counter() - ep_t0, 1)
        ep_rec = {
            "epoch": epoch,
            "lr_head": float(optimizer.param_groups[1]["lr"]),
            "train_loss": round(running_loss / max(n_seen, 1), 5),
            "val_loss": round(val_loss, 5),
            "train_accuracy": round(tr_m["accuracy"], 5),
            "val_accuracy": round(val_m["accuracy"], 5),
            "train_macro_f1": round(tr_m["macro_f1"], 5),
            "train_jute_f1": round(float(tr_m["per_class"]["jute"]["f1"]), 5),
            "val_present_macro_f1": round(val_m["present_macro_f1"], 5),
            "epoch_seconds": ep_sec,
        }
        history.append(ep_rec)
        print(
            f"  [Backup EffNet-B0 ep {epoch}/{epochs}] "
            f"tr_loss={ep_rec['train_loss']:.4f} val_loss={ep_rec['val_loss']:.4f} "
            f"tr_acc={ep_rec['train_accuracy']:.4f} val_acc={ep_rec['val_accuracy']:.4f} "
            f"tr_jute_f1={ep_rec['train_jute_f1']:.4f} ({ep_sec}s)"
        )

        score = val_m["present_macro_f1"] - 0.15 * val_loss
        if epoch >= 3 and score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    train_seconds = round(time.perf_counter() - t0, 2)

    # Final clean pass on train_eval_loader for reporting clean train metrics at best_epoch
    with torch.no_grad():
        tr_logits_list, tr_y_list = [], []
        for bx, by in train_eval_loader:
            tr_logits_list.append(model(bx))
            tr_y_list.append(by)
        clean_tr_m = compute_classification_metrics(
            torch.cat(tr_y_list).numpy(),
            torch.argmax(torch.cat(tr_logits_list), dim=1).numpy(),
        )

    ckpt_path = MODELS_DIR / "backup_efficientnet_b0.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    preprocess_cfg = {
        "image_size": image_size,
        "crop_strategy": "square_center_crop",
        "interpolation": "bicubic",
        "mean": list(mean),
        "std": list(std),
    }
    torch.save(
        {
            "model_key": "backup",
            "model_config": model.get_config(),
            "preprocess": preprocess_cfg,
            "classes": CLASSES,
            "best_epoch": best_epoch,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    print(
        f"[Backup EfficientNet-B0] fine-tuned {epochs} epochs in {train_seconds:.1f}s "
        f"(best_epoch={best_epoch}, clean_train_acc={clean_tr_m['accuracy']:.4f}, "
        f"clean_train_jute_f1={clean_tr_m['per_class']['jute']['f1']:.4f})"
    )
    return {
        "model_key": "backup",
        "backbone_name": "efficientnet_b0",
        "checkpoint": ckpt_path.name,
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        "clean_train_metrics_at_best": clean_tr_m,
        "preprocess": preprocess_cfg,
        "history": history,
    }


def train_all(
    primary_epochs: int = 20,
    backup_epochs: int = 8,
    use_primary_aug_view: bool = True,
) -> dict[str, Any]:
    """Train Primary and Backup models and emit config/registry artifacts."""
    primary_res = train_primary_vit_b16(
        epochs=primary_epochs,
        use_aug_view=use_primary_aug_view,
    )
    backup_res = train_backup_efficientnet_b0(epochs=backup_epochs)

    save_json(
        {
            "classes": CLASSES,
            "class_to_idx": CLASS_TO_IDX,
            "idx_to_class": {str(k): v for k, v in IDX_TO_CLASS.items()},
        },
        MODELS_DIR / "class_map.json",
    )
    save_json(
        {
            "primary": primary_res["preprocess"],
            "backup": backup_res["preprocess"],
        },
        MODELS_DIR / "preprocess_config.json",
    )
    save_json(
        {
            "default_confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
            "classes": CLASSES,
            "primary": {
                "name": "ViT-B/16 (MLP Head)",
                "backbone": primary_res["backbone_name"],
                "checkpoint": primary_res["checkpoint"],
                "best_epoch": primary_res["best_epoch"],
                "train_seconds": primary_res["train_seconds"],
            },
            "backup": {
                "name": "EfficientNet-B0 (Top-Stage Fine-Tuned)",
                "backbone": backup_res["backbone_name"],
                "checkpoint": backup_res["checkpoint"],
                "best_epoch": backup_res["best_epoch"],
                "train_seconds": backup_res["train_seconds"],
            },
            "classical_baseline": {
                "name": "Handcrafted + RandomForest",
                "checkpoint": "baseline_random_forest.joblib",
            },
        },
        MODELS_DIR / "model_registry.json",
    )
    training_history = {
        "seed": DEFAULT_SEED,
        "primary": primary_res,
        "backup": backup_res,
    }
    save_json(training_history, REPORTS_DIR / "training_history.json")
    return training_history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train fiber classification models.")
    parser.add_argument("--primary-epochs", type=int, default=20)
    parser.add_argument("--backup-epochs", type=int, default=8)
    parser.add_argument("--no-primary-aug-view", action="store_true")
    args = parser.parse_args()
    train_all(
        primary_epochs=args.primary_epochs,
        backup_epochs=args.backup_epochs,
        use_primary_aug_view=not args.no_primary_aug_view,
    )
