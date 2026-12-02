"""Regression-gated CPU active-learning trainer for Primary ViT-B/16 head."""

from __future__ import annotations

import copy
import json
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.ml.common import (
    CLASS_TO_IDX,
    CLASSES,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    MODELS_DIR,
    PROJECT_ROOT,
    build_eval_transform,
    build_train_transform,
    compute_balanced_class_weights,
    load_manifest,
    resolve_project_path,
    set_seed,
)
from src.ml.feedback_store import (
    export_retrain_batch,
    mark_feedback_status,
    read_feedback_dataframe,
    resolve_feedback_dir,
)
from src.ml.predictor import FiberPredictor

_RETRAIN_LOCK = threading.Lock()
CACHE_DIR = PROJECT_ROOT / "data" / "processed"


def _evaluate_head_accuracy(
    head: nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float]:
    """Return (accuracy, cross_entropy_loss) of a head module on cached embeddings."""
    head.eval()
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        logits = head(torch.from_numpy(features.astype(np.float32)))
        loss = float(criterion(logits, torch.from_numpy(labels.astype(np.int64))).item())
        preds = torch.argmax(logits, dim=1).numpy()
    acc = float((preds == labels).mean()) if len(labels) else 0.0
    return acc, loss


def _extract_feedback_embeddings(
    predictor: FiberPredictor,
    rows: pd.DataFrame,
    feedback_dir: Path,
    include_aug: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Extract clean and optional augmented 768-D features from pending feedback images."""
    model = predictor.models["primary"]
    pp = predictor.preprocess_config.get("primary", {})
    mean = tuple(pp.get("mean", (0.5, 0.5, 0.5)))
    std = tuple(pp.get("std", (0.5, 0.5, 0.5)))
    image_size = int(pp.get("image_size", DEFAULT_IMAGE_SIZE))

    eval_tf = build_eval_transform(mean=mean, std=std, image_size=image_size)
    train_tf = build_train_transform(mean=mean, std=std, image_size=image_size)

    clean_tensors: list[torch.Tensor] = []
    aug_tensors: list[torch.Tensor] = []
    labels: list[int] = []
    valid_ids: list[str] = []

    model.eval()
    for _, row in rows.iterrows():
        raw_path = str(row["image_path"])
        candidate = resolve_project_path(raw_path)
        if not candidate.exists():
            candidate = feedback_dir / "images" / f"{row['md5']}.jpg"
        if not candidate.exists():
            continue
        with Image.open(candidate) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        clean_tensors.append(eval_tf(rgb))
        if include_aug:
            aug_tensors.append(train_tf(rgb))
        labels.append(CLASS_TO_IDX[str(row["true_label"]).strip().lower()])
        valid_ids.append(str(row["feedback_id"]))

    if not clean_tensors:
        empty = np.zeros((0, 768), dtype=np.float32)
        return empty, empty, np.zeros((0,), dtype=np.int64), []

    with torch.no_grad():
        x_clean = model.forward_features(
            torch.stack(clean_tensors).to(predictor.device)
        ).cpu().numpy().astype(np.float32)
        if include_aug and aug_tensors:
            x_aug = model.forward_features(
                torch.stack(aug_tensors).to(predictor.device)
            ).cpu().numpy().astype(np.float32)
        else:
            x_aug = np.zeros((0, x_clean.shape[1]), dtype=np.float32)

    return x_clean, x_aug, np.asarray(labels, dtype=np.int64), valid_ids


def _train_head_steps(
    head: nn.Module,
    anchor_state: dict[str, torch.Tensor],
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weights: np.ndarray,
    epochs: int,
    lr: float,
    anchor_l2: float,
    batch_size: int = 64,
) -> None:
    """Fine-tune head weights with per-sample weights plus anchor L2 regularization."""
    head.train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1
    )
    criterion = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.02)

    ds = TensorDataset(
        torch.from_numpy(x_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.int64)),
        torch.from_numpy(sample_weights.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=min(batch_size, max(len(ds), 1)), shuffle=True, num_workers=0)

    for _ in range(epochs):
        for bx, by, bw in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = head(bx)
            per_sample_loss = criterion(logits, by)
            ce_loss = (per_sample_loss * bw).mean()
            anchor_pen = torch.tensor(0.0, dtype=torch.float32)
            for name, param in head.named_parameters():
                if name in anchor_state:
                    anchor_pen = anchor_pen + ((param - anchor_state[name]) ** 2).sum()
            loss = ce_loss + 0.5 * anchor_l2 * anchor_pen
            loss.backward()
            optimizer.step()
        scheduler.step()
    head.eval()


def _save_updated_checkpoints(
    head_state: dict[str, torch.Tensor],
    models_dir: Path,
    run_record: dict[str, Any],
) -> None:
    """Persist updated ViT-B/16 head weights atomically to head and full checkpoints."""
    cpu_head = {f"head.{k}" if not k.startswith("head.") else k: v.detach().cpu() for k, v in head_state.items()}
    head_path = models_dir / "primary_vit_b16_head.pt"
    if head_path.exists():
        ckpt = torch.load(head_path, map_location="cpu", weights_only=False)
        ckpt["head_state_dict"] = cpu_head
        history = list(ckpt.get("auto_retrain_history", []))
        history.append(run_record)
        ckpt["auto_retrain_history"] = history
        tmp_path = head_path.with_suffix(".pt.tmp")
        torch.save(ckpt, tmp_path)
        tmp_path.replace(head_path)

    full_path = models_dir / "primary_vit_b16.pt"
    if full_path.exists():
        full_ckpt = torch.load(full_path, map_location="cpu", weights_only=False)
        sd = dict(full_ckpt["state_dict"])
        for k, v in cpu_head.items():
            sd[k] = v
        full_ckpt["state_dict"] = sd
        history = list(full_ckpt.get("auto_retrain_history", []))
        history.append(run_record)
        full_ckpt["auto_retrain_history"] = history
        tmp_full = full_path.with_suffix(".pt.tmp")
        torch.save(full_ckpt, tmp_full)
        tmp_full.replace(full_path)


def auto_retrain_from_feedback(
    predictor: FiberPredictor | None = None,
    feedback_dir: Path | None = None,
    models_dir: Path | None = None,
    cache_dir: Path | None = None,
    manifest_path: Path | None = None,
    epochs: int = 8,
    lr: float = 2e-4,
    feedback_sample_weight: float = 4.0,
    anchor_l2: float = 0.02,
) -> dict[str, Any]:
    """Incrementally retrain Primary ViT-B/16 head on pending feedback with regression gating."""
    t0 = time.perf_counter()
    fb_dir = resolve_feedback_dir(feedback_dir)
    mdl_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    c_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    m_path = Path(manifest_path) if manifest_path is not None else (PROJECT_ROOT / "data" / "processed" / "manifest.csv")

    with _RETRAIN_LOCK:
        set_seed(DEFAULT_SEED)
        df = read_feedback_dataframe(fb_dir)
        pending_df = df[(df["retrain_status"] == "pending") & (df["true_label"].isin(CLASSES))].copy()
        if pending_df.empty:
            return {
                "status": "noop",
                "reason": "no_pending_feedback",
                "trained_count": 0,
                "skipped_test_leak_count": 0,
                "accepted": False,
                "duration_seconds": round(time.perf_counter() - t0, 3),
            }

        active_predictor = predictor or FiberPredictor(models_dir=mdl_dir, device="cpu")
        if "primary" not in active_predictor.models:
            return {
                "status": "skipped",
                "reason": "primary_model_not_loaded",
                "trained_count": 0,
                "skipped_test_leak_count": 0,
                "accepted": False,
                "duration_seconds": round(time.perf_counter() - t0, 3),
            }

        # Prevent accidental leakage if a user labeled a held-out test image from Quick Samples
        heldout_md5s: set[str] = set()
        manifest_df: pd.DataFrame | None = None
        if m_path.exists():
            manifest_df = load_manifest(m_path)
            heldout_md5s = set(
                manifest_df.loc[manifest_df["split"].isin(["test_phone", "test_kaggle"]), "md5"].astype(str)
            )

        leak_ids = [
            str(r["feedback_id"])
            for _, r in pending_df.iterrows()
            if str(r["md5"]) in heldout_md5s
        ]
        if leak_ids:
            mark_feedback_status(leak_ids, "skipped_test_leak", feedback_dir=fb_dir)

        trainable_df = pending_df[~pending_df["md5"].isin(heldout_md5s)].copy()
        if trainable_df.empty:
            export_retrain_batch(feedback_dir=fb_dir)
            return {
                "status": "noop",
                "reason": "only_heldout_test_samples_queued",
                "trained_count": 0,
                "skipped_test_leak_count": len(leak_ids),
                "accepted": False,
                "duration_seconds": round(time.perf_counter() - t0, 3),
            }

        x_fb_clean, x_fb_aug, y_fb, valid_fb_ids = _extract_feedback_embeddings(
            active_predictor, trainable_df, fb_dir, include_aug=True
        )
        if len(y_fb) == 0:
            return {
                "status": "noop",
                "reason": "feedback_images_missing_on_disk",
                "trained_count": 0,
                "skipped_test_leak_count": len(leak_ids),
                "accepted": False,
                "duration_seconds": round(time.perf_counter() - t0, 3),
            }

        # Include previously trained user feedback so cumulative corrections never get forgotten
        prev_df = df[
            (df["retrain_status"] == "trained")
            & (df["true_label"].isin(CLASSES))
            & (~df["md5"].isin(heldout_md5s))
        ].copy()
        if not prev_df.empty:
            x_prev_clean, x_prev_aug, y_prev, _ = _extract_feedback_embeddings(
                active_predictor, prev_df, fb_dir, include_aug=True
            )
        else:
            x_prev_clean = np.zeros((0, x_fb_clean.shape[1]), dtype=np.float32)
            x_prev_aug = np.zeros((0, x_fb_clean.shape[1]), dtype=np.float32)
            y_prev = np.zeros((0,), dtype=np.int64)

        head_copy = copy.deepcopy(active_predictor.models["primary"].head).cpu()
        anchor_state = {k: v.detach().clone() for k, v in head_copy.state_dict().items()}
        fb_acc_before, fb_loss_before = _evaluate_head_accuracy(head_copy, x_fb_clean, y_fb)

        cache_clean = c_dir / "cache_vit_base_patch16_224.npz"
        cache_aug = c_dir / "cache_vit_base_patch16_224_aug1.npz"

        phone_acc_before: float | None = None
        phone_acc_after: float | None = None
        mode = "anchor_adapter"

        if manifest_df is not None and cache_clean.exists():
            npz = np.load(cache_clean, allow_pickle=False)
            if np.array_equal(npz["image_id"], manifest_df["image_id"].to_numpy(dtype=str)):
                mode = "full_replay"
                all_emb = npz["features"].astype(np.float32)
                tr_mask = (manifest_df["split"] == "train").to_numpy()
                ph_mask = (manifest_df["split"] == "test_phone").to_numpy()

                x_tr = all_emb[tr_mask]
                y_tr = manifest_df.loc[tr_mask, "label_idx"].to_numpy(dtype=np.int64)
                x_phone = all_emb[ph_mask]
                y_phone = manifest_df.loc[ph_mask, "label_idx"].to_numpy(dtype=np.int64)

                phone_acc_before, _ = _evaluate_head_accuracy(head_copy, x_phone, y_phone)

                x_parts = [x_tr, x_fb_clean]
                y_parts = [y_tr, y_fb]
                base_cw = compute_balanced_class_weights(y_tr)
                w_parts = [
                    np.asarray([base_cw[idx] for idx in y_tr], dtype=np.float32),
                    np.asarray([base_cw[idx] * feedback_sample_weight for idx in y_fb], dtype=np.float32),
                ]

                if len(y_prev) > 0:
                    x_parts.append(x_prev_clean)
                    y_parts.append(y_prev)
                    w_parts.append(
                        np.asarray(
                            [base_cw[idx] * (feedback_sample_weight * 0.75) for idx in y_prev],
                            dtype=np.float32,
                        )
                    )
                    if len(x_prev_aug) > 0:
                        x_parts.append(x_prev_aug)
                        y_parts.append(y_prev)
                        w_parts.append(
                            np.asarray(
                                [base_cw[idx] * (feedback_sample_weight * 0.75) for idx in y_prev],
                                dtype=np.float32,
                            )
                        )

                if cache_aug.exists():
                    aug_npz = np.load(cache_aug, allow_pickle=False)
                    if np.array_equal(
                        aug_npz["image_id"],
                        manifest_df.loc[tr_mask, "image_id"].to_numpy(dtype=str),
                    ):
                        x_tr_aug = aug_npz["features"].astype(np.float32)
                        x_parts.append(x_tr_aug)
                        y_parts.append(y_tr)
                        w_parts.append(np.asarray([base_cw[idx] for idx in y_tr], dtype=np.float32))

                if len(x_fb_aug) > 0:
                    x_parts.append(x_fb_aug)
                    y_parts.append(y_fb)
                    w_parts.append(
                        np.asarray([base_cw[idx] * feedback_sample_weight for idx in y_fb], dtype=np.float32)
                    )

                x_fit = np.concatenate(x_parts, axis=0)
                y_fit = np.concatenate(y_parts, axis=0)
                w_fit = np.concatenate(w_parts, axis=0)

                _train_head_steps(
                    head=head_copy,
                    anchor_state=anchor_state,
                    x_train=x_fit,
                    y_train=y_fit,
                    sample_weights=w_fit,
                    epochs=epochs,
                    lr=lr,
                    anchor_l2=anchor_l2,
                )
                phone_acc_after, _ = _evaluate_head_accuracy(head_copy, x_phone, y_phone)

        if mode == "anchor_adapter":
            x_parts = [x_fb_clean]
            y_parts = [y_fb]
            w_parts = [np.ones(len(y_fb), dtype=np.float32)]
            if len(x_fb_aug) > 0:
                x_parts.append(x_fb_aug)
                y_parts.append(y_fb)
                w_parts.append(np.ones(len(y_fb), dtype=np.float32))
            if len(y_prev) > 0:
                x_parts.append(x_prev_clean)
                y_parts.append(y_prev)
                w_parts.append(np.full(len(y_prev), 0.75, dtype=np.float32))
            x_fit = np.concatenate(x_parts, axis=0)
            y_fit = np.concatenate(y_parts, axis=0)
            w_fit = np.concatenate(w_parts, axis=0)
            _train_head_steps(
                head=head_copy,
                anchor_state=anchor_state,
                x_train=x_fit,
                y_train=y_fit,
                sample_weights=w_fit,
                epochs=max(epochs, 12),
                lr=min(lr, 1.5e-4),
                anchor_l2=max(anchor_l2, 0.05),
            )

        fb_acc_after, fb_loss_after = _evaluate_head_accuracy(head_copy, x_fb_clean, y_fb)

        no_phone_regression = (
            phone_acc_before is None
            or phone_acc_after is None
            or (phone_acc_after >= phone_acc_before - 0.006)
        )
        fb_improved = (fb_acc_after >= fb_acc_before) or (fb_loss_after < fb_loss_before)
        accepted = bool(no_phone_regression and fb_improved)

        duration_s = round(time.perf_counter() - t0, 3)
        run_record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "mode": mode,
            "trained_count": len(valid_fb_ids),
            "skipped_test_leak_count": len(leak_ids),
            "feedback_acc_before": round(fb_acc_before, 4),
            "feedback_acc_after": round(fb_acc_after, 4),
            "feedback_loss_before": round(fb_loss_before, 4),
            "feedback_loss_after": round(fb_loss_after, 4),
            "phone_acc_before": round(phone_acc_before, 4) if phone_acc_before is not None else None,
            "phone_acc_after": round(phone_acc_after, 4) if phone_acc_after is not None else None,
            "accepted": accepted,
            "duration_seconds": duration_s,
        }

        if accepted:
            new_state = {k: v.detach().cpu() for k, v in head_copy.state_dict().items()}
            active_predictor.update_primary_head_state(new_state)
            _save_updated_checkpoints(new_state, mdl_dir, run_record)
            mark_feedback_status(valid_fb_ids, "trained", feedback_dir=fb_dir)
        else:
            mark_feedback_status(valid_fb_ids, "rejected_regression", feedback_dir=fb_dir)

        export_retrain_batch(feedback_dir=fb_dir)
        log_json_path = fb_dir / "auto_retrain_log.json"
        fb_dir.mkdir(parents=True, exist_ok=True)
        existing_runs: list[dict[str, Any]] = []
        if log_json_path.exists():
            try:
                existing_runs = json.loads(log_json_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                existing_runs = []
        existing_runs.append(run_record)
        log_json_path.write_text(json.dumps(existing_runs, indent=2), encoding="utf-8")

        return {
            "status": "trained" if accepted else "rejected",
            **run_record,
        }
