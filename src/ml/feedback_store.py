"""Active-learning feedback persistence and Kaggle retrain batch export."""

from __future__ import annotations

import hashlib
import io
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from src.ml.common import CLASSES, PROJECT_ROOT

DEFAULT_FEEDBACK_DIR = PROJECT_ROOT / "data" / "feedback"

FEEDBACK_COLUMNS: list[str] = [
    "feedback_id",
    "timestamp_utc",
    "md5",
    "image_path",
    "model_used",
    "predicted_class",
    "raw_top_class",
    "confidence",
    "is_uncertain",
    "true_label",
    "is_correct",
    "user_note",
    "retrain_status",
]

RETRAIN_COLUMNS: list[str] = [
    "filepath",
    "label",
    "source",
    "split",
    "md5",
    "is_correct",
    "predicted_class",
    "confidence",
    "feedback_id",
    "timestamp_utc",
    "user_note",
]

_FEEDBACK_LOCK = threading.Lock()


def resolve_feedback_dir(feedback_dir: Path | None = None) -> Path:
    """Resolve the active feedback storage directory."""
    if feedback_dir is not None:
        return Path(feedback_dir)
    env_dir = os.environ.get("FIBER_FEEDBACK_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return DEFAULT_FEEDBACK_DIR


def _normalize_true_label(true_label: str) -> str:
    label = str(true_label).strip().lower()
    if label not in CLASSES:
        raise ValueError(f"Invalid true_label {true_label!r}. Must be one of {CLASSES}.")
    return label


def _normalize_image_and_md5(image_bytes_or_pil: bytes | bytearray | Image.Image) -> tuple[Image.Image, str]:
    """Validate an image payload and return EXIF-oriented RGB PIL image plus MD5 hex digest."""
    if isinstance(image_bytes_or_pil, (bytes, bytearray)):
        raw_bytes = bytes(image_bytes_or_pil)
        if not raw_bytes:
            raise ValueError("Image payload is empty.")
        try:
            with Image.open(io.BytesIO(raw_bytes)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(raw_bytes)) as im:
                rgb_img = ImageOps.exif_transpose(im).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            raise ValueError(f"Invalid image payload: {exc}") from exc
        md5_hex = hashlib.md5(raw_bytes).hexdigest()
        return rgb_img, md5_hex

    if isinstance(image_bytes_or_pil, Image.Image):
        rgb_img = ImageOps.exif_transpose(image_bytes_or_pil).convert("RGB")
        buf = io.BytesIO()
        rgb_img.save(buf, format="JPEG", quality=95)
        md5_hex = hashlib.md5(buf.getvalue()).hexdigest()
        return rgb_img, md5_hex

    raise TypeError(
        f"Expected bytes, bytearray, or PIL.Image.Image; got {type(image_bytes_or_pil).__name__}."
    )


def _format_stored_path(img_path: Path) -> str:
    """Return a clean POSIX path relative to PROJECT_ROOT when inside the repository."""
    try:
        return img_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return img_path.resolve().as_posix()


def _read_feedback_df(log_path: Path) -> pd.DataFrame:
    """Read feedback_log.csv safely, enforcing expected schema and dtypes."""
    if not log_path.exists():
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)
    df = pd.read_csv(log_path, dtype=str, keep_default_na=False)
    for col in FEEDBACK_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[FEEDBACK_COLUMNS]


def _parse_bool_cell(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes"}


def save_feedback(
    image_bytes_or_pil: bytes | bytearray | Image.Image,
    model_used: str,
    predicted_class: str,
    raw_top_class: str,
    confidence: float,
    is_uncertain: bool,
    true_label: str,
    user_note: str = "",
    feedback_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist or update a labeled active-learning sample cleanly and thread-safely."""
    true_label_norm = _normalize_true_label(true_label)
    rgb_img, md5_hex = _normalize_image_and_md5(image_bytes_or_pil)

    conf_val = float(confidence)
    if not (0.0 <= conf_val <= 1.0):
        raise ValueError(f"confidence must be within [0.0, 1.0], got {confidence!r}.")

    uncertain_flag = bool(is_uncertain)
    raw_top_norm = str(raw_top_class).strip().lower()
    pred_norm = str(predicted_class).strip().lower()
    is_correct = (not uncertain_flag) and (pred_norm == true_label_norm or raw_top_norm == true_label_norm)

    cleaned_note = " ".join(str(user_note or "").strip().splitlines())[:500]
    timestamp_utc = datetime.now(UTC).isoformat()

    base_dir = resolve_feedback_dir(feedback_dir)
    images_dir = base_dir / "images"
    log_path = base_dir / "feedback_log.csv"

    with _FEEDBACK_LOCK:
        images_dir.mkdir(parents=True, exist_ok=True)
        img_path = images_dir / f"{md5_hex}.jpg"
        if not img_path.exists():
            rgb_img.save(img_path, format="JPEG", quality=95)
        stored_image_path = _format_stored_path(img_path)

        df = _read_feedback_df(log_path)
        pending_mask = (df["md5"] == md5_hex) & (df["retrain_status"] == "pending")
        exact_mask = (df["md5"] == md5_hex) & (df["true_label"] == true_label_norm)
        match_mask = pending_mask | exact_mask

        if match_mask.any():
            idx = df.index[match_mask][0]
            feedback_id = str(df.at[idx, "feedback_id"]) or uuid.uuid4().hex[:12]
            existing_status = str(df.at[idx, "retrain_status"]) or "pending"
            row_data = {
                "feedback_id": feedback_id,
                "timestamp_utc": timestamp_utc,
                "md5": md5_hex,
                "image_path": stored_image_path,
                "model_used": str(model_used).strip(),
                "predicted_class": str(predicted_class).strip(),
                "raw_top_class": raw_top_norm,
                "confidence": f"{conf_val:.6f}",
                "is_uncertain": str(uncertain_flag),
                "true_label": true_label_norm,
                "is_correct": str(is_correct),
                "user_note": cleaned_note,
                "retrain_status": existing_status,
            }
            for col, val in row_data.items():
                df.at[idx, col] = val
        else:
            feedback_id = uuid.uuid4().hex[:12]
            row_data = {
                "feedback_id": feedback_id,
                "timestamp_utc": timestamp_utc,
                "md5": md5_hex,
                "image_path": stored_image_path,
                "model_used": str(model_used).strip(),
                "predicted_class": str(predicted_class).strip(),
                "raw_top_class": raw_top_norm,
                "confidence": f"{conf_val:.6f}",
                "is_uncertain": str(uncertain_flag),
                "true_label": true_label_norm,
                "is_correct": str(is_correct),
                "user_note": cleaned_note,
                "retrain_status": "pending",
            }
            df = pd.concat([df, pd.DataFrame([row_data])], ignore_index=True)

        df.to_csv(log_path, index=False)
        total_count = len(df)

    return {
        "feedback_id": feedback_id,
        "md5": md5_hex,
        "is_correct": is_correct,
        "true_label": true_label_norm,
        "total_feedback_count": total_count,
        "saved_image_path": stored_image_path,
    }


def get_feedback_summary(
    feedback_dir: Path | None = None,
    recent_limit: int = 20,
) -> dict[str, Any]:
    """Return aggregate active-learning counts, class distribution, and recent records."""
    base_dir = resolve_feedback_dir(feedback_dir)
    log_path = base_dir / "feedback_log.csv"

    with _FEEDBACK_LOCK:
        df = _read_feedback_df(log_path)

    per_true_label: dict[str, int] = {cls_name: 0 for cls_name in CLASSES}
    if df.empty:
        return {
            "total_count": 0,
            "confirmed_correct": 0,
            "corrected_mistakes": 0,
            "per_true_label": per_true_label,
            "recent_records": [],
            "ready_for_retrain": 0,
        }

    is_correct_series = df["is_correct"].map(_parse_bool_cell)
    confirmed_correct = int(is_correct_series.sum())
    total_count = len(df)
    corrected_mistakes = int(total_count - confirmed_correct)
    ready_for_retrain = int((df["retrain_status"] == "pending").sum())

    for cls_name in CLASSES:
        per_true_label[cls_name] = int((df["true_label"] == cls_name).sum())

    recent_df = df.sort_values(by="timestamp_utc", ascending=False).head(recent_limit)
    recent_records: list[dict[str, Any]] = []
    for _, row in recent_df.iterrows():
        try:
            conf_float = round(float(row["confidence"]), 4)
        except ValueError:
            conf_float = 0.0
        recent_records.append(
            {
                "feedback_id": row["feedback_id"],
                "timestamp_utc": row["timestamp_utc"],
                "md5": row["md5"],
                "image_path": row["image_path"],
                "model_used": row["model_used"],
                "predicted_class": row["predicted_class"],
                "raw_top_class": row["raw_top_class"],
                "confidence": conf_float,
                "is_uncertain": _parse_bool_cell(row["is_uncertain"]),
                "true_label": row["true_label"],
                "is_correct": _parse_bool_cell(row["is_correct"]),
                "user_note": row["user_note"],
                "retrain_status": row["retrain_status"],
            }
        )

    return {
        "total_count": total_count,
        "confirmed_correct": confirmed_correct,
        "corrected_mistakes": corrected_mistakes,
        "per_true_label": per_true_label,
        "recent_records": recent_records,
        "ready_for_retrain": ready_for_retrain,
    }


def export_retrain_batch(feedback_dir: Path | None = None) -> dict[str, Any]:
    """Export pending feedback entries to retrain_candidates.csv for Kaggle T4 retraining."""
    base_dir = resolve_feedback_dir(feedback_dir)
    log_path = base_dir / "feedback_log.csv"
    export_path = base_dir / "retrain_candidates.csv"

    with _FEEDBACK_LOCK:
        base_dir.mkdir(parents=True, exist_ok=True)
        df = _read_feedback_df(log_path)

        if df.empty:
            out_df = pd.DataFrame(columns=RETRAIN_COLUMNS)
        else:
            pending_df = df[
                (df["retrain_status"] == "pending") & (df["true_label"].isin(CLASSES))
            ].copy()
            if pending_df.empty:
                out_df = pd.DataFrame(columns=RETRAIN_COLUMNS)
            else:
                out_df = pd.DataFrame(
                    {
                        "filepath": pending_df["image_path"],
                        "label": pending_df["true_label"],
                        "source": "user_feedback",
                        "split": "feedback",
                        "md5": pending_df["md5"],
                        "is_correct": pending_df["is_correct"].map(_parse_bool_cell),
                        "predicted_class": pending_df["predicted_class"],
                        "confidence": pending_df["confidence"],
                        "feedback_id": pending_df["feedback_id"],
                        "timestamp_utc": pending_df["timestamp_utc"],
                        "user_note": pending_df["user_note"],
                    }
                )[RETRAIN_COLUMNS]

        out_df.to_csv(export_path, index=False)

    class_counts = {
        cls_name: int((out_df["label"] == cls_name).sum()) if not out_df.empty else 0
        for cls_name in CLASSES
    }
    return {
        "export_path": _format_stored_path(export_path),
        "exported_count": len(out_df),
        "class_counts": class_counts,
    }


def read_feedback_dataframe(feedback_dir: Path | None = None) -> pd.DataFrame:
    """Thread-safely read feedback_log.csv using the standard schema."""
    base_dir = resolve_feedback_dir(feedback_dir)
    log_path = base_dir / "feedback_log.csv"
    with _FEEDBACK_LOCK:
        return _read_feedback_df(log_path)


def mark_feedback_status(
    feedback_ids: list[str],
    status: str,
    feedback_dir: Path | None = None,
) -> int:
    """Thread-safely update retrain_status for a batch of feedback_ids."""
    if not feedback_ids:
        return 0
    base_dir = resolve_feedback_dir(feedback_dir)
    log_path = base_dir / "feedback_log.csv"
    target_ids = {str(fid) for fid in feedback_ids}
    updated = 0
    with _FEEDBACK_LOCK:
        df = _read_feedback_df(log_path)
        if df.empty:
            return 0
        mask = df["feedback_id"].isin(target_ids)
        updated = int(mask.sum())
        if updated > 0:
            df.loc[mask, "retrain_status"] = str(status)
            df.to_csv(log_path, index=False)
    return updated
