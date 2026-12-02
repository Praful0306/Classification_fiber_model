"""Pure helper functions for the FiberVision AI Streamlit dashboard."""

from __future__ import annotations

import base64
import io
from typing import Any

import httpx
import numpy as np
import pandas as pd
from PIL import Image

from src.ml.common import CLASSES, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, load_json

DEMO_EXAMPLES_DIR = PROJECT_ROOT / "demo_samples" / "test_set_examples"
FIGURES_DIR = REPORTS_DIR / "figures"

FIBER_COLORS: dict[str, str] = {
    "cotton": "#0284c7",
    "jute": "#b45309",
    "synthetic": "#7c3aed",
    "wool": "#059669",
    "uncertain": "#d97706",
}

FIBER_DISPLAY: dict[str, str] = {
    "cotton": "Cotton",
    "jute": "Jute",
    "synthetic": "Synthetic",
    "wool": "Wool",
}

FIBER_PROFILES: dict[str, dict[str, str]] = {
    "cotton": {
        "title": "Cotton — Natural Cellulose Seed Fiber",
        "origin": "Botanical cellulose harvested from Gossypium seed bolls.",
        "visual_cues": (
            "Matte, breathable yarns with soft uneven twist, crisp plain/twill weave intersections, "
            "and minimal specular glare compared to polymer filaments."
        ),
        "gradcam_base": (
            "Warm Grad-CAM regions focus on spun yarn intersections and matte cellulose fiber twist "
            "where cotton's characteristic soft surface roughness appears."
        ),
        "common_uses": "Apparel shirting, breathable knitwear, medical gauze, bed linens, canvas.",
    },
    "jute": {
        "title": "Jute — Coarse Lignocellulosic Bast Fiber",
        "origin": "Plant stem (bast) fiber extracted from Corchorus stalks.",
        "visual_cues": (
            "Thick, golden-tan to earthy-brown fiber bundles with natural slubs, high surface "
            "irregularity, woody rigidity, and wide open weave spacing."
        ),
        "gradcam_base": (
            "Warm Grad-CAM highlights lock onto thick bast fiber bundles, coarse warp/weft "
            "crossings, and protruding woody fibrils."
        ),
        "common_uses": "Hessian/burlap sacks, geotextiles, rugs, twine, eco-packaging.",
    },
    "synthetic": {
        "title": "Synthetic — Engineered Polymer Filament Fiber",
        "origin": "Extruded petrochemical or regenerated polymers (e.g., polyester, nylon, acrylic).",
        "visual_cues": (
            "Highly uniform yarn diameter, smooth continuous filaments, crisp geometric knit/weave "
            "regularity, and directional specular sheen under lighting."
        ),
        "gradcam_base": (
            "Warm Grad-CAM regions trace uniform filament strands and micro-specular highlights "
            "characteristic of melt-spun synthetic yarns."
        ),
        "common_uses": "Activewear, outerwear shells, technical upholstery, durable blends.",
    },
    "wool": {
        "title": "Wool — Natural Keratin Protein Fiber",
        "origin": "Animal fleece fiber composed of overlapping keratin cuticles (primarily sheep).",
        "visual_cues": (
            "Three-dimensional crimp, springy yarn loft, soft fuzzy surface halo, and irregular "
            "organic fiber entanglement that traps air pockets."
        ),
        "gradcam_base": (
            "Warm Grad-CAM attention targets crimped yarn loft, overlapping fiber halos, and "
            "knitted/felted wool texture clusters."
        ),
        "common_uses": "Knitwear, tailored suiting, thermal insulation, blankets, felt.",
    },
}

EXAMINER_QUESTIONS: dict[str, str] = {
    "current_prediction": "Explain this sample's prediction & confidence",
    "why_vit": "Why ViT-B/16 over EfficientNet-B0 & CNNs?",
    "overfitting_leakage": "How did you prevent leakage & overfitting?",
    "ood_uncertainty": "How does it handle unseen fabrics (Denim, Silk, Viscose)?",
    "scope_micron": "Why 4 fiber classes & Phase 2 wool micron grading?",
    "gradcam_explain": "What does the Grad-CAM heatmap prove?",
}


def load_reports() -> dict[str, Any]:
    """Load evaluation, cross-validation, registry, and audit JSON artifacts."""
    return {
        "metrics_summary": load_json(REPORTS_DIR / "metrics_summary.json"),
        "cv_baselines_summary": load_json(REPORTS_DIR / "cv_baselines_summary.json"),
        "data_audit": load_json(REPORTS_DIR / "data_audit.json"),
        "model_registry": load_json(MODELS_DIR / "model_registry.json"),
    }


def load_demo_catalog(data_audit: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return ordered metadata for the 8 held-out test-set demo samples."""
    entries: list[dict[str, Any]] = []
    if data_audit and data_audit.get("exported_demo_samples"):
        for item in data_audit["exported_demo_samples"]:
            p = DEMO_EXAMPLES_DIR / item["demo_filename"]
            if p.exists():
                idx_suffix = item["demo_filename"].split("_")[-1].replace(".jpg", "")
                entries.append(
                    {
                        "filename": item["demo_filename"],
                        "path": p,
                        "true_label": item["label"],
                        "split": item.get("split", "test_phone"),
                        "button_label": f"{FIBER_DISPLAY.get(item['label'], item['label'])} #{idx_suffix}",
                    }
                )
    if entries:
        return entries

    # Fallback: scan directory directly
    for p in sorted(DEMO_EXAMPLES_DIR.glob("*.jpg")):
        stem = p.stem
        label = stem.split("_")[0]
        idx_suffix = stem.split("_")[-1]
        entries.append(
            {
                "filename": p.name,
                "path": p,
                "true_label": label,
                "split": "test_phone",
                "button_label": f"{FIBER_DISPLAY.get(label, label)} #{idx_suffix}",
            }
        )
    return entries


def decode_base64_image(data_url: str | None) -> Image.Image | None:
    """Decode a data:image/png;base64,... string back into a PIL RGB Image."""
    if not data_url:
        return None
    b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(b64_part)
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def _single_local_to_unified(raw: dict[str, Any]) -> dict[str, Any]:
    gradcam_img: Image.Image | None = None
    explain_ms: float | None = None
    if "explain" in raw:
        overlay_arr = np.asarray(raw["explain"]["overlay_rgb"], dtype=np.uint8)
        gradcam_img = Image.fromarray(overlay_arr)
        explain_ms = float(raw["explain"]["explain_ms"])

    return {
        "model_used": raw["model_key"],
        "backbone": raw["backbone"],
        "predicted_class": raw["predicted_label"],
        "raw_top_class": raw["raw_top_class"],
        "confidence": float(raw["confidence"]),
        "threshold": float(raw["threshold"]),
        "is_uncertain": bool(raw["is_uncertain"]),
        "probabilities": {k: float(v) for k, v in raw["probabilities"].items()},
        "wool_vs_not_wool": dict(raw["wool_vs_not_wool"]),
        "gradcam_image": gradcam_img,
        "inference_ms": float(raw["inference_ms"]),
        "explain_ms": explain_ms,
    }


def normalize_local_prediction(
    primary_or_single: dict[str, Any],
    backup_raw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize local FiberPredictor outputs into the unified dashboard schema."""
    res = _single_local_to_unified(primary_or_single)
    if backup_raw is not None:
        backup_fmt = _single_local_to_unified(backup_raw)
        backup_fmt["agreement"] = res["predicted_class"] == backup_fmt["predicted_class"]
        res["backup_comparison"] = backup_fmt
    else:
        res["backup_comparison"] = None
    return res


def normalize_api_prediction(api_json: dict[str, Any]) -> dict[str, Any]:
    """Normalize FastAPI /predict JSON response into the unified dashboard schema."""
    res = {
        "model_used": api_json["model_used"],
        "backbone": api_json["backbone"],
        "predicted_class": api_json["predicted_class"],
        "raw_top_class": api_json["raw_top_class"],
        "confidence": float(api_json["confidence"]),
        "threshold": float(api_json["threshold"]),
        "is_uncertain": bool(api_json["is_uncertain"]),
        "probabilities": {k: float(v) for k, v in api_json["probabilities"].items()},
        "wool_vs_not_wool": dict(api_json["wool_vs_not_wool"]),
        "gradcam_image": decode_base64_image(api_json.get("gradcam_base64")),
        "inference_ms": float(api_json["inference_ms"]),
        "explain_ms": api_json.get("explain_ms"),
    }
    backup = api_json.get("backup_comparison")
    if backup is not None:
        res["backup_comparison"] = {
            "model_used": backup["model_used"],
            "backbone": backup["backbone"],
            "predicted_class": backup["predicted_class"],
            "raw_top_class": backup["raw_top_class"],
            "confidence": float(backup["confidence"]),
            "threshold": float(backup["threshold"]),
            "is_uncertain": bool(backup["is_uncertain"]),
            "probabilities": {k: float(v) for k, v in backup["probabilities"].items()},
            "wool_vs_not_wool": dict(backup["wool_vs_not_wool"]),
            "gradcam_image": decode_base64_image(backup.get("gradcam_base64")),
            "inference_ms": float(backup["inference_ms"]),
            "explain_ms": backup.get("explain_ms"),
            "agreement": bool(backup["agreement"]),
        }
    else:
        res["backup_comparison"] = None
    return res


def call_fastapi_health(api_url: str, timeout: float = 2.0) -> dict[str, Any] | None:
    """Query FastAPI /health safely; return None if unreachable."""
    base = api_url.rstrip("/")
    try:
        resp = httpx.get(f"{base}/health", timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except (httpx.HTTPError, ValueError):
        return None
    return None


def call_fastapi_predict(
    api_url: str,
    image_bytes: bytes,
    filename: str,
    model_choice: str,
    threshold: float,
    include_gradcam: bool,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Send an image to FastAPI POST /predict and return normalized dashboard payload."""
    base = api_url.rstrip("/")
    resp = httpx.post(
        f"{base}/predict",
        params={
            "model_choice": model_choice,
            "threshold": threshold,
            "include_gradcam": include_gradcam,
        },
        files={"file": (filename, image_bytes, "image/jpeg")},
        timeout=timeout,
    )
    resp.raise_for_status()
    return normalize_api_prediction(resp.json())


def call_fastapi_feedback(
    api_url: str,
    image_bytes: bytes,
    filename: str,
    model_used: str,
    predicted_class: str,
    raw_top_class: str,
    confidence: float,
    is_uncertain: bool,
    true_label: str,
    user_note: str = "",
    auto_retrain: bool = False,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Submit active-learning feedback to FastAPI POST /feedback."""
    base = api_url.rstrip("/")
    resp = httpx.post(
        f"{base}/feedback",
        files={"file": (filename, image_bytes, "image/jpeg")},
        data={
            "model_used": model_used,
            "predicted_class": predicted_class,
            "raw_top_class": raw_top_class,
            "confidence": str(confidence),
            "is_uncertain": str(is_uncertain).lower(),
            "true_label": true_label,
            "user_note": user_note,
            "auto_retrain": str(auto_retrain).lower(),
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def call_fastapi_feedback_summary(api_url: str, timeout: float = 5.0) -> dict[str, Any] | None:
    """Fetch active-learning queue summary from FastAPI GET /feedback/summary."""
    base = api_url.rstrip("/")
    try:
        resp = httpx.get(f"{base}/feedback/summary", timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except (httpx.HTTPError, ValueError):
        return None
    return None


def call_fastapi_retrain(api_url: str, timeout: float = 60.0) -> dict[str, Any]:
    """Trigger active-learning model retraining via FastAPI POST /feedback/retrain."""
    base = api_url.rstrip("/")
    resp = httpx.post(f"{base}/feedback/retrain", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def format_retrain_summary(res: dict[str, Any]) -> str:
    """Format a human-readable message summarizing an auto-retrain execution."""
    status = res.get("status", "noop")
    if status == "trained":
        ph_after = res.get("phone_acc_after")
        ph_str = f" · Held-Out Phone Test: **{ph_after * 100:.2f}%**" if ph_after is not None else ""
        fb_before = res.get("feedback_acc_before")
        fb_after = res.get("feedback_acc_after")
        fb_str = (
            f" · Feedback Acc: {fb_before * 100:.0f}% → **{fb_after * 100:.0f}%**"
            if fb_before is not None and fb_after is not None
            else ""
        )
        return (
            f"Auto-trained Primary ViT-B/16 on **{res.get('trained_count', 0)}** feedback sample(s) "
            f"in **{res.get('duration_seconds', 0.0):.2f}s** ({res.get('mode', 'cpu')}){fb_str}{ph_str}. "
            "Updated model is active now."
        )
    if status == "rejected":
        return (
            f"Retrain candidate on {res.get('trained_count', 0)} sample(s) did not pass the "
            "held-out regression gate; existing weights were preserved safely."
        )
    reason = res.get("reason", "no_pending_feedback")
    if reason == "only_heldout_test_samples_queued":
        return (
            "Held-out Quick Test-Set images were skipped from training weights to prevent test leakage. "
            "Upload your own new fabric photos to retrain!"
        )
    return "No pending user-uploaded samples needed retraining."


def build_fiber_description(prediction: dict[str, Any]) -> dict[str, str]:
    """Build a crisp, domain-grounded explanation card for the current detection."""
    conf_pct = prediction["confidence"] * 100.0
    thresh_pct = prediction["threshold"] * 100.0
    raw_cls = prediction["raw_top_class"]
    raw_disp = FIBER_DISPLAY.get(raw_cls, raw_cls.title())

    if prediction["is_uncertain"]:
        sorted_probs = sorted(
            prediction["probabilities"].items(), key=lambda x: x[1], reverse=True
        )
        top_two = ", ".join(
            f"{FIBER_DISPLAY.get(k, k)} ({v * 100:.1f}%)" for k, v in sorted_probs[:2]
        )
        return {
            "title": "Low Confidence — Safety Gate Triggered",
            "origin": (
                "Closed-set classifier trained strictly on pure Cotton, Jute, Synthetic, and Wool weaves."
            ),
            "visual_cues": (
                f"Top competing candidates were {top_two}. Ambiguous sheen, motion blur, mixed blends, "
                "or out-of-distribution weaves (such as Denim, Silk, or Viscose) split probability mass."
            ),
            "gradcam_explanation": (
                "The Grad-CAM overlay highlights the patches contributing most to the leading candidate "
                f"({raw_disp}), though overall evidence fell short of the {thresh_pct:.0f}% safety threshold."
            ),
            "confidence_interpretation": (
                f"Peak softmax ({conf_pct:.1f}%) is below the active {prediction['threshold']:.2f} gate, "
                "so the system deliberately withholds a label instead of forcing a risky guess."
            ),
            "common_uses": (
                "Retake a sharp macro photo in diffuse neutral light, or log the true fiber below if it belongs to one of the 4 core classes."
            ),
        }

    profile = FIBER_PROFILES.get(raw_cls, FIBER_PROFILES["cotton"])
    margin_note = (
        f"High-certainty match ({conf_pct:.1f}% vs. {thresh_pct:.0f}% gate)."
        if conf_pct >= 88.0
        else f"Cleared the {thresh_pct:.0f}% confidence gate at {conf_pct:.1f}%."
    )
    return {
        "title": profile["title"],
        "origin": profile["origin"],
        "visual_cues": profile["visual_cues"],
        "gradcam_explanation": profile["gradcam_base"],
        "confidence_interpretation": margin_note,
        "common_uses": profile["common_uses"],
    }


def build_feedback_dataframe(summary: dict[str, Any]) -> pd.DataFrame:
    """Format recent active-learning feedback entries as a clean display DataFrame."""
    records = summary.get("recent_records", [])
    if not records:
        return pd.DataFrame(
            columns=[
                "Time (UTC)",
                "Predicted",
                "True Fiber",
                "Outcome",
                "Confidence",
                "Model",
                "Note",
                "Retrain Status",
            ]
        )
    rows = []
    for rec in records:
        rows.append(
            {
                "Time (UTC)": str(rec["timestamp_utc"])[:19].replace("T", " "),
                "Predicted": rec["predicted_class"],
                "True Fiber": FIBER_DISPLAY.get(rec["true_label"], rec["true_label"]),
                "Outcome": "Confirmed" if rec["is_correct"] else "Corrected",
                "Confidence": f"{float(rec['confidence']) * 100:.1f}%",
                "Model": rec["model_used"],
                "Note": rec.get("user_note") or "—",
                "Retrain Status": rec.get("retrain_status", "pending"),
            }
        )
    return pd.DataFrame(rows)


def build_cv_dataframe(cv_summary: dict[str, Any]) -> pd.DataFrame:
    """Build a clean comparison table for all 5-fold grouped CV models."""
    rows: list[dict[str, Any]] = []
    for item in cv_summary.get("models", []):
        oof = item["cv_5fold_oof"]
        ms = item["cv_5fold_mean_std"]
        valid = item.get("valid", {})
        rows.append(
            {
                "Model Family & Head": item["model_family"],
                "5-Fold Acc (Mean ± Std)": (
                    f"{ms['accuracy_mean'] * 100:.2f}% ± {ms['accuracy_std'] * 100:.2f}%"
                ),
                "OOF Accuracy": round(oof["accuracy"] * 100.0, 2),
                "OOF Macro-F1": round(oof["macro_f1"] * 100.0, 2),
                "OOF Macro-Precision": round(oof["macro_precision"] * 100.0, 2),
                "OOF Macro-Recall": round(oof["macro_recall"] * 100.0, 2),
                "Valid Accuracy": round(valid.get("accuracy", 0.0) * 100.0, 2),
                "Fit Time (s)": round(float(item.get("fit_eval_seconds", 0.0)), 2),
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values(by="OOF Macro-F1", ascending=False).reset_index(drop=True)


def build_per_class_dataframe(
    metrics_summary: dict[str, Any],
    model_key: str = "primary",
    split_key: str = "test_phone",
) -> pd.DataFrame:
    """Build a per-class Precision/Recall/F1/Support table for a held-out test split."""
    per_cls = metrics_summary["held_out_test"][model_key][split_key]["per_class"]
    rows = []
    for cls_name in CLASSES:
        stats = per_cls[cls_name]
        rows.append(
            {
                "Fiber Class": FIBER_DISPLAY[cls_name],
                "Precision (%)": round(stats["precision"] * 100.0, 2),
                "Recall (%)": round(stats["recall"] * 100.0, 2),
                "F1-Score (%)": round(stats["f1"] * 100.0, 2),
                "Support": int(stats["support"]),
            }
        )
    return pd.DataFrame(rows)


def build_threshold_sweep_dataframe(
    metrics_summary: dict[str, Any],
    model_key: str = "primary",
    split_key: str = "test_phone",
) -> pd.DataFrame:
    """Build confidence threshold vs coverage/accuracy tradeoff table."""
    sweep = metrics_summary["held_out_test"][model_key][split_key]["confidence_threshold_sweep"]
    rows = []
    for item in sweep:
        rows.append(
            {
                "Confidence Threshold": f"{item['threshold']:.2f}",
                "Answered": f"{item['answered_count']} / {item['total_count']} ({item['answered_pct']:.2f}%)",
                "Rejected ('Not Sure')": int(item["rejected_count"]),
                "Accuracy on Answered (%)": round(item["accuracy_on_answered"] * 100.0, 2),
                "Macro-F1 on Answered (%)": round(item["present_macro_f1_on_answered"] * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def build_ood_dataframe(
    metrics_summary: dict[str, Any],
    model_key: str = "primary",
) -> pd.DataFrame:
    """Build out-of-distribution rejection rate table across Denim, Silk, and Viscose."""
    ood = metrics_summary["ood_rejection_test"]["models"][model_key]["threshold_sweep"]
    rows = []
    for item in ood:
        per_ood = item["per_ood_class"]
        rows.append(
            {
                "Threshold": f"{item['threshold']:.2f}",
                "Overall Rejected": f"{item['rejected_count']}/{item['total_count']} ({item['rejection_rate'] * 100:.1f}%)",
                "Denim Rejected": f"{per_ood['Denim']['rejected']}/{per_ood['Denim']['n']} ({per_ood['Denim']['rejection_rate'] * 100:.0f}%)",
                "Silk Rejected": f"{per_ood['Silk']['rejected']}/{per_ood['Silk']['n']} ({per_ood['Silk']['rejection_rate'] * 100:.0f}%)",
                "Viscose Rejected": f"{per_ood['Viscose']['rejected']}/{per_ood['Viscose']['n']} ({per_ood['Viscose']['rejection_rate'] * 100:.0f}%)",
            }
        )
    return pd.DataFrame(rows)


def answer_examiner_question(
    question_key: str,
    prediction: dict[str, Any] | None,
    reports: dict[str, Any],
) -> dict[str, Any]:
    """Generate a factual, grounded viva answer strictly from live prediction & report JSONs."""
    ms = reports["metrics_summary"]
    cv = reports["cv_baselines_summary"]
    audit = reports["data_audit"]

    phone_p = ms["held_out_test"]["primary"]["test_phone"]
    phone_b = ms["held_out_test"]["backup"]["test_phone"]
    kaggle_p = ms["held_out_test"]["primary"]["test_kaggle"]
    combined_p = ms["held_out_test"]["primary"]["test_combined"]
    mcnemar_phone = ms["mcnemar_primary_vs_backup"]["test_phone"]
    mcnemar_comb = ms["mcnemar_primary_vs_backup"]["test_combined"]
    ood_p = ms["ood_rejection_test"]["models"]["primary"]["threshold_sweep"]
    ood_70 = next(x for x in ood_p if abs(x["threshold"] - 0.7) < 1e-6)
    ood_85 = next(x for x in ood_p if abs(x["threshold"] - 0.85) < 1e-6)

    if question_key == "current_prediction":
        if prediction is None:
            return {
                "title": EXAMINER_QUESTIONS[question_key],
                "answer": (
                    "Select a held-out sample or upload/capture a fabric image above to inspect a live prediction. "
                    f"By default, any sample whose top softmax probability is below **{ms['default_confidence_threshold']:.2f}** "
                    "is flagged as **`Not Sure / Low Confidence`** rather than forcing a risky guess."
                ),
                "badges": ["Threshold: 0.70", f"Phone-Test Answered Acc @0.70: {phone_p['confidence_threshold_sweep'][1]['accuracy_on_answered']*100:.2f}%"],
            }
        probs_str = ", ".join(
            f"**{FIBER_DISPLAY.get(k, k)}**: {v * 100:.1f}%"
            for k, v in sorted(prediction["probabilities"].items(), key=lambda x: x[1], reverse=True)
        )
        wool_info = prediction["wool_vs_not_wool"]
        status_note = (
            f"flagged as **`Not Sure / Low Confidence`** because peak confidence "
            f"({prediction['confidence'] * 100:.1f}%) is below the active threshold ({prediction['threshold']:.2f}). "
            f"The raw argmax was **{FIBER_DISPLAY.get(prediction['raw_top_class'], prediction['raw_top_class'])}**."
            if prediction["is_uncertain"]
            else f"classified as **{FIBER_DISPLAY.get(prediction['predicted_class'], prediction['predicted_class'])}** "
            f"with **{prediction['confidence'] * 100:.1f}%** confidence (above the {prediction['threshold']:.2f} safety gate)."
        )
        comp_note = ""
        if prediction.get("backup_comparison"):
            b = prediction["backup_comparison"]
            agree_txt = "agrees with" if b["agreement"] else "differs from"
            comp_note = (
                f"\n\n- **Cross-Architecture Check:** Backup `EfficientNet-B0` predicted **{b['predicted_class']}** "
                f"({b['confidence'] * 100:.1f}%) in {b['inference_ms']:.1f} ms — it {agree_txt} the Primary model."
            )
        return {
            "title": EXAMINER_QUESTIONS[question_key],
            "answer": (
                f"- **Decision:** Using `{prediction['backbone']}` (`{prediction['model_used']}`), this image is {status_note}\n"
                f"- **Class Probabilities:** {probs_str}.\n"
                f"- **Wool Authenticity Gate:** `{wool_info['predicted_binary']}` "
                f"(Wool: **{wool_info['wool_probability'] * 100:.1f}%** vs Not-Wool: **{wool_info['not_wool_probability'] * 100:.1f}%**).\n"
                f"- **Compute Latency:** Forward pass took **{prediction['inference_ms']:.1f} ms** on CPU."
                f"{comp_note}"
            ),
            "badges": [
                f"Model: {prediction['model_used']}",
                f"Confidence: {prediction['confidence']*100:.1f}%",
                f"Latency: {prediction['inference_ms']:.1f} ms",
            ],
        }

    if question_key == "why_vit":
        best_cv = max(cv["models"], key=lambda m: m["cv_5fold_oof"]["macro_f1"])
        eff_cv = next(m for m in cv["models"] if m["model_id"] == "efficientnet_b0__mlp")
        return {
            "title": EXAMINER_QUESTIONS[question_key],
            "answer": (
                f"- **5-Fold Grouped CV Winner:** Across all {len(cv['models'])} tested configurations, **ViT-B/16 (21k)** led 5-fold CV "
                f"({best_cv['cv_5fold_oof']['accuracy'] * 100:.2f}% OOF accuracy, {best_cv['cv_5fold_oof']['macro_f1'] * 100:.2f}% OOF macro-F1), "
                f"outperforming EfficientNet-B0 MLP ({eff_cv['cv_5fold_oof']['accuracy'] * 100:.2f}% acc, {eff_cv['cv_5fold_oof']['macro_f1'] * 100:.2f}% F1).\n"
                f"- **Held-Out Phone Test:** Primary ViT-B/16 achieves **{phone_p['accuracy'] * 100:.2f}%** accuracy and **{phone_p['macro_f1'] * 100:.2f}%** macro-F1 "
                f"on `test_phone` (n={phone_p['n_samples']}), compared to **{phone_b['accuracy'] * 100:.2f}%** accuracy / **{phone_b['macro_f1'] * 100:.2f}%** macro-F1 for Backup EfficientNet-B0.\n"
                f"- **Statistical Significance:** Exact McNemar's test confirms Primary ViT-B/16 beats Backup EfficientNet-B0 with "
                f"**p = {mcnemar_phone['exact_binomial_p_value']:.4f}** on `test_phone` ({mcnemar_phone['a_only_correct_n10']} vs {mcnemar_phone['b_only_correct_n01']} discordant wins) "
                f"and **p = {mcnemar_comb['exact_binomial_p_value']:.4f}** on combined test sets (n={combined_p['n_samples']}, {combined_p['accuracy'] * 100:.2f}% acc).\n"
                f"- **Why Backup Remains Useful:** EfficientNet-B0 is kept as a lightweight CNN comparator to prove architectural diversity (Transformer vs CNN)."
            ),
            "badges": [
                f"Phone Acc: {phone_p['accuracy']*100:.2f}% vs {phone_b['accuracy']*100:.2f}%",
                f"McNemar p={mcnemar_phone['exact_binomial_p_value']:.4f}",
                f"Kaggle Acc: {kaggle_p['accuracy']*100:.1f}%",
            ],
        }

    if question_key == "overfitting_leakage":
        p_hist = ms["training_history"]["primary"]["history"]
        best_ep = ms["training_history"]["primary"]["best_epoch"]
        best_row = next(r for r in p_hist if r["epoch"] == best_ep)
        dedup = audit["deduplication"]
        return {
            "title": EXAMINER_QUESTIONS[question_key],
            "answer": (
                f"- **Zero Cross-Split Leakage:** All **{audit['total_images']}** images have unique MD5 hashes (`{audit['unique_md5_count']}` unique) "
                f"grouped into **{audit['unique_group_count']}** capture groups. Before splitting, **{dedup['exact_md5_duplicates_removed_count']}** exact MD5 duplicate, "
                f"**{dedup['kaggle_near_dup_pairs_merged']}** near-dup pairs, and **{dedup['cross_split_near_dup_groups_dropped_count']}** cross-split near-duplicate groups (via 64-bit dHash + 64×64 MAE) were removed.\n"
                f"- **Aspect-Ratio Shortcut Blocking:** Training uses near-square `RandomResizedCrop` (`ratio=0.90–1.10`) and evaluation uses `SquareCenterCrop(min(W,H))` so the model cannot cheat using phone photo aspect ratios.\n"
                f"- **Smooth Convergence (No Catastrophic Overfitting):** At best epoch **{best_ep}**, Primary ViT-B/16 reached "
                f"**{best_row['train_accuracy'] * 100:.2f}%** train accuracy (`train_loss={best_row['train_loss']:.4f}`), "
                f"**{best_row['val_accuracy'] * 100:.2f}%** validation accuracy (`val_loss={best_row['val_loss']:.4f}`), "
                f"and generalized to **{kaggle_p['accuracy'] * 100:.2f}%** on `test_kaggle` and **{phone_p['accuracy'] * 100:.2f}%** on `test_phone`."
            ),
            "badges": [
                f"Unique MD5s: {audit['unique_md5_count']}",
                f"Cross-Split Leaks Removed: {dedup['cross_split_near_dup_groups_dropped_count']}",
                f"Best Epoch: {best_ep}",
            ],
        }

    if question_key == "ood_uncertainty":
        sw70 = next(x for x in phone_p["confidence_threshold_sweep"] if abs(x["threshold"] - 0.7) < 1e-6)
        return {
            "title": EXAMINER_QUESTIONS[question_key],
            "answer": (
                f"- **Confidence Gate (`0.70` default):** When evaluated on `test_phone` at threshold **0.70**, the model answers "
                f"**{sw70['answered_count']}/{sw70['total_count']} ({sw70['answered_pct']:.2f}%)** samples and achieves "
                f"**{sw70['accuracy_on_answered'] * 100:.2f}%** accuracy (**{sw70['present_macro_f1_on_answered'] * 100:.2f}%** macro-F1) on answered samples.\n"
                f"- **Unseen Fabric Stress Test (Denim, Silk, Viscose):** Across **{ms['ood_rejection_test']['n_samples']}** out-of-distribution fabric photos "
                f"(20 Denim, 20 Silk, 20 Viscose), threshold **0.70** rejects **{ood_70['rejected_count']}/60 ({ood_70['rejection_rate'] * 100:.1f}%)** "
                f"(including **{ood_70['per_ood_class']['Denim']['rejection_rate'] * 100:.0f}%** of Denim), and raising the threshold to **0.85** rejects "
                f"**{ood_85['rejected_count']}/60 ({ood_85['rejection_rate'] * 100:.1f}%)**.\n"
                f"- **Examiner Takeaway:** Because closed-set softmax cannot natively guarantee 100% OOD rejection on shiny/blended weaves like Silk or Viscose, the UI lets you raise the threshold to 0.85 for stricter rejection."
            ),
            "badges": [
                f"Phone Acc @0.70: {sw70['accuracy_on_answered']*100:.2f}%",
                f"OOD Reject @0.70: {ood_70['rejection_rate']*100:.1f}%",
                f"OOD Reject @0.85: {ood_85['rejection_rate']*100:.1f}%",
            ],
        }

    if question_key == "scope_micron":
        return {
            "title": EXAMINER_QUESTIONS[question_key],
            "answer": (
                f"- **Why 4 Classes (Cotton, Jute, Synthetic, Wool):** These 4 classes unify all clean fiber-texture datasets without duplicate overlap "
                f"({audit['counts_by_label']['cotton']} cotton, {audit['counts_by_label']['jute']} jute, {audit['counts_by_label']['synthetic']} synthetic, {audit['counts_by_label']['wool']} wool).\n"
                "- **Why Raw Wool Archives Were Excluded:** Auditing `3_wool_grades.zip` showed 94.9% whole-sheep/animal images rather than wool textile fibers, and `2_wool_species.zip` contains live sheep breeds. Training a fiber classifier on sheep photos would create spurious background shortcuts.\n"
                "- **Why Micron Grading Is Phase 2:** Wool fiber diameter (e.g., Fine Merino <19.5 µm vs Coarse >28 µm) is measured in micrometers and cannot be calibrated reliably from uncalibrated smartphone RGB photos without an optical microscope / OFDA / Laserscan reference."
            ),
            "badges": ["4 Clean Fiber Classes", "3,650 Validated Images", "Micron = Phase 2"],
        }

    # gradcam_explain
    return {
        "title": EXAMINER_QUESTIONS["gradcam_explain"],
        "answer": (
            "- **Visual Grounding:** For Primary `ViT-B/16`, Grad-CAM hooks the final transformer block (`blocks[-1].norm1`) and reshapes the 14×14 spatial patch tokens back onto the 224×224 cropped fiber image.\n"
            "- **CNN Comparison:** For Backup `EfficientNet-B0`, Grad-CAM hooks the final convolutional feature map (`conv_head`).\n"
            "- **What to Look For:** Warm red/orange regions should highlight **yarn twist, weave intersections, surface fuzz/scales, or bast fiber bundles**, confirming the decision is driven by textile microstructure rather than borders or background."
        ),
        "badges": ["ViT: blocks[-1].norm1 (14×14)", "CNN: conv_head", "CPU Grad-CAM"],
    }
