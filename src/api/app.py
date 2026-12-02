"""FastAPI inference and evaluation metrics service for 4-class textile fiber classification."""

from __future__ import annotations

import base64
import io
import logging
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.auto_retrain import auto_retrain_from_feedback
from src.ml.common import (
    CLASSES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    MODELS_DIR,
    REPORTS_DIR,
    load_json,
)
from src.ml.explain import overlay_to_png_bytes
from src.ml.feedback_store import (
    DEFAULT_FEEDBACK_DIR,
    get_feedback_summary,
    save_feedback,
)
from src.ml.predictor import FiberPredictor

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
ModelChoice = Literal["primary", "backup", "both"]
FiberLabel = Literal["cotton", "jute", "synthetic", "wool"]
FEEDBACK_DIR = DEFAULT_FEEDBACK_DIR

_predictor_lock = threading.Lock()
_predictor_instance: FiberPredictor | None = None


def get_predictor() -> FiberPredictor:
    """Return a cached thread-safe FiberPredictor singleton."""
    global _predictor_instance
    if _predictor_instance is None:
        with _predictor_lock:
            if _predictor_instance is None:
                _predictor_instance = FiberPredictor(
                    models_dir=MODELS_DIR,
                    confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                    device="cpu",
                )
    return _predictor_instance


class WoolBinaryResult(BaseModel):
    """Binary Wool vs Not-Wool classification summary."""

    wool_probability: float
    not_wool_probability: float
    predicted_binary: Literal["Wool", "Not-Wool", "Uncertain"]


class ModelInferenceResult(BaseModel):
    """Single-model inference output."""

    model_used: Literal["primary", "backup"]
    backbone: str
    predicted_class: str
    raw_top_class: str
    confidence: float
    threshold: float
    is_uncertain: bool
    probabilities: dict[str, float]
    wool_vs_not_wool: WoolBinaryResult
    gradcam_base64: str | None = None
    inference_ms: float
    explain_ms: float | None = None


class BackupComparisonResult(ModelInferenceResult):
    """Backup model result paired with agreement against the primary model."""

    agreement: bool


class PredictResponse(ModelInferenceResult):
    """Strict /predict JSON response schema."""

    backup_comparison: BackupComparisonResult | None = None


class HealthResponse(BaseModel):
    """Strict /health JSON response schema."""

    status: Literal["ok"]
    loaded_models: list[str]
    model_details: dict[str, Any]
    classes: list[str]
    default_threshold: float
    device: str


class RetrainResponse(BaseModel):
    """Strict POST /feedback/retrain JSON response schema."""

    status: str
    reason: str | None = None
    mode: str | None = None
    trained_count: int = 0
    skipped_test_leak_count: int = 0
    feedback_acc_before: float | None = None
    feedback_acc_after: float | None = None
    phone_acc_before: float | None = None
    phone_acc_after: float | None = None
    accepted: bool = False
    duration_seconds: float = 0.0


class FeedbackSaveResponse(BaseModel):
    """Strict POST /feedback JSON response schema."""

    status: Literal["saved"] = "saved"
    feedback_id: str
    md5: str
    is_correct: bool
    true_label: FiberLabel
    total_feedback_count: int
    saved_image_path: str
    retrain: RetrainResponse | None = None


class FeedbackRecord(BaseModel):
    """Single active-learning feedback log entry."""

    feedback_id: str
    timestamp_utc: str
    md5: str
    image_path: str
    model_used: str
    predicted_class: str
    raw_top_class: str
    confidence: float
    is_uncertain: bool
    true_label: FiberLabel
    is_correct: bool
    user_note: str
    retrain_status: str


class FeedbackSummaryResponse(BaseModel):
    """Strict GET /feedback/summary JSON response schema."""

    total_count: int
    confirmed_correct: int
    corrected_mistakes: int
    per_true_label: dict[str, int]
    ready_for_retrain: int
    recent_records: list[FeedbackRecord]


class PredictParams(BaseModel):
    """Validated prediction parameters supporting query and multipart form overrides."""

    model_choice: ModelChoice = "primary"
    threshold: float = Field(default=DEFAULT_CONFIDENCE_THRESHOLD, ge=0.1, le=0.9999)
    include_gradcam: bool = True


def _parse_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


async def _resolve_predict_params(
    request: Request,
    model_choice: ModelChoice | None,
    threshold: float | None,
    include_gradcam: bool | None,
) -> PredictParams:
    """Resolve prediction params from query parameters with multipart form fallback."""
    form_data: dict[str, Any] = {}
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        try:
            form = await request.form()
            for key in ("model_choice", "threshold", "include_gradcam"):
                if key in form and isinstance(form[key], str):
                    form_data[key] = form[key]
        except (RuntimeError, ValueError):  # pragma: no cover - defensive guard
            form_data = {}

    raw_model = model_choice if model_choice is not None else form_data.get("model_choice", "primary")
    raw_threshold = (
        threshold if threshold is not None else form_data.get("threshold", DEFAULT_CONFIDENCE_THRESHOLD)
    )
    raw_gradcam = include_gradcam if include_gradcam is not None else form_data.get("include_gradcam", True)

    try:
        parsed_gradcam = _parse_bool(raw_gradcam, default=True)
        return PredictParams(
            model_choice=raw_model,  # type: ignore[arg-type]
            threshold=float(raw_threshold),
            include_gradcam=parsed_gradcam,
        )
    except (ValidationError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid prediction parameters: {exc}") from exc


def _decode_and_validate_image(raw_bytes: bytes) -> Image.Image:
    """Safely verify size and decode an uploaded image into RGB PIL format."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            transposed = ImageOps.exif_transpose(img)
            rgb = transposed.convert("RGB")
            if rgb.width < 1 or rgb.height < 1:
                raise ValueError("Image has zero dimension.")
            return rgb
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupt image file: {exc}") from exc


def _format_single_result(
    raw_result: dict[str, Any],
    model_used: Literal["primary", "backup"],
) -> dict[str, Any]:
    """Convert FiberPredictor dict into API schema dict with base64 PNG Grad-CAM."""
    gradcam_data_url: str | None = None
    explain_ms: float | None = None
    if "explain" in raw_result:
        png_bytes = overlay_to_png_bytes(raw_result["explain"]["overlay_rgb"])
        b64 = base64.b64encode(png_bytes).decode("ascii")
        gradcam_data_url = f"data:image/png;base64,{b64}"
        explain_ms = float(raw_result["explain"]["explain_ms"])

    return {
        "model_used": model_used,
        "backbone": str(raw_result["backbone"]),
        "predicted_class": str(raw_result["predicted_label"]),
        "raw_top_class": str(raw_result["raw_top_class"]),
        "confidence": float(raw_result["confidence"]),
        "threshold": float(raw_result["threshold"]),
        "is_uncertain": bool(raw_result["is_uncertain"]),
        "probabilities": {str(k): float(v) for k, v in raw_result["probabilities"].items()},
        "wool_vs_not_wool": raw_result["wool_vs_not_wool"],
        "gradcam_base64": gradcam_data_url,
        "inference_ms": float(raw_result["inference_ms"]),
        "explain_ms": explain_ms,
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload model checkpoints cleanly on server startup."""
    get_predictor()
    yield


app = FastAPI(
    title="FiberVision AI Inference API",
    description="4-class textile fiber classification (Cotton, Jute, Synthetic, Wool) with Grad-CAM explainability.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return loaded model availability, class list, and confidence threshold."""
    predictor = get_predictor()
    model_details = {
        key: predictor.registry[key]
        for key in predictor.models
        if key in predictor.registry
    }
    return HealthResponse(
        status="ok",
        loaded_models=list(predictor.models.keys()),
        model_details=model_details,
        classes=list(predictor.classes),
        default_threshold=float(predictor.confidence_threshold),
        device=str(predictor.device),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict_fiber(
    request: Request,
    file: Annotated[
        UploadFile,
        File(description="Image file (PNG, JPG, JPEG, WEBP) <= 15 MB"),
    ],
    model_choice: Annotated[
        ModelChoice | None,
        Query(
            description="Model selection: 'primary' (ViT-B/16), 'backup' (EfficientNet-B0), or 'both'.",
        ),
    ] = None,
    threshold: Annotated[
        float | None,
        Query(
            ge=0.1,
            le=0.9999,
            description="Confidence threshold below which predictions return 'Not Sure / Low Confidence'.",
        ),
    ] = None,
    include_gradcam: Annotated[
        bool | None,
        Query(
            description="Whether to compute and return a base64 PNG Grad-CAM overlay.",
        ),
    ] = None,
) -> PredictResponse:
    """Classify an uploaded textile fiber image using exact training preprocessing."""
    params = await _resolve_predict_params(request, model_choice, threshold, include_gradcam)

    try:
        raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    except Exception as exc:  # pragma: no cover - stream read edge case
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {exc}") from exc

    pil_img = _decode_and_validate_image(raw_bytes)
    predictor = get_predictor()

    if params.model_choice == "both":
        primary_raw = predictor.predict_image(
            pil_img,
            model_key="primary",
            threshold=params.threshold,
            return_explain=params.include_gradcam,
        )
        backup_raw = predictor.predict_image(
            pil_img,
            model_key="backup",
            threshold=params.threshold,
            return_explain=params.include_gradcam,
        )
        primary_fmt = _format_single_result(primary_raw, "primary")
        backup_fmt = _format_single_result(backup_raw, "backup")
        backup_fmt["agreement"] = (
            primary_fmt["predicted_class"] == backup_fmt["predicted_class"]
        )
        return PredictResponse(
            **primary_fmt,
            backup_comparison=BackupComparisonResult(**backup_fmt),
        )

    model_key: Literal["primary", "backup"] = params.model_choice
    if model_key not in predictor.models:
        raise HTTPException(
            status_code=400,
            detail=f"Requested model '{model_key}' is not loaded. Available: {list(predictor.models)}",
        )

    raw_res = predictor.predict_image(
        pil_img,
        model_key=model_key,
        threshold=params.threshold,
        return_explain=params.include_gradcam,
    )
    return PredictResponse(**_format_single_result(raw_res, model_key))


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Serve evaluation metrics, 5-fold CV baselines, and dataset audit summaries."""
    required_files = {
        "metrics_summary": REPORTS_DIR / "metrics_summary.json",
        "cv_baselines_summary": REPORTS_DIR / "cv_baselines_summary.json",
        "data_audit": REPORTS_DIR / "data_audit.json",
    }
    payload: dict[str, Any] = {}
    for key, path in required_files.items():
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Missing report artifact: {path.name}")
        payload[key] = load_json(path)
    return payload


@app.post("/feedback", response_model=FeedbackSaveResponse)
async def submit_feedback(
    file: Annotated[
        UploadFile,
        File(description="Fabric image file (PNG, JPG, JPEG, WEBP) <= 15 MB"),
    ],
    model_used: Annotated[str, Form(...)],
    predicted_class: Annotated[str, Form(...)],
    raw_top_class: Annotated[str, Form(...)],
    confidence: Annotated[float, Form(ge=0.0, le=1.0)],
    is_uncertain: Annotated[bool, Form(...)],
    true_label: Annotated[str, Form(...)],
    user_note: Annotated[str, Form()] = "",
    auto_retrain: Annotated[bool, Form()] = False,
) -> FeedbackSaveResponse:
    """Save an active-learning confirmation or label correction, optionally triggering retrain."""
    true_label_norm = true_label.strip().lower()
    if true_label_norm not in CLASSES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid true_label {true_label!r}. Must be one of {CLASSES}.",
        )

    try:
        raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    except Exception as exc:  # pragma: no cover - stream read edge case
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {exc}") from exc

    _decode_and_validate_image(raw_bytes)

    saved = save_feedback(
        image_bytes_or_pil=raw_bytes,
        model_used=model_used,
        predicted_class=predicted_class,
        raw_top_class=raw_top_class,
        confidence=confidence,
        is_uncertain=is_uncertain,
        true_label=true_label_norm,
        user_note=user_note,
        feedback_dir=FEEDBACK_DIR,
    )
    retrain_info: RetrainResponse | None = None
    if auto_retrain and not saved["is_correct"]:
        res = auto_retrain_from_feedback(
            predictor=get_predictor(),
            feedback_dir=FEEDBACK_DIR,
            models_dir=MODELS_DIR,
        )
        retrain_info = RetrainResponse(**res)
    return FeedbackSaveResponse(**saved, retrain=retrain_info)


@app.post("/feedback/retrain", response_model=RetrainResponse)
def retrain_feedback_model() -> RetrainResponse:
    """Trigger immediate regression-gated CPU retraining on all pending feedback samples."""
    res = auto_retrain_from_feedback(
        predictor=get_predictor(),
        feedback_dir=FEEDBACK_DIR,
        models_dir=MODELS_DIR,
    )
    return RetrainResponse(**res)


@app.get("/feedback/summary", response_model=FeedbackSummaryResponse)
def feedback_summary() -> FeedbackSummaryResponse:
    """Return active-learning feedback queue summary and recent logged samples."""
    summary = get_feedback_summary(feedback_dir=FEEDBACK_DIR)
    return FeedbackSummaryResponse(**summary)
