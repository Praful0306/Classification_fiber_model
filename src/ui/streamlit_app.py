"""FiberVision AI — Studio-Grade Textile Fiber Classification & Active-Learning UI."""

from __future__ import annotations

import hashlib
import html
import io
import sys
from pathlib import Path
from typing import Any

import httpx
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.auto_retrain import auto_retrain_from_feedback
from src.ml.common import CLASSES, DEFAULT_CONFIDENCE_THRESHOLD, MODELS_DIR
from src.ml.feedback_store import (
    export_retrain_batch,
    get_feedback_summary,
    save_feedback,
)
from src.ml.predictor import FiberPredictor
from src.ui.dashboard_helpers import (
    FIBER_COLORS,
    FIBER_DISPLAY,
    FIGURES_DIR,
    build_cv_dataframe,
    build_feedback_dataframe,
    build_fiber_description,
    build_ood_dataframe,
    build_per_class_dataframe,
    build_threshold_sweep_dataframe,
    call_fastapi_feedback,
    call_fastapi_feedback_summary,
    call_fastapi_health,
    call_fastapi_predict,
    call_fastapi_retrain,
    format_retrain_summary,
    load_demo_catalog,
    load_reports,
    normalize_local_prediction,
)

NO_SAMPLE_OPTION = "— Select a held-out sample —"


def _render_html(markup: str) -> None:
    """Render HTML cleanly without CommonMark 4-space code-block escaping."""
    compact = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)

st.set_page_config(
    page_title="FiberVision AI | Textile Fiber Studio",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading ViT-B/16 & EfficientNet-B0 checkpoints...")
def get_cached_predictor() -> FiberPredictor:
    """Load and cache CPU FiberPredictor once across Streamlit reruns."""
    return FiberPredictor(
        models_dir=MODELS_DIR,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        device="cpu",
    )


@st.cache_data(show_spinner=False)
def get_cached_reports() -> dict[str, Any]:
    """Load and cache metrics_summary, cv_baselines_summary, data_audit, and registry."""
    return load_reports()


def _inject_studio_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

        :root {
            --bg-canvas: #060913;
            --surface: #0d1424;
            --surface-muted: #141e33;
            --border-hairline: #1e293b;
            --border-strong: #334155;
            --text-ink: #f8fafc;
            --text-secondary: #cbd5e1;
            --text-muted: #94a3b8;
            --brand-primary: #38bdf8;
            --accent-blue: #38bdf8;
            --accent-emerald: #10b981;
            --accent-amber: #f59e0b;
        }

        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background:
                radial-gradient(circle at 12% 8%, rgba(56, 189, 248, 0.12), transparent 34%),
                radial-gradient(circle at 88% 12%, rgba(99, 102, 241, 0.12), transparent 34%),
                linear-gradient(165deg, #04070f 0%, #070b17 55%, #0b1120 100%) !important;
            color: var(--text-ink);
        }

        [data-testid="stHeader"] {
            background: rgba(6, 9, 19, 0.85);
            backdrop-filter: blur(10px);
        }

        [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none !important;
        }

        .block-container {
            max-width: 1240px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }

        .studio-topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(20, 30, 56, 0.88));
            border: 1px solid rgba(56, 189, 248, 0.24);
            border-radius: 16px;
            padding: 1.15rem 1.5rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
        }

        .studio-brand {
            font-size: 1.42rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: #f8fafc;
            margin: 0;
            line-height: 1.2;
        }

        .studio-sub {
            font-size: 0.86rem;
            color: var(--text-secondary);
            margin: 0.2rem 0 0 0;
        }

        .studio-meta-group {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }

        .meta-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.32rem 0.78rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid var(--border-strong);
            color: #e2e8f0;
        }

        .studio-card {
            background: rgba(13, 20, 36, 0.94);
            border: 1px solid var(--border-hairline);
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
            margin-bottom: 0.9rem;
        }

        .studio-card-warn {
            background: rgba(45, 27, 8, 0.85);
            border: 1px solid rgba(245, 158, 11, 0.55);
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
            margin-bottom: 0.9rem;
        }

        .empty-placeholder {
            background: rgba(13, 20, 36, 0.75);
            border: 1.5px dashed #334155;
            border-radius: 16px;
            padding: 3.6rem 1.8rem;
            text-align: center;
            color: #94a3b8;
            font-size: 0.95rem;
            line-height: 1.6;
        }

        .col-heading {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 0.65rem;
        }

        .fiber-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.42rem 0.95rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.98rem;
            border: 1px solid currentColor;
        }

        .prob-row {
            margin-bottom: 0.7rem;
        }

        .prob-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-ink);
            margin-bottom: 0.25rem;
        }

        .prob-track {
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: var(--surface-muted);
            overflow: hidden;
        }

        .prob-fill {
            height: 100%;
            border-radius: 999px;
        }

        .desc-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 0.65rem;
            margin-top: 0.75rem;
        }

        .desc-item {
            background: var(--bg-canvas);
            border: 1px solid var(--border-hairline);
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
        }

        .desc-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-muted);
            margin-bottom: 0.2rem;
        }

        .desc-body {
            font-size: 0.88rem;
            color: var(--text-ink);
            line-height: 1.5;
        }

        .kpi-tile {
            background: var(--surface);
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        .kpi-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-muted);
        }

        .kpi-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.48rem;
            font-weight: 700;
            color: var(--text-ink);
            margin: 0.2rem 0;
        }

        .kpi-foot {
            font-size: 0.76rem;
            color: var(--text-secondary);
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: var(--surface);
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid var(--border-hairline);
            margin-bottom: 1.15rem;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.55rem 1.35rem;
            white-space: nowrap;
            font-weight: 600;
            color: var(--text-secondary);
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
            color: #ffffff !important;
            box-shadow: 0 4px 14px rgba(14, 165, 233, 0.35);
        }

        div[data-testid="stFileUploader"] section {
            background: rgba(15, 23, 42, 0.85);
            border: 1.5px dashed #38bdf8;
            border-radius: 12px;
        }

        button[kind="primary"] {
            background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%) !important;
            border: 1px solid rgba(56, 189, 248, 0.5) !important;
            color: #ffffff !important;
            font-weight: 700 !important;
            letter-spacing: 0.02em;
            border-radius: 12px !important;
            box-shadow: 0 6px 20px rgba(14, 165, 233, 0.32) !important;
            transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        }

        button[kind="primary"]:hover {
            transform: translateY(-1px) !important;
            box-shadow: 0 10px 26px rgba(99, 102, 241, 0.45) !important;
        }

        button[kind="secondary"] {
            background: #141e33 !important;
            border-radius: 12px !important;
            border: 1px solid #334155 !important;
            color: #f8fafc !important;
            font-weight: 600 !important;
        }

        button[kind="secondary"]:hover {
            border-color: #38bdf8 !important;
            color: #38bdf8 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _run_inference(
    pil_img: Image.Image,
    image_bytes: bytes,
    filename: str,
    model_choice: str,
    threshold: float,
    include_gradcam: bool,
    use_fastapi: bool,
    api_url: str,
) -> dict[str, Any]:
    """Execute prediction either via FastAPI or cached local FiberPredictor."""
    if use_fastapi:
        try:
            return call_fastapi_predict(
                api_url=api_url,
                image_bytes=image_bytes,
                filename=filename,
                model_choice=model_choice,
                threshold=threshold,
                include_gradcam=include_gradcam,
            )
        except (httpx.HTTPError, ValueError) as exc:
            st.warning(f"FastAPI call failed ({exc}); running local CPU engine instead.")

    predictor = get_cached_predictor()
    if model_choice == "both":
        primary_raw = predictor.predict_image(
            pil_img, model_key="primary", threshold=threshold, return_explain=include_gradcam
        )
        backup_raw = predictor.predict_image(
            pil_img, model_key="backup", threshold=threshold, return_explain=include_gradcam
        )
        return normalize_local_prediction(primary_raw, backup_raw=backup_raw)

    single_raw = predictor.predict_image(
        pil_img, model_key=model_choice, threshold=threshold, return_explain=include_gradcam
    )
    return normalize_local_prediction(single_raw)


def _load_feedback_summary_safe(use_fastapi: bool, api_url: str) -> dict[str, Any]:
    """Read active-learning summary via FastAPI (if enabled & up) or local store."""
    if use_fastapi:
        remote = call_fastapi_feedback_summary(api_url)
        if remote is not None:
            return remote
    return get_feedback_summary()


def _submit_feedback_safe(
    image_bytes: bytes,
    filename: str,
    result: dict[str, Any],
    true_label: str,
    user_note: str,
    use_fastapi: bool,
    api_url: str,
    auto_retrain: bool = True,
) -> dict[str, Any]:
    """Save active-learning feedback and trigger automatic self-training on corrections."""
    if use_fastapi:
        try:
            return call_fastapi_feedback(
                api_url=api_url,
                image_bytes=image_bytes,
                filename=filename,
                model_used=result["model_used"],
                predicted_class=result["predicted_class"],
                raw_top_class=result["raw_top_class"],
                confidence=result["confidence"],
                is_uncertain=result["is_uncertain"],
                true_label=true_label,
                user_note=user_note,
                auto_retrain=auto_retrain,
            )
        except (httpx.HTTPError, ValueError):
            pass

    saved = save_feedback(
        image_bytes_or_pil=image_bytes,
        model_used=result["model_used"],
        predicted_class=result["predicted_class"],
        raw_top_class=result["raw_top_class"],
        confidence=result["confidence"],
        is_uncertain=result["is_uncertain"],
        true_label=true_label,
        user_note=user_note,
    )
    if auto_retrain and not saved["is_correct"]:
        saved["retrain"] = auto_retrain_from_feedback(predictor=get_cached_predictor())
    return saved


def _resolve_active_input(
    demo_catalog: list[dict[str, Any]],
) -> tuple[Image.Image | None, bytes | None, str, str | None]:
    """Manage left-column Upload / Quick Sample / Camera inputs cleanly."""
    uploaded = st.file_uploader(
        "Drop fabric photo here (PNG, JPG, JPEG, WEBP)",
        type=["png", "jpg", "jpeg", "webp"],
        key="fabric_uploader",
    )

    demo_map = {f"{item['button_label']} (Test Set)": item for item in demo_catalog}
    sample_options = [NO_SAMPLE_OPTION, *demo_map.keys()]

    sample_col, cam_col = st.columns([1.8, 0.9], gap="small")
    with sample_col:
        selected_demo_label = st.selectbox(
            "Quick Test-Set Sample",
            options=sample_options,
            index=0,
            key="demo_sample_select",
        )
    with cam_col:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        use_camera = st.toggle("Camera", value=False, key="camera_toggle")

    cam_photo = None
    if use_camera:
        cam_photo = st.camera_input("Capture fabric macro", key="fabric_camera")

    upload_bytes = uploaded.getvalue() if uploaded is not None else None
    upload_digest = hashlib.md5(upload_bytes).hexdigest() if upload_bytes else None

    cam_bytes = cam_photo.getvalue() if cam_photo is not None else None
    cam_digest = hashlib.md5(cam_bytes).hexdigest() if cam_bytes else None

    if upload_digest != st.session_state.get("_prev_upload_digest"):
        st.session_state["_prev_upload_digest"] = upload_digest
        if upload_digest is not None:
            st.session_state["active_source"] = "upload"

    if selected_demo_label != st.session_state.get("_prev_demo_choice"):
        st.session_state["_prev_demo_choice"] = selected_demo_label
        if selected_demo_label != NO_SAMPLE_OPTION:
            st.session_state["active_source"] = "demo"
        elif st.session_state.get("active_source") == "demo":
            st.session_state["active_source"] = None

    if cam_digest != st.session_state.get("_prev_cam_digest"):
        st.session_state["_prev_cam_digest"] = cam_digest
        if cam_digest is not None:
            st.session_state["active_source"] = "camera"

    source = st.session_state.get("active_source")
    if source == "upload" and upload_bytes is None:
        source = "camera" if cam_bytes is not None else ("demo" if selected_demo_label != NO_SAMPLE_OPTION else None)
    if source == "camera" and cam_bytes is None:
        source = "upload" if upload_bytes is not None else ("demo" if selected_demo_label != NO_SAMPLE_OPTION else None)
    if source is None:
        if upload_bytes is not None:
            source = "upload"
        elif cam_bytes is not None:
            source = "camera"
        elif selected_demo_label != NO_SAMPLE_OPTION:
            source = "demo"

    if source == "upload" and upload_bytes is not None and uploaded is not None:
        try:
            with Image.open(io.BytesIO(upload_bytes)) as im:
                pil_img = ImageOps.exif_transpose(im).convert("RGB")
            return pil_img, upload_bytes, uploaded.name, None
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"Could not decode uploaded image: {exc}")
            return None, None, "upload.jpg", None

    if source == "camera" and cam_bytes is not None:
        try:
            with Image.open(io.BytesIO(cam_bytes)) as im:
                pil_img = ImageOps.exif_transpose(im).convert("RGB")
            return pil_img, cam_bytes, "camera_capture.jpg", None
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"Could not decode camera capture: {exc}")
            return None, None, "camera_capture.jpg", None

    if source == "demo" and selected_demo_label in demo_map:
        item = demo_map[selected_demo_label]
        raw_bytes = item["path"].read_bytes()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            pil_img = ImageOps.exif_transpose(im).convert("RGB")
        return pil_img, raw_bytes, item["filename"], item["true_label"]

    return None, None, "sample.jpg", None


def _render_detection_summary(res: dict[str, Any], true_label: str | None = None) -> None:
    """Render clean prediction badge, confidence, Wool gate, and probability bars."""
    is_uncertain = res["is_uncertain"]
    raw_cls = res["raw_top_class"]
    conf_pct = res["confidence"] * 100.0
    color = FIBER_COLORS["uncertain"] if is_uncertain else FIBER_COLORS.get(raw_cls, "#0284c7")
    label_text = "Not Sure / Low Confidence" if is_uncertain else FIBER_DISPLAY.get(raw_cls, raw_cls)
    card_cls = "studio-card-warn" if is_uncertain else "studio-card"

    wool_info = res["wool_vs_not_wool"]
    wool_bin = wool_info["predicted_binary"]
    wool_color = "#059669" if wool_bin == "Wool" else ("#d97706" if wool_bin == "Uncertain" else "#0284c7")

    true_pill = ""
    if true_label:
        true_disp = FIBER_DISPLAY.get(true_label, true_label)
        mark = "✅" if (not is_uncertain and raw_cls == true_label) else ("⚠️" if is_uncertain else "❌")
        true_pill = f'<span class="meta-pill">Test Label: {html.escape(true_disp)} {mark}</span>'

    explain_pill = (
        f'<span class="meta-pill">Grad-CAM {res["explain_ms"]:.0f} ms</span>'
        if res.get("explain_ms") is not None
        else ""
    )
    gate_note = (
        f"Below {res['threshold']:.2f} safety threshold · Leading candidate: {html.escape(FIBER_DISPLAY.get(raw_cls, raw_cls))}"
        if is_uncertain
        else f"Passed {res['threshold']:.2f} safety gate · {html.escape(res['backbone'])}"
    )

    _render_html(
        f"""
        <div class="{card_cls}">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.75rem;flex-wrap:wrap;">
                <div>
                    <div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#94a3b8;margin-bottom:0.4rem;">
                        Predicted Fiber ({html.escape(res['model_used'].title())})
                    </div>
                    <span class="fiber-badge" style="color:{color};background:{color}1a;">
                        {"⚠️ " if is_uncertain else ""}{html.escape(label_text)}
                    </span>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#94a3b8;">Confidence</div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:1.75rem;font-weight:800;color:{color};line-height:1.15;">{conf_pct:.1f}%</div>
                </div>
            </div>
            <div style="font-size:0.84rem;color:#cbd5e1;margin:0.65rem 0 0.7rem 0;">{gate_note}</div>
            <div style="display:flex;flex-wrap:wrap;gap:0.4rem;">
                <span class="meta-pill" style="color:{wool_color};border-color:{wool_color}55;background:{wool_color}0f;">
                    Wool Gate: {html.escape(wool_bin)} ({wool_info['wool_probability']*100:.1f}%)
                </span>
                <span class="meta-pill">Inference {res['inference_ms']:.0f} ms</span>
                {explain_pill}
                {true_pill}
            </div>
        </div>
        """
    )

    ordered = sorted(CLASSES, key=lambda c: res["probabilities"].get(c, 0.0), reverse=True)
    bars = [
        '<div class="studio-card"><div style="font-size:0.82rem;font-weight:700;color:#f8fafc;margin-bottom:0.75rem;">4-Class Probability Distribution</div>'
    ]
    for cls_name in ordered:
        pct = res["probabilities"].get(cls_name, 0.0) * 100.0
        c_hex = FIBER_COLORS[cls_name]
        bars.append(
            f"""
            <div class="prob-row">
                <div class="prob-meta">
                    <span>{html.escape(FIBER_DISPLAY[cls_name])}</span>
                    <span style="font-family:'JetBrains Mono',monospace;color:{c_hex};">{pct:.1f}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill" style="width:{min(max(pct, 0.8), 100.0):.1f}%;background:{c_hex};"></div>
                </div>
            </div>
            """
        )
    bars.append("</div>")
    _render_html("".join(bars))


def _render_inspector_tab(reports: dict[str, Any]) -> tuple[bool, str]:
    """Render the clean 2-column Inspector workspace + conditional bottom cards."""
    demo_catalog = load_demo_catalog(reports.get("data_audit"))

    col_upload, col_detect = st.columns([1.0, 1.15], gap="large")

    with col_upload:
        st.markdown('<div class="col-heading">Upload Image</div>', unsafe_allow_html=True)
        with st.container(border=True):
            active_image, active_bytes, active_filename, active_true_label = _resolve_active_input(
                demo_catalog
            )

            with st.popover("⚙️ Detection Settings", width="stretch"):
                model_label = st.selectbox(
                    "Model Architecture",
                    options=[
                        "Primary: ViT-B/16 (21k)",
                        "Backup: EfficientNet-B0",
                        "Side-by-Side Comparison",
                    ],
                    index=0,
                    key="model_select",
                )
                model_map = {
                    "Primary: ViT-B/16 (21k)": "primary",
                    "Backup: EfficientNet-B0": "backup",
                    "Side-by-Side Comparison": "both",
                }
                model_choice = model_map[model_label]
                threshold = st.slider(
                    "Confidence Threshold ('Not Sure' Gate)",
                    min_value=0.10,
                    max_value=0.95,
                    value=DEFAULT_CONFIDENCE_THRESHOLD,
                    step=0.05,
                    key="threshold_slider",
                )
                include_gradcam = st.toggle(
                    "Show Grad-CAM Heatmap",
                    value=True,
                    key="gradcam_toggle",
                )
                use_fastapi = st.toggle(
                    "Route via FastAPI Server",
                    value=False,
                    key="fastapi_toggle",
                    help="Off = Built-in local CPU inference. On = Call running FastAPI service.",
                )
                api_url = st.text_input(
                    "FastAPI Base URL",
                    value="http://127.0.0.1:8000",
                    disabled=not use_fastapi,
                    key="api_url_input",
                )
                if use_fastapi:
                    health = call_fastapi_health(api_url)
                    if health:
                        st.success(f"FastAPI Online · {', '.join(health['loaded_models'])}")
                    else:
                        st.warning("FastAPI unreachable — will fall back to local engine.")

            process_clicked = st.button(
                "Process",
                key="process_btn",
                type="primary",
                width="stretch",
                disabled=(active_image is None or active_bytes is None),
            )

    current_digest = hashlib.md5(active_bytes).hexdigest() if active_bytes is not None else None

    if current_digest != st.session_state.get("processed_digest"):
        st.session_state["processed_result"] = None
        st.session_state["processed_digest"] = None
        st.session_state["processed_bytes"] = None
        st.session_state["processed_filename"] = None
        st.session_state["processed_true_label"] = None
        st.session_state["feedback_receipt"] = None

    if process_clicked and active_image is not None and active_bytes is not None:
        with col_detect, st.spinner("Analyzing textile weave & computing Grad-CAM..."):
            res = _run_inference(
                pil_img=active_image,
                image_bytes=active_bytes,
                filename=active_filename,
                model_choice=model_choice,
                threshold=threshold,
                include_gradcam=include_gradcam,
                use_fastapi=use_fastapi,
                api_url=api_url,
            )
        st.session_state["processed_result"] = res
        st.session_state["processed_digest"] = current_digest
        st.session_state["processed_bytes"] = active_bytes
        st.session_state["processed_filename"] = active_filename
        st.session_state["processed_true_label"] = active_true_label
        st.session_state["feedback_receipt"] = None

    processed_result: dict[str, Any] | None = st.session_state.get("processed_result")

    with col_detect:
        st.markdown('<div class="col-heading">Detection</div>', unsafe_allow_html=True)
        if active_image is None:
            _render_html(
                """
                <div class="empty-placeholder">
                    <div style="font-weight:700;color:#f8fafc;margin-bottom:0.35rem;">Ready for Inspection</div>
                    Upload a fabric image or choose a held-out test sample on the left, then click <b>Process</b>.
                </div>
                """
            )
        elif processed_result is None:
            with st.container(border=True):
                st.image(active_image, caption=f"Selected: {active_filename}", width="stretch")
                st.caption("Click **Process** on the left to classify this fabric and generate Grad-CAM.")
        else:
            _render_detection_summary(
                processed_result,
                true_label=st.session_state.get("processed_true_label"),
            )
            if processed_result.get("gradcam_image") is not None:
                img_c1, img_c2 = st.columns(2, gap="small")
                with img_c1:
                    st.image(active_image, caption="Original Input", width="stretch")
                with img_c2:
                    st.image(
                        processed_result["gradcam_image"],
                        caption=f"Grad-CAM ({processed_result['model_used'].title()})",
                        width="stretch",
                    )
            else:
                st.image(active_image, caption="Original Input", width="stretch")

            if processed_result.get("backup_comparison"):
                b = processed_result["backup_comparison"]
                agree_txt = "Models Agree" if b["agreement"] else "Architecture Disagreement"
                _render_html(
                    f"""
                    <div class="studio-card" style="margin-top:0.5rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
                            <span style="font-weight:700;font-size:0.86rem;color:#f8fafc;">Backup Comparator: EfficientNet-B0</span>
                            <span class="meta-pill">{agree_txt}</span>
                        </div>
                        <div style="font-size:0.84rem;color:#cbd5e1;">
                            Prediction: <b>{html.escape(b['predicted_class'])}</b> ·
                            Confidence: <b>{b['confidence']*100:.1f}%</b> ·
                            Latency: <b>{b['inference_ms']:.0f} ms</b>
                        </div>
                    </div>
                    """
                )

    # Bottom Section: strictly empty until Process is clicked for the active image
    if processed_result is not None:
        st.divider()
        desc_col, fb_col = st.columns([1.1, 0.9], gap="large")

        with desc_col:
            desc = build_fiber_description(processed_result)
            _render_html(
                f"""
                <div class="studio-card">
                    <div class="col-heading" style="margin-bottom:0.25rem;">Fiber Description</div>
                    <div style="font-size:1.1rem;font-weight:800;color:#f8fafc;">{html.escape(desc['title'])}</div>
                    <div class="desc-grid">
                        <div class="desc-item">
                            <div class="desc-label">Origin &amp; Material</div>
                            <div class="desc-body">{html.escape(desc['origin'])}</div>
                        </div>
                        <div class="desc-item">
                            <div class="desc-label">Microstructure &amp; Weave Cues</div>
                            <div class="desc-body">{html.escape(desc['visual_cues'])}</div>
                        </div>
                        <div class="desc-item">
                            <div class="desc-label">Grad-CAM Spatial Focus</div>
                            <div class="desc-body">{html.escape(desc['gradcam_explanation'])}</div>
                        </div>
                        <div class="desc-item">
                            <div class="desc-label">Confidence &amp; Textile Uses</div>
                            <div class="desc-body">{html.escape(desc['confidence_interpretation'])} Common uses: {html.escape(desc['common_uses'])}</div>
                        </div>
                    </div>
                </div>
                """
            )

        with fb_col:
            summary = _load_feedback_summary_safe(use_fastapi=use_fastapi, api_url=api_url)
            _render_html(
                f"""
                <div class="studio-card" style="margin-bottom:0.75rem;">
                    <div class="col-heading" style="margin-bottom:0.25rem;">Active-Learning Feedback Loop</div>
                    <div style="font-size:1.05rem;font-weight:700;color:#f8fafc;margin-bottom:0.25rem;">
                        Help the AI learn daily — was this detection accurate?
                    </div>
                    <div style="font-size:0.82rem;color:#94a3b8;">
                        Logged so far: <b>{summary['total_count']}</b> samples
                        ({summary['confirmed_correct']} confirmed · {summary['corrected_mistakes']} corrected ·
                        {summary['ready_for_retrain']} queued for retraining)
                    </div>
                </div>
                """
            )

            proc_bytes = st.session_state.get("processed_bytes")
            proc_name = st.session_state.get("processed_filename") or "sample.jpg"

            if (
                not processed_result["is_uncertain"]
                and st.button(
                    "✅ Yes, Accurate",
                    key="feedback_yes_btn",
                    width="stretch",
                )
                and proc_bytes is not None
            ):
                receipt = _submit_feedback_safe(
                    image_bytes=proc_bytes,
                    filename=proc_name,
                    result=processed_result,
                    true_label=processed_result["raw_top_class"],
                    user_note="",
                    use_fastapi=use_fastapi,
                    api_url=api_url,
                )
                st.session_state["feedback_receipt"] = receipt
                st.rerun()

            with st.container(border=True):
                st.markdown("**❌ Incorrect or Ambiguous? Select True Fiber**")
                default_idx = (
                    CLASSES.index(processed_result["raw_top_class"])
                    if processed_result["raw_top_class"] in CLASSES
                    else 0
                )
                if not processed_result["is_uncertain"] and processed_result["raw_top_class"] in CLASSES:
                    default_idx = (default_idx + 1) % len(CLASSES)

                true_fiber = st.selectbox(
                    "True Fiber",
                    options=CLASSES,
                    index=default_idx,
                    format_func=lambda c: FIBER_DISPLAY[c],
                    key="feedback_true_label_select",
                )
                user_note = st.text_input(
                    "Optional Note (e.g. macro lighting, weave blend)",
                    value="",
                    key="feedback_note_input",
                )
                if (
                    st.button(
                        "Save Correction",
                        key="feedback_correct_btn",
                        width="stretch",
                    )
                    and proc_bytes is not None
                ):
                    receipt = _submit_feedback_safe(
                        image_bytes=proc_bytes,
                        filename=proc_name,
                        result=processed_result,
                        true_label=true_fiber,
                        user_note=user_note,
                        use_fastapi=use_fastapi,
                        api_url=api_url,
                    )
                    st.session_state["feedback_receipt"] = receipt
                    st.rerun()

            receipt = st.session_state.get("feedback_receipt")
            if receipt:
                label_disp = FIBER_DISPLAY.get(receipt["true_label"], receipt["true_label"])
                msg = (
                    f"Saved to active-learning queue (`{receipt['feedback_id']}`) as **{label_disp}**. "
                    f"Total logged: **{receipt['total_feedback_count']}**."
                )
                if receipt.get("retrain"):
                    msg += "\n\n" + format_retrain_summary(receipt["retrain"])
                st.success(msg)

    return use_fastapi, api_url


def _render_proof_and_queue_tab(
    reports: dict[str, Any],
    use_fastapi: bool,
    api_url: str,
) -> None:
    """Render live active-learning feedback queue plus verified benchmark proof."""
    summary = _load_feedback_summary_safe(use_fastapi=use_fastapi, api_url=api_url)

    st.markdown("#### Active-Learning Feedback Queue")
    q1, q2, q3, q4 = st.columns(4)
    queue_kpis = [
        (q1, "Total Logged", str(summary["total_count"]), "Saved under data/feedback/"),
        (q2, "Confirmed Accurate", str(summary["confirmed_correct"]), "Model matched user label"),
        (q3, "Corrected Mistakes", str(summary["corrected_mistakes"]), "High-value training cases"),
        (q4, "Ready for Retrain", str(summary["ready_for_retrain"]), "Status: pending Kaggle T4 run"),
    ]
    for col, lbl, val, foot in queue_kpis:
        with col:
            _render_html(
                f"""
                <div class="kpi-tile">
                    <div class="kpi-label">{html.escape(lbl)}</div>
                    <div class="kpi-val">{html.escape(val)}</div>
                    <div class="kpi-foot">{html.escape(foot)}</div>
                </div>
                """
            )

    dist_col, retrain_col, exp_col = st.columns([1.8, 1.0, 1.0], gap="medium")
    with dist_col:
        counts_line = " · ".join(
            f"**{FIBER_DISPLAY[c]}**: {summary['per_true_label'].get(c, 0)}" for c in CLASSES
        )
        st.markdown(f"Class distribution in feedback log: {counts_line}")
    with retrain_col:
        if st.button("🔄 Retrain on Feedback Now", key="retrain_now_btn", width="stretch"):
            with st.spinner("Running regression-gated CPU training on pending feedback..."):
                if use_fastapi:
                    try:
                        rt = call_fastapi_retrain(api_url)
                    except (httpx.HTTPError, ValueError):
                        rt = auto_retrain_from_feedback(predictor=get_cached_predictor())
                else:
                    rt = auto_retrain_from_feedback(predictor=get_cached_predictor())
                st.session_state["manual_retrain_info"] = rt
                st.rerun()
    with exp_col:
        if st.button("Export Retrain Batch CSV", key="export_retrain_btn", width="stretch"):
            batch = export_retrain_batch()
            st.session_state["retrain_export_info"] = batch

    if st.session_state.get("manual_retrain_info"):
        st.info(format_retrain_summary(st.session_state["manual_retrain_info"]))
    if st.session_state.get("retrain_export_info"):
        batch = st.session_state["retrain_export_info"]
        st.success(
            f"Exported **{batch['exported_count']}** pending samples to `{batch['export_path']}`."
        )

    fb_df = build_feedback_dataframe(summary)
    if fb_df.empty:
        st.info("No feedback samples logged yet. Process an image in the Inspector tab to contribute.")
    else:
        st.dataframe(fb_df, width="stretch", hide_index=True)

    st.divider()

    ms = reports["metrics_summary"]
    cv = reports["cv_baselines_summary"]
    audit = reports["data_audit"]

    phone_p = ms["held_out_test"]["primary"]["test_phone"]
    kaggle_p = ms["held_out_test"]["primary"]["test_kaggle"]
    combined_p = ms["held_out_test"]["primary"]["test_combined"]
    mcnemar_phone = ms["mcnemar_primary_vs_backup"]["test_phone"]

    st.markdown("#### Verified Benchmark Performance (Held-Out Test & 5-Fold CV)")
    k1, k2, k3, k4, k5 = st.columns(5)
    kpis = [
        (
            k1,
            "Phone-Test Accuracy",
            f"{phone_p['accuracy']*100:.2f}%",
            f"n={phone_p['n_samples']} · {phone_p['confidence_threshold_sweep'][1]['accuracy_on_answered']*100:.2f}% @0.70",
        ),
        (
            k2,
            "Phone Macro-Precision",
            f"{phone_p['macro_precision']*100:.2f}%",
            f"Wool Precision: {phone_p['per_class']['wool']['precision']*100:.2f}%",
        ),
        (
            k3,
            "Phone Macro-F1",
            f"{phone_p['macro_f1']*100:.2f}%",
            f"Wool Gate Acc: {phone_p['wool_vs_not_wool']['accuracy']*100:.2f}%",
        ),
        (
            k4,
            "Kaggle-Test Accuracy",
            f"{kaggle_p['accuracy']*100:.2f}%",
            f"n={kaggle_p['n_samples']} · Combined {combined_p['accuracy']*100:.2f}%",
        ),
        (
            k5,
            "McNemar p-value",
            f"{mcnemar_phone['exact_binomial_p_value']:.4f}",
            "ViT-B/16 > EfficientNet-B0",
        ),
    ]
    for col, lbl, val, foot in kpis:
        with col:
            _render_html(
                f"""
                <div class="kpi-tile">
                    <div class="kpi-label">{html.escape(lbl)}</div>
                    <div class="kpi-val">{html.escape(val)}</div>
                    <div class="kpi-foot">{html.escape(foot)}</div>
                </div>
                """
            )

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
    st.markdown("#### 5-Fold Stratified Group Cross-Validation (All Tested Models)")
    st.dataframe(build_cv_dataframe(cv), width="stretch", hide_index=True)

    st.markdown("#### Train vs. Validation Learning Curves")
    hist_col1, hist_col2 = st.columns(2)
    for col, m_key, title in (
        (hist_col1, "primary", "Primary: ViT-B/16 (Best Epoch 16)"),
        (hist_col2, "backup", "Backup: EfficientNet-B0 (Best Epoch 8)"),
    ):
        hist = ms["training_history"][m_key]["history"]
        epochs = [h["epoch"] for h in hist]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[h["train_accuracy"] * 100 for h in hist],
                mode="lines+markers",
                name="Train Acc (%)",
                line={"color": "#0284c7", "width": 2.5},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[h["val_accuracy"] * 100 for h in hist],
                mode="lines+markers",
                name="Val Acc (%)",
                line={"color": "#059669", "width": 2.5},
            )
        )
        fig.update_layout(
            title=title,
            template="plotly_dark",
            paper_bgcolor="#0d1424",
            plot_bgcolor="#060913",
            height=320,
            margin={"l": 30, "r": 20, "t": 45, "b": 30},
            xaxis_title="Epoch",
            yaxis_title="Accuracy (%)",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        )
        with col:
            st.plotly_chart(fig, width="stretch")

    pc_col, sw_col = st.columns(2)
    with pc_col:
        st.markdown("#### Per-Class Phone-Test Metrics (Primary ViT-B/16)")
        st.dataframe(
            build_per_class_dataframe(ms, "primary", "test_phone"),
            width="stretch",
            hide_index=True,
        )
    with sw_col:
        st.markdown("#### Confidence Threshold Sweep (Phone-Test)")
        st.dataframe(
            build_threshold_sweep_dataframe(ms, "primary", "test_phone"),
            width="stretch",
            hide_index=True,
        )

    st.markdown("#### Out-of-Distribution Rejection Stress Test (Denim, Silk, Viscose · n=60)")
    st.dataframe(build_ood_dataframe(ms, "primary"), width="stretch", hide_index=True)

    with st.expander("Evaluation Plots, Confusion Matrices & Leakage Audit", expanded=False):
        dedup = audit["deduplication"]
        st.caption(
            f"Dataset audit: {audit['total_images']:,} unique MD5 images across {audit['unique_group_count']:,} "
            f"leakage-free groups ({dedup['exact_md5_duplicates_removed_count']} exact MD5 dups, "
            f"{dedup['kaggle_near_dup_pairs_merged']} near-dup pairs, and "
            f"{dedup['cross_split_near_dup_groups_dropped_count']} cross-split near-dup groups purged)."
        )
        fig_specs = [
            ("model_comparison_cv_and_test.png", "5-Fold CV & Held-Out Test Comparison"),
            ("learning_curves.png", "Loss & Accuracy Learning Curves (ViT-B/16 vs EfficientNet-B0)"),
            ("confusion_matrix_phone.png", "Phone-Test Confusion Matrix (n=178)"),
            ("confusion_matrix_kaggle.png", "Kaggle-Test Confusion Matrix (n=131)"),
            ("per_class_precision_recall.png", "Per-Class Precision, Recall & F1 Breakdown"),
        ]
        fig_cols = st.columns(2)
        for idx, (fname, caption) in enumerate(fig_specs):
            fpath = FIGURES_DIR / fname
            if fpath.exists():
                with fig_cols[idx % 2]:
                    st.image(str(fpath), caption=caption, width="stretch")


def main() -> None:
    """Render the FiberVision AI studio interface."""
    _inject_studio_css()
    reports = get_cached_reports()
    summary = get_feedback_summary()

    _render_html(
        f"""
        <div class="studio-topbar">
            <div>
                <h1 class="studio-brand">FiberVision AI</h1>
                <p class="studio-sub">4-Class Textile Fiber Classification &amp; Grad-CAM Studio</p>
            </div>
            <div class="studio-meta-group">
                <span class="meta-pill">ViT-B/16 Primary</span>
                <span class="meta-pill">Gate {DEFAULT_CONFIDENCE_THRESHOLD:.2f}</span>
                <span class="meta-pill">Feedback Logged: {summary['total_count']}</span>
            </div>
        </div>
        """
    )

    tab_inspector, tab_proof = st.tabs(
        ["🔬 Inspector", "📊 Model Proof & Feedback Queue"]
    )

    with tab_inspector:
        use_fastapi, api_url = _render_inspector_tab(reports=reports)
    with tab_proof:
        _render_proof_and_queue_tab(reports=reports, use_fastapi=use_fastapi, api_url=api_url)


if __name__ == "__main__":
    main()
