"""FiberVision AI — Sleek Dark Glassmorphic Textile Fiber Examiner Dashboard."""

from __future__ import annotations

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

from src.ml.common import CLASSES, DEFAULT_CONFIDENCE_THRESHOLD, MODELS_DIR
from src.ml.predictor import FiberPredictor
from src.ui.dashboard_helpers import (
    EXAMINER_QUESTIONS,
    FIBER_COLORS,
    FIBER_DISPLAY,
    FIGURES_DIR,
    answer_examiner_question,
    build_cv_dataframe,
    build_ood_dataframe,
    build_per_class_dataframe,
    build_threshold_sweep_dataframe,
    call_fastapi_health,
    call_fastapi_predict,
    load_demo_catalog,
    load_reports,
    normalize_local_prediction,
)

st.set_page_config(
    page_title="FiberVision AI | Textile Fiber Classifier",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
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


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

        :root {
            --bg-obsidian: #070b14;
            --bg-slate: #0f172a;
            --glass-bg: rgba(15, 23, 42, 0.74);
            --glass-border: rgba(148, 163, 184, 0.18);
            --text-primary: #f8fafc;
            --text-muted: #94a3b8;
            --accent-cyan: #38bdf8;
            --accent-emerald: #10b981;
            --accent-amber: #f59e0b;
            --accent-violet: #a855f7;
        }

        html, body, [data-testid="stAppViewContainer"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background:
                radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.13), transparent 36%),
                radial-gradient(circle at 88% 15%, rgba(168, 85, 247, 0.12), transparent 34%),
                radial-gradient(circle at 50% 95%, rgba(16, 185, 129, 0.08), transparent 40%),
                linear-gradient(160deg, #050811 0%, #0b1120 55%, #0f172a 100%);
            color: var(--text-primary);
        }

        [data-testid="stSidebar"] {
            background: rgba(8, 13, 26, 0.88);
            backdrop-filter: blur(18px);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        @keyframes fadeSlideUp {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes barGrow {
            from { width: 0%; }
        }

        @keyframes pulseAmber {
            0%, 100% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.28); }
            50% { box-shadow: 0 0 22px 2px rgba(245, 158, 11, 0.22); }
        }

        .hero-header {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.62));
            border: 1px solid rgba(56, 189, 248, 0.24);
            border-radius: 18px;
            padding: 1.35rem 1.75rem;
            margin-bottom: 1.15rem;
            backdrop-filter: blur(16px);
            box-shadow: 0 18px 42px rgba(2, 6, 23, 0.45);
            animation: fadeSlideUp 0.45s ease-out;
        }

        .hero-eyebrow {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #38bdf8;
            margin-bottom: 0.3rem;
        }

        .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            background: linear-gradient(90deg, #f8fafc 0%, #bae6fd 60%, #c4b5fd 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-sub {
            color: #cbd5e1;
            font-size: 0.94rem;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }

        .glass-card {
            background: var(--glass-bg);
            border: 1px solid var(--glass-border);
            border-radius: 16px;
            padding: 1.2rem 1.35rem;
            backdrop-filter: blur(14px);
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.35);
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
            animation: fadeSlideUp 0.4s ease-out;
            margin-bottom: 0.85rem;
        }

        .glass-card:hover {
            transform: translateY(-2px);
            border-color: rgba(56, 189, 248, 0.34);
            box-shadow: 0 16px 38px rgba(2, 6, 23, 0.5);
        }

        .uncertain-card {
            background: linear-gradient(135deg, rgba(120, 53, 15, 0.35), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(245, 158, 11, 0.58);
            border-radius: 16px;
            padding: 1.2rem 1.35rem;
            animation: fadeSlideUp 0.4s ease-out, pulseAmber 2.8s infinite;
            margin-bottom: 0.85rem;
        }

        .fiber-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.38rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.92rem;
            letter-spacing: 0.02em;
            border: 1px solid currentColor;
        }

        .pill {
            display: inline-block;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
            background: rgba(30, 41, 59, 0.9);
            border: 1px solid rgba(148, 163, 184, 0.25);
            color: #e2e8f0;
            margin-right: 0.35rem;
            margin-bottom: 0.25rem;
        }

        .prob-row {
            margin-bottom: 0.68rem;
        }

        .prob-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.86rem;
            font-weight: 600;
            margin-bottom: 0.24rem;
            color: #e2e8f0;
        }

        .prob-track {
            width: 100%;
            height: 10px;
            border-radius: 999px;
            background: rgba(30, 41, 59, 0.95);
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.14);
        }

        .prob-fill {
            height: 100%;
            border-radius: 999px;
            animation: barGrow 0.65s cubic-bezier(0.22, 1, 0.36, 1);
            transition: width 0.35s ease;
        }

        .kpi-card {
            background: linear-gradient(145deg, rgba(15, 23, 42, 0.85), rgba(30, 41, 59, 0.55));
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1rem 1.1rem;
            text-align: left;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }

        .kpi-card:hover {
            transform: translateY(-2px);
            border-color: rgba(56, 189, 248, 0.4);
        }

        .kpi-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94a3b8;
            font-weight: 600;
        }

        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.55rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0.2rem 0;
        }

        .kpi-foot {
            font-size: 0.78rem;
            color: #cbd5e1;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: rgba(15, 23, 42, 0.6);
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.14);
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 9px;
            padding: 0.55rem 1.05rem;
            font-weight: 600;
            color: #cbd5e1;
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, rgba(56, 189, 248, 0.22), rgba(168, 85, 247, 0.22)) !important;
            color: #f8fafc !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
        }

        div.stButton > button {
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.24);
            background: rgba(15, 23, 42, 0.75);
            color: #f1f5f9;
            font-weight: 600;
            transition: all 0.2s ease;
        }

        div.stButton > button:hover {
            border-color: #38bdf8;
            background: rgba(30, 41, 59, 0.95);
            transform: translateY(-1px);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(reports: dict[str, Any]) -> tuple[bool, str]:
    audit = reports["data_audit"]
    registry = reports["model_registry"]
    ms = reports["metrics_summary"]
    phone_acc = ms["held_out_test"]["primary"]["test_phone"]["accuracy"] * 100.0
    kaggle_acc = ms["held_out_test"]["primary"]["test_kaggle"]["accuracy"] * 100.0

    with st.sidebar:
        st.markdown("### 🔬 FiberVision Control")
        st.caption("4-Class Textile Fiber Classification & Grad-CAM Lab")

        use_fastapi = st.toggle(
            "Route via FastAPI Server",
            value=False,
            help="Off = Zero-setup offline CPU engine. On = Call local FastAPI /predict endpoint.",
        )
        api_url = st.text_input(
            "FastAPI Base URL",
            value="http://127.0.0.1:8000",
            disabled=not use_fastapi,
        )

        if use_fastapi:
            health = call_fastapi_health(api_url)
            if health:
                st.success(f"FastAPI Online · {', '.join(health['loaded_models'])}")
            else:
                st.warning("FastAPI unreachable — start uvicorn or turn toggle off for offline mode.")
        else:
            st.info("Offline Engine Active (Zero External Server Required)")

        st.divider()
        st.markdown("#### Registered Checkpoints")
        st.markdown(
            f"""
            <div class="glass-card" style="padding:0.85rem 1rem;">
                <div style="font-size:0.82rem;font-weight:700;color:#38bdf8;">Primary: {html.escape(registry['primary']['name'])}</div>
                <div style="font-size:0.75rem;color:#94a3b8;margin-bottom:0.55rem;">Best epoch {registry['primary']['best_epoch']} · Phone {phone_acc:.2f}% · Kaggle {kaggle_acc:.1f}%</div>
                <div style="font-size:0.82rem;font-weight:700;color:#c084fc;">Backup: {html.escape(registry['backup']['name'])}</div>
                <div style="font-size:0.75rem;color:#94a3b8;">Best epoch {registry['backup']['best_epoch']} · CNN comparator</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Dataset Audit Snapshot")
        st.markdown(
            f"""
            <div style="font-size:0.8rem;color:#cbd5e1;line-height:1.6;">
                • <b>{audit['total_images']:,}</b> unique MD5 images<br>
                • <b>{audit['unique_group_count']:,}</b> leakage-free groups<br>
                • <b>{audit['deduplication']['cross_split_near_dup_groups_dropped_count']}</b> cross-split near-dups removed<br>
                • Threshold gate: <b>{DEFAULT_CONFIDENCE_THRESHOLD:.2f}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return use_fastapi, api_url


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
            st.warning(f"FastAPI call failed ({exc}); falling back seamlessly to local engine.")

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


def _render_probability_bars(probabilities: dict[str, float], threshold: float) -> None:
    """Render animated 4-class probability bars."""
    ordered = sorted(CLASSES, key=lambda c: probabilities.get(c, 0.0), reverse=True)
    bars_html = ['<div class="glass-card"><div style="font-weight:700;margin-bottom:0.75rem;font-size:0.96rem;">4-Class Softmax Probability Distribution</div>']
    for cls_name in ordered:
        prob = probabilities.get(cls_name, 0.0)
        pct = prob * 100.0
        color = FIBER_COLORS[cls_name]
        display = FIBER_DISPLAY[cls_name]
        bars_html.append(
            f"""
            <div class="prob-row">
                <div class="prob-meta">
                    <span>{html.escape(display)}</span>
                    <span style="font-family:'JetBrains Mono',monospace;color:{color};">{pct:.2f}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill" style="width:{min(max(pct, 1.0), 100.0):.2f}%;background:linear-gradient(90deg,{color},{color}bb);"></div>
                </div>
            </div>
            """
        )
    bars_html.append(
        f'<div style="font-size:0.76rem;color:#94a3b8;margin-top:0.45rem;">Active decision gate: <b>{threshold:.2f}</b> ({threshold*100:.0f}%). Predictions below this gate trigger <i>Not Sure / Low Confidence</i>.</div></div>'
    )
    st.markdown("".join(bars_html), unsafe_allow_html=True)


def _render_hero_prediction(res: dict[str, Any], true_label: str | None = None) -> None:
    """Render hero predicted fiber card + Wool vs Not-Wool binary indicator."""
    is_uncertain = res["is_uncertain"]
    raw_cls = res["raw_top_class"]
    conf_pct = res["confidence"] * 100.0
    color = FIBER_COLORS["uncertain"] if is_uncertain else FIBER_COLORS.get(raw_cls, "#38bdf8")
    label_text = "Not Sure / Low Confidence" if is_uncertain else FIBER_DISPLAY.get(raw_cls, raw_cls)
    card_cls = "uncertain-card" if is_uncertain else "glass-card"

    wool_info = res["wool_vs_not_wool"]
    wool_bin = wool_info["predicted_binary"]
    wool_pill_color = (
        "#10b981" if wool_bin == "Wool" else ("#f59e0b" if wool_bin == "Uncertain" else "#38bdf8")
    )

    true_badge = ""
    if true_label:
        true_disp = FIBER_DISPLAY.get(true_label, true_label)
        match_icon = "✅" if (not is_uncertain and raw_cls == true_label) else ("⚠️" if is_uncertain else "❌")
        true_badge = f'<span class="pill">Held-Out True Label: {html.escape(true_disp)} {match_icon}</span>'

    sub_note = (
        f"Peak softmax ({conf_pct:.1f}%) is below threshold {res['threshold']:.2f}. Raw top candidate: <b>{html.escape(FIBER_DISPLAY.get(raw_cls, raw_cls))}</b>."
        if is_uncertain
        else f"Passed {res['threshold']:.2f} safety threshold using <code>{html.escape(res['backbone'])}</code>."
    )

    explain_pill = (
        f'<span class="pill">Grad-CAM: {res["explain_ms"]:.0f} ms</span>'
        if res.get("explain_ms") is not None
        else ""
    )

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.75rem;">
                <div>
                    <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.09em;color:#94a3b8;font-weight:700;margin-bottom:0.4rem;">
                        Predicted Fiber Type ({html.escape(res['model_used'].upper())})
                    </div>
                    <span class="fiber-badge" style="color:{color};background:{color}1a;">
                        {"⚠️ " if is_uncertain else "🧬 "}{html.escape(label_text)}
                    </span>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.08em;color:#94a3b8;">Confidence</div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:1.7rem;font-weight:800;color:{color};">{conf_pct:.1f}%</div>
                </div>
            </div>
            <p style="font-size:0.86rem;color:#cbd5e1;margin:0.7rem 0 0.65rem 0;">{sub_note}</p>
            <div style="margin-bottom:0.55rem;">
                <span class="pill" style="color:{wool_pill_color};border-color:{wool_pill_color}66;">
                    Wool Gate: {html.escape(wool_bin)} ({wool_info['wool_probability']*100:.1f}% Wool / {wool_info['not_wool_probability']*100:.1f}% Not-Wool)
                </span>
                <span class="pill">Inference: {res['inference_ms']:.1f} ms</span>
                {explain_pill}
                {true_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_inspector_tab(
    reports: dict[str, Any],
    use_fastapi: bool,
    api_url: str,
) -> None:
    demo_catalog = load_demo_catalog(reports.get("data_audit"))

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.4, 1.2, 0.9])
    with ctrl_col1:
        model_label = st.selectbox(
            "Inference Architecture",
            options=[
                "Primary: ViT-B/16 (21k)",
                "Backup: EfficientNet-B0",
                "Side-by-Side Comparison",
            ],
            index=0,
        )
        model_map = {
            "Primary: ViT-B/16 (21k)": "primary",
            "Backup: EfficientNet-B0": "backup",
            "Side-by-Side Comparison": "both",
        }
        model_choice = model_map[model_label]

    with ctrl_col2:
        threshold = st.slider(
            "Confidence Threshold ('Not Sure' Gate)",
            min_value=0.10,
            max_value=0.95,
            value=DEFAULT_CONFIDENCE_THRESHOLD,
            step=0.05,
        )

    with ctrl_col3:
        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        include_gradcam = st.toggle("Show Grad-CAM Heatmap", value=True)

    st.markdown("#### Select Input Source")
    input_mode = st.radio(
        "Input Mode",
        options=[
            "Held-Out Test Set Showcase (8 Verified Samples)",
            "Upload Fabric Photo",
            "Live Camera / Phone Macro",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    active_image: Image.Image | None = None
    active_bytes: bytes | None = None
    active_filename = "sample.jpg"
    active_true_label: str | None = None

    if input_mode.startswith("Held-Out"):
        st.caption(
            "One-click samples from `demo_samples/test_set_examples/` (**Held-Out Test Set** — never seen during training)."
        )
        cols = st.columns(4)
        for idx, item in enumerate(demo_catalog):
            with cols[idx % 4]:
                if st.button(
                    f"🧪 {item['button_label']} · Test Set",
                    key=f"demo_btn_{item['filename']}",
                    width="stretch",
                ):
                    st.session_state["selected_demo_filename"] = item["filename"]

        selected_name = st.session_state.get("selected_demo_filename")
        if selected_name is None and demo_catalog:
            selected_name = demo_catalog[0]["filename"]
            st.session_state["selected_demo_filename"] = selected_name

        selected_item = next((d for d in demo_catalog if d["filename"] == selected_name), None)
        if selected_item is not None:
            raw_bytes = selected_item["path"].read_bytes()
            with Image.open(io.BytesIO(raw_bytes)) as im:
                active_image = ImageOps.exif_transpose(im).convert("RGB")
            active_bytes = raw_bytes
            active_filename = selected_item["filename"]
            active_true_label = selected_item["true_label"]

    elif input_mode == "Upload Fabric Photo":
        uploaded = st.file_uploader(
            "Upload a macro or close-up fabric image (PNG, JPG, JPEG, WEBP)",
            type=["png", "jpg", "jpeg", "webp"],
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            try:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    active_image = ImageOps.exif_transpose(im).convert("RGB")
                active_bytes = raw_bytes
                active_filename = uploaded.name
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f"Could not decode uploaded image: {exc}")

    else:
        cam_photo = st.camera_input("Capture fabric weave macro using webcam or phone camera")
        if cam_photo is not None:
            raw_bytes = cam_photo.getvalue()
            with Image.open(io.BytesIO(raw_bytes)) as im:
                active_image = ImageOps.exif_transpose(im).convert("RGB")
            active_bytes = raw_bytes
            active_filename = "camera_capture.jpg"

    prediction_result: dict[str, Any] | None = None
    if active_image is not None and active_bytes is not None:
        with st.spinner("Running preprocessing, inference & Grad-CAM..."):
            prediction_result = _run_inference(
                pil_img=active_image,
                image_bytes=active_bytes,
                filename=active_filename,
                model_choice=model_choice,
                threshold=threshold,
                include_gradcam=include_gradcam,
                use_fastapi=use_fastapi,
                api_url=api_url,
            )

        left_col, right_col = st.columns([1.05, 1.15], gap="large")
        with left_col:
            _render_hero_prediction(prediction_result, true_label=active_true_label)
            _render_probability_bars(prediction_result["probabilities"], threshold=threshold)

        with right_col:
            if include_gradcam and prediction_result.get("gradcam_image") is not None:
                img_c1, img_c2 = st.columns(2)
                with img_c1:
                    st.markdown("**Original Input**")
                    st.image(active_image, width="stretch")
                with img_c2:
                    st.markdown(f"**Grad-CAM ({prediction_result['model_used'].title()})**")
                    st.image(prediction_result["gradcam_image"], width="stretch")
            else:
                st.markdown("**Input Image**")
                st.image(active_image, width="stretch")

            if prediction_result.get("backup_comparison"):
                b = prediction_result["backup_comparison"]
                agree_pill = (
                    "✅ Models Agree" if b["agreement"] else "⚡ Architecture Disagreement"
                )
                st.markdown(
                    f"""
                    <div class="glass-card" style="margin-top:0.75rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                            <span style="font-weight:700;color:#c084fc;">Backup: EfficientNet-B0</span>
                            <span class="pill">{agree_pill}</span>
                        </div>
                        <div style="font-size:0.88rem;color:#e2e8f0;">
                            Prediction: <b>{html.escape(b['predicted_class'])}</b> ·
                            Confidence: <b>{b['confidence']*100:.1f}%</b> ·
                            Wool Gate: <b>{html.escape(b['wool_vs_not_wool']['predicted_binary'])}</b> ·
                            Latency: <b>{b['inference_ms']:.1f} ms</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if include_gradcam and b.get("gradcam_image") is not None:
                    st.markdown("**Backup Grad-CAM (EfficientNet-B0 `conv_head`)**")
                    st.image(b["gradcam_image"], width=280)
    else:
        st.info("Upload a fabric photo or switch to the Held-Out Test Set Showcase to inspect live predictions.")

    # Grounded Examiner Q&A Panel
    st.divider()
    st.markdown("### 🎓 Grounded Examiner Q&A (Live Output + Verified Metrics)")
    q_keys = list(EXAMINER_QUESTIONS.keys())
    selected_q = st.selectbox(
        "Choose a viva question to answer strictly from real outputs & metrics_summary.json:",
        options=q_keys,
        format_func=lambda k: EXAMINER_QUESTIONS[k],
    )
    qa_resp = answer_examiner_question(selected_q, prediction_result, reports)
    badges_html = "".join(f'<span class="pill">{html.escape(b)}</span>' for b in qa_resp["badges"])
    st.markdown(f'<div class="glass-card"><div style="margin-bottom:0.45rem;">{badges_html}</div></div>', unsafe_allow_html=True)
    st.markdown(qa_resp["answer"])


def _render_performance_tab(reports: dict[str, Any]) -> None:
    ms = reports["metrics_summary"]
    cv = reports["cv_baselines_summary"]

    phone_p = ms["held_out_test"]["primary"]["test_phone"]
    kaggle_p = ms["held_out_test"]["primary"]["test_kaggle"]
    combined_p = ms["held_out_test"]["primary"]["test_combined"]
    mcnemar_phone = ms["mcnemar_primary_vs_backup"]["test_phone"]

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    kpis = [
        (
            k1,
            "Phone-Test Accuracy",
            f"{phone_p['accuracy']*100:.2f}%",
            f"n={phone_p['n_samples']} · {phone_p['confidence_threshold_sweep'][1]['accuracy_on_answered']*100:.2f}% @0.70 gate",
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
            f"Wool-vs-Not-Wool Acc: {phone_p['wool_vs_not_wool']['accuracy']*100:.2f}%",
        ),
        (
            k4,
            "Kaggle-Test Accuracy",
            f"{kaggle_p['accuracy']*100:.2f}%",
            f"n={kaggle_p['n_samples']} · Combined: {combined_p['accuracy']*100:.2f}%",
        ),
        (
            k5,
            "McNemar p-value",
            f"{mcnemar_phone['exact_binomial_p_value']:.4f}",
            "ViT-B/16 > EfficientNet-B0 (p < 0.05)",
        ),
    ]
    for col, label, val, foot in kpis:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{html.escape(label)}</div>
                    <div class="kpi-value">{html.escape(val)}</div>
                    <div class="kpi-foot">{html.escape(foot)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    # 5-Fold CV Table
    st.markdown("#### 5-Fold Stratified Group Cross-Validation (All Tested Models)")
    cv_df = build_cv_dataframe(cv)
    st.dataframe(cv_df, width="stretch", hide_index=True)

    # Interactive Train vs Val Learning Curves from training_history
    st.markdown("#### Train vs. Validation Learning Curves (Overfitting / Underfitting Check)")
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
                line={"color": "#38bdf8", "width": 2.5},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[h["val_accuracy"] * 100 for h in hist],
                mode="lines+markers",
                name="Val Acc (%)",
                line={"color": "#10b981", "width": 2.5},
            )
        )
        fig.update_layout(
            title=title,
            template="plotly_dark",
            paper_bgcolor="rgba(15,23,42,0.55)",
            plot_bgcolor="rgba(15,23,42,0.35)",
            height=330,
            margin={"l": 30, "r": 20, "t": 45, "b": 30},
            xaxis_title="Epoch",
            yaxis_title="Accuracy (%)",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        )
        with col:
            st.plotly_chart(fig, width="stretch")

    # Per-Class, Threshold Sweep & OOD Tables
    pc_col, sw_col = st.columns(2)
    with pc_col:
        st.markdown("#### Per-Class Phone-Test Metrics (Primary ViT-B/16)")
        st.dataframe(build_per_class_dataframe(ms, "primary", "test_phone"), width="stretch", hide_index=True)
    with sw_col:
        st.markdown("#### Confidence Threshold Sweep (Phone-Test)")
        st.dataframe(build_threshold_sweep_dataframe(ms, "primary", "test_phone"), width="stretch", hide_index=True)

    st.markdown("#### Out-of-Distribution (OOD) Rejection Stress Test (Denim, Silk, Viscose · n=60)")
    st.dataframe(build_ood_dataframe(ms, "primary"), width="stretch", hide_index=True)

    # High-Res Publication Figures
    st.markdown("#### Verified Evaluation Figures (`reports/figures/`)")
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


def _render_scope_guide_tab(reports: dict[str, Any]) -> None:
    audit = reports["data_audit"]
    counts = audit["counts_by_label"]
    splits = audit["counts_by_split"]
    sources = audit["counts_by_source"]
    dedup = audit["deduplication"]

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            f"""
            <div class="glass-card">
                <h4 style="margin-top:0;color:#38bdf8;">1. Why 4-Class Fiber Classification (Phase 1 Scope)</h4>
                <p style="font-size:0.9rem;color:#cbd5e1;line-height:1.6;">
                    FiberVision AI classifies textile surfaces into <b>4 core fiber families</b>:
                    <b>Cotton</b> ({counts['cotton']:,}), <b>Jute</b> ({counts['jute']:,}),
                    <b>Synthetic</b> ({counts['synthetic']:,}), and <b>Wool</b> ({counts['wool']:,})
                    across <b>{audit['total_images']:,}</b> MD5-unique images ({splits['train']:,} train,
                    {splits['valid']:,} valid, {splits['test_phone']:,} phone test, {splits['test_kaggle']:,} Kaggle test).
                </p>
                <ul style="font-size:0.87rem;color:#cbd5e1;line-height:1.6;">
                    <li><b>Excluded Non-Fiber Archives:</b> <code>3_wool_grades.zip</code> (audited at 94.9% whole-sheep/animal images rather than fabric weaves) and <code>2_wool_species.zip</code> (live sheep breeds) were deliberately excluded to prevent animal-background shortcuts.</li>
                    <li><b>OOD Stress Classes Held Out:</b> TextileClass-7 classes without clean 4-class alignment (<i>Denim</i>, <i>Silk</i>, <i>Viscose</i>, <i>Cotton Mixed</i>) were isolated as an Out-of-Distribution rejection benchmark.</li>
                    <li><b>Leakage Prevention:</b> {dedup['exact_md5_duplicates_removed_count']} exact MD5 duplicate, {dedup['kaggle_near_dup_pairs_merged']} near-dup pairs, and {dedup['cross_split_near_dup_groups_dropped_count']} cross-split near-duplicate groups were purged via 64-bit dHash + 64×64 MAE before splitting.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="glass-card">
                <h4 style="margin-top:0;color:#10b981;">2. Why Wool Micron Grading Is Phase 2</h4>
                <p style="font-size:0.9rem;color:#cbd5e1;line-height:1.6;">
                    True wool micron grading (e.g. Ultrafine Merino &lt;17.5 µm vs. Coarse Rug Wool &gt;30 µm)
                    requires measuring individual fiber shaft diameters in micrometers.
                    Uncalibrated smartphone RGB photos lack a known pixel-to-micron scale bar and suffer
                    from lens magnification variance. Phase 2 will pair a calibrated clip-on optical microscope
                    with OFDA/Laserscan ground-truth micron labels.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="glass-card">
                <h4 style="margin-top:0;color:#eab308;">3. Step-by-Step Live Macro-Lens Capture Guide</h4>
                <ol style="font-size:0.9rem;color:#cbd5e1;line-height:1.75;padding-left:1.2rem;">
                    <li><b>Fill the Center Square:</b> Remember our serving transform applies <code>SquareCenterCrop</code> first — keep the fabric texture centered and filling &gt;80% of the frame.</li>
                    <li><b>Hold 5–10 cm Away (Macro Focus):</b> Tap the phone screen to lock sharp focus on individual yarns, twist, and surface fuzz rather than distant garment folds.</li>
                    <li><b>Use Diffuse Neutral Lighting:</b> Avoid direct camera flash (specular glare mimics synthetic sheen on cotton or wool). Natural window light or soft desk lamp works best.</li>
                    <li><b>Flatten &amp; Avoid Seams/Logos:</b> Lay the cloth flat on a neutral surface; keep tags, zippers, buttons, and borders out of frame.</li>
                    <li><b>Respect the 0.70 Gate:</b> If lighting is dim, blurry, or the fabric is a shiny blend (Silk/Viscose/Denim), the model is designed to return <b>Not Sure / Low Confidence</b> instead of guessing blindly.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

        src_rows = [{"Source Dataset": k, "Images": v} for k, v in sources.items()]
        st.markdown("#### Integrated Data Sources")
        st.dataframe(src_rows, width="stretch", hide_index=True)


def main() -> None:
    """Render the FiberVision AI multi-tab examiner dashboard."""
    _inject_custom_css()
    reports = get_cached_reports()
    use_fastapi, api_url = _render_sidebar(reports)

    st.markdown(
        """
        <div class="hero-header">
            <div class="hero-eyebrow">FiberVision AI · ViT-B/16 + EfficientNet-B0 · Grad-CAM Lab</div>
            <h1 class="hero-title">Textile Fiber Classification &amp; Wool Authenticity Inspector</h1>
            <p class="hero-sub">
                Leakage-audited 4-class classification (Cotton, Jute, Synthetic, Wool) with 0.70 uncertainty gating and live spatial explainability.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 Live Fiber Inspector",
            "📊 Model Performance & Proof",
            "🧭 Scope, Dataset Audit & Live Macro Guide",
        ]
    )

    with tab1:
        _render_inspector_tab(reports=reports, use_fastapi=use_fastapi, api_url=api_url)
    with tab2:
        _render_performance_tab(reports=reports)
    with tab3:
        _render_scope_guide_tab(reports=reports)


if __name__ == "__main__":
    main()
