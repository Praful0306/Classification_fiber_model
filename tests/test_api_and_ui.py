"""FastAPI endpoint tests, feedback store unit tests, and Streamlit AppTest tests."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from streamlit.testing.v1 import AppTest

import src.api.app as api_app
from src.ml.auto_retrain import auto_retrain_from_feedback
from src.ml.common import CLASSES, DEFAULT_IMAGE_SIZE, MODELS_DIR, PROJECT_ROOT
from src.ml.feedback_store import (
    FEEDBACK_COLUMNS,
    RETRAIN_COLUMNS,
    export_retrain_batch,
    get_feedback_summary,
    save_feedback,
)
from src.ml.predictor import FiberPredictor
from src.ui.dashboard_helpers import (
    EXAMINER_QUESTIONS,
    answer_examiner_question,
    build_fiber_description,
    load_reports,
)

DEMO_DIR = PROJECT_ROOT / "demo_samples" / "test_set_examples"
STREAMLIT_APP_PATH = PROJECT_ROOT / "src" / "ui" / "streamlit_app.py"


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return FastAPI TestClient with preloaded models."""
    api_app.get_predictor()
    with TestClient(api_app.app) as tc:
        yield tc


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert set(data["loaded_models"]) == {"primary", "backup"}
    assert data["classes"] == CLASSES
    assert pytest.approx(data["default_threshold"], abs=1e-6) == 0.70
    assert "primary" in data["model_details"]
    assert "backup" in data["model_details"]


def test_metrics_endpoint(client: TestClient) -> None:
    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert set(data.keys()) == {"metrics_summary", "cv_baselines_summary", "data_audit"}
    assert data["data_audit"]["total_images"] == 3650
    assert len(data["cv_baselines_summary"]["models"]) == 17
    assert "held_out_test" in data["metrics_summary"]


@pytest.mark.parametrize(
    "filename",
    [
        "cotton_test_phone_01.jpg",
        "jute_test_phone_01.jpg",
        "synthetic_test_phone_01.jpg",
        "wool_test_phone_01.jpg",
    ],
)
def test_predict_valid_demo_images(client: TestClient, filename: str) -> None:
    img_path = DEMO_DIR / filename
    assert img_path.exists(), f"Missing demo sample: {img_path}"

    with img_path.open("rb") as f:
        resp = client.post("/predict", files={"file": (filename, f, "image/jpeg")})

    assert resp.status_code == 200
    body = resp.json()
    assert body["model_used"] == "primary"
    assert body["raw_top_class"] in CLASSES
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body["probabilities"].keys()) == set(CLASSES)
    assert pytest.approx(sum(body["probabilities"].values()), abs=1e-4) == 1.0

    wool = body["wool_vs_not_wool"]
    assert pytest.approx(wool["wool_probability"] + wool["not_wool_probability"], abs=1e-4) == 1.0
    assert wool["predicted_binary"] in {"Wool", "Not-Wool", "Uncertain"}

    assert body["gradcam_base64"] is not None
    assert body["gradcam_base64"].startswith("data:image/png;base64,")
    png_bytes = base64.b64decode(body["gradcam_base64"].split(",", 1)[1])
    with Image.open(io.BytesIO(png_bytes)) as cam_im:
        assert cam_im.size == (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)

    assert body["inference_ms"] > 0.0
    assert body["backup_comparison"] is None


def test_predict_both_models_query_and_form(client: TestClient) -> None:
    img_path = DEMO_DIR / "wool_test_phone_01.jpg"
    raw_bytes = img_path.read_bytes()

    resp_q = client.post(
        "/predict?model_choice=both&include_gradcam=true",
        files={"file": ("wool.jpg", raw_bytes, "image/jpeg")},
    )
    assert resp_q.status_code == 200
    body_q = resp_q.json()
    assert body_q["model_used"] == "primary"
    assert body_q["backup_comparison"] is not None
    assert body_q["backup_comparison"]["model_used"] == "backup"
    assert isinstance(body_q["backup_comparison"]["agreement"], bool)
    assert body_q["backup_comparison"]["gradcam_base64"].startswith("data:image/png;base64,")

    resp_f = client.post(
        "/predict",
        files={"file": ("wool.jpg", raw_bytes, "image/jpeg")},
        data={"model_choice": "both", "include_gradcam": "false"},
    )
    assert resp_f.status_code == 200
    body_f = resp_f.json()
    assert body_f["gradcam_base64"] is None
    assert body_f["backup_comparison"] is not None
    assert body_f["backup_comparison"]["gradcam_base64"] is None


def test_predict_low_confidence_threshold_boundary(client: TestClient) -> None:
    img_path = DEMO_DIR / "cotton_test_phone_01.jpg"
    with img_path.open("rb") as f:
        resp = client.post(
            "/predict?threshold=0.9999&include_gradcam=false",
            files={"file": ("cotton.jpg", f, "image/jpeg")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_uncertain"] is True
    assert body["predicted_class"] == "Not Sure / Low Confidence"
    assert body["wool_vs_not_wool"]["predicted_binary"] == "Uncertain"


def test_predict_rejects_invalid_and_empty_uploads_cleanly(client: TestClient) -> None:
    resp_corrupt = client.post(
        "/predict",
        files={"file": ("corrupt.jpg", b"not-a-valid-image-payload", "image/jpeg")},
    )
    assert resp_corrupt.status_code == 400

    resp_empty = client.post(
        "/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert resp_empty.status_code == 400

    oversized = b"0" * (15 * 1024 * 1024 + 1024)
    resp_big = client.post(
        "/predict",
        files={"file": ("huge.jpg", oversized, "image/jpeg")},
    )
    assert resp_big.status_code == 400


def test_feedback_store_save_dedup_summary_and_export(tmp_path: Path) -> None:
    fb_dir = tmp_path / "feedback"
    wool_bytes = (DEMO_DIR / "wool_test_phone_01.jpg").read_bytes()
    cotton_bytes = (DEMO_DIR / "cotton_test_phone_01.jpg").read_bytes()

    with pytest.raises(ValueError, match="Invalid true_label"):
        save_feedback(
            image_bytes_or_pil=wool_bytes,
            model_used="primary",
            predicted_class="wool",
            raw_top_class="wool",
            confidence=0.95,
            is_uncertain=False,
            true_label="denim",
            feedback_dir=fb_dir,
        )

    res1 = save_feedback(
        image_bytes_or_pil=wool_bytes,
        model_used="primary",
        predicted_class="wool",
        raw_top_class="wool",
        confidence=0.96,
        is_uncertain=False,
        true_label="wool",
        user_note="clean merino knit",
        feedback_dir=fb_dir,
    )
    assert res1["is_correct"] is True
    assert res1["true_label"] == "wool"
    assert res1["total_feedback_count"] == 1
    assert (fb_dir / "images" / f"{res1['md5']}.jpg").exists()

    # Re-submitting the same image updates cleanly without duplicating rows
    res1_dup = save_feedback(
        image_bytes_or_pil=wool_bytes,
        model_used="primary",
        predicted_class="wool",
        raw_top_class="wool",
        confidence=0.96,
        is_uncertain=False,
        true_label="synthetic",
        user_note="corrected to synthetic",
        feedback_dir=fb_dir,
    )
    assert res1_dup["feedback_id"] == res1["feedback_id"]
    assert res1_dup["is_correct"] is False
    assert res1_dup["total_feedback_count"] == 1

    # Second distinct image (via PIL Image) increments count
    with Image.open(io.BytesIO(cotton_bytes)) as pil_cotton:
        res2 = save_feedback(
            image_bytes_or_pil=pil_cotton,
            model_used="primary",
            predicted_class="cotton",
            raw_top_class="cotton",
            confidence=0.91,
            is_uncertain=False,
            true_label="cotton",
            feedback_dir=fb_dir,
        )
    assert res2["total_feedback_count"] == 2

    log_df = pd.read_csv(fb_dir / "feedback_log.csv")
    assert list(log_df.columns) == FEEDBACK_COLUMNS
    assert len(log_df) == 2

    summary = get_feedback_summary(feedback_dir=fb_dir)
    assert summary["total_count"] == 2
    assert summary["confirmed_correct"] == 1
    assert summary["corrected_mistakes"] == 1
    assert summary["ready_for_retrain"] == 2
    assert summary["per_true_label"] == {"cotton": 1, "jute": 0, "synthetic": 1, "wool": 0}
    assert len(summary["recent_records"]) == 2

    exported = export_retrain_batch(feedback_dir=fb_dir)
    assert exported["exported_count"] == 2
    retrain_df = pd.read_csv(fb_dir / "retrain_candidates.csv")
    assert list(retrain_df.columns) == RETRAIN_COLUMNS
    assert len(retrain_df) == 2


def test_feedback_api_endpoints(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fb_dir = tmp_path / "api_feedback"
    monkeypatch.setattr(api_app, "FEEDBACK_DIR", fb_dir)

    wool_bytes = (DEMO_DIR / "wool_test_phone_01.jpg").read_bytes()
    jute_bytes = (DEMO_DIR / "jute_test_phone_01.jpg").read_bytes()

    resp_ok = client.post(
        "/feedback",
        files={"file": ("wool.jpg", wool_bytes, "image/jpeg")},
        data={
            "model_used": "primary",
            "predicted_class": "wool",
            "raw_top_class": "wool",
            "confidence": "0.94",
            "is_uncertain": "false",
            "true_label": "wool",
            "user_note": "macro wool",
        },
    )
    assert resp_ok.status_code == 200
    body_ok = resp_ok.json()
    assert body_ok["status"] == "saved"
    assert body_ok["is_correct"] is True
    assert body_ok["true_label"] == "wool"
    assert body_ok["total_feedback_count"] == 1

    resp_corr = client.post(
        "/feedback",
        files={"file": ("jute.jpg", jute_bytes, "image/jpeg")},
        data={
            "model_used": "primary",
            "predicted_class": "Not Sure / Low Confidence",
            "raw_top_class": "cotton",
            "confidence": "0.52",
            "is_uncertain": "true",
            "true_label": "jute",
            "user_note": "coarse burlap",
        },
    )
    assert resp_corr.status_code == 200
    body_corr = resp_corr.json()
    assert body_corr["is_correct"] is False
    assert body_corr["true_label"] == "jute"
    assert body_corr["total_feedback_count"] == 2

    resp_invalid = client.post(
        "/feedback",
        files={"file": ("wool.jpg", wool_bytes, "image/jpeg")},
        data={
            "model_used": "primary",
            "predicted_class": "wool",
            "raw_top_class": "wool",
            "confidence": "0.90",
            "is_uncertain": "false",
            "true_label": "silk",
        },
    )
    assert resp_invalid.status_code == 422

    resp_bad_img = client.post(
        "/feedback",
        files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        data={
            "model_used": "primary",
            "predicted_class": "wool",
            "raw_top_class": "wool",
            "confidence": "0.90",
            "is_uncertain": "false",
            "true_label": "wool",
        },
    )
    assert resp_bad_img.status_code == 400

    resp_summary = client.get("/feedback/summary")
    assert resp_summary.status_code == 200
    summary = resp_summary.json()
    assert summary["total_count"] == 2
    assert summary["confirmed_correct"] == 1
    assert summary["corrected_mistakes"] == 1
    assert summary["ready_for_retrain"] == 2
    assert len(summary["recent_records"]) == 2


def test_examiner_qa_and_fiber_description_grounding() -> None:
    reports = load_reports()
    for q_key in EXAMINER_QUESTIONS:
        ans = answer_examiner_question(q_key, prediction=None, reports=reports)
        assert ans["title"]
        assert ans["answer"]
        assert len(ans["badges"]) >= 1

    desc = build_fiber_description(
        {
            "raw_top_class": "wool",
            "confidence": 0.92,
            "threshold": 0.70,
            "is_uncertain": False,
            "probabilities": {"wool": 0.92, "cotton": 0.04, "jute": 0.02, "synthetic": 0.02},
        }
    )
    assert "Wool" in desc["title"]
    assert "keratin" in desc["origin"].lower()


def test_streamlit_inspector_empty_bottom_process_and_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui_fb_dir = tmp_path / "ui_feedback"
    monkeypatch.setenv("FIBER_FEEDBACK_DIR", str(ui_fb_dir))

    at = AppTest.from_file(str(STREAMLIT_APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception, f"Streamlit initial render raised exception: {at.exception}"
    assert len(at.tabs) == 2

    # Bottom section must be 100% empty before Process is clicked
    initial_md = "\n".join(m.value for m in at.markdown)
    assert "Help the AI learn daily" not in initial_md
    assert "Fiber Description" not in initial_md
    assert all(b.key != "feedback_yes_btn" for b in at.button)

    # Select a held-out sample from dropdown without clicking Process yet
    sample_box = at.selectbox(key="demo_sample_select")
    wool_opt = next(opt for opt in sample_box.options if opt.startswith("Wool #01"))
    sample_box.select(wool_opt).run()
    assert not at.exception

    pre_process_md = "\n".join(m.value for m in at.markdown)
    assert "Help the AI learn daily" not in pre_process_md
    assert "Fiber Description" not in pre_process_md
    assert all(b.key != "feedback_yes_btn" for b in at.button)

    # Click Process -> Detection, Fiber Description, and Feedback Loop appear
    at.button(key="process_btn").click().run()
    assert not at.exception, f"Streamlit Process click raised exception: {at.exception}"

    post_process_md = "\n".join(m.value for m in at.markdown)
    assert "Help the AI learn daily" in post_process_md
    assert "Fiber Description" in post_process_md
    assert "4-Class Probability Distribution" in post_process_md

    yes_btn = next((b for b in at.button if b.key == "feedback_yes_btn"), None)
    assert yes_btn is not None, "Expected feedback_yes_btn after Process click"
    yes_btn.click().run()
    assert not at.exception

    summary = get_feedback_summary(feedback_dir=ui_fb_dir)
    assert summary["total_count"] == 1
    assert summary["confirmed_correct"] == 1
    assert len(at.success) >= 1

    # Selecting a different image resets processed_result so bottom returns to empty
    cotton_opt = next(opt for opt in sample_box.options if opt.startswith("Cotton #01"))
    at.selectbox(key="demo_sample_select").select(cotton_opt).run()
    assert not at.exception
    reset_md = "\n".join(m.value for m in at.markdown)
    assert "Help the AI learn daily" not in reset_md
    assert "Fiber Description" not in reset_md
    assert all(b.key != "feedback_yes_btn" for b in at.button)


def test_auto_retrain_replay_and_heldout_leak_guard(tmp_path: Path) -> None:
    import shutil

    from PIL import ImageEnhance

    tmp_models = tmp_path / "models"
    tmp_models.mkdir()
    for fname in ("class_map.json", "preprocess_config.json", "model_registry.json", "primary_vit_b16_head.pt"):
        shutil.copy2(MODELS_DIR / fname, tmp_models / fname)

    pred = FiberPredictor(models_dir=tmp_models, device="cpu")
    fb_dir = tmp_path / "feedback"

    # 1) Held-out test image must be skipped from training weights to prevent test leakage
    heldout_bytes = (DEMO_DIR / "cotton_test_phone_01.jpg").read_bytes()
    save_feedback(
        image_bytes_or_pil=heldout_bytes,
        model_used="primary",
        predicted_class="synthetic",
        raw_top_class="synthetic",
        confidence=0.80,
        is_uncertain=False,
        true_label="cotton",
        feedback_dir=fb_dir,
    )

    # 2) Brand-new user photo (modified copy not in manifest.csv) must retrain cleanly
    with Image.open(DEMO_DIR / "cotton_test_phone_02.jpg") as im:
        new_im = ImageEnhance.Brightness(im.convert("RGB")).enhance(1.03)
        buf = io.BytesIO()
        new_im.save(buf, format="JPEG", quality=92)
        novel_bytes = buf.getvalue()

    save_feedback(
        image_bytes_or_pil=novel_bytes,
        model_used="primary",
        predicted_class="synthetic",
        raw_top_class="synthetic",
        confidence=0.72,
        is_uncertain=False,
        true_label="cotton",
        feedback_dir=fb_dir,
    )

    res = auto_retrain_from_feedback(
        predictor=pred,
        feedback_dir=fb_dir,
        models_dir=tmp_models,
        epochs=4,
    )
    assert res["skipped_test_leak_count"] == 1
    assert res["trained_count"] == 1
    assert res["status"] == "trained"
    assert res["accepted"] is True
    assert res["mode"] == "full_replay"
    assert res["phone_acc_after"] >= res["phone_acc_before"] - 0.006

    summary = get_feedback_summary(feedback_dir=fb_dir)
    assert summary["ready_for_retrain"] == 0
    statuses = {r["retrain_status"] for r in summary["recent_records"]}
    assert statuses == {"trained", "skipped_test_leak"}


def test_fastapi_feedback_retrain_endpoint(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fb_dir = tmp_path / "api_retrain_fb"
    monkeypatch.setattr(api_app, "FEEDBACK_DIR", fb_dir)

    resp_empty = client.post("/feedback/retrain")
    assert resp_empty.status_code == 200
    assert resp_empty.json()["status"] == "noop"
    assert resp_empty.json()["trained_count"] == 0
