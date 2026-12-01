"""FastAPI endpoint tests and Streamlit AppTest smoke tests."""

from __future__ import annotations

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.api.app import app, get_predictor
from src.ml.common import CLASSES, DEFAULT_IMAGE_SIZE, PROJECT_ROOT
from src.ui.dashboard_helpers import (
    EXAMINER_QUESTIONS,
    answer_examiner_question,
    load_reports,
)

DEMO_DIR = PROJECT_ROOT / "demo_samples" / "test_set_examples"
STREAMLIT_APP_PATH = PROJECT_ROOT / "src" / "ui" / "streamlit_app.py"


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return FastAPI TestClient with preloaded models."""
    get_predictor()
    with TestClient(app) as tc:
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

    # Via query parameters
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

    # Via multipart form fields with Grad-CAM disabled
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


def test_examiner_qa_grounding() -> None:
    reports = load_reports()
    for q_key in EXAMINER_QUESTIONS:
        ans = answer_examiner_question(q_key, prediction=None, reports=reports)
        assert ans["title"]
        assert ans["answer"]
        assert len(ans["badges"]) >= 1


def test_streamlit_app_smoke_render_and_demo_click() -> None:
    at = AppTest.from_file(str(STREAMLIT_APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception, f"Streamlit initial render raised exception: {at.exception}"
    assert len(at.tabs) == 3

    # Trigger clicking a held-out wool sample button and ensure rerun succeeds cleanly
    wool_btn = next(
        (b for b in at.button if b.key == "demo_btn_wool_test_phone_01.jpg"),
        None,
    )
    assert wool_btn is not None, "Expected demo_btn_wool_test_phone_01.jpg button in UI"
    wool_btn.click().run()
    assert not at.exception, f"Streamlit demo click raised exception: {at.exception}"
