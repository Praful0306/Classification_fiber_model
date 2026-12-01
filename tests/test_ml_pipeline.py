"""Unit and integration tests for the 4-class textile fiber ML/DL pipeline."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch
from PIL import Image

from src.ml.common import (
    CLASSES,
    DEFAULT_IMAGE_SIZE,
    MODELS_DIR,
    PROJECT_ROOT,
    build_eval_transform,
    load_json,
)
from src.ml.predictor import FiberPredictor

DEMO_DIR = PROJECT_ROOT / "demo_samples" / "test_set_examples"


@pytest.fixture(scope="module")
def predictor() -> FiberPredictor:
    assert (MODELS_DIR / "primary_vit_b16.pt").exists(), "Missing primary_vit_b16.pt"
    assert (MODELS_DIR / "backup_efficientnet_b0.pt").exists(), "Missing backup_efficientnet_b0.pt"
    return FiberPredictor(models_dir=MODELS_DIR, confidence_threshold=0.70, device="cpu")


def test_model_artifacts_and_forward_pass_shapes(predictor: FiberPredictor) -> None:
    assert set(predictor.models.keys()) == {"primary", "backup"}
    assert predictor.classes == CLASSES

    dummy = torch.randn(1, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
    for model_key in ("primary", "backup"):
        logits = predictor.models[model_key](dummy)
        assert logits.shape == (1, len(CLASSES))
        probs = predictor.predict_proba_tensor(dummy, model_key=model_key)
        assert probs.shape == (1, len(CLASSES))
        assert np.isclose(probs.sum(), 1.0, atol=1e-4)


def test_train_serve_preprocess_parity(predictor: FiberPredictor) -> None:
    cfg = load_json(MODELS_DIR / "preprocess_config.json")
    for key in ("primary", "backup"):
        assert key in cfg
        expected_tf = build_eval_transform(
            mean=cfg[key]["mean"],
            std=cfg[key]["std"],
            image_size=cfg[key]["image_size"],
        )
        # Test aspect-ratio invariance on synthetic 16:9 and 4:3 images
        for w, h in ((1024, 576), (768, 1024)):
            pil_img = Image.new("RGB", (w, h), color=(120, 140, 160))
            t_serve = predictor.transforms[key](pil_img)
            t_expected = expected_tf(pil_img)
            assert t_serve.shape == (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
            assert torch.allclose(t_serve, t_expected, atol=1e-6)


def test_confidence_threshold_boundary(predictor: FiberPredictor) -> None:
    sample_path = min(DEMO_DIR.glob("*.jpg"))
    res_strict = predictor.predict_image(sample_path, model_key="primary", threshold=0.999999)
    assert res_strict["is_uncertain"] is True
    assert "Not Sure" in res_strict["predicted_label"]
    assert res_strict["wool_vs_not_wool"]["predicted_binary"] == "Uncertain"

    # With threshold 0.0, top prediction is always accepted
    res_permissive = predictor.predict_image(sample_path, model_key="primary", threshold=0.0)
    assert res_permissive["is_uncertain"] is False
    assert res_permissive["predicted_label"] in CLASSES


def test_gradcam_overlay_shape_and_speed(predictor: FiberPredictor) -> None:
    sample_path = min(DEMO_DIR.glob("*.jpg"))
    for model_key in ("primary", "backup"):
        t0 = time.perf_counter()
        res = predictor.predict_image(
            sample_path, model_key=model_key, threshold=0.70, return_explain=True
        )
        elapsed = time.perf_counter() - t0
        assert "explain" in res
        overlay = res["explain"]["overlay_rgb"]
        heatmap = res["explain"]["heatmap"]
        assert overlay.shape == (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE, 3)
        assert overlay.dtype == np.uint8
        assert heatmap.shape == (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
        assert 0.0 <= float(heatmap.min()) <= float(heatmap.max()) <= 1.0
        assert elapsed < 3.0, f"Grad-CAM too slow for {model_key}: {elapsed:.2f}s"


def test_smoke_inference_demo_samples(predictor: FiberPredictor) -> None:
    demo_files = sorted(DEMO_DIR.glob("*.jpg"))
    assert len(demo_files) == 8, f"Expected 8 demo images, found {len(demo_files)}"
    for img_path in demo_files:
        for model_key in ("primary", "backup"):
            res = predictor.predict_image(img_path, model_key=model_key, threshold=0.70)
            assert res["raw_top_class"] in CLASSES
            assert 0.0 <= res["confidence"] <= 1.0
            assert set(res["probabilities"].keys()) == set(CLASSES)
            assert pytest.approx(sum(res["probabilities"].values()), abs=1e-4) == 1.0
            w = res["wool_vs_not_wool"]
            assert pytest.approx(w["wool_probability"] + w["not_wool_probability"], abs=1e-4) == 1.0
