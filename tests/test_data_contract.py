"""Data contract tests verifying zero leakage, image integrity, and split balance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "manifest.csv"
AUDIT_PATH = PROJECT_ROOT / "reports" / "data_audit.json"
DEMO_DIR = PROJECT_ROOT / "demo_samples" / "test_set_examples"

EXPECTED_LABELS = {"cotton", "jute", "synthetic", "wool"}
EXPECTED_SPLITS = {"train", "valid", "test_kaggle", "test_phone"}
EXPECTED_DOMAINS = {"macro_or_micro", "phone_photo"}
EXPECTED_COLUMNS = [
    "image_id",
    "filepath",
    "label",
    "source_dataset",
    "domain",
    "split",
    "group_id",
    "fold",
    "md5",
    "width",
    "height",
]


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    return pd.read_csv(MANIFEST_PATH)


@pytest.fixture(scope="module")
def audit() -> dict:
    assert AUDIT_PATH.exists(), f"Missing audit JSON: {AUDIT_PATH}"
    return json.loads(AUDIT_PATH.read_text(encoding="utf-8"))


def test_manifest_schema_and_values(manifest: pd.DataFrame) -> None:
    assert list(manifest.columns) == EXPECTED_COLUMNS
    assert not manifest.isna().any().any(), "Manifest contains NaN values"
    assert manifest["image_id"].is_unique
    assert set(manifest["label"].unique()) == EXPECTED_LABELS
    assert set(manifest["split"].unique()) == EXPECTED_SPLITS
    assert set(manifest["domain"].unique()) == EXPECTED_DOMAINS

    train_folds = set(manifest.loc[manifest["split"] == "train", "fold"].unique())
    assert train_folds == {0, 1, 2, 3, 4}
    non_train_folds = set(manifest.loc[manifest["split"] != "train", "fold"].unique())
    assert non_train_folds == {-1}


def test_zero_corrupt_images_and_exact_metadata(manifest: pd.DataFrame) -> None:
    for row in manifest.itertuples(index=False):
        img_path = PROJECT_ROOT / row.filepath
        assert img_path.exists(), f"Missing file: {img_path}"
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im:
            im.load()
            # Check orientation-adjusted dimensions match manifest
            from PIL import ImageOps

            w, h = ImageOps.exif_transpose(im).size
        assert w > 0 and h > 0
        assert (w, h) == (row.width, row.height), f"Size mismatch for {row.filepath}"
        assert _md5(img_path) == row.md5, f"MD5 mismatch for {row.filepath}"


def test_zero_md5_leakage_across_splits_and_globally(manifest: pd.DataFrame) -> None:
    assert manifest["md5"].is_unique, "Duplicate MD5s found in manifest"
    splits = list(EXPECTED_SPLITS)
    for i, s1 in enumerate(splits):
        m1 = set(manifest.loc[manifest["split"] == s1, "md5"])
        for s2 in splits[i + 1 :]:
            m2 = set(manifest.loc[manifest["split"] == s2, "md5"])
            assert m1.isdisjoint(m2), f"MD5 overlap between {s1} and {s2}"


def test_zero_group_id_leakage_across_splits_and_folds(manifest: pd.DataFrame) -> None:
    splits = list(EXPECTED_SPLITS)
    for i, s1 in enumerate(splits):
        g1 = set(manifest.loc[manifest["split"] == s1, "group_id"])
        for s2 in splits[i + 1 :]:
            g2 = set(manifest.loc[manifest["split"] == s2, "group_id"])
            assert g1.isdisjoint(g2), f"group_id overlap between {s1} and {s2}"

    train_df = manifest[manifest["split"] == "train"]
    for f1 in range(5):
        g1 = set(train_df.loc[train_df["fold"] == f1, "group_id"])
        for f2 in range(f1 + 1, 5):
            g2 = set(train_df.loc[train_df["fold"] == f2, "group_id"])
            assert g1.isdisjoint(g2), f"group_id overlap between fold {f1} and {f2}"


def test_all_classes_present_and_balanced(manifest: pd.DataFrame) -> None:
    for split_name in ("train", "test_kaggle", "test_phone"):
        present = set(manifest.loc[manifest["split"] == split_name, "label"].unique())
        assert present == EXPECTED_LABELS, f"{split_name} missing classes: {EXPECTED_LABELS - present}"

    train_df = manifest[manifest["split"] == "train"]
    for fold in range(5):
        fold_classes = set(train_df.loc[train_df["fold"] == fold, "label"].unique())
        assert fold_classes == EXPECTED_LABELS, f"Fold {fold} missing classes"
        counts = train_df.loc[train_df["fold"] == fold, "label"].value_counts()
        assert (counts >= 20).all(), f"Fold {fold} severely imbalanced: {counts.to_dict()}"


def test_demo_samples_strictly_from_test_split(manifest: pd.DataFrame) -> None:
    assert DEMO_DIR.exists(), f"Missing demo directory: {DEMO_DIR}"
    demo_files = sorted(p for p in DEMO_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")
    assert len(demo_files) == 8, f"Expected 8 demo test images (2/class), found {len(demo_files)}"

    train_valid_md5s = set(manifest.loc[manifest["split"].isin(["train", "valid"]), "md5"])
    test_df = manifest[manifest["split"].isin(["test_phone", "test_kaggle"])]
    test_md5_to_label = dict(zip(test_df["md5"], test_df["label"]))

    seen_per_label: dict[str, int] = {lbl: 0 for lbl in EXPECTED_LABELS}
    for demo_path in demo_files:
        with Image.open(demo_path) as im:
            im.verify()
        digest = _md5(demo_path)
        assert digest not in train_valid_md5s, f"Leak! Demo file {demo_path.name} is in train/valid"
        assert digest in test_md5_to_label, f"Demo file {demo_path.name} not found in test splits"
        expected_label = demo_path.name.split("_")[0]
        assert test_md5_to_label[digest] == expected_label
        seen_per_label[expected_label] += 1

    assert all(cnt == 2 for cnt in seen_per_label.values()), f"Bad demo class counts: {seen_per_label}"


def test_audit_matches_manifest(manifest: pd.DataFrame, audit: dict) -> None:
    assert audit["total_images"] == len(manifest)
    assert audit["unique_md5_count"] == manifest["md5"].nunique()
    assert audit["unique_group_count"] == manifest["group_id"].nunique()
    assert audit["counts_by_label"] == manifest["label"].value_counts().sort_index().to_dict()
    assert audit["counts_by_split"] == manifest["split"].value_counts().sort_index().to_dict()
