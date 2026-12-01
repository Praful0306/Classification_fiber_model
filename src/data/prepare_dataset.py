"""Build a leakage-free, 4-class textile fiber dataset manifest and audit report.

Sources integrated (read-only on raw/external directories):
1. ``data/raw/kaggle_four_fibers`` (clean ``kaggle_*`` subsets of 1_four_fibers)
2. ``data/raw/user_jute_macros`` (two WhatsApp phone macro capture sessions)
3. ``data/external/textileclass7`` (Mendeley TextileClass-7: Cotton, Polyester->synthetic, Wool)

Outputs:
- ``data/processed/manifest.csv``
- ``reports/data_audit.json``
- ``demo_samples/test_set_examples/<label>_test_phone_0{1,2}.jpg``
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

RANDOM_STATE = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VALID_LABELS = ("cotton", "jute", "synthetic", "wool")
SPLIT_PRIORITY = {
    "test_phone": 4,
    "test_kaggle": 3,
    "valid": 2,
    "train": 1,
    "pool_kaggle": 0,
}

TC7_CLASS_MAP = {
    "Cotton": "cotton",
    "Polyester": "synthetic",
    "Wool": "wool",
}
TC7_OOD_CLASSES = ("Cotton MIxed", "Denim", "Silk", "Viscose")


@dataclass
class ImageRecord:
    """In-memory representation of a validated candidate image."""

    filepath: str
    label: str
    source_dataset: str
    domain: str
    split: str
    group_id: str
    base_name: str
    md5: str
    width: int
    height: int
    dhash: int
    thumb64: np.ndarray


def compute_md5(path: Path) -> str:
    """Return hex MD5 digest of a file."""
    hasher = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_image(path: Path) -> tuple[int, int, int, np.ndarray]:
    """Verify image readability and return (width, height, 64-bit dhash, 64x64 RGB array)."""
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        width, height = im.size
        rgb = im.convert("RGB")
        thumb64 = np.asarray(
            rgb.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32
        )
        gray9x8 = np.asarray(
            rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16
        )
    diff = gray9x8[:, 1:] > gray9x8[:, :-1]
    dhash = sum(1 << i for i, bit in enumerate(diff.flatten()) if bit)
    return width, height, dhash, thumb64


def strip_roboflow_suffix(stem: str) -> str:
    """Strip Roboflow ``.rf.<hex>`` augmentation hash from a filename stem."""
    return re.sub(r"\.rf\.[0-9a-fA-F]+$", "", stem)


def collect_kaggle_records(
    project_root: Path, skipped_files: list[dict[str, str]]
) -> list[ImageRecord]:
    """Scan ``data/raw/kaggle_four_fibers/<label>/<subsource>/*``."""
    base_dir = project_root / "data" / "raw" / "kaggle_four_fibers"
    records: list[ImageRecord] = []
    if not base_dir.exists():
        raise FileNotFoundError(f"Missing directory: {base_dir}")

    for path in sorted(base_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(project_root).as_posix()
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            skipped_files.append({"filepath": rel, "reason": "non_image_extension"})
            continue
        parts = path.relative_to(base_dir).parts
        if len(parts) < 3 or parts[0] not in VALID_LABELS:
            skipped_files.append({"filepath": rel, "reason": "unexpected_layout"})
            continue
        label, subsource = parts[0], parts[1]
        try:
            width, height, dhash, thumb64 = inspect_image(path)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            skipped_files.append({"filepath": rel, "reason": f"corrupt: {exc}"})
            continue
        base_name = path.stem
        records.append(
            ImageRecord(
                filepath=rel,
                label=label,
                source_dataset=subsource,
                domain="macro_or_micro",
                split="pool_kaggle",
                group_id=f"kff:{label}:{subsource}:{base_name}",
                base_name=base_name,
                md5=compute_md5(path),
                width=width,
                height=height,
                dhash=dhash,
                thumb64=thumb64,
            )
        )
    return records


def collect_user_jute_records(
    project_root: Path, skipped_files: list[dict[str, str]]
) -> list[ImageRecord]:
    """Scan ``data/raw/user_jute_macros/<session>/*``.

    Keeps the two capture sessions cleanly separated:
    - ``session_20261130_1852_portrait`` (8 photos) -> ``train`` (one burst group)
    - ``session_20261130_1832_landscape`` (4 photos) -> ``test_phone`` (held-out unseen session)
    """
    base_dir = project_root / "data" / "raw" / "user_jute_macros"
    records: list[ImageRecord] = []
    if not base_dir.exists():
        raise FileNotFoundError(f"Missing directory: {base_dir}")

    for path in sorted(base_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(project_root).as_posix()
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            skipped_files.append({"filepath": rel, "reason": "non_image_extension"})
            continue
        session = path.relative_to(base_dir).parts[0]
        if "1832" in session or "landscape" in session:
            split = "test_phone"
        else:
            split = "train"
        try:
            width, height, dhash, thumb64 = inspect_image(path)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            skipped_files.append({"filepath": rel, "reason": f"corrupt: {exc}"})
            continue
        base_name = path.stem
        records.append(
            ImageRecord(
                filepath=rel,
                label="jute",
                source_dataset="user_jute_macros",
                domain="phone_photo",
                split=split,
                group_id=f"user_jute:{session}",
                base_name=base_name,
                md5=compute_md5(path),
                width=width,
                height=height,
                dhash=dhash,
                thumb64=thumb64,
            )
        )
    return records


def collect_textileclass7_records(
    project_root: Path, skipped_files: list[dict[str, str]]
) -> tuple[list[ImageRecord], dict[str, Any]]:
    """Scan ``data/external/textileclass7/{train,valid,test}/<class>/*`` and log OOD classes."""
    base_dir = project_root / "data" / "external" / "textileclass7"
    if not base_dir.exists():
        raise FileNotFoundError(f"Missing directory: {base_dir}")

    records: list[ImageRecord] = []
    ood_summary: dict[str, Any] = {"counts_by_split_class": {}, "sample_paths": {}}

    for orig_split, mapped_split in (
        ("train", "train"),
        ("valid", "valid"),
        ("test", "test_phone"),
    ):
        split_dir = base_dir / orig_split
        if not split_dir.exists():
            continue
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            cls_name = class_dir.name
            if cls_name in TC7_OOD_CLASSES:
                ood_files = sorted(
                    f.relative_to(project_root).as_posix()
                    for f in class_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
                )
                key = f"{orig_split}/{cls_name}"
                ood_summary["counts_by_split_class"][key] = len(ood_files)
                ood_summary["sample_paths"][key] = ood_files[:5]
                continue

            if cls_name not in TC7_CLASS_MAP:
                continue

            label = TC7_CLASS_MAP[cls_name]
            for path in sorted(class_dir.iterdir()):
                if not path.is_file():
                    continue
                rel = path.relative_to(project_root).as_posix()
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    skipped_files.append({"filepath": rel, "reason": "non_image_extension"})
                    continue
                try:
                    width, height, dhash, thumb64 = inspect_image(path)
                except (OSError, UnidentifiedImageError, ValueError) as exc:
                    skipped_files.append({"filepath": rel, "reason": f"corrupt: {exc}"})
                    continue
                base_name = strip_roboflow_suffix(path.stem)
                records.append(
                    ImageRecord(
                        filepath=rel,
                        label=label,
                        source_dataset="textileclass7",
                        domain="phone_photo",
                        split=mapped_split,
                        group_id=f"tc7:{label}:{base_name}",
                        base_name=base_name,
                        md5=compute_md5(path),
                        width=width,
                        height=height,
                        dhash=dhash,
                        thumb64=thumb64,
                    )
                )
    return records, ood_summary


def deduplicate_exact_md5(
    records: list[ImageRecord],
) -> tuple[list[ImageRecord], list[dict[str, str]]]:
    """Keep one deterministic record per MD5, prioritizing test > valid > train > pool."""
    ordered = sorted(
        records,
        key=lambda r: (-SPLIT_PRIORITY[r.split], r.filepath),
    )
    seen: dict[str, ImageRecord] = {}
    kept: list[ImageRecord] = []
    removed: list[dict[str, str]] = []
    for rec in ordered:
        if rec.md5 in seen:
            removed.append(
                {
                    "removed_filepath": rec.filepath,
                    "kept_filepath": seen[rec.md5].filepath,
                    "md5": rec.md5,
                    "reason": "exact_md5_duplicate",
                }
            )
            continue
        seen[rec.md5] = rec
        kept.append(rec)
    return kept, removed


def merge_kaggle_near_duplicate_groups(records: list[ImageRecord]) -> int:
    """Merge near-identical ``pool_kaggle`` images into shared ``group_id`` via union-find."""
    kaggle_indices = [i for i, r in enumerate(records) if r.split == "pool_kaggle"]
    parent = {i: i for i in kaggle_indices}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Deterministic root: keep lexicographically smaller group_id
            if records[ra].group_id <= records[rb].group_id:
                parent[rb] = ra
            else:
                parent[ra] = rb

    merged_pairs = 0
    n = len(kaggle_indices)
    for idx_a in range(n):
        i = kaggle_indices[idx_a]
        ri = records[i]
        for idx_b in range(idx_a + 1, n):
            j = kaggle_indices[idx_b]
            rj = records[j]
            if ri.label != rj.label:
                continue
            if int(ri.dhash ^ rj.dhash).bit_count() <= 3:
                mae = float(np.mean(np.abs(ri.thumb64 - rj.thumb64)))
                if mae <= 5.0:
                    union(i, j)
                    merged_pairs += 1

    for i in kaggle_indices:
        root = find(i)
        if root != i:
            records[i].group_id = records[root].group_id
    return merged_pairs


def split_kaggle_train_test(
    records: list[ImageRecord], test_size: float = 0.15
) -> None:
    """Split ``pool_kaggle`` records into ``train`` and ``test_kaggle`` grouped by ``group_id``."""
    kaggle_recs = [r for r in records if r.split == "pool_kaggle"]
    group_meta: dict[str, tuple[str, str]] = {}
    for r in kaggle_recs:
        group_meta.setdefault(r.group_id, (r.label, r.source_dataset))

    groups = sorted(group_meta.keys())
    strata = [f"{group_meta[g][0]}__{group_meta[g][1]}" for g in groups]

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=RANDOM_STATE
    )
    _train_idx, test_idx = next(splitter.split(groups, strata))
    test_groups = {groups[i] for i in test_idx}

    for r in kaggle_recs:
        r.split = "test_kaggle" if r.group_id in test_groups else "train"


def remove_cross_split_near_duplicates(
    records: list[ImageRecord],
) -> tuple[list[ImageRecord], list[dict[str, Any]]]:
    """Drop ``train``/``valid`` groups whose images match higher-priority splits via perceptual hash.

    Catches UUID-renamed Roboflow copies (e.g. TextileClass-7 images present in both
    ``train`` and ``valid``/``test`` under different filenames).
    """
    higher_splits = ("test_phone", "test_kaggle", "valid")
    flagged_groups: dict[str, dict[str, Any]] = {}

    for rec in records:
        if rec.split != "train":
            continue
        for other in records:
            if other.split not in higher_splits:
                continue
            if rec.label != other.label:
                continue
            dist = int(rec.dhash ^ other.dhash).bit_count()
            if dist <= 2:
                mae = float(np.mean(np.abs(rec.thumb64 - other.thumb64)))
                if mae <= 5.0:
                    flagged_groups[rec.group_id] = {
                        "dropped_group_id": rec.group_id,
                        "dropped_split": rec.split,
                        "matched_filepath": other.filepath,
                        "matched_split": other.split,
                        "trigger_filepath": rec.filepath,
                        "dhash_dist": dist,
                        "thumb64_mae": round(mae, 3),
                    }
                    break

    # Also check valid vs test_*
    for rec in records:
        if rec.split != "valid":
            continue
        for other in records:
            if other.split not in ("test_phone", "test_kaggle"):
                continue
            if rec.label != other.label:
                continue
            dist = int(rec.dhash ^ other.dhash).bit_count()
            if dist <= 2:
                mae = float(np.mean(np.abs(rec.thumb64 - other.thumb64)))
                if mae <= 5.0:
                    flagged_groups[rec.group_id] = {
                        "dropped_group_id": rec.group_id,
                        "dropped_split": rec.split,
                        "matched_filepath": other.filepath,
                        "matched_split": other.split,
                        "trigger_filepath": rec.filepath,
                        "dhash_dist": dist,
                        "thumb64_mae": round(mae, 3),
                    }
                    break

    kept = [r for r in records if r.group_id not in flagged_groups]
    return kept, list(flagged_groups.values())


def assign_cv_folds(df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Assign 5-fold ``StratifiedGroupKFold`` over ``split == 'train'`` rows."""
    df = df.copy()
    df["fold"] = -1
    train_mask = df["split"] == "train"
    train_df = df.loc[train_mask]

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
    )
    folds = np.full(len(train_df), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(train_df, train_df["label"], train_df["group_id"])
    ):
        folds[val_idx] = fold_idx
    df.loc[train_mask, "fold"] = folds
    return df


def export_demo_samples(
    df: pd.DataFrame, project_root: Path, per_class: int = 2
) -> list[dict[str, str]]:
    """Copy ``per_class`` held-out ``test_phone`` images per class into ``demo_samples/test_set_examples``."""
    out_dir = project_root / "demo_samples" / "test_set_examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_file in out_dir.iterdir():
        if old_file.is_file():
            old_file.unlink()

    exported: list[dict[str, str]] = []
    for label in VALID_LABELS:
        candidates = (
            df[(df["split"] == "test_phone") & (df["label"] == label)]
            .sort_values("filepath")
            .reset_index(drop=True)
        )
        if len(candidates) < per_class:
            raise ValueError(
                f"Not enough test_phone images for {label}: found {len(candidates)}, need {per_class}"
            )
        # Pick evenly spaced samples across the sorted list for visual variety
        indices = np.linspace(0, len(candidates) - 1, num=per_class, dtype=int)
        for sample_num, idx in enumerate(indices, start=1):
            row = candidates.iloc[int(idx)]
            src = project_root / row["filepath"]
            dst_name = f"{label}_test_phone_{sample_num:02d}.jpg"
            dst = out_dir / dst_name
            shutil.copy2(src, dst)
            exported.append(
                {
                    "demo_filename": dst_name,
                    "source_image_id": str(row["image_id"]),
                    "source_filepath": str(row["filepath"]),
                    "label": label,
                    "split": str(row["split"]),
                    "md5": str(row["md5"]),
                }
            )
    return exported


def build_audit_report(
    df: pd.DataFrame,
    skipped_files: list[dict[str, str]],
    md5_dups_removed: list[dict[str, str]],
    kaggle_near_dup_merges: int,
    cross_split_dropped: list[dict[str, Any]],
    ood_summary: dict[str, Any],
    exported_demos: list[dict[str, str]],
) -> dict[str, Any]:
    """Compile structured dataset audit metrics."""
    train_df = df[df["split"] == "train"]
    return {
        "total_images": len(df),
        "unique_md5_count": int(df["md5"].nunique()),
        "unique_group_count": int(df["group_id"].nunique()),
        "counts_by_label": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "counts_by_split": {str(k): int(v) for k, v in df["split"].value_counts().sort_index().items()},
        "counts_by_source": {
            str(k): int(v) for k, v in df["source_dataset"].value_counts().sort_index().items()
        },
        "counts_by_domain": {str(k): int(v) for k, v in df["domain"].value_counts().sort_index().items()},
        "counts_by_split_and_label": {
            f"{split}__{label}": int(cnt)
            for (split, label), cnt in df.groupby(["split", "label"]).size().items()
        },
        "train_counts_by_fold_and_label": {
            f"fold_{fold}__{label}": int(cnt)
            for (fold, label), cnt in train_df.groupby(["fold", "label"]).size().items()
        },
        "train_groups_by_fold": {
            f"fold_{fold}": int(cnt)
            for fold, cnt in train_df.groupby("fold")["group_id"].nunique().items()
        },
        "deduplication": {
            "exact_md5_duplicates_removed_count": len(md5_dups_removed),
            "exact_md5_duplicates_removed": md5_dups_removed,
            "kaggle_near_dup_pairs_merged": kaggle_near_dup_merges,
            "cross_split_near_dup_groups_dropped_count": len(cross_split_dropped),
            "cross_split_near_dup_groups_dropped": cross_split_dropped,
        },
        "skipped_non_image_or_corrupt_count": len(skipped_files),
        "skipped_non_image_or_corrupt": skipped_files,
        "textileclass7_ood_excluded": ood_summary,
        "exported_demo_samples": exported_demos,
    }


def main(project_root: Path | None = None) -> pd.DataFrame:
    """Run the full data preparation pipeline and persist manifest, audit, and demos."""
    root = project_root or Path(__file__).resolve().parents[2]
    skipped_files: list[dict[str, str]] = []

    kaggle_records = collect_kaggle_records(root, skipped_files)
    jute_records = collect_user_jute_records(root, skipped_files)
    tc7_records, ood_summary = collect_textileclass7_records(root, skipped_files)

    all_records = kaggle_records + jute_records + tc7_records
    deduped_records, md5_dups_removed = deduplicate_exact_md5(all_records)
    kaggle_near_dup_merges = merge_kaggle_near_duplicate_groups(deduped_records)
    split_kaggle_train_test(deduped_records, test_size=0.15)
    clean_records, cross_split_dropped = remove_cross_split_near_duplicates(
        deduped_records
    )

    clean_records.sort(key=lambda r: (r.split, r.label, r.source_dataset, r.filepath))
    rows = [
        {
            "image_id": f"fiber_{idx:05d}",
            "filepath": r.filepath,
            "label": r.label,
            "source_dataset": r.source_dataset,
            "domain": r.domain,
            "split": r.split,
            "group_id": r.group_id,
            "fold": -1,
            "md5": r.md5,
            "width": r.width,
            "height": r.height,
        }
        for idx, r in enumerate(clean_records, start=1)
    ]

    df = pd.DataFrame(rows)
    df = assign_cv_folds(df, n_splits=5)

    manifest_path = root / "data" / "processed" / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_path, index=False)

    exported_demos = export_demo_samples(df, root, per_class=2)
    audit = build_audit_report(
        df=df,
        skipped_files=skipped_files,
        md5_dups_removed=md5_dups_removed,
        kaggle_near_dup_merges=kaggle_near_dup_merges,
        cross_split_dropped=cross_split_dropped,
        ood_summary=ood_summary,
        exported_demos=exported_demos,
    )

    audit_path = root / "reports" / "data_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Saved manifest ({len(df)} rows) -> {manifest_path}")
    print(f"Saved audit report -> {audit_path}")
    print("Split x Label counts:")
    print(pd.crosstab(df["split"], df["label"], margins=True))
    print("\nTrain Fold x Label counts:")
    train_df = df[df["split"] == "train"]
    print(pd.crosstab(train_df["fold"], train_df["label"], margins=True))
    return df


if __name__ == "__main__":
    main()
