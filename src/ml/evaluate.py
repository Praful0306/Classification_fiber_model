"""Final held-out evaluation, OOD rejection sweep, McNemar test, and figure generation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from src.ml.baselines_and_cv import get_or_extract_handcrafted
from src.ml.common import (
    CLASS_TO_IDX,
    CLASSES,
    FIGURES_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    FiberImageDataset,
    compute_classification_metrics,
    load_json,
    load_manifest,
    save_json,
)
from src.ml.predictor import FiberPredictor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _predict_pytorch_split(
    predictor: FiberPredictor,
    model_key: str,
    filepaths: list[str],
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic batch inference returning (y_pred, probs [N, C])."""
    ds = FiberImageDataset(filepaths, labels=None, transform=predictor.transforms[model_key])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    prob_chunks = []
    for bx in loader:
        prob_chunks.append(predictor.predict_proba_tensor(bx, model_key=model_key))
    probs = np.concatenate(prob_chunks, axis=0)
    preds = np.argmax(probs, axis=1)
    return preds, probs


def _compute_wool_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    wool_idx: int,
) -> dict[str, Any]:
    """Compute derived binary Wool vs Not-Wool Accuracy, Precision, Recall, F1."""
    yt_bin = (y_true == wool_idx).astype(int)
    yp_bin = (y_pred == wool_idx).astype(int)
    acc = float(accuracy_score(yt_bin, yp_bin))
    p, r, f1, sup = precision_recall_fscore_support(
        yt_bin, yp_bin, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": acc,
        "wool_precision": float(p[1]),
        "wool_recall": float(r[1]),
        "wool_f1": float(f1[1]),
        "wool_support": int(sup[1]),
        "not_wool_support": int(sup[0]),
    }


def _compute_threshold_sweep(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: tuple[float, ...] = (0.50, 0.70, 0.85),
) -> list[dict[str, Any]]:
    """Evaluate selective accuracy and coverage across confidence thresholds."""
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    n_total = len(y_true)
    rows: list[dict[str, Any]] = []
    for th in thresholds:
        mask = confs >= th
        n_ans = int(np.sum(mask))
        cov = float(n_ans / n_total) if n_total > 0 else 0.0
        if n_ans > 0:
            acc_ans = float(accuracy_score(y_true[mask], preds[mask]))
            _, _, f1_arr, sup_arr = precision_recall_fscore_support(
                y_true[mask], preds[mask], labels=list(range(len(CLASSES))), zero_division=0
            )
            present = sup_arr > 0
            mac_f1_ans = float(np.mean(f1_arr[present])) if np.any(present) else 0.0
        else:
            acc_ans = 0.0
            mac_f1_ans = 0.0
        rows.append(
            {
                "threshold": float(th),
                "answered_count": n_ans,
                "rejected_count": int(n_total - n_ans),
                "total_count": int(n_total),
                "answered_pct": round(cov * 100.0, 2),
                "accuracy_on_answered": round(acc_ans, 4),
                "present_macro_f1_on_answered": round(mac_f1_ans, 4),
            }
        )
    return rows


def _mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, Any]:
    """Compute exact McNemar's binomial test comparing Model A vs Model B."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    n11 = int(np.sum(correct_a & correct_b))
    n10 = int(np.sum(correct_a & (~correct_b)))  # A right, B wrong
    n01 = int(np.sum((~correct_a) & correct_b))  # A wrong, B right
    n00 = int(np.sum((~correct_a) & (~correct_b)))
    discordant = n10 + n01
    if discordant > 0:
        p_val = float(binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided").pvalue)
        chi2_cc = float(((abs(n10 - n01) - 1.0) ** 2) / discordant) if abs(n10 - n01) >= 1 else 0.0
    else:
        p_val = 1.0
        chi2_cc = 0.0
    return {
        "both_correct_n11": n11,
        "a_only_correct_n10": n10,
        "b_only_correct_n01": n01,
        "both_wrong_n00": n00,
        "discordant_pairs": discordant,
        "exact_binomial_p_value": p_val,
        "continuity_corrected_chi2": chi2_cc,
        "significant_at_0_05": bool(p_val < 0.05),
    }


def _sample_ood_images(per_class: int = 20) -> list[dict[str, str]]:
    """Deterministically sample OOD textile images (Denim, Silk, Viscose) from textileclass7/test."""
    ood_root = PROJECT_ROOT / "data" / "external" / "textileclass7" / "test"
    samples: list[dict[str, str]] = []
    for cls_name in ("Denim", "Silk", "Viscose"):
        cls_dir = ood_root / cls_name
        if not cls_dir.exists():
            continue
        files = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for p in files[:per_class]:
            samples.append(
                {
                    "ood_class": cls_name,
                    "filepath": p.relative_to(PROJECT_ROOT).as_posix(),
                }
            )
    return samples


def _evaluate_ood_rejection(
    predictor: FiberPredictor,
    ood_samples: list[dict[str, str]],
    thresholds: tuple[float, ...] = (0.50, 0.70, 0.85),
) -> dict[str, Any]:
    """Measure OOD rejection rate across thresholds for Primary and Backup models."""
    if not ood_samples:
        return {"n_samples": 0}
    filepaths = [s["filepath"] for s in ood_samples]
    ood_classes = np.array([s["ood_class"] for s in ood_samples])

    out: dict[str, Any] = {"n_samples": len(ood_samples), "models": {}}
    for model_key in ("primary", "backup"):
        preds, probs = _predict_pytorch_split(predictor, model_key, filepaths)
        confs = np.max(probs, axis=1)
        th_stats = []
        for th in thresholds:
            rejected = confs < th
            per_ood_cls = {}
            for cls_name in ("Denim", "Silk", "Viscose"):
                m = ood_classes == cls_name
                if np.any(m):
                    per_ood_cls[cls_name] = {
                        "n": int(np.sum(m)),
                        "rejected": int(np.sum(rejected[m])),
                        "rejection_rate": round(float(np.mean(rejected[m])), 4),
                    }
            th_stats.append(
                {
                    "threshold": float(th),
                    "rejected_count": int(np.sum(rejected)),
                    "total_count": len(confs),
                    "rejection_rate": round(float(np.mean(rejected)), 4),
                    "mean_confidence": round(float(np.mean(confs)), 4),
                    "median_confidence": round(float(np.median(confs)), 4),
                    "per_ood_class": per_ood_cls,
                }
            )
        pred_counts = {CLASSES[i]: int(np.sum(preds == i)) for i in range(len(CLASSES))}
        out["models"][model_key] = {
            "threshold_sweep": th_stats,
            "raw_predicted_class_distribution": pred_counts,
        }
    return out


def _plot_model_comparison(
    cv_summary: dict[str, Any],
    test_results: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot 5-fold CV comparison across all models + held-out test comparison."""
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: 5-fold CV across key representative models
    models_list = cv_summary.get("models", [])
    labels = [m["model_family"] for m in models_list]
    accs = [m["cv_5fold_oof"]["accuracy"] for m in models_list]
    mac_p = [m["cv_5fold_oof"]["macro_precision"] for m in models_list]
    mac_f1 = [m["cv_5fold_oof"]["macro_f1"] for m in models_list]

    y = np.arange(len(labels))
    h = 0.26
    ax = axes[0]
    ax.barh(y + h, accs, height=h, label="Accuracy", color="#1f77b4")
    ax.barh(y, mac_p, height=h, label="Macro-Precision", color="#2ca02c")
    ax.barh(y - h, mac_f1, height=h, label="Macro-F1", color="#ff7f0e")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Score (5-Fold Grouped CV OOF)")
    ax.set_title("5-Fold Grouped CV: Classical vs Frozen Backbones")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)

    # Right panel: Held-out test_phone & test_kaggle comparison
    ax2 = axes[1]
    deployed_keys = [
        ("primary", "Primary\n(ViT-B/16)"),
        ("backup", "Backup\n(EffNet-B0)"),
        ("classical_rf", "Baseline\n(RandomForest)"),
    ]
    x = np.arange(len(deployed_keys))
    w = 0.18
    phone_acc = [test_results[k]["test_phone"]["accuracy"] for k, _ in deployed_keys]
    phone_f1 = [test_results[k]["test_phone"]["macro_f1"] for k, _ in deployed_keys]
    kag_acc = [test_results[k]["test_kaggle"]["accuracy"] for k, _ in deployed_keys]
    kag_f1 = [test_results[k]["test_kaggle"]["macro_f1"] for k, _ in deployed_keys]

    b1 = ax2.bar(x - 1.5 * w, phone_acc, width=w, label="Phone Acc", color="#1f77b4")
    b2 = ax2.bar(x - 0.5 * w, phone_f1, width=w, label="Phone Macro-F1", color="#6baed6")
    b3 = ax2.bar(x + 0.5 * w, kag_acc, width=w, label="Kaggle Acc", color="#d95f02")
    b4 = ax2.bar(x + 1.5 * w, kag_f1, width=w, label="Kaggle Macro-F1", color="#fdae6b")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in deployed_keys])
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Score")
    ax2.set_title("Held-Out Test Splits: Phone vs Kaggle")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_learning_curves(training_history: dict[str, Any], out_path: Path) -> None:
    """Plot Train vs Val Loss and Accuracy curves for Primary and Backup models."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    configs = [
        ("primary", "Primary: ViT-B/16 (MLP Head)", 0),
        ("backup", "Backup: EfficientNet-B0 (Top-Stage Fine-Tuned)", 1),
    ]
    for key, title, row in configs:
        hist = training_history[key]["history"]
        best_ep = training_history[key]["best_epoch"]
        epochs = [h["epoch"] for h in hist]
        tr_loss = [h["train_loss"] for h in hist]
        val_loss = [h["val_loss"] for h in hist]
        tr_acc = [h["train_accuracy"] for h in hist]
        val_acc = [h["val_accuracy"] for h in hist]

        ax_l = axes[row, 0]
        ax_l.plot(epochs, tr_loss, marker="o", linewidth=1.8, label="Train Loss")
        ax_l.plot(epochs, val_loss, marker="s", linewidth=1.8, label="Valid Loss")
        ax_l.axvline(best_ep, color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_ep})")
        ax_l.set_title(f"{title} — Loss")
        ax_l.set_xlabel("Epoch")
        ax_l.set_ylabel("Weighted Cross-Entropy")
        ax_l.grid(True, linestyle="--", alpha=0.35)
        ax_l.legend(fontsize=8.5)

        ax_a = axes[row, 1]
        ax_a.plot(epochs, tr_acc, marker="o", linewidth=1.8, label="Train Acc (4-cls)")
        ax_a.plot(epochs, val_acc, marker="s", linewidth=1.8, label="Valid Acc (3-cls)")
        ax_a.axvline(best_ep, color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_ep})")
        ax_a.set_ylim(0.5, 1.03)
        ax_a.set_title(f"{title} — Accuracy")
        ax_a.set_xlabel("Epoch")
        ax_a.set_ylabel("Accuracy")
        ax_a.grid(True, linestyle="--", alpha=0.35)
        ax_a.legend(fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(
    primary_cm: list[list[int]],
    backup_cm: list[list[int]],
    split_title: str,
    out_path: Path,
) -> None:
    """Plot Primary vs Backup confusion matrices side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, cm_list, name in (
        (axes[0], primary_cm, "Primary: ViT-B/16"),
        (axes[1], backup_cm, "Backup: EfficientNet-B0"),
    ):
        cm = np.asarray(cm_list, dtype=int)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sums, 1), dtype=float)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=20)
        ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"{name} ({split_title})")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                cnt = cm[i, j]
                pct = cm_norm[i, j] * 100.0
                color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(j, i, f"{cnt}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_per_class_precision_recall(test_results: dict[str, Any], out_path: Path) -> None:
    """Plot per-class Precision, Recall, and F1 for Primary on test_phone and test_kaggle."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, split_name, title in (
        (axes[0], "test_phone", "Primary (ViT-B/16) — Held-Out Phone Test"),
        (axes[1], "test_kaggle", "Primary (ViT-B/16) — Held-Out Kaggle Test"),
    ):
        pc = test_results["primary"][split_name]["per_class"]
        x = np.arange(len(CLASSES))
        w = 0.25
        prec = [pc[c]["precision"] for c in CLASSES]
        rec = [pc[c]["recall"] for c in CLASSES]
        f1 = [pc[c]["f1"] for c in CLASSES]

        b1 = ax.bar(x - w, prec, width=w, label="Precision", color="#1b9e77")
        b2 = ax.bar(x, rec, width=w, label="Recall", color="#7570b3")
        b3 = ax.bar(x + w, f1, width=w, label="F1-Score", color="#d95f02")
        for bars in (b1, b2, b3):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.015,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n(n={pc[c]['support']})" for c in CLASSES])
        ax.set_ylim(0.0, 1.14)
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_evaluation() -> dict[str, Any]:
    """Run held-out test evaluation, OOD test, McNemar test, and generate figures."""
    t0 = time.perf_counter()
    df = load_manifest()
    predictor = FiberPredictor(models_dir=MODELS_DIR, confidence_threshold=0.70, device="cpu")
    rf_model = joblib.load(MODELS_DIR / "baseline_random_forest.joblib")
    hc_feats = get_or_extract_handcrafted(df)

    wool_idx = CLASS_TO_IDX["wool"]

    splits_data: dict[str, dict[str, Any]] = {}
    for split_name in ("test_kaggle", "test_phone"):
        mask = (df["split"] == split_name).to_numpy()
        splits_data[split_name] = {
            "filepaths": df.loc[mask, "filepath"].tolist(),
            "y_true": df.loc[mask, "label_idx"].to_numpy(dtype=int),
            "hc_X": hc_feats[mask],
        }
    splits_data["test_combined"] = {
        "filepaths": splits_data["test_kaggle"]["filepaths"] + splits_data["test_phone"]["filepaths"],
        "y_true": np.concatenate(
            [splits_data["test_kaggle"]["y_true"], splits_data["test_phone"]["y_true"]]
        ),
        "hc_X": np.concatenate(
            [splits_data["test_kaggle"]["hc_X"], splits_data["test_phone"]["hc_X"]]
        ),
    }

    test_results: dict[str, dict[str, Any]] = {"primary": {}, "backup": {}, "classical_rf": {}}
    preds_cache: dict[tuple[str, str], np.ndarray] = {}
    probs_cache: dict[tuple[str, str], np.ndarray] = {}

    for split_name, sdata in splits_data.items():
        y_true = sdata["y_true"]
        for model_key in ("primary", "backup"):
            preds, probs = _predict_pytorch_split(predictor, model_key, sdata["filepaths"])
            preds_cache[(model_key, split_name)] = preds
            probs_cache[(model_key, split_name)] = probs
            m = compute_classification_metrics(y_true, preds)
            m["wool_vs_not_wool"] = _compute_wool_binary_metrics(y_true, preds, wool_idx)
            m["confidence_threshold_sweep"] = _compute_threshold_sweep(y_true, probs)
            test_results[model_key][split_name] = m

        # Classical Random Forest baseline
        rf_probs = rf_model.predict_proba(sdata["hc_X"])
        rf_preds = np.argmax(rf_probs, axis=1)
        preds_cache[("classical_rf", split_name)] = rf_preds
        m_rf = compute_classification_metrics(y_true, rf_preds)
        m_rf["wool_vs_not_wool"] = _compute_wool_binary_metrics(y_true, rf_preds, wool_idx)
        m_rf["confidence_threshold_sweep"] = _compute_threshold_sweep(y_true, rf_probs)
        test_results["classical_rf"][split_name] = m_rf

    # Paired McNemar's test comparing Primary vs Backup on identical test images
    mcnemar_results = {
        split_name: _mcnemar_test(
            splits_data[split_name]["y_true"],
            preds_cache[("primary", split_name)],
            preds_cache[("backup", split_name)],
        )
        for split_name in ("test_phone", "test_kaggle", "test_combined")
    }

    # OOD rejection evaluation (20 each from Denim, Silk, Viscose = 60 OOD images)
    ood_samples = _sample_ood_images(per_class=20)
    ood_results = _evaluate_ood_rejection(predictor, ood_samples)

    cv_summary = load_json(REPORTS_DIR / "cv_baselines_summary.json")
    training_history = load_json(REPORTS_DIR / "training_history.json")

    # Generate publication figures
    _plot_model_comparison(
        cv_summary, test_results, FIGURES_DIR / "model_comparison_cv_and_test.png"
    )
    _plot_learning_curves(training_history, FIGURES_DIR / "learning_curves.png")
    _plot_confusion_matrices(
        test_results["primary"]["test_phone"]["confusion_matrix"],
        test_results["backup"]["test_phone"]["confusion_matrix"],
        "Held-Out Phone Test (n=178)",
        FIGURES_DIR / "confusion_matrix_phone.png",
    )
    _plot_confusion_matrices(
        test_results["primary"]["test_kaggle"]["confusion_matrix"],
        test_results["backup"]["test_kaggle"]["confusion_matrix"],
        "Held-Out Kaggle Test (n=131)",
        FIGURES_DIR / "confusion_matrix_kaggle.png",
    )
    _plot_per_class_precision_recall(
        test_results, FIGURES_DIR / "per_class_precision_recall.png"
    )

    metrics_summary = {
        "classes": CLASSES,
        "default_confidence_threshold": 0.70,
        "evaluation_seconds": round(time.perf_counter() - t0, 2),
        "cv_and_baselines": cv_summary,
        "training_history": training_history,
        "held_out_test": test_results,
        "mcnemar_primary_vs_backup": mcnemar_results,
        "ood_rejection_test": ood_results,
    }
    save_json(metrics_summary, REPORTS_DIR / "metrics_summary.json")

    print("\n=== Held-Out Test Summary ===")
    for model_key in ("primary", "backup", "classical_rf"):
        for split_name in ("test_phone", "test_kaggle"):
            m = test_results[model_key][split_name]
            w = m["wool_vs_not_wool"]
            print(
                f"{model_key:14s} | {split_name:11s} | "
                f"Acc={m['accuracy']:.4f} MacP={m['macro_precision']:.4f} "
                f"MacR={m['macro_recall']:.4f} MacF1={m['macro_f1']:.4f} | "
                f"JuteF1={m['per_class']['jute']['f1']:.4f} | "
                f"WoolBinF1={w['wool_f1']:.4f}"
            )
    return metrics_summary


if __name__ == "__main__":
    run_evaluation()
