---
title: FiberVision AI
emoji: 🔬
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
short_description: 4-Class Textile Fiber Classifier (Cotton, Jute, Synthetic, Wool)
---

# FiberVision AI — 4-Class Textile Fiber Classification & Wool Authenticity System

Production-grade ML/DL pipeline, FastAPI inference server, and dark glassmorphic Streamlit examiner dashboard for classifying **Cotton**, **Jute**, **Synthetic**, and **Wool** textile surfaces with **0.70 uncertainty gating** and **Grad-CAM** visual explainability.

---

## Key Verified Results

- **Primary Model (`primary_vit_b16.pt`):** `vit_base_patch16_224.augreg_in21k_ft_in1k` + MLP Head
  - **5-Fold Grouped CV (OOF, n=3,167):** `90.24%` accuracy (`ViT-B/16 + RBF-SVM`), `88.82%` accuracy / `91.27%` macro-F1 (`ViT-B/16 + PyTorch MLP`)
  - **Held-Out Phone Test (`test_phone`, n=178):** `89.33%` accuracy · `91.85%` macro-precision · `91.82%` macro-F1 · `94.38%` Wool-vs-Not-Wool accuracy
  - **Confidence Gate @ 0.70 (`test_phone`):** `95.95%` accuracy on answered samples (`148/178`, `83.15%` coverage)
  - **Held-Out Kaggle Test (`test_kaggle`, n=131):** `100.00%` accuracy · `100.00%` macro-F1
  - **Combined Held-Out Test (`n=309`):** `93.85%` accuracy · `94.92%` macro-F1
- **Backup Model (`backup_efficientnet_b0.pt`):** `efficientnet_b0` (Top-Stage Fine-Tuned)
  - **Held-Out Phone Test (`n=178`):** `83.15%` accuracy · `87.08%` macro-F1
  - **Held-Out Kaggle Test (`n=131`):** `99.24%` accuracy · `99.36%` macro-F1
- **McNemar's Exact Binomial Test (Primary vs. Backup):**
  - `test_phone`: `p = 0.0433` (statistically significant at `alpha = 0.05`)
  - `test_combined`: `p = 0.0290` (statistically significant at `alpha = 0.05`)

---

## Project Structure

```text
fiber_project/
├── demo_samples/test_set_examples/   # 8 held-out phone test images (2 per class)
├── models/
│   ├── class_map.json
│   ├── model_registry.json
│   ├── preprocess_config.json
│   ├── primary_vit_b16.pt
│   ├── backup_efficientnet_b0.pt
│   └── baseline_random_forest.joblib
├── notebooks/
│   ├── fiber_classification_kaggle.ipynb
│   └── kernel-metadata.json
├── reports/
│   ├── cv_baselines_summary.json
│   ├── data_audit.json
│   ├── metrics_summary.json
│   ├── training_history.json
│   └── figures/
├── src/
│   ├── api/app.py                   # FastAPI (/health, /predict, /metrics)
│   ├── data/prepare_dataset.py
│   ├── ml/                          # architectures, baselines, train, evaluate, explain, predictor
│   └── ui/
│       ├── dashboard_helpers.py
│       └── streamlit_app.py         # Offline-first Streamlit examiner dashboard
└── tests/
    ├── test_data_contract.py
    ├── test_ml_pipeline.py
    └── test_api_and_ui.py
```

---

## Quick Start

All commands below assume your working directory is `fiber_project/`:

```bash
cd "d:\mini project data sets\fiber_project"
```

### 1. Run the Streamlit Examiner Dashboard (Single Command, Offline-Ready)

Works out-of-the-box with no external API server required:

```bash
streamlit run src/ui/streamlit_app.py
```

### 2. Run the FastAPI Inference Server (Optional / API Mode)

```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Available endpoints:
- `GET /health` — loaded models (`primary`, `backup`), class list, and default threshold (`0.70`)
- `POST /predict` — multipart image upload (`<= 15 MB`), `model_choice` (`primary|backup|both`), `threshold` (`0.1–0.9999`), `include_gradcam` (`true|false`)
- `GET /metrics` — combined `metrics_summary.json`, `cv_baselines_summary.json`, and `data_audit.json`

Once running, you can also toggle **"Route via FastAPI Server"** in the Streamlit sidebar.

### 3. Run All Tests & Linting

```bash
python -m pytest -v
python -m pytest tests/test_api_and_ui.py -v
python -m ruff check src/api src/ui tests/test_api_and_ui.py
```

### 4. Push the Kaggle Notebook via Kaggle CLI

Ensure `~/.kaggle/kaggle.json` is configured and update `"id"` in `notebooks/kernel-metadata.json` to your Kaggle username if needed, then run:

```bash
kaggle kernels push -p notebooks
```

This pushes `notebooks/fiber_classification_kaggle.ipynb` using `notebooks/kernel-metadata.json`.
