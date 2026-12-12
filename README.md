<div align="center">

# 🛰️ AeroClassify

### Land-Use Intelligence from High-Resolution Aerial Imagery

*End-to-end deep learning pipeline classifying aerial orthophotos across 21 land-use categories with fine-tuned CNNs, Vision Transformers, and real-time Grad-CAM explainability.*

<br />

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces/balu5555/AeroClassify)
[![Best Accuracy](https://img.shields.io/badge/ViT--B%2F16%20Test%20Acc-99.37%25-10B981?style=for-the-badge)](https://huggingface.co/spaces/balu5555/AeroClassify)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.x-111827?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![React](https://img.shields.io/badge/React-19-0EA5E9?style=for-the-badge&logo=react&logoColor=white)](https://react.dev/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

<br />

[Live Space](https://huggingface.co/spaces/balu5555/AeroClassify) · [Benchmarks](#-model-performance) · [Architecture](#-system-architecture) · [Quick Start](#-quick-start) · [API Reference](#-api-reference) · [Deployment](#-deployment)

</div>

---

## ✨ Overview

**AeroClassify** pairs three fine-tuned ImageNet-1K backbones (**ResNet-50**, **EfficientNet-B0**, and **ViT-B/16**) with a production-ready **Flask + Waitress** inference server and a **React 19** web workspace.

- **Multi-Architecture Inference** — Switch between CNNs and a Vision Transformer on the fly, with automatic best-model selection.
- **Explainable AI (Grad-CAM)** — Live saliency heatmaps and overlays for `ResNet-50` and `EfficientNet-B0` with adjustable opacity and PNG export *(hooks are cleanly released per request)*.
- **Full-Stack Workspace** — Five dedicated views: *Overview*, *Classification Workspace*, *Dashboard*, *Explainability*, and *Dataset Explorer*.
- **Production Hardened** — Safe image decoding (corrupt, truncated, oversized, or disguised uploads), thread-safe per-model locking, readiness-aware `/api/health`, and `pytest` coverage.

---

## 📊 Model Performance

Evaluated on the held-out **UC Merced test split** (315 images, 15 per class — `results/metrics/metrics.json`):

| Model | Family | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Parameters | GPU Latency* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ViT-B/16** 🏆 | Transformer | **99.37%** | **0.9940** | **0.9937** | **0.9936** | 85.8 M | 12.7 ms |
| **ResNet-50** | CNN | 98.10% | 0.9831 | 0.9810 | 0.9807 | 23.6 M | **8.9 ms** |
| **EfficientNet-B0** | CNN | 96.51% | 0.9677 | 0.9651 | 0.9651 | **4.0 M** | 13.5 ms |

> <sub>*Mean of 100 single-image forward passes on GPU. Validation accuracy at best checkpoint: ViT-B/16 `100.00%`, ResNet-50 `99.68%`, EfficientNet-B0 `98.73%`.</sub>

---

## 📸 Visual Showcase

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/screenshots/home.png" alt="Overview" /><br />
      <sub><b>Overview</b> — Project summary & quick launch</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/screenshots/classify.png" alt="Classification Workspace" /><br />
      <sub><b>Classification Workspace</b> — Drag-and-drop, top-3 confidence & Grad-CAM</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/screenshots/dashboard.png" alt="Dashboard" /><br />
      <sub><b>Dashboard</b> — Live server status, test metrics & session history</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/screenshots/explainability.png" alt="Explainability" /><br />
      <sub><b>Explainability</b> — Side-by-side Grad-CAM saliency inspection</sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="docs/screenshots/dataset.png" alt="Dataset Explorer" width="75%" /><br />
      <sub><b>Dataset Explorer</b> — All 21 UC Merced categories with sample tiles & original browser</sub>
    </td>
  </tr>
</table>

---

## 🏗️ System Architecture

```text
 Browser (React 19 SPA)                    Flask API (backend/)                          Artifacts
┌────────────────────────┐   /api/*    ┌──────────────────────────────────┐
│ Overview · Dashboard   │ ──────────▶ │ app.py        routes, validation,│◀── results/metrics/*.json
│ Classify               │             │               JSON errors        │◀── results/plots & gradcam
│ Explainability         │ ◀────────── │ images.py     safe image decode  │
│ Dataset Explorer       │    JSON     │ inference.py  ModelManager       │◀── checkpoints/<arch>_best.pt
└────────────────────────┘             │ gradcam.py    Grad-CAM (per-call │◀── UCMerced_LandUse (optional)
        ▲                              │               hook cleanup)      │
        │  static SPA (frontend/dist)  └──────────────────────────────────┘
        └───────────── served from a single origin by Flask / Waitress ─────────────┘
```

- **Development:** Vite (`:5173`) serves the React app with HMR and proxies `/api` to Flask (`:5000`).
- **Production:** `npm run build` outputs `frontend/dist/`; Waitress serves both the SPA and API from one origin (zero CORS overhead).
- **Concurrency:** Models load **once** at startup with per-model locks; CNN predictions and Grad-CAM share a single forward pass.

---

## 🧠 Models, Dataset & Training

### Dataset — UC Merced Land Use
- **Source:** Yang & Newsam, *ACM SIGSPATIAL 2010* — 2,100 RGB aerial orthophotos (`256×256 px`, ≈0.3 m/px) across **21 classes** (100 images/class).
- **Stratified Split (`seed=42`):** `1,470` train · `315` validation · `315` test (recorded in `results/split_metadata.json`).

### Fine-Tuning Protocol (`notebooks/02_train_models.ipynb`)

| Component | ResNet-50 | EfficientNet-B0 | ViT-B/16 |
| :--- | :---: | :---: | :---: |
| **Classification Head** | `fc` → `Linear(2048, 21)` | `classifier[1]` → `Linear(1280, 21)` | `heads.head` → `Linear(768, 21)` |
| **Learning Rate** | `1e-4` | `1e-4` | `3e-5` |
| **Grad-CAM Target** | `layer4[-1]` | `features[-1]` | *N/A (global attention)* |

- **Preprocessing:** Resize to `224×224`, ImageNet normalization; training uses random H/V flips, `0°/90°/180°/270°` rotations, and color jitter.
- **Optimization:** `AdamW` (`wd=0.01`), 1-epoch linear warm-up + cosine annealing (up to 15 epochs, batch size 16), label-smoothed Cross-Entropy (`0.1`), `torch.amp` mixed precision, and early stopping (`patience=4`).

---

## 🚀 Quick Start

### 1. Clone & Set Up Python Environment

```powershell
git clone https://github.com/balaji-mallepalli/Land-Use-Classifier-Deep-Learning.git
cd Land-Use-Classifier-Deep-Learning

python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate

# Install PyTorch first (choose GPU or CPU):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # NVIDIA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu     # CPU only

pip install -r requirements.txt        # Web app runtime
pip install -r requirements-dev.txt    # + Jupyter notebooks & pytest
```

### 2. Add Trained Checkpoints

Place the trained `.pt` weights (~454 MB total, excluded from git) in `checkpoints/`:

```text
checkpoints/
├── resnet50_best.pt          (~90 MB)
├── efficientnet_b0_best.pt   (~16 MB)
└── vit_b_16_best.pt          (~327 MB)
```

*(Generated by `notebooks/02_train_models.ipynb`. The server still starts without them and reports `"status": "unavailable"` on `/api/health`.)*

### 3. Build Frontend & Launch

```powershell
cd frontend; npm install; npm run build; cd ..

# Production server (Waitress, single port)
python -m backend.serve
```

Open **http://127.0.0.1:5000** in your browser.

<details>
<summary><b>Development Mode (Hot Reload) & Environment Variables</b></summary>

Run Flask and Vite in separate terminals:
```powershell
python -m backend.app            # Terminal 1 — API on :5000
cd frontend; npm run dev         # Terminal 2 — Vite on :5173 (proxies /api -> :5000)
```

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `AEROCLASSIFY_CHECKPOINT_DIR` | `checkpoints/` | Directory containing `<arch>_best.pt` |
| `AEROCLASSIFY_MODELS` | *(all three)* | Comma-separated subset (e.g. `resnet50,efficientnet_b0`) |
| `AEROCLASSIFY_DEVICE` | *(auto)* | Force `cpu` or `cuda` |
| `AEROCLASSIFY_RESULTS_DIR` | `results/` | Metrics, plots, and Grad-CAM figures |
| `AEROCLASSIFY_DATASET_ROOT` | `UCMerced_LandUse` | Optional dataset root for image browsing |
| `AEROCLASSIFY_FRONTEND_DIST` | `frontend/dist` | Built SPA directory |
| `AEROCLASSIFY_MAX_UPLOAD_MB` | `10` | Maximum upload size |
| `AEROCLASSIFY_HOST` / `PORT` | `127.0.0.1` / `5000` | Server bind address |
| `AEROCLASSIFY_THREADS` | `4` | Waitress worker threads |
| `AEROCLASSIFY_CORS_ORIGINS` | *(disabled)* | Allowed origins for split-origin hosting |
| `AEROCLASSIFY_LOG_LEVEL` | `INFO` | Logging verbosity |

</details>

---

## 🔌 API Reference

All endpoints return JSON with a `success` boolean and clean error messages (`400`, `413`, `503`, `500`).

| Method & Path | Purpose |
| :--- | :--- |
| `GET /api/health` | Readiness & liveness (`200` if ≥1 model loaded, `503` if none) |
| `GET /api/models` | Loaded architectures, parameter counts, class list, upload limits |
| `POST /api/predict` | Classify an uploaded image (`file`, optional `model`, `gradcam=true\|false`) |
| `GET /api/metrics` | Test metrics, training histories, split metadata, figure list |
| `GET /api/results/<plots\|gradcam>/<file>.png` | Serve saved evaluation figures |
| `GET /api/dataset` & `/api/dataset/<class>/<idx>` | Dataset availability and original tile thumbnails |

<details>
<summary><b>Example: <code>POST /api/predict</code></b></summary>

```powershell
curl.exe -F "file=@tile.tif" -F "model=resnet50" http://127.0.0.1:5000/api/predict
```

```json
{
  "success": true,
  "predicted_class": "harbor",
  "confidence": 99.12,
  "top3": [
    { "class": "harbor", "confidence": 99.12 },
    { "class": "buildings", "confidence": 0.51 },
    { "class": "runway", "confidence": 0.14 }
  ],
  "model_used": "resnet50",
  "model_display_name": "ResNet-50",
  "supports_gradcam": true,
  "processing_ms": 41.3,
  "device": "cuda",
  "image_size": [256, 256],
  "gradcam": "<base64 PNG overlay>",
  "heatmap": "<base64 PNG heatmap>",
  "gradcam_available": true
}
```

</details>

---

## 🧪 Testing

```powershell
python -m pytest -v
```

- **`tests/test_api.py`** (40 tests) — Exercises health states, model loading, validation/error paths, upload limits, path-traversal protection, Grad-CAM hook cleanup, and SPA routing using temporary synthetic checkpoints.
- **`tests/test_real_models.py`** (4 tests) — Verifies the real checkpoints in `checkpoints/` load and classify sample tiles across all three architectures *(auto-skipped when `checkpoints/` is empty)*.

---

## ☁️ Deployment

### Hugging Face Spaces

Live at **[huggingface.co/spaces/balu5555/AeroClassify](https://huggingface.co/spaces/balu5555/AeroClassify)** ([direct link](https://balu5555-aeroclassify.hf.space)):

```powershell
cd frontend; npm run build; cd ..
python deploy/huggingface/stage.py ..\aeroclassify-space
hf upload balu5555/AeroClassify ..\aeroclassify-space . --repo-type space
```

### Docker

Multi-stage [Dockerfile](Dockerfile) (builds React frontend, runs slim Python + CPU PyTorch + Waitress, mounts `checkpoints/` at runtime):

```bash
docker build -t aeroclassify .
docker run -p 5000:5000 -v "$(pwd)/checkpoints:/app/checkpoints:ro" aeroclassify
```

> [!TIP]
> Loading all three models on CPU requires **~1.5–2 GB RAM**. On memory-constrained hosts, set `AEROCLASSIFY_MODELS=resnet50,efficientnet_b0`.

---

## 📂 Project Structure & Troubleshooting

<details>
<summary><b>Repository Layout</b></summary>

```text
Land-Use-Classifier-Deep-Learning/
├── backend/
│   ├── app.py                # Flask app factory, API routes & SPA serving
│   ├── config.py             # Environment-based configuration
│   ├── images.py             # Safe upload decoding & validation
│   ├── inference.py          # Thread-safe ModelManager
│   ├── gradcam.py            # Hook-based Grad-CAM engine
│   └── serve.py              # Waitress production entry point
├── frontend/
│   ├── public/samples/       # 21 sample tiles for quick demo
│   └── src/
│       ├── pages/            # Home, Dashboard, Classify, Explainability, Dataset
│       ├── components/       # Layout, SVG charts, UI primitives
│       ├── context/          # Backend state & session history
│       └── api.js            # API client
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_models.ipynb
│   └── 03_evaluation.ipynb
├── results/
│   ├── metrics/              # metrics.json, model_comparison.csv, training_histories.json
│   ├── plots/                # Confusion matrices, learning curves, comparisons
│   └── gradcam/              # Saved Grad-CAM grids & overlays
├── deploy/huggingface/       # Gradio/Flask Space wrapper & staging script
├── tests/                    # pytest suite (44 tests)
├── checkpoints/              # Place trained *_best.pt files here
├── utils.py                  # Shared classes, transforms & split logic
├── Dockerfile
├── requirements.txt
└── requirements-dev.txt
```

</details>

<details>
<summary><b>Troubleshooting</b></summary>

| Symptom | Fix |
| :--- | :--- |
| Status shows **“No models loaded”** / `/api/health` returns `503` | Place the three `*_best.pt` files in `checkpoints/` (or set `AEROCLASSIFY_CHECKPOINT_DIR`) and restart. |
| `http://127.0.0.1:5000` says web interface not built | Run `cd frontend && npm install && npm run build`, or use Vite dev mode on `:5173`. |
| Dev server says **“Cannot reach the AeroClassify server”** | Start `python -m backend.app` on `:5000` (or set `AEROCLASSIFY_BACKEND`). |
| `localhost:5000` fails while `127.0.0.1:5000` works | `localhost` resolved to IPv6; use `127.0.0.1` or set `AEROCLASSIFY_HOST=::`. |
| TIFF preview blank in browser | Browsers don't natively render TIFF; classification still runs and the Grad-CAM overlay is displayed. |
| Out of memory on startup | Load CNNs only: `AEROCLASSIFY_MODELS=resnet50,efficientnet_b0`. |

</details>

---

<div align="center">

**Dataset:** UC Merced Land Use (Yang & Newsam, 2010) · **Explainability:** Grad-CAM (Selvaraju et al., ICCV 2017)
<br />
<sub>Deep Learning — Semester VII</sub>

</div>
