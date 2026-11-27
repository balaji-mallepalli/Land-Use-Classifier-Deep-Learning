<div align="center">

# 🛰️ AeroClassify — Land Use Classification of Aerial Images

*A complete, end-to-end Deep Learning pipeline classifying high-resolution aerial orthophotos into 21 land-use categories using fine-tuned CNNs, Vision Transformers, and Grad-CAM Explainable AI.*

[![PyTorch](https://img.shields.io/badge/PyTorch-2.14%2Bcu130-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Best Accuracy](https://img.shields.io/badge/Best%20Accuracy-99.37%25-brightgreen?style=for-the-badge)](https://github.com/)
[![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![React](https://img.shields.io/badge/React-19.1-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev)
[![Flask](https://img.shields.io/badge/Flask-3.1-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![CUDA](https://img.shields.io/badge/CUDA-RTX%203050%206GB-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)

</div>

---

## 📸 Screenshots

| Class Distribution | Model Accuracy Comparison |
| :---: | :---: |
| ![Class Distribution](Land-Use-Deep-Learning/results/plots/class_distribution.png) | ![Accuracy Comparison](Land-Use-Deep-Learning/results/plots/model_accuracy_comparison.png) |

| ResNet-50 Grad-CAM | EfficientNet-B0 Grad-CAM |
| :---: | :---: |
| ![ResNet-50 Grad-CAM](Land-Use-Deep-Learning/results/gradcam/resnet50_gradcam_grid.png) | ![EfficientNet-B0 Grad-CAM](Land-Use-Deep-Learning/results/gradcam/efficientnet_b0_gradcam_grid.png) |

---

## 📊 Model Benchmark

| Model | Architecture | Test Accuracy | Macro F1 | Latency |
| :--- | :--- | :---: | :---: | :---: |
| **EfficientNet-B0** | Compound-scaled MBConv | 96.51% | 0.9651 | 13.47 ms |
| **ResNet-50** | Deep Residual Bottleneck | 98.10% | 0.9807 | 8.94 ms |
| **ViT-B/16 🏆** | Multi-Head Self-Attention | **99.37%** | **0.9936** | 12.69 ms |

---

## 🧠 The Deep Learning Pipeline

Three ImageNet-pretrained architectures are fine-tuned end-to-end on the UC Merced Land Use Dataset.

### 1. Dataset & Preprocessing
- **Dataset:** UC Merced Land Use Dataset — 2,100 TIF aerial images, 21 classes, 100 images per class.
- **Stratified Split:** 70% train / 15% validation / 15% test (`random_state=42`).
- **Input Size:** 224 × 224 pixels, normalized to ImageNet mean and standard deviation.
- **Training Augmentation:** Random horizontal/vertical flips, ±20° rotation, and color jitter (brightness, contrast, saturation, hue). Validation and test sets receive no augmentation.

### 2. Model Architectures

**ResNet-50**
- Loaded with ImageNet-pretrained weights.
- Final fully-connected layer replaced with a 21-way linear projection.
- Fine-tuned all layers end-to-end.

**EfficientNet-B0**
- Compound-scaled mobile inverted bottlenecks (MBConv).
- Classifier head replaced with dropout + 21-way linear layer.

**Vision Transformer — ViT-B/16**
- Splits each 224×224 image into 196 non-overlapping 16×16 patch tokens.
- 12 Transformer encoder layers with 12-head global self-attention.
- Classification head replaced with a 21-way linear layer.

> [!NOTE]
> Grad-CAM explainability is fully supported for ResNet-50 and EfficientNet-B0. ViT-B/16 uses global multi-head attention — no localized convolutional feature maps — so Grad-CAM is not applicable.

### 3. Training Configuration
- **Optimizer:** AdamW (lr = 1e-4, weight decay = 1e-2)
- **Scheduler:** CosineAnnealingLR (T_max = 15 epochs)
- **Loss:** CrossEntropyLoss with label smoothing (α = 0.1)
- **Mixed Precision:** `torch.amp.autocast('cuda')` with `GradScaler`
- **Early Stopping:** Patience of 4 epochs on validation accuracy
- **Batch Size:** 16 (auto-fallback to 8 on VRAM pressure)

---

## 🏗️ Web Application Architecture

The project features a decoupled architecture — Flask serves both the REST API and the built React frontend from a single port.

**How it works:**
1. A user uploads an aerial image via the React drag-and-drop interface.
2. The image is sent to the Flask backend via a `multipart/form-data` POST request to `/predict`.
3. The backend runs the image through the PyTorch inference pipeline on the selected model.
4. For CNN models (ResNet-50, EfficientNet-B0), Grad-CAM is computed and returned as Base64.
5. The UI renders the top-3 confidence predictions with animated progress bars and the saliency heatmap side-by-side.

---

## 🚀 Quick Setup & Installation

### Prerequisites
- **Python 3.10+** (Python 3.13 tested)
- **Node.js 18+** and npm
- **NVIDIA GPU** with CUDA support (CPU fallback supported)

> [!IMPORTANT]
> Install PyTorch with CUDA support **before** running `pip install -r requirements.txt`:
> ```powershell
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
> ```

### Step 1: Start the Backend (Flask)

```powershell
# 1. Navigate to the project
cd "Land-Use-Deep-Learning"

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start Flask server
python backend/app.py
```

> [!NOTE]
> The server starts at **http://localhost:5000**. The React frontend is served directly from Flask — open your browser to `http://localhost:5000` to use the app. Wait for all models to load:
> ```
> [OK] Loaded resnet50        (val_acc=0.9968)
> [OK] Loaded efficientnet_b0 (val_acc=0.9873)
> [OK] Loaded vit_b_16        (val_acc=1.0000)
> ```

### Step 2 (Optional): Run Frontend in Development Mode

For hot-reload during frontend development, open a **second terminal**:

```powershell
cd "Land-Use-Deep-Learning\frontend"
npm install
npm run dev
```

> [!TIP]
> Dev server starts at **http://localhost:5173** and automatically proxies all API calls to the Flask backend at port 5000.

---

## 📂 Project Structure

```text
Land-Use-Deep-Learning/
├── backend/                   # Flask REST API
│   ├── app.py                 # Server entry point (serves both API and React frontend)
│   ├── inference.py           # ModelManager — loads & runs all 3 checkpoints
│   └── gradcam.py             # Hook-based Grad-CAM heatmap engine
│
├── frontend/                  # React + Vite Web Application
│   ├── src/
│   │   ├── App.jsx            # Dual-card dashboard — model selector, upload, results
│   │   └── App.css            # Dark glassmorphism styling
│   ├── dist/                  # Production build (served by Flask)
│   └── vite.config.js
│
├── notebooks/                 # Executed Jupyter Notebooks (outputs saved)
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_models.ipynb
│   └── 03_evaluation.ipynb
│
├── checkpoints/               # Saved PyTorch model weights
│   ├── resnet50_best.pt
│   ├── efficientnet_b0_best.pt
│   └── vit_b_16_best.pt
│
├── results/
│   ├── plots/                 # Training curves, confusion matrices, comparisons
│   ├── metrics/               # JSON & CSV evaluation metrics
│   └── gradcam/               # Saved Grad-CAM test-image overlays
│
├── utils.py                   # Dataset loader, stratified split, transforms
├── requirements.txt           # Python dependencies
└── README.md
```

---

## 🤝 Contact & Credits

- **Dataset:** UC Merced Land Use Dataset (Yang & Newsam, 2010 — University of California, Merced)
- **Course:** Deep Learning — Semester VII
- **Frameworks:** PyTorch 2.14, torchvision 0.29, Flask 3.1, React 19, Vite 6
