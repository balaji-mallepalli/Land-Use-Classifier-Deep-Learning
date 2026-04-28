<div align="center">

# 🌍 Land Use Classifier API & Web App

*A robust, end-to-end Machine Learning pipeline for classifying aerial satellite imagery using advanced Digital Image Processing techniques.*

[![Accuracy](https://img.shields.io/badge/Accuracy-79.37%25-brightgreen?style=for-the-badge)](https://github.com/)
[![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![React](https://img.shields.io/badge/React-18.2-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://reactjs.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)

</div>

---

## 📸 Screenshots

| Landing Page | Analysis Results |
| :---: | :---: |
| ![Landing Page](webapp/Landing%20Page.png) | ![Analysis Report](webapp/Analysis%20Report.png) |


---

## 🧠 The Intelligence Pipeline

This project is built on a sophisticated pipeline that bridges Digital Image Processing (DIP) and Machine Learning (ML).

### 1. Digital Image Processing (DIP) Pipeline
Before an image is ever seen by the ML model, it undergoes rigorous visual enhancement to maximize the extraction of meaningful features. Our preprocessing steps include:
- **Resizing & Standardization:** All imagery is scaled to 256x256 pixels to ensure uniform feature extraction.
- **Bilateral Filtering:** Applies edge-preserving noise reduction to smooth out artifacts without blurring crucial geographical borders.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Converts the image to the LAB color space to intelligently equalize contrast, preventing over-amplification of noise in homogeneous regions like water or dense forest.
- **Unsharp Masking & Gaussian Blurring:** A sophisticated sharpening technique that subtracts a blurred version of the image from itself to dramatically highlight high-frequency edges (like buildings and roads).

### 2. Feature Extraction
Rather than relying on deep learning, this model utilizes classic, highly-interpretable computer vision feature extraction algorithms. Over **200 distinct features** are extracted per image:
- **Color Statistics:** RGB & HSV channel means, standard deviations, and histograms.
- **Texture Analysis (GLCM):** Extracts Contrast, Dissimilarity, Homogeneity, and Energy using Gray-Level Co-occurrence Matrices across multiple distances and angles.
- **Local Binary Patterns (LBP):** Captures local texture descriptors.
- **Edge Density:** Utilizes Sobel and Canny edge detection algorithms to quantify structural density.
- **Statistical Moments:** Calculates skewness, kurtosis, and entropy.

### 3. Machine Learning (ML) Classification
- **Algorithm:** The features are scaled using `StandardScaler` and fed into a **Random Forest Classifier**.
- **Optimization:** The model underwent rigorous hyperparameter tuning via `GridSearchCV` to optimize the number of estimators, max depth, and minimum samples per split.
- **Result:** The final model achieves a strong **79.37% accuracy** across 21 incredibly diverse land-use categories (e.g., Agricultural, Airplane, Baseball Diamond, Beach, Buildings, Forest, Freeway, Golf Course, Harbor, Intersection, Overpass, Parking Lot, River, Storage Tanks, etc.).

---

## 🏗️ Web Application Architecture

The project features a decoupled architecture allowing for rapid inference directly through the browser.

![Web Application Architecture](webapp/Web%20Application%20Architecture.png)

**How it works:**
1. A user uploads an image via the React dropzone.
2. The image is sent to the Flask backend via a `multipart/form-data` POST request.
3. The backend runs the image through the exact same DIP pipeline used during training.
4. Features are extracted, scaled, and passed to the pickled `optimized_best_model.pkl`.
5. The backend returns the Top 3 predictions, confidence percentages, and a Base64 string of the preprocessed image for the user to view.

---

## 🚀 Quick Setup & Installation

Follow these steps to get the application running on your local machine.

### Prerequisites
- **Python 3.8+**
- **Node.js 16+** & npm

### Step 1: Start the Backend (Flask)
```bash
# 1. Navigate to the backend folder
cd webapp/backend

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the server
python app.py
```
> [!NOTE]  
> The backend will start on **http://localhost:5000**. Wait to see the message `✓ Model loaded: Tuned Random Forest` before proceeding.

### Step 2: Start the Frontend (React)
Open a **new** terminal window:
```bash
# 1. Navigate to the frontend folder
cd webapp/frontend

# 2. Install Node dependencies
npm install

# 3. Start the React development server
npm start
```
> [!TIP]  
> Your browser should automatically open to **http://localhost:3000**. If you have port conflicts, let React automatically choose port `3001`.

---

## 📂 Project Structure

```text
PROJECT_ROOT/
├── 1_data_exploration.ipynb              # Exploratory Data Analysis
├── 2_preprocessing_IMPROVED.ipynb        # Advanced DIP & Feature Extraction
├── 2_preprocessing_feature_extraction.ipynb # (Legacy preprocessing reference)
├── 3_classification.ipynb                # Baseline ML Model Training
├── 4_optimization.ipynb                  # GridSearchCV Hyperparameter Tuning
├── features/                             # Contains saved extracted dataset
├── models/                               # Contains all saved .pkl models
└── webapp/
    ├── backend/
    │   ├── app.py                        # Flask API Server
    │   ├── requirements.txt              # Backend dependencies
    │   ├── models/                       # Pickled Random Forest
    │   └── features/                     # Pickled StandardScaler
    └── frontend/
        ├── public/
        ├── src/
        │   ├── App.jsx                   # Main Application Logic
        │   └── App.css                   # Custom Monochrome Styles
        └── package.json
```

---

## 🤝 Contact & Credits

- Dataset provided by **UC Merced Land Use Dataset**.
- Developed as a comprehensive Digital Image Processing (DIP) and Machine Learning project.
