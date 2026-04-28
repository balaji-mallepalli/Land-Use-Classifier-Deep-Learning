"""
Land Use Classification - Flask Backend API
Handles image upload, preprocessing, feature extraction, and classification
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import cv2
import pickle
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from scipy.stats import skew, kurtosis, entropy
import base64
from io import BytesIO
from PIL import Image
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Load the trained model
MODEL_PATH = 'models/optimized_best_model.pkl'  # or 'models/best_model.pkl'

print("Loading model...")
with open(MODEL_PATH, 'rb') as f:
    model_data = pickle.load(f)

MODEL = model_data['model']
CLASS_NAMES = model_data['class_names']
SCALER_PATH = 'features/processed_data.pkl'

with open(SCALER_PATH, 'rb') as f:
    scaler_data = pickle.load(f)
    SCALER = scaler_data['scaler']

print(f"✓ Model loaded: {model_data.get('model_name', 'Unknown')}")
print(f"✓ Classes: {len(CLASS_NAMES)}")


# ==================== PREPROCESSING FUNCTIONS ====================

def preprocess_image(image):
    """Apply preprocessing to image"""
    # Resize to standard size
    image = cv2.resize(image, (256, 256))
    
    # Bilateral filter
    denoised = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
    
    # CLAHE enhancement
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    enhanced_lab = cv2.merge([l_clahe, a, b])
    enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    
    # Sharpening
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    sharpened = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    
    # Normalize
    normalized = sharpened.astype(np.float32) / 255.0
    
    return normalized, sharpened


# ==================== FEATURE EXTRACTION FUNCTIONS ====================

def extract_color_features(image):
    """Extract color features"""
    features = []
    img_uint8 = (image * 255).astype(np.uint8)
    
    # RGB statistics
    for i in range(3):
        channel = img_uint8[:, :, i]
        features.append(np.mean(channel))
        features.append(np.std(channel))
        features.append(np.median(channel))
        features.append(np.percentile(channel, 25))
        features.append(np.percentile(channel, 75))
    
    # HSV features
    hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)
    for i in range(3):
        channel = hsv[:, :, i]
        features.append(np.mean(channel))
        features.append(np.std(channel))
    
    # Color histograms
    for i in range(3):
        hist = cv2.calcHist([img_uint8], [i], None, [16], [0, 256])
        hist = hist.flatten() / hist.sum()
        features.extend(hist)
    
    return np.array(features)


def extract_texture_features_glcm(image):
    """Extract GLCM texture features"""
    img_uint8 = (image * 255).astype(np.uint8)
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    
    features = []
    distances = [1, 3, 5]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    
    for distance in distances:
        glcm = graycomatrix(gray, distances=[distance], angles=angles,
                           levels=256, symmetric=True, normed=True)
        
        properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
        
        for prop in properties:
            values = graycoprops(glcm, prop).flatten()
            features.append(np.mean(values))
            features.append(np.std(values))
    
    return np.array(features)


def extract_lbp_features(image):
    """Extract LBP features"""
    img_uint8 = (image * 255).astype(np.uint8)
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    
    radius = 3
    n_points = 8 * radius
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
    
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins), density=True)
    
    return hist


def extract_edge_features(image):
    """Extract edge features"""
    img_uint8 = (image * 255).astype(np.uint8)
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    
    features = []
    
    # Sobel edges
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    features.append(np.mean(np.abs(sobelx)))
    features.append(np.std(np.abs(sobelx)))
    features.append(np.mean(np.abs(sobely)))
    features.append(np.std(np.abs(sobely)))
    
    # Canny edges
    edges = cv2.Canny(gray, 100, 200)
    features.append(np.sum(edges > 0) / edges.size)
    
    return np.array(features)


def extract_statistical_features(image):
    """Extract statistical features"""
    features = []
    img_flat = image.flatten()
    
    features.append(np.mean(img_flat))
    features.append(np.std(img_flat))
    features.append(np.median(img_flat))
    features.append(skew(img_flat))
    features.append(kurtosis(img_flat))
    features.append(entropy(img_flat + 1e-10))
    
    return np.array(features)


def extract_all_features(image):
    """Extract all features from preprocessed image"""
    color_feat = extract_color_features(image)
    texture_glcm = extract_texture_features_glcm(image)
    lbp_feat = extract_lbp_features(image)
    edge_feat = extract_edge_features(image)
    stat_feat = extract_statistical_features(image)
    
    all_features = np.concatenate([color_feat, texture_glcm, lbp_feat, edge_feat, stat_feat])
    
    # Handle NaN/Inf
    all_features = np.nan_to_num(all_features, nan=0.0, posinf=0.0, neginf=0.0)
    
    return all_features


# ==================== API ENDPOINTS ====================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'model_loaded': MODEL is not None,
        'num_classes': len(CLASS_NAMES)
    })


@app.route('/api/classes', methods=['GET'])
def get_classes():
    """Get all class names"""
    return jsonify({
        'classes': CLASS_NAMES,
        'total': len(CLASS_NAMES)
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict land use class from uploaded image
    Expects: multipart/form-data with 'image' file
    Returns: JSON with prediction, confidence, and top-3 predictions
    """
    try:
        # Check if image is in request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        # Read image
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        preprocessed, preprocessed_uint8 = preprocess_image(image)
        
        # Extract features
        features = extract_all_features(preprocessed)
        
        # Scale features
        features_scaled = SCALER.transform([features])
        
        # Predict
        prediction = MODEL.predict(features_scaled)[0]
        
        # Get probabilities if available
        if hasattr(MODEL, 'predict_proba'):
            probabilities = MODEL.predict_proba(features_scaled)[0]
            confidence = float(probabilities[prediction]) * 100
            
            # Get top 3 predictions
            top_3_indices = np.argsort(probabilities)[-3:][::-1]
            top_3_predictions = [
                {
                    'class': CLASS_NAMES[idx],
                    'confidence': float(probabilities[idx]) * 100
                }
                for idx in top_3_indices
            ]
        else:
            confidence = None
            top_3_predictions = [
                {
                    'class': CLASS_NAMES[prediction],
                    'confidence': None
                }
            ]
        
        # Convert preprocessed image to base64 for frontend display
        _, buffer = cv2.imencode('.jpg', cv2.cvtColor(preprocessed_uint8, cv2.COLOR_RGB2BGR))
        preprocessed_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Response
        response = {
            'success': True,
            'prediction': CLASS_NAMES[prediction],
            'confidence': confidence,
            'top_predictions': top_3_predictions,
            'preprocessed_image': f'data:image/jpeg;base64,{preprocessed_base64}'
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/', methods=['GET'])
def home():
    """Root endpoint"""
    return jsonify({
        'message': 'Land Use Classification API',
        'version': '1.0',
        'endpoints': {
            'health': '/api/health',
            'classes': '/api/classes',
            'predict': '/api/predict (POST)'
        }
    })


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 LAND USE CLASSIFICATION API SERVER")
    print("="*60)
    print(f"Model: {model_data.get('model_name', 'Unknown')}")
    print(f"Accuracy: {model_data.get('accuracy', 'N/A')}")
    print(f"Classes: {len(CLASS_NAMES)}")
    print("="*60)
    print("\nServer running on http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
