"""Flask backend for AeroClassify – Land Use Classification."""

import os
import sys
import io
import base64
import traceback

import numpy as np
import torch
from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
from PIL import Image

# Add project root and webapp directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

try:
    from backend.inference import ModelManager, get_inference_transform
    from backend.gradcam import GradCAM
except ImportError:
    from inference import ModelManager, get_inference_transform
    from gradcam import GradCAM

from utils import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, IDX_TO_CLASS

# ─── App setup ──────────────────────────────────────────────────────────
# Serve React build from frontend/dist
FRONTEND_DIST = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'frontend', 'dist'))

app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path='')
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB

# Locate models / checkpoints directory
CHECKPOINT_DIR = None
for candidate in [
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models')),
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models')),
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'checkpoints')),
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoints')),
]:
    if os.path.exists(candidate):
        CHECKPOINT_DIR = candidate
        break

if not CHECKPOINT_DIR:
    CHECKPOINT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models'))

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'tif', 'tiff'}

# Load models once at startup
print("Loading models...")
manager = ModelManager(CHECKPOINT_DIR)
print(f"Models ready: {list(manager.models.keys())}")


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ─── Serve React frontend ────────────────────────────────────────────────
@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_frontend(path):
    """Serve the React frontend for all non-API routes."""
    if path and os.path.exists(os.path.join(FRONTEND_DIST, path)):
        return send_from_directory(FRONTEND_DIST, path)
    return send_from_directory(FRONTEND_DIST, 'index.html')


# ─── API Endpoints ───────────────────────────────────────────────────────
@app.route('/health', methods=['GET'])
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'models_loaded': len(manager.models)})


@app.route('/models', methods=['GET'])
@app.route('/api/models', methods=['GET'])
def get_models():
    models_info = manager.get_available_models()
    return jsonify({
        'models': models_info,
        'default': manager.default_model,
        'total_classes': 21,
    })


@app.route('/predict', methods=['POST'])
@app.route('/api/predict', methods=['POST'])
def predict():
    # Validate file (accepts either 'file' or 'image')
    file = request.files.get('file') or request.files.get('image')
    if not file:
        return jsonify({'error': 'No file uploaded', 'success': False}), 400

    if file.filename == '':
        return jsonify({'error': 'Empty filename', 'success': False}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': f'Unsupported format. Allowed: {", ".join(ALLOWED_EXTENSIONS)}', 'success': False}), 400

    # Get model selection
    model_name = request.form.get('model', None)
    if model_name and model_name not in manager.models:
        return jsonify({'error': f'Model "{model_name}" not available', 'success': False}), 400

    try:
        # Read and validate image
        image_bytes = file.read()
        if len(image_bytes) == 0:
            return jsonify({'error': 'Empty file'}), 400

        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

        # Run prediction
        result = manager.predict(image, model_name)

        # Generate Grad-CAM if supported
        gradcam_base64 = None
        actual_model_name = result['model_used']

        if result['supports_gradcam']:
            try:
                model = manager.get_model(actual_model_name)
                if actual_model_name == 'resnet50':
                    target_layer = model.layer4[-1]
                elif actual_model_name == 'efficientnet_b0':
                    target_layer = model.features[-1]
                else:
                    target_layer = None

                if target_layer is not None:
                    cam_gen = GradCAM(model, target_layer)
                    transform = get_inference_transform()
                    img_tensor = transform(image).unsqueeze(0).to(manager.device)
                    cam, _, _ = cam_gen.generate(img_tensor)

                    image_resized = image.resize((224, 224))
                    image_np = np.array(image_resized)
                    overlay = cam_gen.overlay_heatmap(image_np, cam)

                    overlay_pil = Image.fromarray(overlay)
                    buffer = io.BytesIO()
                    overlay_pil.save(buffer, format='PNG')
                    gradcam_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
            except Exception as e:
                print(f"Grad-CAM error: {e}")
                traceback.print_exc()

        response = {
            'predicted_class': result['predicted_class'],
            'confidence': round(result['confidence'], 2),
            'top3': result['top3'],
            'model_used': result['model_used'],
            'model_display_name': result['model_display_name'],
            'gradcam': gradcam_base64,
            'gradcam_available': gradcam_base64 is not None,
        }
        return jsonify(response)

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 10 MB.'}), 413


@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  AeroClassify — Land Use Classification API")
    print("=" * 60)
    print(f"  Frontend : http://127.0.0.1:5000")
    print(f"  API      : http://127.0.0.1:5000/api/predict")
    print(f"  Models   : {list(manager.models.keys())}")
    print("=" * 60 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
