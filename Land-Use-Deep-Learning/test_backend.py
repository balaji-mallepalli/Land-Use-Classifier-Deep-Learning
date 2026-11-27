"""
Comprehensive automated tests for Flask backend and inference modules.
"""

import os
import sys
import io
import json
import base64
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.app import app, manager
from backend.inference import ModelManager
from backend.gradcam import GradCAM

def test_backend_suite():
    print("=" * 60)
    print("BACKEND TEST SUITE")
    print("=" * 60)

    # 1. Verify models loaded
    print(f"Loaded models: {list(manager.models.keys())}")
    assert len(manager.models) == 3, f"Expected 3 models, got {len(manager.models)}"
    print(f"Default model: {manager.default_model}")
    assert manager.default_model in manager.models, "Default model not in loaded models"

    client = app.test_client()

    # 2. Test GET /health
    res = client.get('/health')
    assert res.status_code == 200, f"/health status code {res.status_code}"
    data = res.get_json()
    assert data['status'] == 'ok'
    assert data['models_loaded'] == 3
    print("✓ GET /health PASSED")

    # 3. Test GET /models
    res = client.get('/models')
    assert res.status_code == 200, f"/models status code {res.status_code}"
    data = res.get_json()
    assert len(data['models']) == 3
    assert data['default'] == manager.default_model
    assert data['total_classes'] == 21
    print("✓ GET /models PASSED")

    # Create dummy aerial test image
    img = Image.new('RGB', (256, 256), color=(73, 109, 137))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_bytes = img_byte_arr.getvalue()

    # 4. Test POST /predict with each model
    for model_name in ['resnet50', 'efficientnet_b0', 'vit_b_16']:
        res = client.post('/predict', data={
            'file': (io.BytesIO(img_bytes), 'test.jpg'),
            'model': model_name,
        }, content_type='multipart/form-data')
        
        assert res.status_code == 200, f"/predict {model_name} failed: {res.status_code} {res.get_data(as_text=True)}"
        pred = res.get_json()
        assert 'predicted_class' in pred, f"Missing predicted_class for {model_name}"
        assert 'confidence' in pred, f"Missing confidence for {model_name}"
        assert len(pred['top3']) == 3, f"Expected top 3 predictions, got {len(pred['top3'])}"
        assert pred['model_used'] == model_name

        if model_name in ['resnet50', 'efficientnet_b0']:
            assert pred['gradcam_available'] is True, f"Grad-CAM should be available for {model_name}"
            assert pred['gradcam'] is not None and len(pred['gradcam']) > 100, f"Grad-CAM base64 missing for {model_name}"
        else:
            assert pred['gradcam_available'] is False, "Grad-CAM should NOT be available for ViT"
            assert pred['gradcam'] is None, "Grad-CAM should be None for ViT"

        print(f"✓ POST /predict [{model_name}]: predicted={pred['predicted_class']} ({pred['confidence']}%), Grad-CAM={'Available' if pred['gradcam_available'] else 'N/A'}")

    # 5. Test POST /predict with default model (no model parameter)
    res = client.post('/predict', data={
        'file': (io.BytesIO(img_bytes), 'test_default.png'),
    }, content_type='multipart/form-data')
    assert res.status_code == 200
    pred = res.get_json()
    assert pred['model_used'] == manager.default_model
    print(f"✓ POST /predict [default]: used {pred['model_used']}")

    # 6. Test upload validations
    # 6a. Empty file
    res = client.post('/predict', data={'file': (io.BytesIO(b''), 'empty.jpg')}, content_type='multipart/form-data')
    assert res.status_code == 400
    print("✓ Upload validation: empty file rejected (400)")

    # 6b. Unsupported extension
    res = client.post('/predict', data={'file': (io.BytesIO(b'dummy content'), 'test.txt')}, content_type='multipart/form-data')
    assert res.status_code == 400
    print("✓ Upload validation: invalid extension rejected (400)")

    # 6c. Missing file field
    res = client.post('/predict', data={}, content_type='multipart/form-data')
    assert res.status_code == 400
    print("✓ Upload validation: missing file field rejected (400)")

    # 6d. Invalid model name
    res = client.post('/predict', data={
        'file': (io.BytesIO(img_bytes), 'test.jpg'),
        'model': 'nonexistent_model',
    }, content_type='multipart/form-data')
    assert res.status_code == 400
    print("✓ Upload validation: invalid model rejected (400)")

    print("\n" + "=" * 60)
    print("ALL BACKEND TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == '__main__':
    test_backend_suite()
