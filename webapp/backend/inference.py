"""Model loading and inference for the Flask backend."""

import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import (ResNet50_Weights, EfficientNet_B0_Weights,
                                 ViT_B_16_Weights)
from PIL import Image
import numpy as np

# Import constants from project utils
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from utils import CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS, NUM_CLASSES, IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE


def create_model(arch_name, num_classes=NUM_CLASSES):
    """Create model architecture (without pretrained weights for loading checkpoints)."""
    if arch_name == 'resnet50':
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch_name == 'vit_b_16':
        model = models.vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch_name}")
    return model


def get_inference_transform():
    """Standard eval/inference transform."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class ModelManager:
    """Loads and manages all available trained models."""

    SUPPORTED_ARCHS = ['resnet50', 'efficientnet_b0', 'vit_b_16']
    DISPLAY_NAMES = {
        'resnet50': 'ResNet50',
        'efficientnet_b0': 'EfficientNet-B0',
        'vit_b_16': 'ViT-B/16',
    }

    def __init__(self, checkpoint_dir):
        self.checkpoint_dir = checkpoint_dir
        self.models = {}
        self.checkpoints = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.transform = get_inference_transform()
        self.default_model = None
        self._load_all_models()

    def _load_all_models(self):
        """Load all available model checkpoints at startup."""
        best_acc = 0.0
        for arch in self.SUPPORTED_ARCHS:
            ckpt_path = os.path.join(self.checkpoint_dir, f'{arch}_best.pt')
            if not os.path.exists(ckpt_path):
                ckpt_path = os.path.join(self.checkpoint_dir, f'{arch}_best.pth')
            if not os.path.exists(ckpt_path):
                print(f"[WARNING] Checkpoint not found: {ckpt_path}")
                continue
            try:
                checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                model = create_model(arch)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.to(self.device)
                model.eval()
                self.models[arch] = model
                self.checkpoints[arch] = checkpoint
                acc = checkpoint.get('best_val_acc', 0)
                print(f"[OK] Loaded {arch} (val_acc={acc:.4f})")
                if acc > best_acc:
                    best_acc = acc
                    self.default_model = arch
            except Exception as e:
                print(f"[ERROR] Failed to load {arch}: {e}")

        if not self.models:
            print("[WARNING] No models loaded!")
        elif self.default_model:
            print(f"[INFO] Default model: {self.default_model}")

    def get_available_models(self):
        """Return list of loaded model info dicts."""
        result = []
        for arch in self.SUPPORTED_ARCHS:
            if arch in self.models:
                result.append({
                    'name': arch,
                    'display_name': self.DISPLAY_NAMES[arch],
                    'val_accuracy': self.checkpoints[arch].get('best_val_acc', None),
                    'supports_gradcam': arch != 'vit_b_16',
                })
        return result

    def predict(self, image: Image.Image, model_name: str = None):
        """
        Run inference on a PIL image.
        Returns dict with predicted_class, top3, confidence, model_used.
        """
        if model_name is None:
            model_name = self.default_model
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not available. "
                           f"Available: {list(self.models.keys())}")

        model = self.models[model_name]
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = model(img_tensor)
            probs = torch.softmax(output, dim=1)[0]

        # Top 3 predictions
        top3_probs, top3_indices = probs.topk(3)
        top3 = []
        for prob, idx in zip(top3_probs.cpu().numpy(), top3_indices.cpu().numpy()):
            top3.append({
                'class': IDX_TO_CLASS[int(idx)],
                'confidence': float(prob) * 100,
            })

        predicted_idx = top3_indices[0].item()
        return {
            'predicted_class': IDX_TO_CLASS[predicted_idx],
            'confidence': float(top3_probs[0]) * 100,
            'top3': top3,
            'model_used': model_name,
            'model_display_name': self.DISPLAY_NAMES[model_name],
            'supports_gradcam': model_name != 'vit_b_16',
        }

    def get_model(self, model_name):
        """Get a loaded model by name."""
        return self.models.get(model_name)
