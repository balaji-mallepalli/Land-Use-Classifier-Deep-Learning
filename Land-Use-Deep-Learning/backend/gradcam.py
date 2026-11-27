"""Grad-CAM implementation for model explainability."""

import numpy as np
import torch
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    import matplotlib.cm as cm


class GradCAM:
    """Generate Grad-CAM heatmaps for CNN models."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, target_class=None):
        """Generate Grad-CAM heatmap.
        
        Returns: (cam_heatmap_0to1, predicted_class_idx, confidence)
        """
        self.model.eval()
        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1.0
        output.backward(gradient=one_hot, retain_graph=True)

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()

        if HAS_CV2:
            cam = cv2.resize(cam, (224, 224))
        else:
            cam_img = Image.fromarray(np.uint8(255 * cam)).resize((224, 224), Image.BILINEAR)
            cam = np.array(cam_img, dtype=np.float32) / 255.0

        confidence = torch.softmax(output, dim=1)[0, target_class].item()
        return cam, target_class, confidence

    @staticmethod
    def overlay_heatmap(image_np, cam, alpha=0.5):
        """Overlay heatmap on image. image_np should be HxWx3 uint8 RGB."""
        if HAS_CV2:
            heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        else:
            import matplotlib.cm as cm
            heatmap = cm.jet(cam)[:, :, :3]
            heatmap = np.uint8(255 * heatmap)
        overlay = np.uint8(alpha * heatmap + (1 - alpha) * image_np)
        return overlay

    @staticmethod
    def get_target_layer(model, arch_name):
        """Get the appropriate target layer for Grad-CAM based on architecture."""
        if arch_name == 'resnet50':
            return model.layer4[-1]
        elif arch_name == 'efficientnet_b0':
            return model.features[-1]
        else:
            return None  # ViT not supported
