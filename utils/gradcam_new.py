import torch
import torch.nn.functional as F
import cv2
import numpy as np
import os


class GradCAM:
    """
    Grad-CAM for CNN-based models (ConvNeXt compatible)

    This class:
    - Captures activations + gradients from a target Conv layer
    - Computes class-specific Grad-CAM heatmaps
    - Returns normalized CAM (no resizing or overlay here)
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        # Register hooks (SAFE for modern PyTorch)
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        # Save activations from forward pass
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        # Save gradients from backward pass
        self.gradients = grad_output[0].detach()

    def generate(self, logits, class_idx):
        """
        Generate Grad-CAM for a specific class index

        Args:
            logits (Tensor): model output logits, shape [1, num_classes]
            class_idx (int): target class index

        Returns:
            cam (Tensor): normalized Grad-CAM, shape [H, W]
        """

        # Zero existing gradients
        self.model.zero_grad()

        # Backprop target class score
        score = logits[:, class_idx].sum()
        score.backward(retain_graph=True)

        # Global-average-pool gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted sum of activations
        cam = (weights * self.activations).sum(dim=1)

        # ReLU + normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-6)

        return cam


# ============================================================
# Utility: Save Grad-CAM overlay on ORIGINAL image
# ============================================================
def save_gradcam_on_image(
    cam,
    original_image_path,
    save_path,
    alpha_heatmap=0.4,
    alpha_image=0.6,
):
    """
    Overlay Grad-CAM heatmap on original mammogram image

    Args:
        cam (np.ndarray): Grad-CAM heatmap [H, W] in range [0,1]
        original_image_path (str): path to original image
        save_path (str): output PNG path
    """

    assert os.path.exists(original_image_path), (
        f"Original image not found: {original_image_path}"
    )

    # Load original image (grayscale mammogram)
    orig_img = cv2.imread(original_image_path, cv2.IMREAD_GRAYSCALE)
    orig_img = cv2.cvtColor(orig_img, cv2.COLOR_GRAY2RGB)

    # Resize CAM to original image size
    cam_resized = cv2.resize(
        cam,
        (orig_img.shape[1], orig_img.shape[0])
    )

    # Create heatmap
    heatmap = cv2.applyColorMap(
        np.uint8(255 * cam_resized),
        cv2.COLORMAP_JET
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Overlay heatmap on original image
    overlay = (
        heatmap * alpha_heatmap +
        orig_img * alpha_image
    )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Save image
    cv2.imwrite(
        save_path,
        cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    )
