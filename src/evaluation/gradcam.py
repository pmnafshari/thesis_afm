"""
GradCAM visualization for image branch of multimodal models.

GradCAM (Gradient-weighted Class Activation Mapping) highlights the
regions of an input image that most influenced the model's prediction.
It works by computing the gradient of the class score with respect to
the last convolutional feature map.

Reference: Selvaraju et al. (2017), "Grad-CAM: Visual Explanations from
Deep Networks via Gradient-based Localization"

Output: PNG images saved in results/<task>/gradcam/
"""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from datetime import date
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm


class GradCAM:
    """
    Computes GradCAM activation maps for a CNN image encoder.

    Registers hooks on the target convolutional layer to capture
    activations and gradients during the forward and backward pass.

    Args:
        model:        the full model (must have an image_encoder attribute)
        target_layer: the convolutional layer to attach hooks to
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        # Register forward hook to capture activations
        self._forward_hook = target_layer.register_forward_hook(
            self._save_activation
        )
        # Register backward hook to capture gradients
        self._backward_hook = target_layer.register_full_backward_hook(
            self._save_gradient
        )

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        """Remove the hooks to avoid memory leaks."""
        self._forward_hook.remove()
        self._backward_hook.remove()

    def compute(
        self,
        image: torch.Tensor,
        afm: torch.Tensor = None,
        class_index: int = None,
        mode: str = "multimodal"
    ) -> np.ndarray:
        """
        Compute the GradCAM heatmap for one image input.

        Args:
            image:       (1, 3, H, W) single image tensor
            afm:         (1, 512) single AFM curve tensor (for multimodal mode)
            class_index: class to compute gradients for (None = predicted class)
            mode:        forward pass mode for the model

        Returns:
            heatmap: (H, W) numpy array with values in [0, 1]
        """
        self.model.eval()

        # Reset stored values
        self.gradients = None
        self.activations = None

        image.requires_grad_(False)

        # Forward pass
        model_kwargs = {"image": image, "mode": mode}
        if afm is not None:
            model_kwargs["afm"] = afm

        output = self.model(**model_kwargs)
        logits = output["logits"]

        # Use predicted class if not specified
        if class_index is None:
            class_index = logits.argmax(dim=1).item()

        # Zero gradients and compute class score
        self.model.zero_grad()
        score = logits[0, class_index]
        score.backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError(
                "Gradients or activations were not captured. "
                "Make sure the target_layer is inside the model's computation graph."
            )

        # Global average pool the gradients over spatial dimensions
        # Shape: (channels, H, W) -> (channels,)
        weights = self.gradients[0].mean(dim=(1, 2))

        # Weighted combination of activation maps
        activations = self.activations[0]   # (channels, H, W)
        cam = torch.zeros(activations.shape[1:], device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # ReLU and normalize to [0, 1]
        cam = torch.relu(cam)
        cam_np = cam.cpu().numpy()

        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()

        return cam_np


def overlay_heatmap(
    image_pil: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: str = "jet"
) -> Image.Image:
    """
    Overlay a GradCAM heatmap on an RGB image.

    Args:
        image_pil: original PIL image
        heatmap:   (H, W) array with values in [0, 1]
        alpha:     transparency of the heatmap overlay
        colormap:  matplotlib colormap name

    Returns a PIL Image with the heatmap overlaid.
    """
    # Resize heatmap to match image size
    h, w = image_pil.size[1], image_pil.size[0]
    heatmap_resized = np.array(
        Image.fromarray(np.uint8(heatmap * 255)).resize(
            (w, h), Image.BILINEAR
        )
    ) / 255.0

    # Apply colormap
    cmap = plt.get_cmap(colormap)
    heatmap_colored = cmap(heatmap_resized)[:, :, :3]   # drop alpha channel
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    heatmap_pil = Image.fromarray(heatmap_colored)

    # Blend with original image
    image_rgb = image_pil.convert("RGB")
    blended = Image.blend(image_rgb, heatmap_pil, alpha=alpha)
    return blended


def save_gradcam_result(
    original_image: Image.Image,
    heatmap: np.ndarray,
    save_path: str,
    title: str = ""
):
    """
    Save a side-by-side comparison of the original image and GradCAM overlay.
    """
    overlay = overlay_heatmap(original_image, heatmap)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(original_image)
    axes[0].set_title("Original Patch")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("GradCAM Overlay")
    axes[1].axis("off")

    if title:
        fig.suptitle(title, fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_gradcam_on_test_set(
    model: nn.Module,
    test_loader,
    target_layer: nn.Module,
    save_dir: str,
    task_name: str,
    model_name: str,
    class_names: list = None,
    num_samples: int = 20,
    device: str = "cpu",
    mode: str = "multimodal"
):
    """
    Generate and save GradCAM visualizations for a sample of the test set.

    Args:
        model:        trained model
        test_loader:  DataLoader for test set
        target_layer: last convolutional layer in the image branch
        save_dir:     root results directory
        task_name:    "task1" or "task2"
        model_name:   string identifier for filenames
        class_names:  list of class name strings
        num_samples:  maximum number of images to process
        device:       "cuda" or "cpu"
        mode:         "multimodal" or "image_only"
    """
    today = date.today().isoformat()
    output_dir = Path(save_dir) / task_name / "gradcam"
    output_dir.mkdir(parents=True, exist_ok=True)

    gradcam = GradCAM(model.to(device), target_layer)
    safe_model_name = model_name.replace("/", "_")
    count = 0

    for batch in test_loader:
        if count >= num_samples:
            break

        images = batch.get("image")
        afms = batch.get("afm")
        labels = batch["label"]

        if images is None:
            print("No image data in batch, skipping GradCAM.")
            break

        for i in range(images.shape[0]):
            if count >= num_samples:
                break

            img_tensor = images[i:i+1].to(device)
            afm_tensor = afms[i:i+1].to(device) if afms is not None else None
            true_label = labels[i].item()

            heatmap = gradcam.compute(img_tensor, afm_tensor, mode=mode)

            # Convert tensor back to PIL for saving
            img_np = images[i].permute(1, 2, 0).numpy()
            img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
            img_pil = Image.fromarray(img_np)

            label_str = class_names[true_label] if class_names else str(true_label)
            title = f"{model_name} | True: {label_str}"
            filename = f"gradcam_{safe_model_name}_{mode}_sample{count:03d}_{today}.png"

            save_gradcam_result(img_pil, heatmap, str(output_dir / filename), title)
            count += 1

    gradcam.remove_hooks()
    print(f"GradCAM: {count} images saved to {output_dir}")
