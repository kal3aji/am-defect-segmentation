"""
Segmentation result visualisation.

Saves a 4-panel figure: original image | ground truth mask | predicted mask | overlay.
"""

import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch

# Import class metadata lazily to avoid circular imports
_CLASS_NAMES  = None
_CLASS_COLORS = None   # list of (R, G, B) floats in [0, 1]


def _load_meta():
    global _CLASS_NAMES, _CLASS_COLORS
    if _CLASS_NAMES is None:
        import sys, os as _os
        sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
        from configs.config import CLASS_NAMES, CLASS_COLORS
        _CLASS_NAMES  = CLASS_NAMES
        # Convert BGR uint8 to RGB float
        _CLASS_COLORS = [(b / 255, g / 255, r / 255)
                         for (b, g, r) in CLASS_COLORS]


def _mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convert (H, W) int mask to (H, W, 3) RGB image."""
    _load_meta()
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for c, color in enumerate(_CLASS_COLORS):
        rgb[mask == c] = color
    return rgb


def save_prediction_panel(img_tensor: torch.Tensor, gt_mask: np.ndarray,
                           pred_mask: np.ndarray, save_path: str,
                           model_name: str = ""):
    """
    Save a 4-panel figure:
        1. Original image (de-normalised)
        2. Ground truth mask
        3. Predicted mask
        4. Predicted mask overlaid on original image
    """
    _load_meta()

    # De-normalise image tensor: (3, H, W) → (H, W, 3) numpy
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img_np = img_tensor.permute(1, 2, 0).numpy()
    img_np = np.clip(img_np * std + mean, 0, 1)

    gt_rgb   = _mask_to_rgb(gt_mask)
    pred_rgb = _mask_to_rgb(pred_mask)

    # Overlay: blend predicted mask onto original image
    alpha   = 0.4
    overlay = np.clip(img_np * (1 - alpha) + pred_rgb * alpha, 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    axes[0].imshow(img_np);  axes[0].set_title("Original")
    axes[1].imshow(gt_rgb);  axes[1].set_title("Ground Truth")
    axes[2].imshow(pred_rgb);axes[2].set_title(f"Prediction ({model_name})")
    axes[3].imshow(overlay); axes[3].set_title("Overlay")

    for ax in axes:
        ax.axis("off")

    # Add legend
    patches = [mpatches.Patch(color=_CLASS_COLORS[i], label=_CLASS_NAMES[i])
               for i in range(len(_CLASS_NAMES))]
    fig.legend(handles=patches, loc="lower center", ncol=len(_CLASS_NAMES),
               bbox_to_anchor=(0.5, -0.05), frameon=False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()
