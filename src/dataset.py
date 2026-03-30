"""
AM defect dataset loader.

Expected folder layout (produced by generate_synthetic.py or real data prep):

    data/am_defects/
        train/
            images/   ← RGB PNG images
            masks/    ← single-channel PNG masks (pixel values = class index 0–3)
        val/
            images/
            masks/

Class index → defect type:
    0  background
    1  porosity
    2  lack_of_fusion
    3  spatter
"""

import os
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


# ── Transforms ────────────────────────────────────────────────────────────────

def _image_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def _mask_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
    ])


class AMDefectDataset(Dataset):
    """
    Returns (image_tensor, mask_tensor) pairs where:
        image_tensor  — float32 (3, H, W), ImageNet-normalised
        mask_tensor   — int64   (H, W),    values in [0, NUM_CLASSES-1]
    """

    def __init__(self, root: str, split: str, image_size: int = 512,
                 augment: bool = False):
        assert split in ("train", "val"), f"split must be 'train' or 'val', got {split!r}"
        self.augment    = augment and split == "train"
        self.img_tf     = _image_transform(image_size)
        self.mask_tf    = _mask_transform(image_size)

        img_dir  = Path(root) / split / "images"
        mask_dir = Path(root) / split / "masks"

        self.samples = []
        for img_path in sorted(img_dir.glob("*.png")):
            mask_path = mask_dir / img_path.name
            if mask_path.exists():
                self.samples.append((img_path, mask_path))

        if not self.samples:
            raise FileNotFoundError(
                f"No image/mask pairs found in {img_dir} / {mask_dir}.\n"
                "Run `python src/generate_synthetic.py` first to create synthetic data."
            )

    def __len__(self):
        return len(self.samples)

    def _augment(self, img: Image.Image, mask: Image.Image):
        """Apply identical random spatial transforms to image and mask."""
        if random.random() > 0.5:
            img  = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() > 0.5:
            img  = img.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
        # Random 90° rotation
        k = random.choice([0, 1, 2, 3])
        for _ in range(k):
            img  = img.rotate(90)
            mask = mask.rotate(90)
        return img, mask

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        img  = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")   # single channel, 0-3 pixel values

        if self.augment:
            img, mask = self._augment(img, mask)

        img_t  = self.img_tf(img)
        mask_t = torch.from_numpy(
            np.array(self.mask_tf(mask), dtype=np.int64)
        )
        return img_t, mask_t
