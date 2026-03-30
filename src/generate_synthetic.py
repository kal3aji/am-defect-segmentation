"""
Synthetic AM defect image generator.

Creates plausible LPBF (Laser Powder Bed Fusion) cross-section images with
pixel-accurate segmentation masks. Run this once before training.

Classes generated:
    0  background     — polished metal matrix texture
    1  porosity       — small, near-circular dark voids
    2  lack_of_fusion — larger, irregular dark regions
    3  spatter        — bright circular deposits

Usage:
    python src/generate_synthetic.py
    python src/generate_synthetic.py --n-train 400 --n-val 100 --size 512
"""

import argparse
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def _make_base_texture(size: int) -> np.ndarray:
    """Simulate a polished metal cross-section: grey base + fine grain noise."""
    base = np.full((size, size), 160, dtype=np.float32)
    grain = np.random.normal(0, 12, (size, size)).astype(np.float32)
    img = np.clip(base + grain, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    # Add subtle banding to simulate layer structure
    for y in range(0, size, random.randint(40, 70)):
        thickness = random.randint(1, 3)
        band_val  = random.randint(-15, 15)
        img[y:y+thickness, :] = np.clip(img[y:y+thickness, :].astype(int) + band_val, 0, 255)
    return img


def _draw_porosity(img: np.ndarray, mask: np.ndarray, n_pores: int):
    """Add near-circular dark voids (gas/keyhole pores)."""
    h, w = img.shape
    for _ in range(n_pores):
        cx = random.randint(10, w - 10)
        cy = random.randint(10, h - 10)
        rx = random.randint(3, 12)
        ry = random.randint(int(rx * 0.7), int(rx * 1.3))
        fill = random.randint(20, 60)
        cv2.ellipse(img,  (cx, cy), (rx, ry), 0, 0, 360, fill, -1)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1,    -1)


def _draw_lack_of_fusion(img: np.ndarray, mask: np.ndarray, n_lof: int):
    """Add irregular elongated dark regions (incomplete melting)."""
    h, w = img.shape
    for _ in range(n_lof):
        # Irregular polygon approximating an elongated void
        cx   = random.randint(30, w - 30)
        cy   = random.randint(30, h - 30)
        pts  = []
        n_pts = random.randint(5, 9)
        for i in range(n_pts):
            angle = 2 * np.pi * i / n_pts + random.uniform(-0.3, 0.3)
            rx = random.randint(15, 40)
            ry = random.randint(5, 15)
            px = int(cx + rx * np.cos(angle))
            py = int(cy + ry * np.sin(angle))
            pts.append([px, py])
        pts = np.array(pts, dtype=np.int32)
        fill = random.randint(30, 70)
        cv2.fillPoly(img,  [pts], fill)
        cv2.fillPoly(mask, [pts], 2)


def _draw_spatter(img: np.ndarray, mask: np.ndarray, n_spatter: int):
    """Add bright circular deposits (re-solidified spatter)."""
    h, w = img.shape
    for _ in range(n_spatter):
        cx   = random.randint(5, w - 5)
        cy   = random.randint(5, h - 5)
        r    = random.randint(2, 8)
        fill = random.randint(210, 255)
        cv2.circle(img,  (cx, cy), r, fill, -1)
        cv2.circle(mask, (cx, cy), r, 3,    -1)


def generate_sample(size: int) -> tuple:
    """Generate one (image, mask) pair. Both are uint8 numpy arrays (H, W)."""
    img  = _make_base_texture(size)
    mask = np.zeros((size, size), dtype=np.uint8)

    _draw_lack_of_fusion(img, mask, n_lof=random.randint(1, 4))
    _draw_porosity(img, mask, n_pores=random.randint(5, 25))
    _draw_spatter(img,  mask, n_spatter=random.randint(3, 15))

    # Convert greyscale image to BGR for saving as colour PNG
    img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img_bgr, mask


def generate_split(out_dir: Path, n: int, size: int, split: str):
    img_dir  = out_dir / split / "images"
    mask_dir = out_dir / split / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    for i in tqdm(range(n), desc=f"Generating {split}"):
        img, mask = generate_sample(size)
        name = f"{i:04d}.png"
        cv2.imwrite(str(img_dir  / name), img)
        cv2.imwrite(str(mask_dir / name), mask)

    print(f"  {split}: {n} samples → {out_dir / split}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic AM defect dataset")
    parser.add_argument("--out",     default="data/am_defects", help="Output root directory")
    parser.add_argument("--n-train", type=int, default=200,  help="Training samples")
    parser.add_argument("--n-val",   type=int, default=50,   help="Validation samples")
    parser.add_argument("--size",    type=int, default=512,  help="Image size (square)")
    parser.add_argument("--seed",    type=int, default=42,   help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.out)
    print(f"Generating synthetic AM defect dataset → {out}")
    generate_split(out, args.n_train, args.size, "train")
    generate_split(out, args.n_val,   args.size, "val")
    print("Done.")
