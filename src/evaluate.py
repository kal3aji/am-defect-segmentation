"""
Evaluate a trained model on the validation set.

Computes per-class IoU, Dice, pixel accuracy, and mean class accuracy.
Saves a JSON results file and prediction visualisations.

Usage:
    python src/evaluate.py --model unet
    python src/evaluate.py --model deeplabv3plus
    python src/evaluate.py --model both
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.dataset import AMDefectDataset
from src.models import build_model
from src.visualize import save_prediction_panel
from configs.config import (
    DATA_ROOT, IMAGE_SIZE, BATCH_SIZE, NUM_CLASSES,
    CLASS_NAMES, MODEL_DIR, RESULTS_DIR,
)


def compute_metrics(all_preds: np.ndarray, all_targets: np.ndarray,
                    num_classes: int) -> dict:
    """
    Compute segmentation metrics from flattened prediction and target arrays.

    Returns a dict with keys:
        iou          — per-class IoU list
        dice         — per-class Dice list
        mean_iou     — mIoU (only over classes present in ground truth)
        pixel_acc    — overall pixel accuracy
        mean_cls_acc — mean per-class recall
    """
    eps = 1e-6
    iou_list, dice_list, recall_list = [], [], []

    for c in range(num_classes):
        tp = ((all_preds == c) & (all_targets == c)).sum()
        fp = ((all_preds == c) & (all_targets != c)).sum()
        fn = ((all_preds != c) & (all_targets == c)).sum()

        union = tp + fp + fn
        iou   = (tp + eps) / (union + eps) if union > 0 else None
        dice  = (2 * tp + eps) / (2 * tp + fp + fn + eps)
        recall = (tp + eps) / (tp + fn + eps)

        iou_list.append(float(iou) if iou is not None else None)
        dice_list.append(float(dice))
        recall_list.append(float(recall))

    valid_iou = [v for v in iou_list if v is not None]
    mean_iou  = float(np.mean(valid_iou)) if valid_iou else 0.0
    pixel_acc = float((all_preds == all_targets).sum() / all_targets.size)
    mean_cls_acc = float(np.mean(recall_list))

    return {
        "iou":          iou_list,
        "dice":         dice_list,
        "mean_iou":     mean_iou,
        "pixel_acc":    pixel_acc,
        "mean_cls_acc": mean_cls_acc,
    }


def print_results(model_name: str, metrics: dict):
    w = 18
    print(f"\n── {model_name} Evaluation Results ──────────────────────────────")
    print(f"{'Class':<{w}}{'IoU':>8}{'Dice':>10}")
    print("-" * (w + 18))
    for i, name in enumerate(CLASS_NAMES):
        iou_str  = f"{metrics['iou'][i]:.4f}"  if metrics['iou'][i]  is not None else "  N/A"
        dice_str = f"{metrics['dice'][i]:.4f}"
        print(f"{name:<{w}}{iou_str:>8}{dice_str:>10}")
    print("-" * (w + 18))
    print(f"{'Mean IoU':<{w}}{metrics['mean_iou']:>8.4f}")
    print(f"{'Pixel Accuracy':<{w}}{metrics['pixel_acc']:>8.4f}")
    print(f"{'Mean Class Acc':<{w}}{metrics['mean_cls_acc']:>8.4f}")
    print("─" * (w + 18))


def evaluate_model(model_name: str, device: str) -> dict:
    # ── Load model ────────────────────────────────────────────────────────────
    ckpt = f"{MODEL_DIR}/{model_name}_best.pth"
    model = build_model(model_name, NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"\nLoaded: {ckpt}")

    # ── Data ──────────────────────────────────────────────────────────────────
    val_ds     = AMDefectDataset(DATA_ROOT, "val", IMAGE_SIZE)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    all_preds, all_targets = [], []
    os.makedirs(f"{RESULTS_DIR}/predictions/{model_name}", exist_ok=True)
    n_saved = 0

    for i, (imgs, masks) in enumerate(tqdm(val_loader, desc=f"Eval {model_name}")):
        imgs = imgs.to(device)
        with torch.no_grad():
            preds = model(imgs).argmax(dim=1)

        all_preds.append(preds[0].cpu().numpy())
        all_targets.append(masks[0].numpy())

        # Save first 8 prediction panels
        if n_saved < 8:
            save_path = f"{RESULTS_DIR}/predictions/{model_name}/sample_{i:03d}.png"
            save_prediction_panel(imgs[0].cpu(), masks[0].numpy(),
                                  preds[0].cpu().numpy(), save_path, model_name)
            n_saved += 1

    all_preds   = np.concatenate([p.ravel() for p in all_preds])
    all_targets = np.concatenate([t.ravel() for t in all_targets])
    metrics = compute_metrics(all_preds, all_targets, NUM_CLASSES)

    print_results(model_name, metrics)

    # Save JSON
    os.makedirs(f"{RESULTS_DIR}/metrics", exist_ok=True)
    out_path = f"{RESULTS_DIR}/metrics/{model_name}_results.json"
    with open(out_path, "w") as f:
        json.dump({**metrics, "model": model_name, "classes": CLASS_NAMES}, f, indent=2)
    print(f"Metrics saved to {out_path}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["unet", "deeplabv3plus", "both"],
                        default="both")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}

    models_to_eval = ["unet", "deeplabv3plus"] if args.model == "both" else [args.model]
    for m in models_to_eval:
        results[m] = evaluate_model(m, device)

    if len(results) > 1:
        print("\n── Model Comparison ─────────────────────────────────────────")
        print(f"{'Model':<20}{'mIoU':>8}{'Dice(bg)':>12}{'Pixel Acc':>12}")
        print("-" * 52)
        for name, m in results.items():
            print(f"{name:<20}{m['mean_iou']:>8.4f}"
                  f"{m['dice'][0]:>12.4f}{m['pixel_acc']:>12.4f}")
