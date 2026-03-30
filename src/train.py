"""
Train U-Net or DeepLabV3+ on the AM defect dataset.

Model is selected via configs/config.py:
    MODEL = "unet"          # train U-Net from scratch
    MODEL = "deeplabv3plus" # fine-tune pretrained DeepLabV3+

Usage:
    python src/train.py
"""

import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.dataset import AMDefectDataset
from src.models import build_model
from src.losses import CombinedLoss
from configs.config import (
    DATA_ROOT, IMAGE_SIZE, BATCH_SIZE, NUM_EPOCHS,
    LEARNING_RATE, LR_MIN, WEIGHT_DECAY,
    NUM_CLASSES, CLASS_WEIGHTS, MODEL,
    FREEZE_BACKBONE_EPOCHS, MODEL_DIR,
)


def compute_miou(preds: torch.Tensor, targets: torch.Tensor,
                 num_classes: int) -> float:
    """Fast mean IoU over a batch (ignores classes absent from ground truth)."""
    iou_list = []
    preds   = preds.view(-1)
    targets = targets.view(-1)
    for c in range(num_classes):
        inter = ((preds == c) & (targets == c)).sum().item()
        union = ((preds == c) | (targets == c)).sum().item()
        if union > 0:
            iou_list.append(inter / union)
    return float(sum(iou_list) / len(iou_list)) if iou_list else 0.0


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}  |  Model: {MODEL}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_ds = AMDefectDataset(DATA_ROOT, "train", IMAGE_SIZE, augment=True)
    val_ds   = AMDefectDataset(DATA_ROOT, "val",   IMAGE_SIZE, augment=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=2, pin_memory=True)
    print(f"Train: {len(train_ds)} samples | Val: {len(val_ds)} samples")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(MODEL, NUM_CLASSES).to(device)

    # ── Loss ──────────────────────────────────────────────────────────────────
    weights = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device)
    criterion = CombinedLoss(NUM_CLASSES, weight=weights, alpha=0.5)

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=LR_MIN)

    # Freeze backbone for DeepLabV3+
    if MODEL == "deeplabv3plus":
        for param in model.backbone.parameters():
            param.requires_grad_(False)
        print(f"Backbone frozen for first {FREEZE_BACKBONE_EPOCHS} epochs.")

    # ── Training loop ─────────────────────────────────────────────────────────
    best_miou = 0.0
    os.makedirs(MODEL_DIR, exist_ok=True)
    ckpt_path = f"{MODEL_DIR}/{MODEL}_best.pth"

    for epoch in range(1, NUM_EPOCHS + 1):
        # Unfreeze backbone after warmup
        if MODEL == "deeplabv3plus" and epoch == FREEZE_BACKBONE_EPOCHS + 1:
            for param in model.backbone.parameters():
                param.requires_grad_(True)
            print(f"Epoch {epoch}: backbone unfrozen, full fine-tuning.")

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0
        for imgs, masks in tqdm(train_loader,
                                desc=f"Epoch {epoch}/{NUM_EPOCHS} [train]",
                                leave=False):
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            loss   = criterion(logits, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_miou = 0.0
        with torch.no_grad():
            for imgs, masks in tqdm(val_loader,
                                    desc=f"Epoch {epoch}/{NUM_EPOCHS} [val]",
                                    leave=False):
                imgs, masks = imgs.to(device), masks.to(device)
                preds = model(imgs).argmax(dim=1)
                val_miou += compute_miou(preds, masks, NUM_CLASSES)
        val_miou /= len(val_loader)

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | Loss: {avg_loss:.4f} | Val mIoU: {val_miou:.4f}")

        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(model.state_dict(), ckpt_path)

    print(f"\nDone. Best Val mIoU: {best_miou:.4f}")
    print(f"Model saved to {ckpt_path}")


if __name__ == "__main__":
    train()
