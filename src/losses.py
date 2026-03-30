"""
Loss functions for semantic segmentation.

    CrossEntropyLoss  — standard; use with class weights for imbalance
    DiceLoss          — differentiable Dice; good for small structures
    CombinedLoss      — weighted sum of CE and Dice
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice loss for multi-class segmentation.
    Computed per class, then averaged (macro Dice).
    """

    def __init__(self, num_classes: int, smooth: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)          # (B, C, H, W)
        targets_oh = F.one_hot(targets, self.num_classes)  # (B, H, W, C)
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)   # reduce over batch, H, W — keep class dim
        inter = (probs * targets_oh).sum(dims)
        denom = probs.sum(dims) + targets_oh.sum(dims)
        dice  = (2 * inter + self.smooth) / (denom + self.smooth)
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    """Weighted sum: alpha * CrossEntropy + (1 - alpha) * DiceLoss."""

    def __init__(self, num_classes: int, weight: torch.Tensor = None,
                 alpha: float = 0.5):
        super().__init__()
        self.ce   = nn.CrossEntropyLoss(weight=weight)
        self.dice = DiceLoss(num_classes)
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.ce(logits, targets) + \
               (1 - self.alpha) * self.dice(logits, targets)
