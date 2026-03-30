"""
DeepLabV3+ with a pretrained ResNet-50 backbone via torchvision.

The final classifier head is replaced to output `num_classes` channels
instead of the default 21 (COCO). The backbone is frozen for the first
FREEZE_BACKBONE_EPOCHS epochs, then unfrozen for fine-tuning.

Reference: Chen et al., Encoder-Decoder with Atrous Separable Convolution
           for Semantic Image Segmentation (DeepLabV3+), ECCV 2018.
"""

import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.models.segmentation.deeplabv3 import DeepLabHead


class DeepLabV3Plus(nn.Module):
    """
    Thin wrapper around torchvision's DeepLabV3 (ResNet-50 backbone).

    Input:  (B, 3, H, W)
    Output: (B, num_classes, H, W) — raw logits
    """

    def __init__(self, num_classes: int = 4):
        super().__init__()
        # Load with COCO pretrained weights (21 classes)
        self._model = deeplabv3_resnet50(
            weights="DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1"
        )
        # Replace classifier head for our num_classes
        self._model.classifier = DeepLabHead(2048, num_classes)
        # Keep the auxiliary classifier disabled (we don't use it)
        self._model.aux_classifier = None

    @property
    def backbone(self):
        return self._model.backbone

    def forward(self, x):
        # torchvision returns an OrderedDict; unwrap the "out" key
        return self._model(x)["out"]
