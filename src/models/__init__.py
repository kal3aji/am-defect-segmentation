"""Model factory — returns the right model for configs.MODEL."""

from .unet import UNet
from .deeplabv3plus import DeepLabV3Plus


def build_model(model_name: str, num_classes: int):
    if model_name == "unet":
        return UNet(num_classes=num_classes)
    elif model_name == "deeplabv3plus":
        return DeepLabV3Plus(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name!r}. Choose 'unet' or 'deeplabv3plus'.")
