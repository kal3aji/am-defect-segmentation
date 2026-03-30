"""
U-Net for semantic segmentation — built from scratch.

Architecture: 4-stage encoder → bottleneck → 4-stage decoder with skip connections.
Reference: Ronneberger et al., U-Net: Convolutional Networks for Biomedical
           Image Segmentation, MICCAI 2015.
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two consecutive Conv2d → BN → ReLU blocks (the U-Net building block)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class EncoderBlock(nn.Module):
    """DoubleConv followed by MaxPool. Returns both the skip feature and pooled output."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skip = self.conv(x)
        return self.pool(skip), skip


class DecoderBlock(nn.Module):
    """Upsample → concatenate skip → DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        # in_ch comes from previous decoder level; skip has out_ch channels
        self.up   = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_ch * 2, out_ch)   # *2 because of skip concat

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    Standard U-Net for multi-class semantic segmentation.

    Input:  (B, 3, H, W)
    Output: (B, num_classes, H, W) — raw logits
    """

    def __init__(self, num_classes: int = 4):
        super().__init__()
        # Encoder
        self.enc1 = EncoderBlock(3,    64)
        self.enc2 = EncoderBlock(64,  128)
        self.enc3 = EncoderBlock(128, 256)
        self.enc4 = EncoderBlock(256, 512)
        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)
        # Decoder
        self.dec4 = DecoderBlock(1024, 512)
        self.dec3 = DecoderBlock(512,  256)
        self.dec2 = DecoderBlock(256,  128)
        self.dec1 = DecoderBlock(128,   64)
        # Segmentation head
        self.head = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        x, s1 = self.enc1(x)
        x, s2 = self.enc2(x)
        x, s3 = self.enc3(x)
        x, s4 = self.enc4(x)
        x = self.bottleneck(x)
        x = self.dec4(x, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        return self.head(x)
