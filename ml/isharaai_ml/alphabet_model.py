"""Compact depthwise-separable CNN for static PSL alphabet images.

Trained from scratch on the real Mendeley PSL alphabet dataset
(ImageNet-pretrained weights were not used; see README). Input
[batch, 3, 96, 96] normalised RGB -> [batch, 37] logits.
"""
from __future__ import annotations

import torch
from torch import nn


def _ds_block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    """Depthwise-separable conv block (MobileNet-style, from scratch)."""
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class AlphabetCNN(nn.Module):
    def __init__(self, num_classes: int = 37, dropout: float = 0.4):
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),   # 96->48
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _ds_block(32, 64, stride=2),                            # 48->24
            _ds_block(64, 64),
            _ds_block(64, 128, stride=2),                           # 24->12
            _ds_block(128, 128),
            _ds_block(128, 192, stride=2),                          # 12->6
            _ds_block(192, 192),
            _ds_block(192, 256, stride=2),                          # 6->3
            _ds_block(256, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.head(self.dropout(x))

    def config(self) -> dict:
        return {"architecture": "depthwise-separable CNN (from scratch)",
                "num_classes": self.num_classes,
                "input_shape": [3, 96, 96]}
