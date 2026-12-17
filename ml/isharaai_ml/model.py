"""LSTM classifier for dynamic sign landmark sequences.

Input:  float32 [batch, 30, 126]  (30 frames x 2 hands x 21 landmarks x xyz)
Output: float32 [batch, 50]       (logits over the 50 sign classes)
"""
from __future__ import annotations

import torch
from torch import nn

from .features import FRAME_DIM, NUM_CLASSES


class IsharaLSTM(nn.Module):
    def __init__(self, input_dim: int = FRAME_DIM, hidden_dim: int = 128,
                 num_layers: int = 2, num_classes: int = NUM_CLASSES,
                 dropout: float = 0.3):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, 30, 126] -> last-timestep hidden state -> logits.
        out, _ = self.lstm(x)
        return self.head(self.dropout(out[:, -1, :]))

    def config(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_classes": self.num_classes,
        }
