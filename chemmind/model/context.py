"""Phase 2 — dilated context CNN (ID-CNN, spec §1).

4 blocks: Conv1d(k=3) with dilations [1, 2, 4, 1], GELU, LayerNorm, residual.
100% parallel on Tensor Cores under bfloat16 autocast.
"""

from __future__ import annotations

import torch
from torch import nn

DEFAULT_DILATIONS = (1, 2, 4, 1)


class DilatedBlock(nn.Module):
    def __init__(self, d_h: int, dilation: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(d_h, d_h, kernel_size=3, padding=dilation, dilation=dilation)
        self.gelu = nn.GELU()
        self.norm = nn.LayerNorm(d_h)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        residual = h  # (B, D, T)
        h = self.conv(h)
        h = h.transpose(1, 2)  # (B, T, D)
        h = self.gelu(h)
        h = self.norm(h)
        h = self.dropout(h)
        return h.transpose(1, 2) + residual


class DilatedContextCNN(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_h: int = 256,
        dilations: tuple[int, ...] = DEFAULT_DILATIONS,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.input_proj = nn.Linear(d_in, d_h)
        self.blocks = nn.ModuleList(
            DilatedBlock(d_h, dilation, dropout) for dilation in dilations
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D_in) -> (B, T, D_h)."""
        h = self.input_proj(x).transpose(1, 2)
        for block in self.blocks:
            h = block(h)
        return h.transpose(1, 2)