"""Phase 2 — dilated context CNN (ID-CNN, spec §1) + V3.3.0 MHSA layer.

V3.3.0: 5 blocks, Conv1d(k=3) with dilations [1, 2, 4, 2, 1], GELU, LayerNorm,
residual. 100% parallel on Tensor Cores under bfloat16 autocast. Also hosts the
lightweight ``SelfAttentionBlock`` (MHSA) stacked on top of the CNN context.
"""

from __future__ import annotations

import torch
from torch import nn

DEFAULT_DILATIONS = (1, 2, 4, 2, 1)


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


class SelfAttentionBlock(nn.Module):
    """V3.3.0 — one lightweight post-LN MHSA layer on the CNN context.

    ``h: (B, T, D_h) -> (B, T, D_h)``: self-attention + residual + LayerNorm.
    Stacked AFTER the dilated ID-CNN blocks and BEFORE the mention/span heads,
    so both heads see globally-mixed token states. ``d_model`` must be divisible
    by ``nhead`` (V3.3.0 default: 256 / 4 = 64).
    """

    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} not divisible by nhead={nhead}")
        self.attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        return self.norm(h + self.dropout(attn_out))