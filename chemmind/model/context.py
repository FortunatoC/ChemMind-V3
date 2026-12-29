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


class PreLNAttentionBlock(nn.Module):
    """V3.10 — clean Pre-LN MHSA with zero-init residual gate(s).

    Pre-LN (LayerNorm BEFORE attention/FFN) plus scalar residual gates::

        h = h + gate_attn * dropout(attn(ln1(h), ln1(h), ln1(h)))
        h = h + gate_ffn  * ffn(ln2(h))        # only when ``ffn_dim > 0``

    With ``zero_init_gate`` (default) BOTH gates start at ``0``, so the block is
    the IDENTITY at step 0: an SSL-pretrained backbone (which predates this
    layer) takes zero shock, while gradients still flow through the gates
    (dL/dgate != 0), so the layer trains up from identity. ``ffn_dim`` > 0 adds
    a small position-wise FFN (d_model -> ffn_dim -> d_model, GELU); 0 keeps
    attention only. ``nhead`` must divide ``d_model`` (256 / 4 = 64). Kept
    SEPARATE from the Post-LN ``SelfAttentionBlock`` so pre-V3.10 checkpoints
    load strictly.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int = 4,
        dropout: float = 0.1,
        ffn_dim: int = 0,
        zero_init_gate: bool = True,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} not divisible by nhead={nhead}")
        self.ffn_dim = int(ffn_dim)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.gate_attn = nn.Parameter(
            torch.zeros(()) if zero_init_gate else torch.ones(())
        )
        if self.ffn_dim > 0:
            self.ln2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, self.ffn_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.ffn_dim, d_model),
            )
            self.gate_ffn = nn.Parameter(
                torch.zeros(()) if zero_init_gate else torch.ones(())
            )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        a = self.ln1(h)
        attn_out, _ = self.attn(a, a, a, need_weights=False)
        h = h + self.gate_attn * self.dropout(attn_out)
        if self.ffn_dim > 0:
            h = h + self.gate_ffn * self.ffn(self.ln2(h))
        return h