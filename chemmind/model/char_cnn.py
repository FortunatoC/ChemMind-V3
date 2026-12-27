"""Phase 1b — byte-level character CNN (spec §1).

Case-sensitive embedding over 257 indices (0 = padding, 1..256 = UTF-8 bytes),
parallel Conv1d over the kernel schedule (V3.8 default k = 2, 3, 4, 5;
pre-V3.8 checkpoints used k = 2, 3, 4), global max-pool over the byte axis ->
one vector per token. Runs natively in bfloat16 under autocast on Ada Lovelace.
"""

from __future__ import annotations

import torch
from torch import nn

KERNEL_SIZES = (2, 3, 4)  # legacy pre-V3.8 schedule (back-compat default)


class ByteCharCNN(nn.Module):
    def __init__(self, d_c: int = 96, max_bytes: int = 24, dropout: float = 0.2,
                 kernels: tuple[int, ...] = KERNEL_SIZES):
        super().__init__()
        self.max_bytes = max_bytes
        self.kernels = tuple(kernels)
        emb_dim = d_c // len(self.kernels)
        self.embedding = nn.Embedding(257, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            nn.Conv1d(emb_dim, emb_dim, kernel_size=k, padding=k // 2) for k in self.kernels
        )
        self.dropout = nn.Dropout(dropout)
        # Robustness: the kernel concat is len(kernels)*(d_c//len(kernels)),
        # which differs from d_c when d_c is not divisible by len(kernels)
        # (e.g. d_c=128, 3 kernels -> 126). Project to exactly d_c so
        # d_in = d_w + d_c always holds. V3.8 default d_c=128 with 4 kernels
        # (32*4=128) is exact -> Identity, no projection params.
        cat_dim = emb_dim * len(self.kernels)
        self.out_proj = nn.Linear(cat_dim, d_c) if cat_dim != d_c else nn.Identity()

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """byte_ids: (B, T, W) long tensor with values 0..256."""
        b, t, w = byte_ids.shape
        x = self.embedding(byte_ids)  # (B, T, W, E)
        x = x.reshape(b * t, w, -1).transpose(1, 2)  # (B*T, E, W)
        outs = []
        for conv in self.convs:
            # Global max over the byte axis. NOT nn.AdaptiveMaxPool1d: its CUDA
            # backward lacks a deterministic implementation and would violate
            # torch.use_deterministic_algorithms(True).
            h = conv(x).max(dim=-1).values  # (B*T, E)
            outs.append(h)
        h = torch.cat(outs, dim=-1)
        h = self.out_proj(h.reshape(b, t, -1))  # (B, T, D_c) exactly
        return self.dropout(h)  # (B, T, D_c)