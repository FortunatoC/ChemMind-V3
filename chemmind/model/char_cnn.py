"""Phase 1b — byte-level character CNN (spec §1).

Case-sensitive embedding over 257 indices (0 = padding, 1..256 = UTF-8 bytes),
3 parallel Conv1d (k = 2, 3, 4), global max-pool over the byte axis -> one
vector per token. Runs natively in bfloat16 under autocast on Ada Lovelace.
"""

from __future__ import annotations

import torch
from torch import nn

KERNEL_SIZES = (2, 3, 4)


class ByteCharCNN(nn.Module):
    def __init__(self, d_c: int = 96, max_bytes: int = 24, dropout: float = 0.2):
        super().__init__()
        self.max_bytes = max_bytes
        emb_dim = d_c // len(KERNEL_SIZES)
        self.embedding = nn.Embedding(257, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            nn.Conv1d(emb_dim, emb_dim, kernel_size=k, padding=k // 2) for k in KERNEL_SIZES
        )
        self.dropout = nn.Dropout(dropout)
        # Robustness: the 3-kernel concat is 3*(d_c//3), which differs from d_c
        # when d_c % 3 != 0 (e.g. d_c=128 -> 126). Project to exactly d_c so
        # d_in = d_w + d_c always holds. For d_c=96 (3*32) this is Identity —
        # no state_dict change, fully backward compatible.
        cat_dim = emb_dim * len(KERNEL_SIZES)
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