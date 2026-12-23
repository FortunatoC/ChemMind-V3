"""Phase 1a — subword hashing embedding (spec §1).

Deterministic xxhash buckets -> learned embedding, masked mean pooling.
Trained with dropout; frozen at inference (``model.eval()``).
"""

from __future__ import annotations

import torch
from torch import nn


class SubwordHashEncoder(nn.Module):
    def __init__(self, num_buckets: int = 100_000, d_w: int = 128, dropout: float = 0.25):
        super().__init__()
        self.embedding = nn.Embedding(num_buckets, d_w, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, buckets: torch.Tensor) -> torch.Tensor:
        """buckets: (B, T, S) long tensor, 0 = padding."""
        emb = self.embedding(buckets)  # (B, T, S, D)
        mask = (buckets != 0).unsqueeze(-1).to(emb.dtype)  # (B, T, S, 1)
        summed = (emb * mask).sum(dim=2)
        counts = mask.sum(dim=2).clamp(min=1.0)
        return self.dropout(summed / counts)  # (B, T, D)