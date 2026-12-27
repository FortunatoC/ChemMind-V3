"""Phase 1a — subword hashing embedding (spec §1).

Deterministic xxhash buckets -> learned embedding, masked mean pooling.
Trained with dropout; frozen at inference (``model.eval()``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SubwordHashEncoder(nn.Module):
    def __init__(self, num_buckets: int = 100_000, d_w: int = 128, dropout: float = 0.25):
        super().__init__()
        self.embedding = nn.Embedding(num_buckets, d_w, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, buckets: torch.Tensor) -> torch.Tensor:
        """buckets: (B, T, S) long tensor, 0 = padding."""
        b, t, s = buckets.shape
        flat = buckets.reshape(-1)
        offsets = torch.arange(0, b * t * s, s, device=buckets.device, dtype=torch.long)
        mask = (flat != 0).to(dtype=self.embedding.weight.dtype)
        # embedding_bag sums each token's subwords without materializing the
        # dense (B, T, S, D) tensor, which OOMs on rare long tokens (S > 200).
        summed = F.embedding_bag(
            flat,
            self.embedding.weight,
            offsets=offsets,
            mode="sum",
            per_sample_weights=mask,
            padding_idx=0,
        )
        counts = (buckets != 0).sum(dim=2).reshape(-1, 1).clamp(min=1.0).to(summed.dtype)
        out = (summed / counts).reshape(b, t, self.embedding.embedding_dim)
        return self.dropout(out)  # (B, T, D)