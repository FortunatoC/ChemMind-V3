"""Phase 3 + 5 — mentionness pre-filter and multi-label span classifier.

The mentionness head emits per-token logits for P(token belongs to an entity);
sigmoid is applied by callers (BCEWithLogitsLoss stays numerically stable).
The span classifier admits composite labels (e.g. ORGANIC + INORGANIC).
"""

from __future__ import annotations

import torch
from torch import nn


class MentionnessHead(nn.Module):
    def __init__(self, d_h: int):
        super().__init__()
        self.proj = nn.Linear(d_h, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, T, D_h) -> (B, T, 1) logits."""
        return self.proj(h)


class SpanClassifier(nn.Module):
    def __init__(self, d_span: int, num_classes: int, dropout: float = 0.15):
        super().__init__()
        self.fc1 = nn.Linear(d_span, d_span)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_span, num_classes)

    def forward(self, spans: torch.Tensor) -> torch.Tensor:
        """spans: (B, K, D_span) -> (B, K, C) logits."""
        return self.fc2(self.dropout(self.gelu(self.fc1(spans))))


class PolyabsAdapter(nn.Module):
    """V3.5 — residual bottleneck adapter for polymer-abstract ORGANIC.

    Shares 100% of the ChemMindNet backbone; adds only this light head
    (bottleneck=32 -> ~17k params). ``fc2`` is ZERO-INIT so the adapter is an
    identity at initialization (max|polyabs - general| = 0): adding it never
    changes V3.4.0 predictions until it is trained. Applied as a residual on the
    general classifier's span logits for polyabs rows (see network.forward).
    """

    def __init__(self, d_span: int, num_classes: int, bottleneck: int = 32,
                 dropout: float = 0.15):
        super().__init__()
        self.fc1 = nn.Linear(d_span, bottleneck)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(bottleneck, num_classes)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, spans: torch.Tensor) -> torch.Tensor:
        """spans: (B, K, D_span) -> (B, K, C) residual logits."""
        return self.fc2(self.dropout(self.gelu(self.fc1(spans))))