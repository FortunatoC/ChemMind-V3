"""Masked multi-label focal loss + mentionness auxiliary BCE (spec §1 phase 3/5).

Focal loss handles the PU-style noise of span candidates; per-example tier
weights (source quality) scale the masked mean. Runs inside bfloat16 autocast
(forward + loss only; ``backward()`` stays outside — ADR-6).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    span_mask: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    example_weights: torch.Tensor | None = None,
    class_mask: torch.Tensor | None = None,
    class_weight: torch.Tensor | None = None,
    pos_weight: torch.Tensor | None = None,
    span_class_ignore: torch.Tensor | None = None,
) -> torch.Tensor:
    """logits/targets: (B, K, C); span_mask: (B, K) bool; example_weights: (B,).

    ``class_mask``: (B, C) float — per-dataset supervision mask (0 = the class
    gets no gradient from this example, e.g. ORGANIC on materials-only data).
    ``class_weight``: (C,) float — per-class weight applied to BOTH the positive
    and negative terms (class rebalancing; e.g. down-weight CHEM_OR_MAT).
    ``pos_weight``: (C,) float — per-class weight on the POSITIVE term only
    (keep >= 1.0; < 1.0 would suppress recall on frequent classes).
    ``span_class_ignore``: (B, K, C) bool — True = this (span, class) pair gets
    NO gradient at all. Finer-grained than ``class_mask`` (which is per-example):
    e.g. ORGANIC on a MONOMER gold span, whose ORGANIC=0 target would otherwise
    be a contradictory negative for an organic molecule.
    """
    p = torch.sigmoid(logits)
    log_p = F.logsigmoid(logits)
    log_1mp = F.logsigmoid(-logits)
    pos = -alpha * (1.0 - p) ** gamma * log_p
    neg = -(1.0 - alpha) * p ** gamma * log_1mp
    if pos_weight is not None:
        pos = pos * pos_weight.view(1, 1, -1)
    per_elem = targets * pos + (1.0 - targets) * neg  # (B, K, C)
    if class_weight is not None:
        per_elem = per_elem * class_weight.view(1, 1, -1)  # both terms
    if class_mask is not None:
        per_elem = per_elem * class_mask.unsqueeze(1)  # (B, 1, C)
    if span_class_ignore is not None:
        per_elem = per_elem * (~span_class_ignore).to(per_elem.dtype)  # (B, K, C)
    per_span = per_elem.sum(dim=-1)  # (B, K)
    mask = span_mask.to(per_span.dtype)
    if example_weights is not None:
        mask = mask * example_weights.view(-1, 1)
    return (per_span * mask).sum() / mask.sum().clamp(min=1.0)


def mention_bce_loss(
    mention_logits: torch.Tensor,
    mention_targets: torch.Tensor,
    token_mask: torch.Tensor,
) -> torch.Tensor:
    """Mentionness pre-filter auxiliary loss. (B, T, 1) logits, (B, T) targets,
    (B, T) bool mask over real tokens."""
    loss = F.binary_cross_entropy_with_logits(
        mention_logits.squeeze(-1), mention_targets, reduction="none"
    )  # (B, T)
    mask = token_mask.to(loss.dtype)
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)