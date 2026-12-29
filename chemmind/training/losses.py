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
    gamma_pos: float | None = None,
    gamma_neg: float | None = None,
    hard_neg_weight: float = 1.0,
    label_smoothing: float = 0.0,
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
    ``gamma_pos``/``gamma_neg``: asymmetric focal exponents — the positive term
    uses ``(1-p)**gamma_pos``, the negative term ``p**gamma_neg``. ``None`` falls
    back to ``gamma`` (so the default 2.0/2.0 = symmetric focal, unchanged).
    Lowering ``gamma_pos`` damps hard positives less, lifting recall on
    under-predicted classes (e.g. ``gamma_pos=0.5, gamma_neg=2.0``).
    ``hard_neg_weight``: scalar multiplier on the NEGATIVE term only (pos/neg
    balance knob; 1.0 = unchanged); mirrors ``pos_weight`` on the positive side.
    ``label_smoothing``: V3.10 eps for ``y_s = y*(1-eps) + 0.5*eps`` (0.0 = off;
    default). ``class_mask``/``span_class_ignore`` still zero the masked/ignored
    entries afterwards, so smoothing never adds gradient to them.
    """
    g_pos = gamma if gamma_pos is None else gamma_pos
    g_neg = gamma if gamma_neg is None else gamma_neg
    p = torch.sigmoid(logits)
    log_p = F.logsigmoid(logits)
    log_1mp = F.logsigmoid(-logits)
    pos = -alpha * (1.0 - p) ** g_pos * log_p
    neg = -(1.0 - alpha) * p ** g_neg * log_1mp * hard_neg_weight
    if pos_weight is not None:
        pos = pos * pos_weight.view(1, 1, -1)
    if label_smoothing > 0.0:
        # y_s = y*(1-eps) + 0.5*eps (non-inplace). class_mask / span_class_ignore
        # are applied to per_elem below, so masked/ignored entries stay zero.
        targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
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