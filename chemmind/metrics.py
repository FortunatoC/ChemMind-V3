"""Evaluation metrics: span F1 (exact match) and masked BCE NLL."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from chemmind.taxonomy import CLASSES, CLASS_TO_INDEX


def span_f1(
    predictions: list[frozenset[tuple[int, int, str]]],
    golds: list[frozenset[tuple[int, int, str]]],
    class_masks: Sequence | None = None,
) -> dict:
    """Per-class and macro span F1 over exact (start, end, label) triples.

    ``predictions``/``golds``: list per example of frozensets of
    ``(start, end, label)`` token-index triples.

    ``class_masks``: optional per-example (C,) 0/1 supervision mask (one entry
    per example, aligned with ``predictions``). A (example, class) pair whose
    mask is 0 is skipped: that dataset does not annotate the class, so a
    prediction there is out of scope, NOT a false positive. Without this, the
    materials-only datasets (CHEM_OR_MAT) would sink ORGANIC/INORGANIC/POLYMER
    precision with unannotated-span false positives.
    """
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for cls in CLASSES:
        c_idx = CLASS_TO_INDEX[cls]
        tp = fp = fn = 0
        for i, (pred, gold) in enumerate(zip(predictions, golds)):
            if class_masks is not None and float(class_masks[i][c_idx]) == 0.0:
                continue  # class not supervised for this example
            pred_c = {(s, e) for (s, e, lbl) in pred if lbl == cls}
            gold_c = {(s, e) for (s, e, lbl) in gold if lbl == cls}
            tp += len(pred_c & gold_c)
            fp += len(pred_c - gold_c)
            fn += len(gold_c - pred_c)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[cls] = {"precision": precision, "recall": recall, "f1": f1,
                          "tp": tp, "fp": fp, "fn": fn}
        f1s.append(f1)
    return {"per_class": per_class, "macro_f1": float(np.mean(f1s)) if f1s else 0.0}


def fbeta_score(precision: float, recall: float, beta: float) -> float:
    """F-beta from precision/recall: ``beta=1`` is the ordinary F1, ``beta>1``
    weights recall higher, ``beta<1`` weights precision higher. Returns 0.0 when
    ``beta**2 * precision + recall == 0``. Stateless sibling of :func:`span_f1`;
    calibration uses it to optimise tau at a non-default P/R tradeoff."""
    if beta <= 0.0:
        return precision
    b2 = beta * beta
    denom = b2 * precision + recall
    if denom <= 0.0:
        return 0.0
    return (1.0 + b2) * precision * recall / denom


def bce_nll(
    logits: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
    class_mask: np.ndarray | None = None,
) -> float:
    """Masked binary-cross-entropy NLL. logits/targets: (..., C); mask: (...,)
    bool over the span axis. Invalid spans contribute nothing.

    ``class_mask``: optional (B, C) 0/1 supervision mask; classes with mask 0
    are excluded from the per-span NLL sum (out-of-scope classes contribute
    nothing), matching the supervised-loss masking."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0
    p = 1.0 / (1.0 + np.exp(-logits))
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    per_elem = -(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p))
    if class_mask is not None:
        cm = np.asarray(class_mask, dtype=np.float64)
        if cm.ndim == 2:  # (B, C) -> (B, 1, C): broadcast over the span axis
            cm = cm[:, None, :]
        per_elem = per_elem * cm
    total = per_elem.sum(axis=-1)  # over classes
    return float((total * mask).sum() / mask.sum())