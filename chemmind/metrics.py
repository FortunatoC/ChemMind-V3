"""Evaluation metrics: span F1 (exact match) and masked BCE NLL."""

from __future__ import annotations

import numpy as np

from chemmind.taxonomy import CLASSES


def span_f1(
    predictions: list[frozenset[tuple[int, int, str]]],
    golds: list[frozenset[tuple[int, int, str]]],
) -> dict:
    """Per-class and macro span F1 over exact (start, end, label) triples.

    ``predictions``/``golds``: list per example of frozensets of
    ``(start, end, label)`` token-index triples.
    """
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for cls in CLASSES:
        tp = fp = fn = 0
        for pred, gold in zip(predictions, golds):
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


def bce_nll(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> float:
    """Masked binary-cross-entropy NLL. logits/targets: (..., C); mask: (...,)
    bool over the span axis. Invalid spans contribute nothing."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0
    p = 1.0 / (1.0 + np.exp(-logits))
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    per_elem = -(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p))
    total = per_elem.sum(axis=-1)  # over classes
    return float((total * mask).sum() / mask.sum())