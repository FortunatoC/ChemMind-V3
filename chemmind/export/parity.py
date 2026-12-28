"""Parity harness: PyTorch vs safetensors vs ONNX Runtime (export verification).

Shared by ``scripts/export_hf_bundle.py --verify`` and
``tests/unit/test_export_parity.py``. Mirrors the canonical decode flow of
``scripts/predict_golden200.py::_predict_record`` (normalize_unicode ->
tokenize -> token_features -> collate_fn -> model -> per-class temperature ->
threshold decode -> out-of-range + solvent-stopword filter -> sorted token-index
preds), with the model forward replaceable by an ONNX Runtime session.

No top-level onnxruntime import: the harness is importable without the
optional ``export`` group (sessions are passed in by the caller).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from chemmind.decoding import decode
from chemmind.taxonomy import CLASS_TO_INDEX
from chemmind.text import (
    is_solvent_stopword,
    normalize_unicode,
    token_features,
    tokenize,
)
from chemmind.training.data import collate_fn


def sentence_batch(text: str, model_cfg: Any) -> dict[str, Any]:
    """One raw sentence -> canonical inference batch + token metadata.

    Returns ``{"row", "text", "tokens", "batch"}`` where ``batch`` holds the
    collated ``buckets``/``byte_ids``/``seq_len`` tensors (single row, B=1).
    """
    norm = normalize_unicode(text)
    tokens = tokenize(norm)
    buckets, byte_ids = token_features(tokens, model_cfg.num_buckets, model_cfg.max_bytes)
    row = {
        "id": 0,
        "dataset": "parity",
        "text": norm,
        "char_offset": 0,
        "tokens": [t.text for t in tokens],
        "token_starts": [t.start for t in tokens],
        "token_ends": [t.end for t in tokens],
        "buckets": buckets,
        "byte_ids": byte_ids,
        "span_starts": [],
        "span_ends": [],
        "span_labels": [],
        "tier_weight": 1.0,
    }
    batch = collate_fn(
        [row], model_cfg.l_max, model_cfg.max_bytes, {}, model_cfg.num_dataset_biases
    )
    return {"row": row, "text": norm, "tokens": tokens, "batch": batch}


def build_tau(calib: dict[str, Any]) -> tuple[Any, np.ndarray, np.ndarray]:
    """(temperature, tau_general, tau_polyabs) from a calib.json dict.

    Same construction as ``scripts/predict_golden200.py``: T from calib (or
    1.0), tau = 0.5 per class overridden by ``thresholds`` / ``thresholds_polyabs``.
    """
    temperature = calib.get("temperature", 1.0)
    tau = np.full(len(CLASS_TO_INDEX), 0.5, dtype=np.float32)
    tau_polyabs = tau.copy()
    for cls, value in calib.get("thresholds", {}).items():
        if cls in CLASS_TO_INDEX:
            tau[CLASS_TO_INDEX[cls]] = float(value)
    for cls, value in calib.get("thresholds_polyabs", {}).items():
        if cls in CLASS_TO_INDEX:
            tau_polyabs[CLASS_TO_INDEX[cls]] = float(value)
    return temperature, tau, tau_polyabs


def probs_from_np(logits: np.ndarray, temperature: Any) -> np.ndarray:
    """numpy mirror of :func:`chemmind.decoding.logits_to_probs`.

    Identical stable-sigmoid math (float32 divide by per-class temperature,
    float64 clip at +-88, float32 cast) so engine parity isolates the graph,
    not the probability layer.
    """
    arr = np.asarray(logits, dtype=np.float32)
    t = np.asarray(temperature, dtype=np.float32)
    if t.ndim == 0:  # scalar
        if t != np.float32(1.0):
            arr = arr / t
    else:  # per-class (C,)
        arr = arr / t
    clipped = np.clip(arr.astype(np.float64, copy=False), -88.0, 88.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def torch_forward(net: torch.nn.Module, batch: dict[str, Any], polyabs: bool):
    """PyTorch eval/float32/CPU forward -> (span_logits, span_mask, mention_logits) np."""
    b = int(batch["seq_len"].shape[0])
    mask = torch.ones(b, dtype=torch.bool) if polyabs else None
    with torch.no_grad():
        out = net(batch["buckets"], batch["byte_ids"], batch["seq_len"], None,
                  polyabs_mask=mask)
    return (
        out.span_logits.detach().float().cpu().numpy(),
        out.span_mask.cpu().numpy(),
        out.mention_logits.detach().float().cpu().numpy(),
    )


def ort_forward(sess: Any, batch: dict[str, Any], polyabs: bool):
    """ONNX Runtime forward -> (span_logits, span_mask, mention_logits) np.

    ``sess`` is an ``onnxruntime.InferenceSession`` over the exported graph
    (input names: buckets/byte_ids/seq_len/polyabs_mask).
    """
    b = int(batch["seq_len"].shape[0])
    feed = {
        "buckets": batch["buckets"].numpy(),
        "byte_ids": batch["byte_ids"].numpy(),
        "seq_len": batch["seq_len"].numpy(),
        "polyabs_mask": np.ones(b, dtype=bool) if polyabs else np.zeros(b, dtype=bool),
    }
    span_logits, span_mask, mention_logits = sess.run(None, feed)
    return span_logits, span_mask, mention_logits


def decode_preds(
    text: str,
    token_starts: list[int],
    token_ends: list[int],
    span_logits: np.ndarray,
    span_mask: np.ndarray,
    seq_len: np.ndarray,
    temperature: Any,
    tau: np.ndarray,
    l_max: int,
) -> list[dict[str, Any]]:
    """Canonical threshold-decode -> filtered, sorted token-index predictions.

    Tail of ``scripts/predict_golden200.py::_predict_record`` (out-of-range
    guard ``ent.end > n`` + solvent-stopword surface filter + sort), engine
    agnostic: works on numpy logits from either engine.
    """
    n = len(token_starts)
    if n == 0 or span_logits.size == 0:
        return []
    probs = probs_from_np(span_logits, temperature)
    entities = decode(probs, span_mask, seq_len, l_max, mode="threshold", thresholds=tau)
    preds: list[dict[str, Any]] = []
    for ent in entities[0]:
        if ent.end > n:
            continue
        surface = text[token_starts[ent.start] : token_ends[ent.end - 1]]
        if is_solvent_stopword(surface):
            continue
        preds.append({"start": int(ent.start), "end": int(ent.end), "label": ent.label})
    preds.sort(key=lambda p: (p["start"], p["end"], p["label"]))
    return preds


def compare_preds(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> list[str]:
    """Mismatch descriptions between two prediction lists (empty == identical)."""
    if len(a) != len(b):
        return [f"count {len(a)} vs {len(b)}: {a} != {b}"]
    diffs = []
    for x, y in zip(a, b):
        if (x["start"], x["end"], x["label"]) != (y["start"], y["end"], y["label"]):
            diffs.append(f"{x} vs {y}")
    return diffs