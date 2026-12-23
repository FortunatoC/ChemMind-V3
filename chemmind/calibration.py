"""Post-training calibration (spec §3 step 4): temperature ``T_c`` + per-class
thresholds ``tau_c`` on the validation set, saved atomically as ``calib.json``.

Search is coordinate ascent over fixed deterministic grids; ties resolve to the
first (smaller temperature / lower threshold) candidate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from chemmind.checkpoint import atomic_write_json
from chemmind.config import ModelConfig
from chemmind.decoding import decode_threshold
from chemmind.metrics import bce_nll, span_f1
from chemmind.taxonomy import CLASSES

T_GRID = np.geomspace(0.25, 4.0, 15)
TAU_GRID = np.arange(0.05, 0.951, 0.05)


def collect_val_arrays(
    model,
    model_cfg: ModelConfig,
    val_loader,
    device: str,
    max_examples: int | None = None,
) -> list[dict]:
    """Forward the val set once; keep per-batch probs/masks/lengths/golds.
    ``max_examples=None`` uses the FULL validation set: the T_c/tau_c grid
    search below is numpy-only over the collected arrays, so this costs a
    single model forward (cheap even for the whole val split)."""
    model.eval()
    batches: list[dict] = []
    seen = 0
    autocast_on = device == "cuda"
    with torch.no_grad():
        for batch in val_loader:
            if max_examples is not None and seen >= max_examples:
                break
            batch = {
                k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()
            }
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_on):
                out = model(batch["buckets"], batch["byte_ids"], batch["seq_len"], None)
            logits = out.span_logits.detach().float().cpu().numpy()
            batches.append(
                {
                    "logits": logits,
                    "span_mask": out.span_mask.cpu().numpy(),
                    "seq_len": batch["seq_len"].cpu().numpy(),
                    "targets": batch["span_targets"].cpu().numpy(),
                    "valid": batch["span_valid"].cpu().numpy(),
                    "class_mask": batch["class_mask"].cpu().numpy(),
                    "golds": batch["gold_triples"],
                }
            )
            seen += len(batch["gold_triples"])
    return batches


def _macro_at(
    batches: list[dict], temperature, tau: np.ndarray, l_max: int
) -> tuple[float, dict]:
    # ``temperature`` is a scalar float or a per-class (C,) array; both broadcast
    # over the class dim of ``logits`` (B, K, C).
    t = np.asarray(temperature, dtype=np.float32)
    predictions: list[frozenset] = []
    golds: list[frozenset] = []
    class_masks: list = []
    for item in batches:
        # Clip before exp(): at small T, |logits/T| can exceed ~88 and overflow
        # float32. sigmoid is 0/1 to within ~1e-21 beyond +-50, so clipping is exact.
        x = np.clip(item["logits"] / t, np.float32(-50.0), np.float32(50.0))
        probs = 1.0 / (1.0 + np.exp(-x))
        per_example = decode_threshold(
            probs.astype(np.float32), item["span_mask"], item["seq_len"], l_max, tau
        )
        # decode_threshold returns one entity list per example; keep example
        # order aligned with golds for span_f1's zip.
        predictions.extend(
            frozenset((e.start, e.end, e.label) for e in ents) for ents in per_example
        )
        golds.extend(item["golds"])
        class_masks.extend(item["class_mask"])  # (C,) per example
    result = span_f1(predictions, golds, class_masks)
    return result["macro_f1"], result


def calibrate(
    model,
    model_cfg: ModelConfig,
    val_loader,
    device: str,
    max_examples: int | None = None,
    t_grid: np.ndarray = T_GRID,
    tau_grid: np.ndarray = TAU_GRID,
) -> dict:
    """Return ``{"temperature", "thresholds", "metrics"}`` (JSON-safe).

    ``temperature`` is a per-class vector ``T_c`` (list of ``len(CLASSES)`` floats):
    each class's temperature is optimized independently on the rows with
    ``class_mask[:, c] == 1`` (span_f1 restricts each class's F1 to its supervised
    rows). Coordinate ascent over fixed grids; ties -> first (smaller T / lower tau).
    """
    batches = collect_val_arrays(model, model_cfg, val_loader, device, max_examples)
    if not batches:
        raise ValueError("empty validation set: nothing to calibrate on")
    l_max = model_cfg.l_max

    # Per-class (T_c, tau_c) coordinate ascent on macro_f1, classes in CLASSES
    # order. decode_threshold's token occupancy is GLOBAL (one ``occ`` array
    # shared across classes, resolved in CLASSES order), so class c's T/tau also
    # affect the F1 of later classes through the tokens they occupy. Optimizing
    # each class against the joint macro_f1 (not just its own F1) avoids greedily
    # stealing tokens from later classes. span_f1 computes each class's F1 only
    # over rows with class_mask[:, c] == 1. Ties resolve to the first (smaller T
    # / lower tau) candidate.
    T_vec = np.ones(len(CLASSES), dtype=np.float32)
    tau = np.full(len(CLASSES), 0.5, dtype=np.float32)
    for c in range(len(CLASSES)):
        best_t, best_tau, best_macro = float(T_vec[c]), float(tau[c]), -1.0
        for t in t_grid:
            for candidate in tau_grid:
                probe_t = T_vec.copy()
                probe_t[c] = t
                probe_tau = tau.copy()
                probe_tau[c] = candidate
                macro, _ = _macro_at(batches, probe_t, probe_tau, l_max)
                if macro > best_macro:
                    best_macro = macro
                    best_t = float(t)
                    best_tau = float(candidate)
        T_vec[c] = best_t
        tau[c] = best_tau

    final_macro, final_result = _macro_at(batches, T_vec, tau, l_max)
    # NLL at the per-class calibrated temperature (probs = sigmoid(logits / T_c)).
    nll_num = nll_den = 0.0
    for item in batches:
        nll = bce_nll(
            item["logits"] / T_vec, item["targets"], item["valid"],
            class_mask=item["class_mask"],
        )
        n = int(item["valid"].sum())
        nll_num += nll * n
        nll_den += n
    calib_nll = nll_num / nll_den if nll_den else 0.0
    return {
        "temperature": [float(x) for x in T_vec],
        "thresholds": {cls: float(tau[i]) for i, cls in enumerate(CLASSES)},
        "metrics": {
            "macro_f1": final_macro,
            "nll": calib_nll,
            "per_class": final_result["per_class"],
            "calibrated": True,
        },
    }


def write_calibration(calib: dict, path: str | Path) -> Path:
    return atomic_write_json(calib, path)