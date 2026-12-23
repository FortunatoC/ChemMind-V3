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

T_GRID = np.geomspace(0.5, 4.0, 15)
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
    batches: list[dict], temperature: float, tau: np.ndarray, l_max: int
) -> tuple[float, dict]:
    predictions: list[frozenset] = []
    golds: list[frozenset] = []
    class_masks: list = []
    for item in batches:
        probs = 1.0 / (1.0 + np.exp(-item["logits"] / np.float32(temperature)))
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
    """Return ``{"temperature", "thresholds", "metrics"}`` (JSON-safe)."""
    batches = collect_val_arrays(model, model_cfg, val_loader, device, max_examples)
    if not batches:
        raise ValueError("empty validation set: nothing to calibrate on")
    l_max = model_cfg.l_max

    # Stage 1: temperature at baseline tau = 0.5 (ties -> smaller T).
    baseline_tau = np.full(len(CLASSES), 0.5, dtype=np.float32)
    best_t = float(t_grid[0])
    best_macro = float("-inf")
    for t in t_grid:
        macro, _ = _macro_at(batches, float(t), baseline_tau, l_max)
        if macro > best_macro:
            best_macro = macro
            best_t = float(t)

    # Stage 2: per-class tau coordinate ascent at the chosen temperature
    # (ties -> lower threshold).
    tau = baseline_tau.copy()
    for c, cls in enumerate(CLASSES):
        best_c_tau = float(tau[c])
        best_c_f1 = -1.0
        for candidate in tau_grid:
            probe = tau.copy()
            probe[c] = candidate
            _, result = _macro_at(batches, best_t, probe, l_max)
            f1 = result["per_class"][cls]["f1"]
            if f1 > best_c_f1:
                best_c_f1 = f1
                best_c_tau = float(candidate)
        tau[c] = best_c_tau

    final_macro, final_result = _macro_at(batches, best_t, tau, l_max)
    # NLL at the calibrated temperature (probs = sigmoid(logits / T)).
    nll_num = nll_den = 0.0
    for item in batches:
        nll = bce_nll(
            item["logits"] / np.float32(best_t), item["targets"], item["valid"],
            class_mask=item["class_mask"],
        )
        n = int(item["valid"].sum())
        nll_num += nll * n
        nll_den += n
    calib_nll = nll_num / nll_den if nll_den else 0.0
    return {
        "temperature": best_t,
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