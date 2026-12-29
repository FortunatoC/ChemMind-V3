"""Post-training calibration (spec §3 step 4): temperature ``T_c`` + per-class
thresholds ``tau_c`` on the validation set, saved atomically as ``calib.json``.

Two decoupled stages over fixed deterministic grids (ties resolve to the first:
smaller temperature / lower threshold):

1. ``T_c`` minimizes each class's BCE NLL on the rows where it is supervised
   (temperature scaling is class-separable: ``T_c`` enters only its class term).
2. ``tau_c`` maximizes each class's span F1 on its own supervised rows, with
   per-class token occupancy in the decoder (no cross-class token stealing).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from chemmind.checkpoint import atomic_write_json
from chemmind.config import ModelConfig
from chemmind.decoding import decode_threshold
from chemmind.metrics import bce_nll, fbeta_score, span_f1
from chemmind.taxonomy import CLASSES

T_GRID = np.geomspace(0.25, 4.0, 15)
TAU_GRID = np.arange(0.05, 0.951, 0.05)

# Rare-class guard (s9 + V3.7 fix): on small val samples the F1-optimal tau can
# be an extreme that zeroes recall (s8: tau_ORGANIC=0.80 chosen from 44 val
# spans, test ORGANIC recall collapsed to 0.11). For classes with fewer than
# RARE_CLASS_MIN_POSITIVES val gold spans: cap tau at RARE_TAU_CAP, then keep
# only candidates satisfying ALL of (V3.7: the recall floor ALONE once pinned
# tau=0.20 with val precision 0.071 / F1 0.1117 over tau=0.65 with precision
# 0.200 / F1 0.1493 — a catastrophic-precision collapse):
#   - val recall    >= RARE_RECALL_FLOOR    (the original s8 guard),
#   - val precision >= RARE_MIN_PRECISION   (no precision collapse),
#   - val F-beta    >= best - RARE_F1_TOLERANCE (the floor may not sacrifice
#     more than this much F1 vs the best capped candidate).
# If NO capped candidate satisfies all three, fall back to the best F1 under
# the cap (the guard never does worse than plain F1 argmax).
#
# Val-conditioned fallback extension (V3.10): when that fallback fires, ALSO
# score tau in (RARE_TAU_CAP, RARE_TAU_EXT] and accept a tau above the cap ONLY
# if the GLOBAL POOLED val macro F1 strictly improves vs the capped choice
# (_choose_val_conditioned_tau). Rescues rare classes whose best under-cap tau
# is an extreme (e.g. tau_ORGANIC=0.35) that collapses routing precision, while
# never accepting a change the val macro F1 rejects.
RARE_CLASS_MIN_POSITIVES = 100
RARE_TAU_CAP = 0.65
RARE_TAU_EXT = 0.80
RARE_RECALL_FLOOR = 0.25
RARE_MIN_PRECISION = 0.10
RARE_F1_TOLERANCE = 0.02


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
                out = model(batch["buckets"], batch["byte_ids"], batch["seq_len"], None,
                            polyabs_mask=batch.get("polyabs_mask"))
            logits = out.span_logits.detach().float().cpu().numpy()
            ds = batch.get("dataset_id")
            if ds is None:
                ds_ids = np.zeros(len(batch["gold_triples"]), dtype=np.int64)
            else:
                ds_ids = ds.cpu().numpy()
            batches.append(
                {
                    "logits": logits,
                    "span_mask": out.span_mask.cpu().numpy(),
                    "seq_len": batch["seq_len"].cpu().numpy(),
                    "targets": batch["span_targets"].cpu().numpy(),
                    "valid": batch["span_valid"].cpu().numpy(),
                    "class_mask": batch["class_mask"].cpu().numpy(),
                    "dataset_id": ds_ids,
                    "golds": batch["gold_triples"],
                }
            )
            seen += len(batch["gold_triples"])
    return batches


def _decode_all(
    batches: list[dict], temperature, tau: np.ndarray, l_max: int
) -> tuple[list[frozenset], list[frozenset], list, list[int]]:
    """Decode every val example once at per-class temperature/thresholds.

    Returns ``(predictions, golds, class_masks, dataset_ids)`` aligned by
    example. ``temperature`` is a scalar float or a per-class (C,) array; both
    broadcast over the class dim of ``logits`` (B, K, C). decode_threshold uses
    PER-CLASS token occupancy, so each class's decoded spans depend only on its
    own (T_c, tau_c) -- classes never block one another.
    """
    t = np.asarray(temperature, dtype=np.float32)
    predictions: list[frozenset] = []
    golds: list[frozenset] = []
    class_masks: list = []
    dataset_ids: list[int] = []
    for item in batches:
        # Clip before exp(): at small T, |logits/T| can exceed ~88 and overflow
        # float32. sigmoid is 0/1 to within ~1e-21 beyond +-50, so clipping does
        # not change any prob >= tau comparison.
        x = np.clip(item["logits"] / t, np.float32(-50.0), np.float32(50.0))
        probs = (1.0 / (1.0 + np.exp(-x))).astype(np.float32)
        per_example = decode_threshold(
            probs, item["span_mask"], item["seq_len"], l_max, tau
        )
        # decode_threshold returns one entity list per example; keep example
        # order aligned with golds for span_f1's zip.
        predictions.extend(
            frozenset((e.start, e.end, e.label) for e in ents) for ents in per_example
        )
        golds.extend(item["golds"])
        class_masks.extend(item["class_mask"])  # (C,) per example
        ds = item.get("dataset_id")
        if ds is None:
            dataset_ids.extend([0] * len(item["golds"]))
        else:
            dataset_ids.extend(int(x) for x in ds)
    return predictions, golds, class_masks, dataset_ids


def _result_at(
    batches: list[dict], temperature, tau: np.ndarray, l_max: int
) -> dict:
    """Decode + span_f1 at per-class temperature/thresholds; returns the full
    span_f1 result (``per_class`` + ``macro_f1``)."""
    predictions, golds, class_masks, _ = _decode_all(batches, temperature, tau, l_max)
    return span_f1(predictions, golds, class_masks)


def _result_at_by_dataset(
    batches: list[dict], temperature, tau: np.ndarray, l_max: int
) -> tuple[dict, dict[int, dict]]:
    """Decode once and return ``(overall, {dataset_id: span_f1_result})``.

    Used by ``--balance-datasets`` so each val dataset contributes equally to
    the tau objective instead of being weighted by its row count.
    """
    predictions, golds, class_masks, dataset_ids = _decode_all(
        batches, temperature, tau, l_max
    )
    overall = span_f1(predictions, golds, class_masks)
    groups: dict[int, list[int]] = {}
    for i, ds in enumerate(dataset_ids):
        groups.setdefault(ds, []).append(i)
    by_dataset = {
        ds: span_f1(
            [predictions[i] for i in idxs],
            [golds[i] for i in idxs],
            [class_masks[i] for i in idxs],
        )
        for ds, idxs in groups.items()
    }
    return overall, by_dataset


def _supervised_datasets(batches: list[dict], c: int) -> list[int]:
    """Dataset ids that supervise class ``c`` (``class_mask[:, c] == 1``) on at
    least one val example. Datasets without supervision on ``c`` are excluded
    from the balanced mean (they have no gold for the class)."""
    datasets: set[int] = set()
    for item in batches:
        supervised = item["class_mask"][:, c] > 0.5
        ds = item.get("dataset_id")
        if ds is None:
            if bool(supervised.any()):
                datasets.add(0)
            continue
        for i in np.nonzero(supervised)[0]:
            datasets.add(int(ds[i]))
    return sorted(datasets)


def _filter_batches(batches: list[dict], ds_subset: set[int], keep: bool) -> list[dict]:
    """Subset val batches to rows whose ``dataset_id`` is in ``ds_subset``
    (``keep=True``) or outside it (``keep=False``).

    Used for schema-specific tau: general rows vs polyabs rows. Arrays are
    sliced on axis 0 (every per-example array leads with B); ``golds`` (the
    per-example frozenset list) is filtered in parallel. Rows with no dataset_id
    cannot be assigned to a schema and are dropped.
    """
    out: list[dict] = []
    subset = list(ds_subset)
    for item in batches:
        ds = item.get("dataset_id")
        if ds is None or len(ds) == 0:
            continue
        mask = np.isin(np.asarray(ds), subset)
        if not keep:
            mask = ~mask
        if bool(mask.all()):
            out.append(item)
            continue
        if not bool(mask.any()):
            continue
        new_item: dict = {}
        for k, v in item.items():
            if k == "golds":
                new_item[k] = [g for g, m in zip(v, mask) if m]
            elif isinstance(v, np.ndarray):
                new_item[k] = v[mask]
            else:
                new_item[k] = v
        out.append(new_item)
    return out


def _class_nll_at(batches: list[dict], temperature, c: int) -> float:
    """Mean BCE NLL of class ``c`` over the valid spans of the rows where it is
    supervised (``class_mask[:, c] == 1``), at temperature ``temperature[c]``.

    Temperature scaling is class-separable: ``T_c`` enters only this class's
    term, so each class's temperature is optimized independently and the
    calibrated NLL cannot end up worse than the T=1 baseline.
    """
    t_c = np.float32(np.asarray(temperature, dtype=np.float32)[c])
    num = den = 0.0
    for item in batches:
        x = np.clip(item["logits"][:, :, c] / t_c, np.float32(-50.0), np.float32(50.0))
        p = np.clip(1.0 / (1.0 + np.exp(-x)), 1e-7, 1.0 - 1e-7)
        target_c = item["targets"][:, :, c]
        bce = -(target_c * np.log(p) + (1.0 - target_c) * np.log(1.0 - p))
        supervised = item["class_mask"][:, c] > 0.5  # (B,)
        m = item["valid"] & supervised[:, None]  # (B, K)
        num += float((bce * m).sum())
        den += int(m.sum())
    return num / den if den else 0.0


def _class_val_positives(batches: list[dict], c: int) -> int:
    """Gold span count of class ``c`` over the rows where it is supervised —
    the same population span_f1 scores (mask-0 examples are skipped)."""
    cls = CLASSES[c]
    n = 0
    for item in batches:
        supervised = item["class_mask"][:, c] > 0.5
        for i, gold in enumerate(item["golds"]):
            if not bool(supervised[i]):
                continue
            n += sum(1 for (_s, _e, lbl) in gold if lbl == cls)
    return n


def _rare_feasible(
    scored: list[tuple[float, float, float, float]],
) -> list[tuple[float, float, float, float]]:
    """Capped candidates meeting ALL rare-guard floors (recall, precision, F1
    tolerance vs the best). Shared by the guard and the fallback detector so the
    two can never drift apart."""
    best = max(s[1] for s in scored)
    return [
        s for s in scored
        if s[2] >= RARE_RECALL_FLOOR
        and s[3] >= RARE_MIN_PRECISION
        and s[1] >= best - RARE_F1_TOLERANCE
    ]


def _score_candidates(
    batches: list[dict],
    temperature,
    c: int,
    candidates,
    tau_base: np.ndarray,
    l_max: int,
    f_beta: float,
    balance_datasets: bool,
) -> list[tuple[float, float, float, float]]:
    """Score each tau candidate for class ``c`` -> ``(tau, f_beta, recall,
    precision)``; with ``balance_datasets`` the score is the unweighted mean of
    the per-dataset F-beta over the supervising datasets."""
    cls = CLASSES[c]
    supervised_datasets = _supervised_datasets(batches, c) if balance_datasets else []
    scored: list[tuple[float, float, float, float]] = []
    for candidate in candidates:
        probe = tau_base.copy()
        probe[c] = candidate
        if balance_datasets:
            overall, by_dataset = _result_at_by_dataset(
                batches, temperature, probe, l_max
            )
            per_dataset_scores = []
            for ds in supervised_datasets:
                pc = by_dataset[ds]["per_class"][cls]
                per_dataset_scores.append(
                    pc["f1"]
                    if f_beta == 1.0
                    else fbeta_score(pc["precision"], pc["recall"], f_beta)
                )
            score = (
                float(np.mean(per_dataset_scores)) if per_dataset_scores else 0.0
            )
            pc = overall["per_class"][cls]
            recall = pc["recall"]
            precision = pc["precision"]
        else:
            pc = _result_at(batches, temperature, probe, l_max)["per_class"][cls]
            # beta=1 scores the canonical F1 field (identical to fbeta(P,R,1));
            # other betas recompute F-beta from the per-class precision/recall.
            score = (
                pc["f1"]
                if f_beta == 1.0
                else fbeta_score(pc["precision"], pc["recall"], f_beta)
            )
            recall = pc["recall"]
            precision = pc["precision"]
        scored.append((float(candidate), score, recall, precision))
    return scored


def _apply_rare_guard(
    scored: list[tuple[float, float, float, float]],
    rare: bool,
) -> list[tuple[float, float, float, float]]:
    """Filter rare-class tau candidates; entries are ``(tau, f_beta, recall,
    precision)``.

    When ``rare``, keep candidates with val recall >= RARE_RECALL_FLOOR AND
    val precision >= RARE_MIN_PRECISION AND f_beta >= best_f_beta -
    RARE_F1_TOLERANCE. If none qualifies, return the unfiltered list (best F1
    under the tau cap). Non-rare classes pass through untouched. Pure function:
    unit-testable with synthetic sweep numbers (no batches needed).
    """
    if not rare or not scored:
        return scored
    feasible = _rare_feasible(scored)
    return feasible if feasible else scored


def _best_tau_for_class(
    batches: list[dict],
    temperature,
    c: int,
    tau_grid: np.ndarray,
    l_max: int,
    tau_base: np.ndarray,
    f_beta: float = 1.0,
    balance_datasets: bool = False,
    return_detail: bool = False,
):
    """tau_c maximizing class-c span F-beta on val (F1 when ``f_beta=1``;
    T_c fixed, per-class occupancy => no cross-class interference), with the
    rare-class guard documented at RARE_CLASS_MIN_POSITIVES. Ties resolve to
    the lower tau: the grid is ascending and ``max`` keeps the first maximum.

    With ``balance_datasets=True`` the objective is the unweighted mean of the
    per-dataset F-beta over the val datasets that supervise class ``c`` (e.g.
    ORGANIC = mean of polymerabstracts and biomaterials val), so large datasets
    cannot dominate the threshold choice.

    ``return_detail=True`` returns ``{"tau", "rare", "fell_back", "ext"}``:
    ``fell_back`` is True when a rare class's guard found no feasible capped
    candidate, and ``ext`` scores tau in ``(RARE_TAU_CAP, RARE_TAU_EXT]`` — the
    val-conditioned fallback search space (empty unless ``fell_back``).
    """
    rare = _class_val_positives(batches, c) < RARE_CLASS_MIN_POSITIVES
    # +1e-9: the cap IS a grid point, but np.arange(0.05, 0.951, 0.05) stores
    # it as 0.6500000000000001 (float accumulation) — a bare <= would drop the
    # cap point itself and the guard would never see tau=0.65.
    candidates = [t for t in tau_grid
                  if not rare or float(t) <= RARE_TAU_CAP + 1e-9]
    if not candidates:  # custom grid entirely above the cap: fall back to it
        candidates = list(tau_grid)
    scored = _score_candidates(
        batches, temperature, c, candidates, tau_base, l_max, f_beta,
        balance_datasets,
    )
    guarded = _apply_rare_guard(scored, rare)
    best_tau = max(guarded, key=lambda s: s[1])[0]
    if not return_detail:
        return best_tau
    fell_back = bool(rare and scored and not _rare_feasible(scored))
    ext: list[tuple[float, float, float, float]] = []
    if fell_back:
        ext_candidates = [t for t in tau_grid
                          if RARE_TAU_CAP + 1e-9 < float(t) <= RARE_TAU_EXT + 1e-9]
        if ext_candidates:
            ext = _score_candidates(
                batches, temperature, c, ext_candidates, tau_base, l_max,
                f_beta, balance_datasets,
            )
    return {"tau": float(best_tau), "rare": bool(rare),
            "fell_back": fell_back, "ext": ext}


def _choose_val_conditioned_tau(
    tau: np.ndarray,
    tau_polyabs: np.ndarray | None,
    gen_detail: list[dict],
    poly_detail: list[dict] | None,
    capped_result: dict,
    final_result_fn,
) -> tuple[np.ndarray, np.ndarray | None, bool, dict, dict]:
    """Val-conditioned rare-class tau fallback (V3.10).

    For every rare class whose guard FELL BACK (no capped candidate met the
    floors), the search extends to ``(RARE_TAU_CAP, RARE_TAU_EXT]`` and the
    best-F-beta tau there is proposed. The proposal is accepted ONLY if the
    global POOLED val macro F1 strictly improves vs the capped choice; otherwise
    the capped selection is kept (the guard never does worse than plain F1
    argmax). ``final_result_fn(tau_g, tau_p)`` returns the span_f1 result dict
    (with ``macro_f1``) for a candidate selection. Returns
    ``(tau, tau_polyabs, applied, ext_map, final_result)``.
    """
    opts: list[tuple[bool, int, float]] = []
    for details, use_poly in ((gen_detail, False), (poly_detail, True)):
        if not details:
            continue
        for c, d in enumerate(details):
            if d.get("fell_back") and d.get("ext"):
                opts.append((use_poly, c, max(d["ext"], key=lambda s: s[1])[0]))
    if not opts:
        return tau, tau_polyabs, False, {}, capped_result
    tau_e = tau.copy()
    tau_pe = tau_polyabs.copy() if tau_polyabs is not None else None
    ext_map: dict[str, float] = {}
    for use_poly, c, t_ext in opts:
        (tau_pe if use_poly else tau_e)[c] = float(t_ext)
        ext_map[f"{'polyabs' if use_poly else 'gen'}.{CLASSES[c]}"] = float(t_ext)
    ext_result = final_result_fn(tau_e, tau_pe)
    if ext_result["macro_f1"] > capped_result["macro_f1"]:  # strictly better
        return tau_e, tau_pe, True, ext_map, ext_result
    return tau, tau_polyabs, False, {}, capped_result


def calibrate(
    model,
    model_cfg: ModelConfig,
    val_loader,
    device: str,
    max_examples: int | None = None,
    t_grid: np.ndarray = T_GRID,
    tau_grid: np.ndarray = TAU_GRID,
    f_beta: float = 1.0,
    balance_datasets: bool = False,
    polyabs_dataset_ids: set[int] | None = None,
) -> dict:
    """Return ``{"temperature", "thresholds", "metrics"}`` (JSON-safe).

    Two decoupled stages over fixed grids (ties -> first: smaller T / lower tau):

    1. **T_c on NLL** -- each class's temperature minimizes that class's BCE NLL
       over the rows with ``class_mask[:, c] == 1``. Temperature scaling is
       class-separable and T=1.0 is a grid candidate, so the calibrated NLL does
       not rise above the uncalibrated baseline.
    2. **tau_c on F-beta** -- with T_c fixed and per-class occupancy in
       decode_threshold, each class's threshold maximizes that class's F-beta
       (F1 when ``f_beta=1``) on its own supervised rows, independently (no
       cross-class token stealing). Rare classes (< RARE_CLASS_MIN_POSITIVES
       val gold spans) go through the tau cap + recall-floor guard in
       _best_tau_for_class.

    ``temperature`` is a per-class vector (list of ``len(CLASSES)`` floats).
    """
    batches = collect_val_arrays(model, model_cfg, val_loader, device, max_examples)
    if not batches:
        raise ValueError("empty validation set: nothing to calibrate on")
    l_max = model_cfg.l_max
    num_classes = len(CLASSES)

    # Stage 1: per-class T_c minimizing per-class NLL (class-separable).
    T_vec = np.ones(num_classes, dtype=np.float32)
    for c in range(num_classes):
        best_t, best_nll = 1.0, float("inf")
        for t in t_grid:
            probe = T_vec.copy()
            probe[c] = t
            nll_c = _class_nll_at(batches, probe, c)
            if nll_c < best_nll:
                best_nll = nll_c
                best_t = float(t)
        T_vec[c] = best_t

    # Schema split: general rows (non-polyabs) vs polyabs rows. tau is fitted
    # PER SCHEMA so tau_ORGANIC_general (biomaterials/...) and
    # tau_ORGANIC_polyabs (polymerabstracts) never compete for the same value.
    # T_c stays pooled (temperature is a global, class-separable probability
    # calibration; the user asked for tau separation, not T separation).
    if polyabs_dataset_ids:
        gen_batches = _filter_batches(batches, polyabs_dataset_ids, keep=False)
        if not gen_batches:  # no general val rows: fall back to the full val set
            gen_batches = batches
        poly_batches = _filter_batches(batches, polyabs_dataset_ids, keep=True)
    else:
        gen_batches, poly_batches = batches, None

    def _fit_tau(bs: list[dict]) -> tuple[np.ndarray, list[dict]]:
        t = np.full(num_classes, 0.5, dtype=np.float32)
        details: list[dict] = []
        for c in range(num_classes):
            d = _best_tau_for_class(
                bs, T_vec, c, tau_grid, l_max, t, f_beta,
                balance_datasets=balance_datasets, return_detail=True,
            )
            t[c] = d["tau"]
            details.append(d)
        return t, details

    # Stage 2: per-class tau_c maximizing per-class F1 (T_c fixed; per-class
    # occupancy => class c's F1 depends only on tau_c). Rare classes go through
    # the guard in _best_tau_for_class (tau cap + val-recall floor).
    tau, gen_detail = _fit_tau(gen_batches)
    tau_polyabs, poly_detail = _fit_tau(poly_batches) if poly_batches else (None, None)

    # Schema-aware final metrics: general rows decoded at tau, polyabs rows at
    # tau_polyabs (deployment-accurate summary).
    def _final_result(tau_g: np.ndarray, tau_p: np.ndarray | None) -> dict:
        if tau_p is not None:
            pred_g, gold_g, cm_g, _ = _decode_all(gen_batches, T_vec, tau_g, l_max)
            pred_p, gold_p, cm_p, _ = _decode_all(poly_batches, T_vec, tau_p, l_max)
            return span_f1(pred_g + pred_p, gold_g + gold_p, cm_g + cm_p)
        return _result_at(batches, T_vec, tau_g, l_max)

    capped_result = _final_result(tau, tau_polyabs)
    # Val-conditioned rare-class fallback: accept a tau above RARE_TAU_CAP only
    # if the GLOBAL POOLED val macro F1 strictly improves (else keep capped).
    tau_use, tau_poly_use, ext_applied, ext_map, final_result = (
        _choose_val_conditioned_tau(
            tau, tau_polyabs, gen_detail, poly_detail,
            capped_result, _final_result,
        )
    )
    per_class = final_result["per_class"]
    # Per-class F-beta at the selected tau (beta=1 reproduces f1 exactly); this
    # is the same objective the tau grid optimised when f_beta != 1.
    for _cls, _pc in per_class.items():
        _pc["fbeta"] = fbeta_score(_pc["precision"], _pc["recall"], f_beta)
    macro_fbeta = float(np.mean([_pc["fbeta"] for _pc in per_class.values()]))

    # Weighted NLL at the calibrated T_c and at the T=1 baseline (raw logits);
    # the baseline matches trainer._validate's NLL for a direct comparison.
    def _weighted_nll(scale):
        num = den = 0.0
        for item in batches:
            logits = item["logits"] if scale is None else item["logits"] / scale
            nll = bce_nll(
                logits, item["targets"], item["valid"], class_mask=item["class_mask"]
            )
            n = int(item["valid"].sum())
            num += nll * n
            den += n
        return num / den if den else 0.0

    result = {
        "temperature": [float(x) for x in T_vec],
        "thresholds": {cls: float(tau_use[i]) for i, cls in enumerate(CLASSES)},
        "metrics": {
            "macro_f1": final_result["macro_f1"],
            "macro_fbeta": macro_fbeta,
            "f_beta": float(f_beta),
            "nll": _weighted_nll(T_vec),
            "nll_uncalibrated": _weighted_nll(None),
            "per_class": per_class,
            "calibrated": True,
            "balance_datasets": bool(balance_datasets),
            "rare_ext_applied": ext_applied,
            "rare_ext": ext_map,
        },
    }
    if tau_poly_use is not None:
        # Schema-specific thresholds for polyabs rows (polymerabstracts +
        # polydb-organic); decoding picks these over ``thresholds`` for polyabs.
        result["thresholds_polyabs"] = {
            cls: float(tau_poly_use[i]) for i, cls in enumerate(CLASSES)
        }
    return result


def write_calibration(calib: dict, path: str | Path) -> Path:
    return atomic_write_json(calib, path)