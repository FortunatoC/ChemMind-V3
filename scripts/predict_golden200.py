"""Predict ChemMind entities over the Pareto golden sample (reproducible golden-200).

Runs a trained run's ``best_val.pt`` (or a packaged release ``model.pt``) with
its ``calib.json`` over ``data/benchmarks/pareto_golden_200.jsonl`` using the
**canonical decode** (``decode`` in ``threshold`` mode = ``decode_threshold`` +
per-class ``tau`` from calib, ``l_max`` from the model config) and emits
eval-ready predictions for ``scripts/eval_external_preds.py``::

    {"id": <golden id>, "predictions": [{"start": tok, "end": tok, "label": CLASS}]}

``start``/``end`` are TOKEN indices into the golden record's ``tokens`` array
(end exclusive); ``label`` is one of ORGANIC/INORGANIC/POLYMER/CHEM_OR_MAT.
ChemMind's ``tokenize`` on each golden ``text`` reproduces the golden ``tokens``
(verified 200/200 in the Pareto protocol), so token indices align 1:1 with the
scorer's expectation. Mentionness pruning is OFF (``epsilon=0``: eval/predict
parity — the MentionnessHead stays an auxiliary training loss).

This is the internal-pipeline golden-200 path (NOT ``run_external_pareto.py``,
which is for external models only). Score the output with::

    uv run --no-sync python scripts/eval_external_preds.py \
        --preds reports/preds_<tag>_golden200.jsonl --name "<tag>" \
        --source external --out reports/pareto_external_<tag>_golden200.json

Usage:
    # from a training run (best_val.pt + calib.json):
    uv run --no-sync python scripts/predict_golden200.py \
        --run runs/<ts>_full --out reports/preds_v340_golden200.jsonl
    # or from a packaged release:
    uv run --no-sync python scripts/predict_golden200.py \
        --model artifacts/releases/current/model.pt \
        --calib artifacts/releases/current/calib.json \
        --out reports/preds_<tag>_golden200.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chemmind.checkpoint import read_json
from chemmind.cli.common import bootstrap, latest_run_dir
from chemmind.cli.predict import load_model_and_config
from chemmind.decoding import decode, logits_to_probs
from chemmind.text import (
    is_solvent_stopword,
    normalize_unicode,
    token_features,
    tokenize,
)
from chemmind.taxonomy import CLASS_TO_INDEX, POLYABS_DATASETS
from chemmind.training.data import collate_fn

GOLDEN_DEFAULT = REPO / "data" / "benchmarks" / "pareto_golden_200.jsonl"


def _predict_record(rec: dict, model, model_cfg, device, temperature, tau,
                    polyabs: bool = False) -> list[dict]:
    """Canonical-decode one golden record -> token-index predictions.

    V3.5: when the record comes from a polyabs dataset (``polymerabstracts`` /
    ``polydb-organic``) and the model has a PolyabsAdapter, route the row through
    the adapter, mirroring the deployment routing in ``eval_holdout_test.py``.
    """
    import torch

    text = normalize_unicode(rec["text"])
    tokens = tokenize(text)
    if not tokens:
        return []
    buckets, byte_ids = token_features(tokens, model_cfg.num_buckets, model_cfg.max_bytes)
    row = {
        "id": rec["id"],
        "dataset": rec.get("dataset", "golden"),
        "text": text,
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
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    model.eval()
    polyabs_mask = None
    if polyabs and getattr(model, "polyabs_head", None) is not None:
        polyabs_mask = torch.ones(1, dtype=torch.bool, device=device)
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model(batch["buckets"], batch["byte_ids"], batch["seq_len"], None,
                        polyabs_mask=polyabs_mask)
    probs = logits_to_probs(out.span_logits, temperature)
    span_mask = out.span_mask.cpu().numpy()
    seq_len = batch["seq_len"].cpu().numpy()
    entities = decode(
        probs, span_mask, seq_len, model_cfg.l_max, mode="threshold", thresholds=tau
    )
    n = len(row["tokens"])
    preds: list[dict] = []
    for ent in entities[0]:
        if ent.end > n:  # out-of-range guard (fragment spans beyond the sequence)
            continue
        surface = text[row["token_starts"][ent.start] : row["token_ends"][ent.end - 1]]
        if is_solvent_stopword(surface):
            continue
        preds.append({"start": int(ent.start), "end": int(ent.end), "label": ent.label})
    preds.sort(key=lambda p: (p["start"], p["end"], p["label"]))
    return preds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="predict_golden200")
    parser.add_argument("--run", type=Path, default=None,
                        help="run dir with best_val.pt (+ calib.json); default: latest")
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--model", type=Path, default=None,
                        help="explicit model.pt / checkpoint (overrides --run)")
    parser.add_argument("--calib", type=Path, default=None,
                        help="calib.json (default: <run>/calib.json; none -> T=1.0, tau=0.5)")
    parser.add_argument("--golden", default=str(GOLDEN_DEFAULT),
                        help="golden sample JSONL (default: pareto_golden_200.jsonl)")
    parser.add_argument("--out", type=Path, required=True, help="predictions JSONL output")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args(argv)

    bootstrap()
    import torch

    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model_path, calib_path = args.model, args.calib
    if model_path is None:
        run_dir = args.run
        if run_dir is None:
            run_dir = latest_run_dir(args.run_root, "best_val.pt")
        if run_dir is None:
            raise SystemExit("error: no --run/--model and no run with best_val.pt "
                             f"under {args.run_root}")
        model_path = run_dir / "best_val.pt"
        if calib_path is None:
            calib_path = run_dir / "calib.json"
    if not model_path.exists():
        raise SystemExit(f"error: no model at {model_path}")

    model, state = load_model_and_config(model_path)
    model_cfg = model.config
    model.load_state_dict(state)
    model.to(device)

    temperature = 1.0
    tau = np.full(len(CLASS_TO_INDEX), 0.5, dtype=np.float32)
    tau_polyabs = tau.copy()
    if calib_path is not None and Path(calib_path).exists():
        calib = read_json(Path(calib_path))
        temperature = calib.get("temperature", 1.0)
        for cls, value in calib.get("thresholds", {}).items():
            if cls in CLASS_TO_INDEX:
                tau[CLASS_TO_INDEX[cls]] = float(value)
        tau_polyabs = tau.copy()
        for cls, value in calib.get("thresholds_polyabs", {}).items():
            if cls in CLASS_TO_INDEX:
                tau_polyabs[CLASS_TO_INDEX[cls]] = float(value)
    else:
        print(f"[warn] no calib at {calib_path}; using T=1.0, tau=0.5", file=sys.stderr)

    golden = [json.loads(line)
              for line in Path(args.golden).read_text(encoding="utf-8").splitlines()
              if line.strip()]
    if not golden:
        raise SystemExit(f"error: no records in {args.golden}")

    n_spans = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for rec in golden:
            is_polyabs = rec.get("dataset") in POLYABS_DATASETS
            tau_use = tau_polyabs if is_polyabs else tau
            preds = _predict_record(rec, model, model_cfg, device, temperature,
                                    tau_use, polyabs=is_polyabs)
            n_spans += len(preds)
            fh.write(json.dumps({"id": rec["id"], "predictions": preds},
                                ensure_ascii=False) + "\n")
    print(f"wrote {len(golden)} records, {n_spans} spans -> {args.out} "
          f"(device={device}, model={model_path})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())