"""Evaluate external model predictions against the Pareto golden sample.

Computes the same span-level metrics as ``scripts/bench_pareto.py`` (per-class
P/R/F1, macro-F1, ``original5`` aggregate, per-dataset breakdown) over
``data/benchmarks/pareto_golden_200.jsonl`` so an external BERT/LLM can be
dropped onto the Quality-vs-Efficiency Pareto table. The declared
efficiency/cost numbers (latency, €/100k, params) are supplied by the caller
and passed through untouched — they are *declared*, not measured here.

External predictions JSONL — one object per golden-sample id::

    {"id": <same id as the golden sample>,
     "predictions": [{"start": 3, "end": 5, "label": "CHEM_OR_MAT"}, ...]}

``start``/``end`` are TOKEN indices into the golden sample's ``tokens`` array
(end exclusive); ``label`` must be one of ORGANIC / INORGANIC / POLYMER /
CHEM_OR_MAT. Convert your model's own offsets and label set to this scheme
before running (e.g. BC5CDR ``CHEMICAL``→``CHEM_OR_MAT``). The evaluator is
lenient about the container key (``predictions``/``predicted_spans``/``spans``/
``entities``) and the label key (``label``/``type``/``tag``).

Usage:
    uv run --no-sync python scripts/eval_external_preds.py \
        --preds /tmp/basalt_preds.jsonl --name "basalt-chemmind" \
        --latency-ms 12 --cost-eur-per-100k 0.05 --params-m 110 \
        --out reports/pareto_external_basalt.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chemmind.metrics import span_f1
from chemmind.taxonomy import dataset_mask

GOLDEN_DEFAULT = REPO / "data" / "benchmarks" / "pareto_golden_200.jsonl"
_PRED_KEYS = ("predictions", "predicted_spans", "spans", "entities")
_LABEL_KEYS = ("label", "type", "tag")


def _load_jsonl(path: Path) -> dict:
    out: dict = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rec = json.loads(line)
            out[rec["id"]] = rec
    return out


def _pred_list(rec: dict) -> list:
    for key in _PRED_KEYS:
        if key in rec:
            return rec[key]
    return []


def _pred_label(e: dict) -> str | None:
    for key in _LABEL_KEYS:
        if key in e:
            return e[key]
    return None


def _build(id_list: list[str], golden: dict, preds: dict):
    """Assemble (pred_sets, gold_sets, masks) for a list of golden ids."""
    pred_sets, gold_sets, masks = [], [], []
    for gid in id_list:
        g = golden[gid]
        gold = frozenset(
            (s["start"], s["end"], lbl)
            for s in g.get("gold_spans", []) for lbl in s.get("labels", [])
        )
        pred = frozenset(
            (e["start"], e["end"], _pred_label(e))
            for e in _pred_list(preds[gid]) if _pred_label(e) is not None
        )
        gold_sets.append(gold)
        pred_sets.append(pred)
        masks.append(np.asarray(dataset_mask(g["dataset"]), dtype=np.float32))
    return pred_sets, gold_sets, masks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval_external_preds")
    parser.add_argument("--golden", default=str(GOLDEN_DEFAULT),
                        help="golden sample JSONL (default: pareto_golden_200.jsonl)")
    parser.add_argument("--preds", required=True, help="external predictions JSONL")
    parser.add_argument("--name", required=True, help="external model name for the table")
    parser.add_argument("--latency-ms", type=float, default=None,
                        help="declared end-to-end latency per request (ms)")
    parser.add_argument("--cost-eur-per-100k", type=float, default=None,
                        help="declared cost per 100k requests (EUR)")
    parser.add_argument("--params-m", type=float, default=None,
                        help="declared parameter count (millions)")
    parser.add_argument("--source", default="external", choices=["external", "literature"],
                        help="mark the row as a measured external run or a literature ref")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    golden = _load_jsonl(Path(args.golden))
    preds = _load_jsonl(Path(args.preds))

    ids = [gid for gid in golden if gid in preds]
    missing = [gid for gid in golden if gid not in preds]
    if missing:
        print(f"warning: {len(missing)}/{len(golden)} golden ids lack predictions",
              file=sys.stderr)
    if not ids:
        raise SystemExit("error: no overlapping ids between golden sample and predictions")

    pred_sets, gold_sets, masks = _build(ids, golden, preds)
    overall = span_f1(pred_sets, gold_sets, masks)

    # original5 = aggregate over entries that are not the silver biomaterials set.
    o5_ids = [gid for gid in ids if golden[gid]["dataset"] != "biomaterials"]
    if o5_ids and len(o5_ids) != len(ids):
        p5, g5, m5 = _build(o5_ids, golden, preds)
        original5 = span_f1(p5, g5, m5)
    else:
        original5 = overall  # golden sample is pure original5 (no biomaterials)

    by_ds: dict[str, list[str]] = defaultdict(list)
    for gid in ids:
        by_ds[golden[gid]["dataset"]].append(gid)
    per_dataset = {}
    for ds, ds_ids in sorted(by_ds.items()):
        pd_, gd_, md_ = _build(ds_ids, golden, preds)
        per_dataset[ds] = span_f1(pd_, gd_, md_)

    row = {
        "name": args.name,
        "source": args.source,
        "n_examples": len(ids),
        "n_golden": len(golden),
        "quality": {
            "overall": overall,
            "original5": original5,
            "per_dataset": per_dataset,
        },
        "declared": {
            "latency_ms": args.latency_ms,
            "cost_eur_per_100k": args.cost_eur_per_100k,
            "params_m": args.params_m,
        },
    }

    if args.out:
        out_path = args.out if args.out.is_absolute() else REPO / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {out_path}")
    else:
        print(json.dumps(row, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())