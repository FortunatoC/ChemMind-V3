"""Recall by entity length (token span) against the Pareto golden sample.

Audit 3 found recall drops with entity length (L=4..6 loses ~20pt vs L=1). This
tool breaks recall down by gold-entity token length so a training run can be
compared on the lengths that matter.

For each gold span (``start``/``end`` token indices, ``end`` exclusive) the
length is ``end - start``. A gold span is a true positive when the run's
predictions contain a matching span:
  * default (span-agnostic): same ``(start, end)``, label ignored;
  * ``--strict``: same ``(start, end)`` AND a shared class label.

Buckets: ``1``, ``2-3``, ``4-6``, ``7-12``, ``>12`` (the model only predicts up
to ``l_max``, so ``>12`` recall is a ceiling indicator). Recall = TP / gold.

Usage:
    uv run --no-sync python scripts/eval_recall_by_length.py \
        --preds reports/preds_v310_b192int_golden200.jsonl \
        --golden data/benchmarks/pareto_golden_200.jsonl [--strict] \
        [--out reports/recall_by_length_v310_b192int.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

GOLDEN_DEFAULT = REPO / "data" / "benchmarks" / "pareto_golden_200.jsonl"
_PRED_KEYS = ("predictions", "predicted_spans", "spans", "entities")
_LABEL_KEYS = ("label", "type", "tag")
BUCKETS = [(1, 1), (2, 3), (4, 6), (7, 12)]
_ORDER = ["1", "2-3", "4-6", "7-12", ">12"]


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


def _pred_label(e: dict):
    for key in _LABEL_KEYS:
        if key in e:
            return e[key]
    return None


def _bucket(length: int) -> str:
    for lo, hi in BUCKETS:
        if lo <= length <= hi:
            return str(lo) if lo == hi else f"{lo}-{hi}"
    return ">12"


def main() -> None:
    ap = argparse.ArgumentParser(description="Recall by entity length on the golden sample.")
    ap.add_argument("--preds", required=True, help="predictions JSONL (predict_golden200 output)")
    ap.add_argument("--golden", default=str(GOLDEN_DEFAULT))
    ap.add_argument("--strict", action="store_true",
                    help="require a shared class label (default: span-agnostic)")
    ap.add_argument("--out", default=None, help="optional JSON report path")
    args = ap.parse_args()

    golden = _load_jsonl(Path(args.golden))
    preds = _load_jsonl(Path(args.preds))

    stat: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # bucket -> [tp, gold]
    total_tp = total_gold = matched = 0
    for gid, g in golden.items():
        if gid not in preds:
            continue
        matched += 1
        pred = _pred_list(preds[gid])
        if args.strict:
            pred_set = {(e["start"], e["end"], _pred_label(e)) for e in pred
                        if _pred_label(e) is not None}
        else:
            pred_set = {(e["start"], e["end"]) for e in pred}
        for s in g.get("gold_spans", []):
            start, end = s["start"], s["end"]
            b = _bucket(end - start)
            if args.strict:
                tp = any((start, end, lbl) in pred_set for lbl in s.get("labels", []))
            else:
                tp = (start, end) in pred_set
            stat[b][1] += 1
            total_gold += 1
            if tp:
                stat[b][0] += 1
                total_tp += 1

    mode = "strict label" if args.strict else "span-agnostic"
    print(f"\n== Recall by entity length ({mode}) ==")
    print(f"  golden samples matched: {matched}/{len(golden)}")
    print(f"  {'length':>8s} | {'recall':>7s} | {'tp':>5s} / {'gold':>5s}")
    for b in _ORDER:
        if b in stat:
            tp, gold = stat[b]
            print(f"  {b:>8s} | {tp / gold if gold else 0.0:7.4f} | {tp:5d} / {gold:5d}")
    overall = total_tp / total_gold if total_gold else 0.0
    print(f"  {'ALL':>8s} | {overall:7.4f} | {total_tp:5d} / {total_gold:5d}")

    if args.out:
        payload = {
            "mode": "strict" if args.strict else "agnostic",
            "matched_ids": matched,
            "overall_recall": overall,
            "by_length": {b: {"recall": (stat[b][0] / stat[b][1] if stat[b][1] else 0.0),
                              "tp": stat[b][0], "gold": stat[b][1]}
                          for b in _ORDER if b in stat},
        }
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()