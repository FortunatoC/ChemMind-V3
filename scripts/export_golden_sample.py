"""Export the Pareto golden sample (``data/benchmarks/pareto_golden_200.jsonl``).

200 stratified sentences drawn exclusively from the pure ``s11`` **test** split:
50 bc5cdr, 50 chemu, 50 matscholar, 50 polymerabstracts. Zero train/val rows,
zero silver ``biomaterials``. ``sofc-exp`` is deliberately excluded from the
golden sample (only 86 test rows and no published literature benchmark to
compare against); it stays part of the internal ``original5`` metric but not of
the external-comparison golden sample.

Deterministic: seed 42, rows sorted by ``id`` within each dataset, fixed
dataset order, so the file is byte-reproducible.

Each JSONL line::

    {"id", "dataset", "text", "tokens",
     "gold_spans": [{"start", "end", "labels", "surface", "ignored"}]}

``start``/``end`` are token indices (``end`` exclusive). ``labels`` use the
ChemMind V3 taxonomy (ORGANIC / INORGANIC / POLYMER / CHEM_OR_MAT). ``ignored``
lists labels deliberately withheld for that span (polymerabstracts MONOMER spans
stamp ORGANIC-ignored at ingest); it drives the lenient ORGANIC metric so an
external predictor is not penalised for an annotation the corpus withholds.

Usage:
    uv run --no-sync python scripts/export_golden_sample.py
    uv run --no-sync python scripts/export_golden_sample.py --seed 42 --per-dataset 50
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chemmind.cli.common import bootstrap
from chemmind.ingestion.pipeline import load_examples

# Literature-comparable original5 subsets (sofc-exp excluded on purpose).
DATASETS = ("bc5cdr", "chemu", "matscholar", "polymerabstracts")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="export_golden_sample")
    parser.add_argument("--snapshot", default="data/processed/s11_2026.12.25_45e86d")
    parser.add_argument("--out", default="data/benchmarks/pareto_golden_200.jsonl")
    parser.add_argument("--per-dataset", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    bootstrap()
    rows = load_examples(Path(args.snapshot))
    test_rows = [r for r in rows if r.get("split") == "test"]

    by_ds: dict[str, list] = defaultdict(list)
    for r in test_rows:
        if r["dataset"] in DATASETS:
            by_ds[r["dataset"]].append(r)

    rng = random.Random(args.seed)
    selected: list[dict] = []
    for ds in DATASETS:  # fixed order -> deterministic sample stream
        ds_rows = sorted(by_ds[ds], key=lambda r: str(r["id"]))
        n = min(args.per_dataset, len(ds_rows))
        if n < args.per_dataset:
            print(f"warning: {ds} has only {len(ds_rows)} test rows (< {args.per_dataset})")
        selected.extend(rng.sample(ds_rows, n))

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in selected:
            n_spans = len(r["span_starts"])
            ign = r.get("span_ignored") or []
            spans = []
            for i in range(n_spans):
                spans.append({
                    "start": int(r["span_starts"][i]),
                    "end": int(r["span_ends"][i]),
                    "labels": list(r["span_labels"][i]),
                    "surface": r["span_surfaces"][i],
                    "ignored": list(ign[i]) if i < len(ign) else [],
                })
            f.write(json.dumps({
                "id": r["id"],
                "dataset": r["dataset"],
                "text": r["text"],
                "tokens": r["tokens"],
                "gold_spans": spans,
            }, ensure_ascii=False) + "\n")

    print(f"wrote {len(selected)} sentences -> {out_path}")
    print("per_dataset:", dict(Counter(r["dataset"] for r in selected)))
    return 0


if __name__ == "__main__":
    sys.exit(main())