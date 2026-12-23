"""Pre-training diagnostics over a processed snapshot (mandatory gate before
``chemmind-train``).

Reports:
  1. Span length distribution (tokens) per dataset x class, with the % of spans
     that cannot be represented at L_max=6 (current ModelConfig.l_max) vs 8.
     Spans longer than L_max are skipped by collate (bounded-span capacity).
  2. Sentence/chunk counts (T <= t_max) and exact span counts per class x split.
  3. Top-N cross-dataset conflict n-grams (conflicts.json) and Top-N MONOMER
     surfaces (re-parsed from the raw polymerabstracts file).

Usage:
    uv run python scripts/diagnose_snapshot.py data/processed/<snapshot> \
        [--polymer-raw data/raw/polymerabstracts/train.json] [--top 20]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chemmind.ingestion.adapters import parse_jsonl_ner
from chemmind.ingestion.pipeline import load_examples
from chemmind.taxonomy import CLASSES

L_MAX_CURRENT = 6  # ModelConfig.l_max
L_MAX_ALT = 8      # candidate alternative (spec comparison)


def _fmt_pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.1f}%" if d else "-"


def report_span_lengths(rows: list[dict]) -> None:
    hist: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    hard_neg: Counter = Counter()
    for row in rows:
        ds = row["dataset"]
        for labels, ts, te in zip(row["span_labels"], row["span_starts"], row["span_ends"]):
            length = int(te) - int(ts)
            bucket = min(length, 12)  # 12 -> "12+"
            if labels:
                for cls in labels:
                    hist[ds][cls][bucket] += 1
            else:
                hard_neg[ds] += 1
    print("=" * 78)
    print("REPORT 1 - span length distribution (tokens) per dataset x class")
    print(f"  truncated = span longer than L_max -> skipped by collate")
    print(f"  (L_max={L_MAX_CURRENT} current, {L_MAX_ALT} alternative)")
    print("=" * 78)
    for ds in sorted(hist):
        print(f"\n  [{ds}]  hard-negative spans: {hard_neg.get(ds, 0)}")
        print(f"    {'class':<12} {'n':>7} {'%L>6':>7} {'%L>8':>7}  hist L=1..12 (12 = 12+)")
        for cls in sorted(hist[ds]):
            h = hist[ds][cls]
            n = sum(h.values())
            gt6 = sum(c for b, c in h.items() if b > L_MAX_CURRENT)
            gt8 = sum(c for b, c in h.items() if b > L_MAX_ALT)
            hist_str = " ".join(f"{h.get(b, 0):>3}" for b in range(1, 13))
            print(f"    {cls:<12} {n:>7} {_fmt_pct(gt6, n):>7} {_fmt_pct(gt8, n):>7}  {hist_str}")


def report_counts(rows: list[dict], t_max: int) -> None:
    per_ds: dict[str, dict] = defaultdict(lambda: {
        "rows": 0,
        "max_tokens": 0,
        "splits": Counter(),
        "spans": defaultdict(Counter),  # class -> split -> n (positive spans)
        "neg": Counter(),               # split -> n hard negatives
    })
    for row in rows:
        d = per_ds[row["dataset"]]
        d["rows"] += 1
        d["max_tokens"] = max(d["max_tokens"], len(row["tokens"]))
        split = row.get("split", "train")
        d["splits"][split] += 1
        for labels in row["span_labels"]:
            if labels:
                for cls in labels:
                    d["spans"][cls][split] += 1
            else:
                d["neg"][split] += 1
    print()
    print("=" * 78)
    print("REPORT 2 - sentence counts (T <= t_max) and span counts per class x split")
    print("=" * 78)
    for ds in sorted(per_ds):
        d = per_ds[ds]
        over = "  ** OVER t_max **" if d["max_tokens"] > t_max else ""
        print(f"\n  [{ds}] sentences/chunks: {d['rows']}  "
              f"(max tokens {d['max_tokens']}, t_max={t_max}){over}")
        print(f"        train rows: {d['splits'].get('train', 0):>6}   "
              f"val rows: {d['splits'].get('val', 0):>6}")
        for cls in CLASSES:
            if cls in d["spans"]:
                print(f"        {cls:<12} train={d['spans'][cls].get('train', 0):>6}   "
                      f"val={d['spans'][cls].get('val', 0):>5}")
        if d["neg"]:
            print(f"        {'hard-neg':<12} train={d['neg'].get('train', 0):>6}   "
                  f"val={d['neg'].get('val', 0):>5}")


def report_conflicts(snapshot_dir: Path, top_n: int) -> None:
    print()
    print("=" * 78)
    print(f"REPORT 3a - Top-{top_n} cross-dataset conflict n-grams (conflicts.json)")
    print("=" * 78)
    path = snapshot_dir / "conflicts.json"
    conflicts = json.loads(path.read_text()) if path.exists() else []
    if not conflicts:
        print("  (no conflicting surfaces)")
        return
    for c in conflicts[:top_n]:
        detail = ", ".join(
            f"{t['dataset']}/{t['raw']}->{t['class']}" for t in c["targets"]
        )
        print(f"    {c['surface']!r:<30} {c['classes']}  n={c['n_annotations']}")
        print(f"      {detail}")


def report_monomer(polymer_raw: Path | None, top_n: int) -> None:
    print()
    print("=" * 78)
    print(f"REPORT 3b - Top-{top_n} MONOMER surfaces (candidate ORGANIC promotions)")
    print("=" * 78)
    if polymer_raw is None or not Path(polymer_raw).exists():
        print(f"  (skip: {polymer_raw} not found)")
        return
    docs = parse_jsonl_ner(polymer_raw)
    counter: Counter = Counter()
    for doc in docs:
        for ann in doc.annotations:
            if "MONOMER" in ann.labels:
                counter[doc.text[ann.start : ann.end].strip()] += 1
    for surf, n in counter.most_common(top_n):
        print(f"    {surf!r:<40} {n}")


def report_pos_weight_suggestion(rows: list[dict]) -> None:
    totals: Counter = Counter()
    for row in rows:
        for labels in row["span_labels"]:
            for cls in labels:
                totals[cls] += 1
    if not totals:
        return
    print()
    print("=" * 78)
    print("SUGGESTION - informational pos_weight (inverse sqrt frequency, mean 1)")
    print("=" * 78)
    weights = []
    for cls in CLASSES:
        n = totals.get(cls, 0)
        weights.append(1.0 / math.sqrt(max(n, 1)))
    mean = sum(weights) / len(weights)
    normalized = [round(w / mean, 2) for w in weights]
    counts = ", ".join(f"{cls}={totals.get(cls, 0)}" for cls in CLASSES)
    print(f"  positive span counts: {counts}")
    print(f"  suggested --pos-weight {','.join(str(x) for x in normalized)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="diagnose_snapshot",
        description="Pre-training diagnostics over a processed snapshot.",
    )
    parser.add_argument("snapshot", type=Path, help="processed snapshot dir")
    parser.add_argument("--polymer-raw", type=Path,
                        default=REPO_ROOT / "data/raw/polymerabstracts/train.json",
                        help="raw polymerabstracts train file (MONOMER surfaces)")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--t-max", type=int, default=256)
    args = parser.parse_args(argv)

    rows = load_examples(args.snapshot)
    if not rows:
        print(f"error: no examples in {args.snapshot}", file=sys.stderr)
        return 2
    report_span_lengths(rows)
    report_counts(rows, args.t_max)
    report_conflicts(args.snapshot, args.top)
    report_monomer(args.polymer_raw, args.top)
    report_pos_weight_suggestion(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())