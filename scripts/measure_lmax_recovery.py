"""Measure how much of the L>8 gold-span mass an L_max=12 builder recovers.

V3.6 lever 1 raises the span builder from ``L_max=8`` to ``L_max=12``. Gold
spans of length 9..12 tokens become representable (at ``L_max=8`` they were
span-ignored and dropped from the span loss); spans longer than 12 still are
not and rely on the opt-in post-decode adjacent-merge rule. This reports, per
dataset on a given split:

    total     gold spans
    L>8       unrepresentable at the V3.5 ``L_max=8``
    8<L<=12   RECOVERED by ``L_max=12``
    L>12      still too long (merge rule / mention-only)
    recov%    recovery = (8<L<=12) / (L>8)
    sf_ext%   space-free fraction of the L>12 spans (surface with no
              whitespace) -- contiguous SMILES/formula mass an adjacent-merge
              rule could reassemble, versus spaced IUPAC names.

Usage:
    uv run --no-sync python scripts/measure_lmax_recovery.py \
        --snapshot data/processed/s13_2026.12.26_1b4dff --split train
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

_OLD = 8   # V3.5 L_max
_NEW = 12  # V3.6 L_max


def _latest_snapshot(root: Path = Path("data/processed")) -> Path:
    cands = sorted(p for p in root.glob("s1[34]_*") if p.is_dir())
    if not cands:
        raise SystemExit(f"no s13/s14 snapshot under {root}")
    return cands[-1]


def measure_snapshot(snapshot_dir: Path, split: str = "train") -> dict:
    """Return per-dataset ``L>8`` / ``L>12`` recovery stats for the given split."""
    from chemmind.ingestion.pipeline import load_examples

    rows = load_examples(snapshot_dir)
    stats: dict[str, dict] = defaultdict(lambda: {
        "total": 0, "gt_old": 0, "recovered": 0, "extreme": 0,
        "extreme_spacefree": 0,
    })
    for r in rows:
        if split != "all" and r.get("split", "train") != split:
            continue
        st = stats[r["dataset"]]
        surfaces = r.get("span_surfaces") or []
        for i, (s, e) in enumerate(zip(r["span_starts"], r["span_ends"])):
            length = e - s
            if length <= 0:
                continue
            st["total"] += 1
            if length > _OLD:
                st["gt_old"] += 1
                if length <= _NEW:
                    st["recovered"] += 1
                else:
                    st["extreme"] += 1
                    surf = surfaces[i] if i < len(surfaces) else ""
                    if surf and not any(c.isspace() for c in surf):
                        st["extreme_spacefree"] += 1
    return dict(stats)


def _pct(n: int, d: int) -> float:
    return 100.0 * n / d if d else 0.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="measure_lmax_recovery",
        description="L>8 gold-span recovery under L_max=12 (V3.6 lever 1).",
    )
    ap.add_argument("--snapshot", type=Path, default=None,
                    help="snapshot dir (default: latest s13/s14 under data/processed)")
    ap.add_argument("--split", default="train", help="split to measure (default: train)")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = ap.parse_args(argv)

    snap = args.snapshot or _latest_snapshot()
    stats = measure_snapshot(snap, args.split)

    if args.json:
        print(json.dumps({"snapshot": str(snap), "split": args.split,
                          "datasets": stats}, indent=2))
        return 0

    hdr = (f"{'dataset':<20}{'total':>9}{f'L>{_OLD}':>8}"
           f"{f'{_OLD}<L<={_NEW}':>10}{f'L>{_NEW}':>8}{'recov%':>9}{'sf_ext%':>9}")
    print(f"snapshot={snap}  split={args.split}")
    print(hdr)
    print("-" * len(hdr))
    tot: dict[str, int] = defaultdict(int)
    for ds in sorted(stats):
        st = stats[ds]
        print(f"{ds:<20}{st['total']:>9}{st['gt_old']:>8}{st['recovered']:>10}"
              f"{st['extreme']:>8}{_pct(st['recovered'], st['gt_old']):>8.1f}%"
              f"{_pct(st['extreme_spacefree'], st['extreme']):>8.1f}%")
        for k in st:
            tot[k] += st[k]
    print("-" * len(hdr))
    print(f"{'TOTAL':<20}{tot['total']:>9}{tot['gt_old']:>8}{tot['recovered']:>10}"
          f"{tot['extreme']:>8}{_pct(tot['recovered'], tot['gt_old']):>8.1f}%"
          f"{_pct(tot['extreme_spacefree'], tot['extreme']):>8.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())