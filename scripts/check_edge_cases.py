"""V3.6 Lever-4 edge-case supervision checks over a snapshot's TRAIN split.

Verifies the three supervision patterns called out for V3.6, generically (by
surface form / co-occurrence — never by hardcoding a sentence):

1. **cisplatin** — a drug the model must learn as INORGANIC (not POLYMER).
   Expects cisplatin surfaces to carry an INORGANIC label and the source
   dataset's supervision mask to allow INORGANIC.
2. **collagen-hydroxyapatite** — a biocomposite: collagen (POLYMER) +
   hydroxyapatite (INORGANIC) must each keep their own label (no collapse).
3. **Curcumin-loaded alginate** — guards against a spurious term-prefix /
   sub-span FUSION that would merge two distinct entities into one span. A
   fusion shows up as curcumin and alginate co-occurring inside one span surface.

Imported by ``scripts/build_s14.py``; also standalone:
    uv run --no-sync python scripts/check_edge_cases.py \
        --snapshot data/processed/s13_2026.12.26_1b4dff
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _iter_spans(row: dict):
    surfaces = row.get("span_surfaces") or []
    for s, e, surf, labs in zip(row["span_starts"], row["span_ends"],
                                surfaces, row["span_labels"]):
        yield s, e, (surf or ""), labs


def check_snapshot(snapshot_dir: str | Path) -> dict:
    """Return the edge-case supervision report for a snapshot's train split."""
    from chemmind.ingestion.pipeline import load_examples

    rows = load_examples(snapshot_dir)
    train = [r for r in rows if r.get("split") == "train"]

    # 1. cisplatin -> taught as INORGANIC somewhere, NEVER as POLYMER
    cis_spans = cis_inorg = cis_poly = 0
    cis_by_ds: dict[str, int] = {}
    for r in train:
        dm = r.get("dataset_mask") or [1, 1, 1, 1]
        # CLASS_ORDER: ORGANIC, INORGANIC, POLYMER, CHEM_OR_MAT
        for _, _, surf, labs in _iter_spans(r):
            if surf.strip().lower() == "cisplatin":
                cis_spans += 1
                cis_by_ds[r["dataset"]] = cis_by_ds.get(r["dataset"], 0) + 1
                if "INORGANIC" in labs and dm[1] == 1:
                    cis_inorg += 1
                if "POLYMER" in labs and dm[2] == 1:
                    cis_poly += 1

    # 2. collagen (POLYMER) + hydroxyapatite (INORGANIC) in biomaterials
    col_poly = hapat_inorg = 0
    for r in train:
        if r["dataset"] != "biomaterials":
            continue
        for _, _, surf, labs in _iter_spans(r):
            sl = surf.strip().lower()
            if sl == "collagen" and "POLYMER" in labs:
                col_poly += 1
            elif sl == "hydroxyapatite" and "INORGANIC" in labs:
                hapat_inorg += 1

    # 3. Curcumin-loaded alginate -> no spurious fusion
    cooc_rows = fused_spans = 0
    for r in train:
        tl = r["text"].lower()
        if "curcumin" in tl and "alginate" in tl:
            cooc_rows += 1
            for _, _, surf, _ in _iter_spans(r):
                sl = surf.lower()
                if "curcumin" in sl and "alginate" in sl:
                    fused_spans += 1

    return {
        "cisplatin": {
            "spans": cis_spans,
            "by_dataset": cis_by_ds,
            "inorganic_supervised": cis_inorg,
            "polymer_supervised": cis_poly,
            # INORGANIC taught somewhere (bc5cdr); never taught as POLYMER.
            # nlm-chem cisplatin is CHEM_OR_MAT-only by its (0,0,0,1) mask.
            "ok": cis_inorg > 0 and cis_poly == 0,
        },
        "collagen_hydroxyapatite": {
            "collagen_polymer_spans": col_poly,
            "hydroxyapatite_inorganic_spans": hapat_inorg,
            "ok": col_poly > 0 and hapat_inorg > 0,
        },
        "curcumin_alginate": {
            "cooccurrence_rows": cooc_rows,
            "fused_spans": fused_spans,
            "ok": fused_spans == 0,
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="check_edge_cases",
                                 description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--json", action="store_true", help="emit JSON only")
    args = ap.parse_args(argv)

    report = check_snapshot(args.snapshot)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"edge-case supervision checks :: {args.snapshot}")
    ok_all = True
    for name, rep in report.items():
        ok = rep.pop("ok")
        ok_all &= ok
        status = "OK " if ok else "FAIL"
        print(f"  [{status}] {name}: {json.dumps(rep)}")
    print(f"  => {'ALL EDGE CASES OK' if ok_all else 'EDGE-CASE FAILURES PRESENT'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())