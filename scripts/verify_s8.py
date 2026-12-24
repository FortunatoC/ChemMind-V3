"""Verify the s8 snapshot (gate G7).

Checks: schema 8; every dataset in ``per_dataset_rows`` checkpointed with
chunks; per-dataset row counts match; splits sane; WEAK-BRIDGE TRAIN-ONLY
invariant (val/test rows of weak-bridge datasets keep mask (0,0,0,1), empty
ignored lists and CHEM_OR_MAT-only labels); biomaterials rows carry tier 0.5,
mask (1,1,1,1) and parallel span arrays. Prints diagnostics; exit 0 on
success, nonzero on any violation.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path("/home/pc/Documenti/Workspace/ChemMind-V3")
sys.path.insert(0, str(REPO))
from chemmind.ingestion.pipeline import dataset_complete, load_examples
from chemmind.ingestion.weak_bridge import WEAK_BRIDGE_DATASETS
from chemmind.taxonomy import CLASS_TO_INDEX

PROCESSED = REPO / "data/processed"
cands = sorted(PROCESSED.glob("s8_*"))
if not cands:
    sys.exit("FAIL: no s8_* snapshot found — run scripts/build_s8.py first")
snap = max(cands, key=lambda p: p.stat().st_mtime)
print(f"snapshot: {snap.name}")

failures: list[str] = []


def check(cond, msg):
    if cond:
        print(f"  OK  {msg}")
    else:
        failures.append(msg)
        print(f"  FAIL {msg}")


meta = json.loads((snap / "snapshot_meta.json").read_text(encoding="utf-8"))
check(meta.get("schema") == 8, f"schema == 8 (got {meta.get('schema')})")
check(bool(meta.get("built_from")), f"built_from recorded ({meta.get('built_from')})")

per_ds = meta.get("per_dataset_rows", {})
check("biomaterials" in per_ds, "biomaterials dataset present in per_dataset_rows")
for ds, n in sorted(per_ds.items()):
    ds_dir = snap / ds
    check(dataset_complete(snap, ds), f"{ds}: _dataset.done checkpoint present")
    chunks = sorted(ds_dir.glob("chunk_*.parquet"))
    check(len(chunks) > 0, f"{ds}: {len(chunks)} chunk file(s)")
    check(not list(ds_dir.glob("*.tmp*")), f"{ds}: no leftover .tmp files")

rows = load_examples(snap)
by_ds = defaultdict(list)
for r in rows:
    by_ds[r["dataset"]].append(r)
check(len(rows) == meta.get("n_examples"),
      f"row count matches meta ({len(rows)} vs {meta.get('n_examples')})")
for ds, n in sorted(per_ds.items()):
    check(len(by_ds.get(ds, [])) == n, f"{ds}: {len(by_ds.get(ds, []))} rows == meta {n}")

# Structural sanity: splits, token/span arrays.
bad_split = [r["id"] for r in rows if r["split"] not in ("train", "val", "test")]
check(not bad_split, f"all rows have a valid split ({len(bad_split)} bad)")
no_tokens = [r["id"] for r in rows if not r["tokens"]]
check(not no_tokens, f"all rows have tokens ({len(no_tokens)} empty)")
ragged = [
    r["id"] for r in rows
    if not (len(r["span_starts"]) == len(r["span_ends"]) == len(r["span_labels"])
            == len(r["span_ignored"]) == len(r.get("span_surfaces", [])))
]
check(not ragged, f"span arrays parallel in all rows ({len(ragged)} ragged)")

# Weak-bridge TRAIN-ONLY purity: val/test of weak-bridge datasets must look
# exactly like original gold (mask (0,0,0,1), no ignored lists, CHEM_OR_MAT only).
wb_viol = []
for ds in WEAK_BRIDGE_DATASETS:
    for r in by_ds.get(ds, []):
        if r["split"] == "train":
            continue
        if list(r["dataset_mask"]) != [0, 0, 0, 1]:
            wb_viol.append((r["id"], "mask", r["dataset_mask"]))
        if any(r["span_ignored"]):
            wb_viol.append((r["id"], "ignored", "non-empty"))
        for lab in r["span_labels"]:
            if set(lab) - {"CHEM_OR_MAT"}:
                wb_viol.append((r["id"], "labels", lab))
check(not wb_viol, f"weak-bridge val/test purity ({len(wb_viol)} violations)"
      + (f": {wb_viol[:5]}" if wb_viol else ""))

# Biomaterials shape.
bio = by_ds.get("biomaterials", [])
check(all(r["tier_weight"] == 0.5 for r in bio), "biomaterials tier_weight == 0.5")
check(all(list(r["dataset_mask"]) == [1, 1, 1, 1] for r in bio),
      "biomaterials dataset_mask == (1,1,1,1)")
protected = sum(
    1 for r in bio for lab, ign in zip(r["span_labels"], r["span_ignored"])
    if not lab and sorted(ign) == sorted(CLASS_TO_INDEX)
)
print(f"  ..  biomaterials: {len(bio)} rows, {protected} protected hard-negative spans")
bio_splits = Counter(r["split"] for r in bio)
print(f"  ..  biomaterials splits: {dict(sorted(bio_splits.items()))}")

print()
if failures:
    print(f"S8 VERIFY FAILED: {len(failures)} check(s)")
    sys.exit(1)
print("S8 VERIFY OK")