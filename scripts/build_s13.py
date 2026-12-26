"""Build the s13 snapshot: s12 carryover + the new polydb-organic silver set.

s13 = the seven s12 datasets (original5 + biomaterials + nlm-chem) carried
VERBATIM — val/test byte-identical to s12 so the 1:1 scientific comparison stays
honest — PLUS ``polydb-organic``: silver ORGANIC supervision mined from
PolyDB-SFT-Open (CC-BY-4.0, train split only). Schema bump 12 -> 13.

Zero test leakage by construction:
  * polydb-organic is mined from PolyDB **train** only;
  * the organic dictionary is general polymer-chemistry knowledge, never a
    polymerabstracts surface (test or train);
  * MinHash dedup drops every PolyDB doc that is a near-duplicate
    (Jaccard >= 0.7) of a polymerabstracts val+test doc.
"""
import hashlib
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

REPO = Path("/home/pc/Documenti/Workspace/ChemMind-V3")
sys.path.insert(0, str(REPO))
from chemmind.config import PipelineConfig
from chemmind.ingestion import polydb
from chemmind.ingestion.pipeline import _write_dataset_chunks, load_examples
from chemmind.ingestion.weak_bridge import count_span_classes
from chemmind.taxonomy import CLASSES, dataset_mask, tier_weight

S12 = REPO / "data/processed/s12_2026.12.26_81735a"
ORIGINAL5 = ["bc5cdr", "chemu", "matscholar", "polymerabstracts", "sofc-exp"]
CARRYOVER = ORIGINAL5 + ["biomaterials", "nlm-chem"]
SCHEMA = 13

pipe_cfg = PipelineConfig()
# Deterministic s13 directory name (schema + sources), mirroring
# pipeline.snapshot_name but pinned to schema 13 (polydb-organic is built
# token-direct here, not through ingest(), so it is not a SourceSpec).
payload = json.dumps(
    {
        "schema": SCHEMA,
        "pipe_cfg": pipe_cfg.to_dict(),
        "sources": [{"dataset": "polydb-organic", "fmt": "polydb-token-direct"}],
        "label_maps": {},
    },
    sort_keys=True,
)
digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:6]
S13 = REPO / "data/processed" / f"s{SCHEMA}_{date.today().strftime('%Y.%m.%d')}_{digest}"
if S13.exists():
    print(f"[warn] removing existing {S13} (rebuild)", flush=True)
    shutil.rmtree(S13)
S13.mkdir(parents=True, exist_ok=True)
print(f"S13 = {S13} (schema {SCHEMA})", flush=True)

# 1) carry the seven s12 datasets VERBATIM (val/test byte-identical to s12).
for ds in CARRYOVER:
    rows = load_examples(S12 / ds)
    n = _write_dataset_chunks(rows, ds, S13 / ds, pipe_cfg.chunk_size)
    print(f"[{ds}] carried {n} rows verbatim from s12", flush=True)

# 2) polydb-organic: MinHash dedup vs polymerabstracts val+test, mine ORGANIC,
#    build token-direct rows (ORGANIC positives + zero-gradient non-organics).
print("[polydb-organic] downloading + parsing PolyDB-SFT-Open train ...", flush=True)
docs = polydb.load_polydb_docs()
print(f"[polydb-organic] parsed {len(docs)} polymer-relevant docs", flush=True)
control = polydb.reconstruct_polyabs_control_docs(S12)
print(f"[polydb-organic] control docs (polymerabstracts val+test): {len(control)}", flush=True)
kept, discarded = polydb.minhash_dedup(docs, control)
print(f"[polydb-organic] MinHash dedup (J>={polydb.DEDUP_THRESHOLD}): "
      f"{len(docs)} -> {len(kept)} docs ({discarded} discarded)", flush=True)
stats: dict = {}
rows = polydb.build_polydb_organic_rows(kept, pipe_cfg, stats_out=stats)
print(f"[polydb-organic] rows={stats['rows']} organic_spans={stats['organic_spans']} "
      f"ignored_spans={stats['ignored_spans']} too_long={stats['too_long_dropped']} "
      f"no_organic={stats['no_organic_dropped']}", flush=True)
_n = _write_dataset_chunks(rows, "polydb-organic", S13 / "polydb-organic", pipe_cfg.chunk_size)
print(f"[polydb-organic] wrote {_n} rows", flush=True)
examples = polydb.collect_organic_examples(kept, pipe_cfg, n=10)

# 3) conflicts: carry s12's report verbatim (polydb-organic adds no conflicts).
shutil.copyfile(S12 / "conflicts.json", S13 / "conflicts.json")

# 4) snapshot metadata + class_weight over the COMBINED snapshot (polydb-organic
#    ORGANIC spans are included, so ORGANIC's inverse-sqrt weight drops).
all_rows = load_examples(S13)
by_ds = defaultdict(list)
for r in all_rows:
    by_ds[r["dataset"]].append(r)
per_ds = {ds: len(rs) for ds, rs in sorted(by_ds.items())}
splits = {ds: dict(sorted(Counter(r["split"] for r in rs).items()))
          for ds, rs in sorted(by_ds.items())}
wb_now = count_span_classes(all_rows)

train_totals: Counter = Counter()
for r in all_rows:
    if r["split"] != "train":
        continue
    for labels in r["span_labels"]:
        for cls in labels:
            train_totals[cls] += 1
raw = [1.0 / math.sqrt(max(train_totals.get(cls, 0), 1)) for cls in CLASSES]
mean = sum(raw) / len(raw)
class_weight = [round(min(2.0, max(0.5, w / mean)), 3) for w in raw]

meta = {
    "schema": SCHEMA,
    "pipe_cfg": pipe_cfg.to_dict(),
    "n_examples": len(all_rows),
    "per_dataset_rows": per_ds,
    "splits": splits,
    "weak_bridge_counts_now": {s: dict(cc) for s, cc in wb_now.items()},
    "built_from": S12.name,
    "interventions": {
        "carryover_verbatim_from_s12": CARRYOVER,
        "polydb_organic": {
            "source": "Ayodele01/PolyDB-SFT-Open (CC-BY-4.0), train split only",
            "dataset_mask": list(dataset_mask("polydb-organic")),
            "tier_weight": tier_weight("polydb-organic"),
            "dedup": (f"MinHash {polydb.NUM_HASHES} vs polymerabstracts val+test, "
                      f"J>={polydb.DEDUP_THRESHOLD} -> {discarded} discarded"),
            "mining": ("exclude role in {monomer,repeat_unit,comonomer}; ORGANIC iff "
                       "RDKit-organic SMILES or general organic dictionary"),
            "mention_excluded": True,
            "docs_in": len(docs),
            "docs_kept": len(kept),
            "docs_discarded_dedup": discarded,
            "rows": stats["rows"],
            "organic_spans": stats["organic_spans"],
            "ignored_spans": stats["ignored_spans"],
        },
        "schema_bump": "12->13",
    },
    "class_weight_suggestion": dict(zip(CLASSES, class_weight)),
    "class_weight_train_span_counts": {cls: train_totals.get(cls, 0) for cls in CLASSES},
}
(S13 / "snapshot_meta.json").write_text(
    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"[meta] schema={SCHEMA} total={len(all_rows)} per_dataset={per_ds}", flush=True)
print(f"[meta] splits={json.dumps(splits)}", flush=True)
print(f"[class_weight] train span counts: "
      f"{ {cls: train_totals.get(cls, 0) for cls in CLASSES} }", flush=True)
print(f"[class_weight] suggestion (inv-sqrt, mean 1, clamp [0.5, 2.0]): "
      f"{','.join(str(w) for w in class_weight)}", flush=True)

# 5) invariant: carried val/test rows must be byte-identical to s12.
def _row_sig(r: dict) -> str:
    return json.dumps({k: r[k] for k in sorted(r)}, sort_keys=True, default=str)

mismatches = []
for ds in CARRYOVER:
    s12_vt = sorted(_row_sig(r) for r in load_examples(S12 / ds)
                    if r["split"] in ("val", "test"))
    s13_vt = sorted(_row_sig(r) for r in load_examples(S13 / ds)
                    if r["split"] in ("val", "test"))
    ok = s12_vt == s13_vt
    print(f"[verify] {ds} val/test byte-identical to s12: {ok} ({len(s13_vt)} rows)",
          flush=True)
    if not ok:
        mismatches.append(ds)
if mismatches:
    raise RuntimeError(f"val/test NOT byte-identical for: {mismatches}")

# 6) verification report artifact (dedup/mining stats + 10 real examples).
report = {
    "schema": SCHEMA,
    "snapshot": S13.name,
    "polydb_docs_in": len(docs),
    "polydb_docs_kept": len(kept),
    "polydb_docs_discarded_dedup": discarded,
    "polydb_rows": stats["rows"],
    "polydb_organic_spans": stats["organic_spans"],
    "polydb_ignored_spans": stats["ignored_spans"],
    "organic_examples": examples,
    "per_dataset_rows": per_ds,
    "splits": splits,
    "class_weight_suggestion": dict(zip(CLASSES, class_weight)),
    "class_weight_train_span_counts": {cls: train_totals.get(cls, 0) for cls in CLASSES},
}
(REPO / "reports" / "s13_polydb_organic_report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
)
print("[report] wrote reports/s13_polydb_organic_report.json", flush=True)
print(f"\nS13 snapshot ready: {S13}", flush=True)