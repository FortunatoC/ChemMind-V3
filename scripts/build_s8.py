"""Build the s8 snapshot from s7 (copy where possible — no re-ingest):

- bc5cdr / chemu / matscholar / sofc-exp (WEAK_BRIDGE_DATASETS): reset the s7
  weak-bridge on TRAIN back to original gold (CHEM_OR_MAT-only labels, empty
  ignored, mask (0,0,0,1)), then re-apply the V3.2 promoter (-ite mineral
  keywords, organic-acid roots, pharma stems, curated bioactives).
- polymerabstracts: copied AS-IS from s7 (its train-only CHEM_OR_MAT-ignore
  fix already stands; no s7->s8 rule change touches it).
- biomaterials: NEW token-direct dataset (V3.2 adapter: curated-dictionary
  selection, 70/15/15 hash split, V3.1.0 false-negative protection pass on CPU).

val/test rows are byte-identical to s7 (1:1 comparison preserved). schema 8.

Usage: uv run --env-file .env --no-sync python scripts/build_s8.py
"""
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path("/home/pc/Documenti/Workspace/ChemMind-V3")
sys.path.insert(0, str(REPO))
from chemmind.config import PipelineConfig
from chemmind.ingestion.pipeline import (
    SourceSpec, load_examples, count_span_classes, _write_dataset_chunks,
    snapshot_name,
)
from chemmind.ingestion.weak_bridge import apply_weak_bridge, WEAK_BRIDGE_DATASETS

S7 = REPO / "data/processed/s7_2026.12.24_e7b00a"
pipe_cfg = PipelineConfig()
# snapshot_name emits schema 8; sources mirror the s7 digest set plus the new
# biomaterials source so the digest covers everything in the snapshot.
bc5cdr_src = SourceSpec(dataset="bc5cdr", fmt="bioc", path="/tmp/CDR_TrainingSet.BioC.xml")
sofc_src = SourceSpec(dataset="sofc-exp", fmt="hf", hf_repo="open-mixb/sofc-exp")
bio_src = SourceSpec(dataset="biomaterials", fmt="biomaterials",
                     hf_repo="lamm-mit/bio-materials-text-60K")
label_maps: dict[str, dict[str, tuple[str, ...]]] = {
    "bc5cdr": {"CHEMICAL": ("CHEM_OR_MAT",)},
}
S8 = REPO / "data/processed" / snapshot_name(
    pipe_cfg, [bc5cdr_src, sofc_src, bio_src], label_maps
)
S8.mkdir(parents=True, exist_ok=True)
print(f"S8 = {S8}", flush=True)

COPIED = ["polymerabstracts"]  # supervision unchanged from s7
REBRIDGED = ["bc5cdr", "chemu", "matscholar", "sofc-exp"]  # weak-bridge reset+reapply
assert set(REBRIDGED) <= set(WEAK_BRIDGE_DATASETS)


def _reset_wb(rows):
    """Restore TRAIN rows to original gold (pre-weak-bridge): CHEM_OR_MAT-only
    labels, empty ignored, mask (0,0,0,1). val/test untouched."""
    for r in rows:
        if r["split"] != "train":
            continue
        r["span_labels"] = [
            ["CHEM_OR_MAT"] if "CHEM_OR_MAT" in lab else [] for lab in r["span_labels"]
        ]
        r["span_ignored"] = [[] for _ in r["span_labels"]]
        r["dataset_mask"] = [0, 0, 0, 1]


for ds in COPIED + REBRIDGED:
    rows = load_examples(S7 / ds)
    rows.sort(key=lambda r: r.get("id", ""))
    if ds in REBRIDGED:
        _reset_wb(rows)
        rows, wb = apply_weak_bridge(rows)
        print(f"[{ds}] weak-bridge re-apply: {json.dumps(wb, ensure_ascii=False)}", flush=True)
        note = "rebridged from s7"
    else:
        note = "copied as-is from s7"
    n = _write_dataset_chunks(rows, ds, S8 / ds, pipe_cfg.chunk_size)
    print(f"[{ds}] wrote {n} rows ({note})", flush=True)

# biomaterials: fresh token-direct build (V3.1.0 protection pass, CPU only).
from chemmind.ingestion.biomaterials import (
    BIOMATERIALS_DATASET, HF_REPO, build_biomaterials_rows, load_control_texts,
    load_hf_texts, make_release_predictor,
)

texts = load_hf_texts(HF_REPO)
predict = make_release_predictor(REPO / "artifacts/releases")
controls = load_control_texts(REPO / "data/control_sentences.jsonl")
bio_stats: dict = {}
bio_rows = build_biomaterials_rows(
    texts, predict, pipe_cfg=pipe_cfg, control_texts=controls, stats_out=bio_stats,
)
n = _write_dataset_chunks(
    bio_rows, BIOMATERIALS_DATASET, S8 / BIOMATERIALS_DATASET, pipe_cfg.chunk_size
)
print(f"[biomaterials] wrote {n} rows; funnel={json.dumps(bio_stats)}", flush=True)

# Conflicts describe annotation<->class conflicts; s8 changes supervision on
# weak-bridge datasets (labels/ignored/mask), not annotations -> s7 report stays.
shutil.copyfile(S7 / "conflicts.json", S8 / "conflicts.json")

all_rows = load_examples(S8)
by_ds = defaultdict(list)
for r in all_rows:
    by_ds[r["dataset"]].append(r)
per_ds = {ds: len(rs) for ds, rs in sorted(by_ds.items())}
splits = {ds: dict(sorted(Counter(r["split"] for r in rs).items()))
          for ds, rs in sorted(by_ds.items())}
wb_now = count_span_classes(all_rows)
meta = {
    "schema": 8,
    "pipe_cfg": pipe_cfg.to_dict(),
    "n_examples": len(all_rows),
    "per_dataset_rows": per_ds,
    "splits": splits,
    "weak_bridge_counts_now": {s: dict(cc) for s, cc in wb_now.items()},
    "built_from": S7.name,
    "weak_bridge_reset_reapplied": sorted(REBRIDGED),
    "polymerabstracts_fix": "unchanged from s7 (train-only CHEM_OR_MAT ignore)",
    "biomaterials": {
        "source": HF_REPO,
        "funnel": bio_stats,
        "protection": "V3.1.0 release predictor, score >= 0.45, all four classes ignored",
    },
}
(S8 / "snapshot_meta.json").write_text(
    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"[meta] schema=8 total={len(all_rows)} per_dataset={per_ds}", flush=True)
print(f"\nS8 snapshot ready: {S8}", flush=True)