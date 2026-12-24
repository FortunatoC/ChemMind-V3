"""Build the s10 snapshot from s9 + the V3.3.0 data interventions.

s10 = s9 with three data interventions (the code fixes live in ``chemmind/``):

  1. **weak-bridge re-bridge (Task 1)** — ``bc5cdr`` / ``chemu`` /
     ``matscholar`` / ``sofc-exp`` TRAIN rows are reset to their original gold
     (CHEM_OR_MAT-only) and re-promoted with the *expanded*
     ``_CURATED_ORGANIC`` drug list (39 new organic drugs). Val/test rows are
     untouched, so the weak-bridge val/test gold is unchanged vs s9.

  2. **biomaterials rebuild (Task 3a/3c)** — rebuilt from
     ``lamm-mit/bio-materials-text-60K`` with the fixed ``_build_row``: a
     multi-word match's single-token term components (e.g. "alginate" inside
     "sodium alginate") now carry the parent's ``span_ignored`` as explicit
     hard negatives instead of contradicting the standalone positives, and
     ``token_starts``/``token_ends`` are computed consistently with ``text``.

  3. **token offset fix (Task 3c)** — ``token_starts``/``token_ends`` are
     patched on ALL original5 rows (recomputed from the stored ``tokens``; the
     s8-era ingest stored double-subtracted negatives). This is provenance
     only — metrics/training use token indices, buckets and byte_ids — so
     s10-vs-s9 test comparisons remain valid.

The original5 val/test rows are label-identical to s9 (weak-bridge touches
train only); the token_starts change is provenance-only. Schema 9 -> 10;
existing s9 snapshots keep schema 9 (resume-safety rejects cross-schema
resumes by design).

Usage: uv run --env-file .env --no-sync python scripts/build_s10.py
"""
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path("/home/pc/Documenti/Workspace/ChemMind-V3")
sys.path.insert(0, str(REPO))
from chemmind.config import PipelineConfig
from chemmind.ingestion.pipeline import (
    SourceSpec, load_examples, count_span_classes, _write_dataset_chunks,
    snapshot_name, SNAPSHOT_SCHEMA,
)
from chemmind.ingestion.weak_bridge import apply_weak_bridge, WEAK_BRIDGE_DATASETS
from chemmind.taxonomy import CLASSES

S9 = REPO / "data/processed/s9_2026.12.24_6419ad"
ORIGINAL5 = ["bc5cdr", "chemu", "matscholar", "polymerabstracts", "sofc-exp"]
PER_TERM_BUDGET = 70
GLOBAL_CAP = 3500

pipe_cfg = PipelineConfig()
# snapshot_name now emits schema 10; sources mirror the s9 digest set.
bc5cdr_src = SourceSpec(dataset="bc5cdr", fmt="bioc", path="/tmp/CDR_TrainingSet.BioC.xml")
sofc_src = SourceSpec(dataset="sofc-exp", fmt="hf", hf_repo="open-mixb/sofc-exp")
bio_src = SourceSpec(dataset="biomaterials", fmt="biomaterials",
                     hf_repo="lamm-mit/bio-materials-text-60K")
label_maps: dict[str, dict[str, tuple[str, ...]]] = {
    "bc5cdr": {"CHEMICAL": ("CHEM_OR_MAT",)},
}

S10 = REPO / "data/processed" / snapshot_name(
    pipe_cfg, [bc5cdr_src, sofc_src, bio_src], label_maps
)
if S10.exists():
    print(f"[warn] removing existing {S10} (rebuild)", flush=True)
    shutil.rmtree(S10)
S10.mkdir(parents=True, exist_ok=True)
print(f"S10 = {S10} (schema {SNAPSHOT_SCHEMA})", flush=True)


def _reset_wb(rows: list[dict]) -> None:
    """Reset weak-bridge TRAIN rows to their original gold (CHEM_OR_MAT only).

    Mirrors build_s8._reset_wb: weak-bridge sources are annotated at the
    CHEM_OR_MAT granularity, so the pre-promotion state is a lone CHEM_OR_MAT
    label, no ignored classes, and the (0,0,0,1) source mask. Val/test rows are
    left untouched (apply_weak_bridge only lifts train anyway).
    """
    for row in rows:
        if row.get("split") != "train":
            continue
        row["span_labels"] = [["CHEM_OR_MAT"] if "CHEM_OR_MAT" in lab else []
                              for lab in row["span_labels"]]
        row["span_ignored"] = [[] for _ in row["span_labels"]]
        row["dataset_mask"] = [0, 0, 0, 1]


def _patch_offsets(rows: list[dict]) -> None:
    """Recompute token_starts/token_ends from the stored ``tokens`` (Task 3c).

    Rows carry ``tokens`` as plain strings and ``text == " ".join(tokens)``, so
    cumulative single-space offsets are consistent with the stored text and
    always >= 0 (the s8-era ingest stored double-subtracted negatives).
    """
    for row in rows:
        toks = row.get("tokens") or []
        starts: list[int] = []
        ends: list[int] = []
        pos = 0
        for t in toks:
            starts.append(pos)
            pos += len(t)
            ends.append(pos)
            pos += 1  # single-space separator in the stored join
        row["token_starts"] = starts
        row["token_ends"] = ends


# 1) original5: load from s9, re-bridge weak-bridge datasets (Task 1) + patch
#    token offsets on every row (Task 3c), then rewrite.
rebridge_stats: dict[str, dict] = {}
for ds in ORIGINAL5:
    rows = load_examples(S9 / ds)
    if ds in WEAK_BRIDGE_DATASETS:
        _reset_wb(rows)
        rows, stats = apply_weak_bridge(rows)
        rebridge_stats[ds] = stats
    _patch_offsets(rows)
    n = _write_dataset_chunks(rows, ds, S10 / ds, pipe_cfg.chunk_size)
    tag = f" re-bridged {rebridge_stats[ds]}" if ds in rebridge_stats else ""
    print(f"[{ds}] rewrote {n} rows (weak_bridge={ds in WEAK_BRIDGE_DATASETS}){tag}",
          flush=True)

# 2) biomaterials: balanced per-term rebuild (sub-span + offset fixes in
#    _build_row; V3.2.0 release as the false-negative protection predictor).
from chemmind.ingestion.biomaterials import (
    BIOMATERIALS_DATASET, HF_REPO, build_biomaterials_rows, load_control_texts,
    load_hf_texts, make_release_predictor,
)

texts = load_hf_texts(HF_REPO)
predict = make_release_predictor(REPO / "artifacts/releases")
controls = load_control_texts(REPO / "data/control_sentences.jsonl")
bio_stats: dict = {}
bio_rows = build_biomaterials_rows(
    texts, predict, pipe_cfg=pipe_cfg, control_texts=controls,
    max_sentences=GLOBAL_CAP, per_term_budget=PER_TERM_BUDGET,
    stats_out=bio_stats,
)
n = _write_dataset_chunks(
    bio_rows, BIOMATERIALS_DATASET, S10 / BIOMATERIALS_DATASET, pipe_cfg.chunk_size
)
print(f"[biomaterials] wrote {n} rows; funnel={json.dumps(bio_stats)}", flush=True)

# 3) conflicts + snapshot metadata + class_weight suggestion.
shutil.copyfile(S9 / "conflicts.json", S10 / "conflicts.json")

all_rows = load_examples(S10)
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
    "schema": SNAPSHOT_SCHEMA,
    "pipe_cfg": pipe_cfg.to_dict(),
    "n_examples": len(all_rows),
    "per_dataset_rows": per_ds,
    "splits": splits,
    "weak_bridge_counts_now": {s: dict(cc) for s, cc in wb_now.items()},
    "built_from": S9.name,
    "interventions": {
        "task1_weak_bridge_rebridge": sorted(WEAK_BRIDGE_DATASETS),
        "task1_rebridge_stats": rebridge_stats,
        "task3a_biomaterials_subspan_ignored": True,
        "task3c_token_offsets_patched": ORIGINAL5,
        "schema_bump": "9->10",
    },
    "biomaterials": {
        "source": HF_REPO,
        "sampling": f"per-term balanced: budget={PER_TERM_BUDGET}, cap={GLOBAL_CAP}",
        "funnel": bio_stats,
        "protection": "V3.2.0 release predictor (backward-compatible: use_mhsa=False)",
    },
    "class_weight_suggestion": dict(zip(CLASSES, class_weight)),
    "class_weight_train_span_counts": {cls: train_totals.get(cls, 0) for cls in CLASSES},
}
(S10 / "snapshot_meta.json").write_text(
    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"[meta] schema={SNAPSHOT_SCHEMA} total={len(all_rows)} per_dataset={per_ds}", flush=True)
print(f"[meta] splits={json.dumps(splits)}", flush=True)
print(f"[class_weight] train span counts: "
      f"{ {cls: train_totals.get(cls, 0) for cls in CLASSES} }", flush=True)
print(f"[class_weight] suggestion (inv-sqrt, mean 1, clamp [0.5, 2.0]): "
      f"{','.join(str(w) for w in class_weight)}", flush=True)
print(f"\nS10 snapshot ready: {S10}", flush=True)