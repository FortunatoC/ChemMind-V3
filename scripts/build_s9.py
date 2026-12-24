"""Build the s9 snapshot from s8 (original5 byte-identical + balanced biomaterials).

- bc5cdr / chemu / matscholar / polymerabstracts / sofc-exp: dataset directories
  copied VERBATIM from s8 (byte-identical train/val/test rows), so the
  ``original5`` aggregate stays 1:1 comparable between s8 and s9 runs (and
  s9-vs-s7 test comparisons remain valid: weak-bridge val/test gold is
  unchanged since s7).
- biomaterials: REBUILT from ``lamm-mit/bio-materials-text-60K`` with
  per-term balanced sampling (``per_term_budget=70``, global cap 3500): up
  to 70 sentences per dictionary term instead of the s8 source-order
  first-2000 that let common terms saturate the budget (s8 train had only
  2 curcumin / 4 ti-6al-4v / 2 magnetite / 2 doxorubicin gold spans). The
  V3.1.0 false-negative protection pass is unchanged (CPU only).
- schema 9 (pipeline.SNAPSHOT_SCHEMA); existing s8 snapshots keep schema 8
  (resume-safety rejects cross-schema resumes by design).

Usage: uv run --env-file .env --no-sync python scripts/build_s9.py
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
from chemmind.taxonomy import CLASSES

S8 = REPO / "data/processed/s8_2026.12.24_75392c"
ORIGINAL5 = ["bc5cdr", "chemu", "matscholar", "polymerabstracts", "sofc-exp"]
PER_TERM_BUDGET = 70
GLOBAL_CAP = 3500

pipe_cfg = PipelineConfig()
# snapshot_name emits schema 9; sources mirror the s8 digest set.
bc5cdr_src = SourceSpec(dataset="bc5cdr", fmt="bioc", path="/tmp/CDR_TrainingSet.BioC.xml")
sofc_src = SourceSpec(dataset="sofc-exp", fmt="hf", hf_repo="open-mixb/sofc-exp")
bio_src = SourceSpec(dataset="biomaterials", fmt="biomaterials",
                     hf_repo="lamm-mit/bio-materials-text-60K")
label_maps: dict[str, dict[str, tuple[str, ...]]] = {
    "bc5cdr": {"CHEMICAL": ("CHEM_OR_MAT",)},
}
S9 = REPO / "data/processed" / snapshot_name(
    pipe_cfg, [bc5cdr_src, sofc_src, bio_src], label_maps
)
if S9.exists():
    print(f"[warn] removing existing {S9} (rebuild)", flush=True)
    shutil.rmtree(S9)
S9.mkdir(parents=True, exist_ok=True)
print(f"S9 = {S9} (schema {SNAPSHOT_SCHEMA})", flush=True)

# 1) original5: byte-identical copy of the s8 dataset dirs.
for ds in ORIGINAL5:
    dst = S9 / ds
    shutil.copytree(S8 / ds, dst)
    n = len(load_examples(dst))
    print(f"[{ds}] copied verbatim from s8: {n} rows", flush=True)

# 2) biomaterials: balanced per-term rebuild (protection pass on CPU).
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
    bio_rows, BIOMATERIALS_DATASET, S9 / BIOMATERIALS_DATASET, pipe_cfg.chunk_size
)
print(f"[biomaterials] wrote {n} rows; funnel={json.dumps(bio_stats)}", flush=True)

# 3) conflicts + snapshot metadata + class_weight suggestion.
shutil.copyfile(S8 / "conflicts.json", S9 / "conflicts.json")

all_rows = load_examples(S9)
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
    "built_from": S8.name,
    "original5_copied_verbatim": ORIGINAL5,
    "biomaterials": {
        "source": HF_REPO,
        "sampling": f"per-term balanced: budget={PER_TERM_BUDGET}, cap={GLOBAL_CAP}",
        "funnel": bio_stats,
        "protection": "V3.1.0 release predictor, score >= 0.45, all four classes ignored",
    },
    "class_weight_suggestion": dict(zip(CLASSES, class_weight)),
    "class_weight_train_span_counts": {cls: train_totals.get(cls, 0) for cls in CLASSES},
}
(S9 / "snapshot_meta.json").write_text(
    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"[meta] schema={SNAPSHOT_SCHEMA} total={len(all_rows)} per_dataset={per_ds}", flush=True)
print(f"[meta] splits={json.dumps(splits)}", flush=True)
print(f"[class_weight] train span counts: "
      f"{ {cls: train_totals.get(cls, 0) for cls in CLASSES} }", flush=True)
print(f"[class_weight] suggestion (inv-sqrt, mean 1, clamp [0.5, 2.0]): "
      f"{','.join(str(w) for w in class_weight)}", flush=True)
print(f"\nS9 snapshot ready: {S9}", flush=True)