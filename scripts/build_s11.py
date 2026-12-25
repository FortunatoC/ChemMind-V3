"""Build the s11 snapshot from s10 + the V3.3.1 biomaterials dictionary expansion.

s11 = s10 with ONE data intervention (the code fixes live in ``chemmind/``):

  **biomaterials dictionary expansion** — GO / MWCNT / MWCNTs / SWCNT / SWCNTs /
  carbon nanotubes (``_CERAMIC``), PDA / polyvinyl alcohol / polylactic acid /
  poly(ethylene glycol) (``_POLYMER``), and DOX + ~16 standard biomedical
  organics/crosslinkers (``_BIOACTIVE``) are added to ``BIOMATERIALS_TERMS`` as
  clean positives. They were protection-only spans in s9 (V3.1.0 predictor,
  1993 protected spans) and lost that protection in s10 when the protection
  predictor changed to V3.2.0 (105 protected spans). Making them dictionary
  positives supervises them directly instead of relying on the (weaker)
  protection pass, and adds honest ORGANIC supervision via the bioactives.

original5 is carried VERBATIM from s10 (no re-bridge, no offset patch — s10
already applied both), so the val/test labels are byte-identical to s10 and the
original5 comparison stays scientifically honest. Schema 10 -> 11; existing s10
snapshots keep schema 10 (resume-safety rejects cross-schema resumes by design).

Usage: uv run --env-file .env --no-sync python scripts/build_s11.py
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

S10 = REPO / "data/processed/s10_2026.12.24_fa11fa"
ORIGINAL5 = ["bc5cdr", "chemu", "matscholar", "polymerabstracts", "sofc-exp"]
PER_TERM_BUDGET = 70
GLOBAL_CAP = 4500

# s11 dictionary additions (provenance; mirrored in chemmind/ingestion/biomaterials.py)
S11_CERAMIC = ["go", "mwcnts", "mwcnt", "swcnts", "swcnt", "carbon nanotubes"]
S11_POLYMER = ["pda", "polyvinyl alcohol", "polylactic acid",
               "poly(ethylene glycol)", "polyethylene glycol"]
S11_BIOACTIVE = ["dox", "paclitaxel", "metformin", "aspirin", "lidocaine",
                 "ciprofloxacin", "amoxicillin", "citric acid", "lactic acid",
                 "glycolic acid", "edc", "nhs", "riboflavin", "beta-carotene",
                 "cholic acid", "sorbitol", "mannitol"]

pipe_cfg = PipelineConfig()
# sources mirror the s10 digest set; schema 11 rides in the snapshot_name digest.
bc5cdr_src = SourceSpec(dataset="bc5cdr", fmt="bioc", path="/tmp/CDR_TrainingSet.BioC.xml")
sofc_src = SourceSpec(dataset="sofc-exp", fmt="hf", hf_repo="open-mixb/sofc-exp")
bio_src = SourceSpec(dataset="biomaterials", fmt="biomaterials",
                     hf_repo="lamm-mit/bio-materials-text-60K")
label_maps: dict[str, dict[str, tuple[str, ...]]] = {
    "bc5cdr": {"CHEMICAL": ("CHEM_OR_MAT",)},
}

S11 = REPO / "data/processed" / snapshot_name(
    pipe_cfg, [bc5cdr_src, sofc_src, bio_src], label_maps
)
if S11.exists():
    print(f"[warn] removing existing {S11} (rebuild)", flush=True)
    shutil.rmtree(S11)
S11.mkdir(parents=True, exist_ok=True)
print(f"S11 = {S11} (schema {SNAPSHOT_SCHEMA})", flush=True)


# 1) original5: carried VERBATIM from s10 (no re-bridge / offset patch — s10
#    already applied both), so the val/test labels are unchanged vs s10.
for ds in ORIGINAL5:
    rows = load_examples(S10 / ds)
    n = _write_dataset_chunks(rows, ds, S11 / ds, pipe_cfg.chunk_size)
    print(f"[{ds}] carried {n} rows verbatim from s10", flush=True)


# 2) biomaterials: balanced per-term rebuild with the s11 dictionary expansion
#    (V3.2.0 release as the false-negative protection predictor).
from chemmind.ingestion.biomaterials import (
    BIOMATERIALS_DATASET, HF_REPO, _norm_surface, build_biomaterials_rows,
    load_control_texts, load_hf_texts, make_release_predictor,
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
    bio_rows, BIOMATERIALS_DATASET, S11 / BIOMATERIALS_DATASET, pipe_cfg.chunk_size
)
print(f"[biomaterials] wrote {n} rows; funnel={json.dumps(bio_stats)}", flush=True)


# 3) conflicts + snapshot metadata + class_weight suggestion.
shutil.copyfile(S10 / "conflicts.json", S11 / "conflicts.json")

all_rows = load_examples(S11)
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
    "built_from": S10.name,
    "interventions": {
        "biomaterials_dictionary_expansion_s11": {
            "ceramic": S11_CERAMIC,
            "polymer": S11_POLYMER,
            "bioactive": S11_BIOACTIVE,
        },
        "original5_carried_verbatim_from_s10": ORIGINAL5,
        "schema_bump": "10->11",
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
(S11 / "snapshot_meta.json").write_text(
    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"[meta] schema={SNAPSHOT_SCHEMA} total={len(all_rows)} per_dataset={per_ds}", flush=True)
print(f"[meta] splits={json.dumps(splits)}", flush=True)
print(f"[class_weight] train span counts: "
      f"{ {cls: train_totals.get(cls, 0) for cls in CLASSES} }", flush=True)
print(f"[class_weight] suggestion (inv-sqrt, mean 1, clamp [0.5, 2.0]): "
      f"{','.join(str(w) for w in class_weight)}", flush=True)

# s11b: per-split positive-span totals + bioactive positive counts (verification).
split_totals: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
for r in all_rows:
    for labels in r["span_labels"]:
        for cls in labels:
            split_totals[r["split"]][cls] += 1
for s in ("train", "val", "test"):
    print(f"[class_totals] {s}: "
          + ", ".join(f"{cls}={split_totals[s].get(cls, 0)}" for cls in CLASSES),
          flush=True)

BIO_POS_TERMS = ["paclitaxel", "aspirin", "ciprofloxacin", "amoxicillin",
                 "citric acid", "lactic acid", "glycolic acid", "edc", "nhs",
                 "riboflavin", "sorbitol", "mannitol", "dox", "curcumin",
                 "doxorubicin", "genipin"]
bio_ds_rows = [r for r in all_rows if r["dataset"] == BIOMATERIALS_DATASET]
for term in BIO_POS_TERMS:
    cnt = 0
    for r in bio_ds_rows:
        labs = r["span_labels"]
        for j, surf in enumerate(r["span_surfaces"]):
            if _norm_surface(surf) == term and "ORGANIC" in labs[j]:
                cnt += 1
    print(f"[bio-positive] {term}: {cnt}", flush=True)

print(f"\nS11 snapshot ready: {S11}", flush=True)