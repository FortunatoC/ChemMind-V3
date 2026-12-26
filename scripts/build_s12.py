"""Build the s12 snapshot from s11 + the NLM-Chem drug/chemical NER corpus.

s12 = s11 with ONE data intervention (the code fixes live in ``chemmind/``):

  **NLM-Chem ingestion** — the NLM-Chem corpus (BC7-NLMChem-corpus_v2, CC0) is
  ingested as a new ``nlm-chem`` dataset. Its single annotation type
  ``Chemical`` maps to ``CHEM_OR_MAT`` under ``dataset_mask=(0,0,0,1)``: only
  CHEM_OR_MAT is supervised, so ORGANIC/INORGANIC/POLYMER receive no gradient
  from nlm-chem rows (class_mask zeroes them) and no contradictory negatives
  are created. The Weak-Bridge promoter is deliberately NOT enabled for
  nlm-chem: its inorganic-keyword rule misfires on this vocabulary
  (benzalkonium chloride / organophosphate / phenylmethylsulfonyl fluoride ->
  INORGANIC), which would inject wrong supervision.

original5 + biomaterials are carried VERBATIM from s11 (no re-processing), so
their val/test labels are byte-identical to s11 and the original5 comparison
stays scientifically honest. Schema 11 -> 12; existing s11 snapshots keep schema
11 (resume-safety rejects cross-schema resumes by design).

Usage: uv run --no-sync python scripts/build_s12.py
"""
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path("/home/pc/Documenti/Workspace/ChemMind-V3")
sys.path.insert(0, str(REPO))
from chemmind.config import PipelineConfig
from chemmind.ingestion.pipeline import (
    SourceSpec, load_examples, count_span_classes, _write_dataset_chunks,
    snapshot_name, SNAPSHOT_SCHEMA, ingest,
)
from chemmind.taxonomy import CLASSES, dataset_mask

S11 = REPO / "data/processed/s11_2026.12.25_45e86d"
ORIGINAL5 = ["bc5cdr", "chemu", "matscholar", "polymerabstracts", "sofc-exp"]
BIOMATERIALS = "biomaterials"
CARRYOVER = ORIGINAL5 + [BIOMATERIALS]

# NLM-Chem: three preprocessed BioC files (encoding="UTF-8"), one dataset key.
NLM_DIR = REPO / "data/raw/nlmchem"
nlm_sources = [
    SourceSpec(dataset="nlm-chem", fmt="bioc",
               path=str(NLM_DIR / "nlmchem-train.BioC.xml")),
    SourceSpec(dataset="nlm-chem", fmt="bioc",
               path=str(NLM_DIR / "nlmchem-dev.BioC.xml")),
    SourceSpec(dataset="nlm-chem", fmt="bioc",
               path=str(NLM_DIR / "nlmchem-test.BioC.xml")),
]
# _map_annotations normalizes raw labels with .strip().upper(), so label_map
# keys MUST be uppercase: NLM-Chem's only type "Chemical" -> "CHEMICAL". A
# mixed-case key silently drops every span as unmapped (the first s12 build
# shipped 35k zero-span rows this way).
label_maps: dict[str, dict[str, tuple[str, ...]]] = {
    "nlm-chem": {"CHEMICAL": ("CHEM_OR_MAT",)},
}

pipe_cfg = PipelineConfig()
S12 = REPO / "data/processed" / snapshot_name(pipe_cfg, nlm_sources, label_maps)
if S12.exists():
    print(f"[warn] removing existing {S12} (rebuild)", flush=True)
    shutil.rmtree(S12)
S12.mkdir(parents=True, exist_ok=True)
print(f"S12 = {S12} (schema {SNAPSHOT_SCHEMA})", flush=True)

# 1) original5 + biomaterials: carried VERBATIM from s11 (no re-processing), so
#    the val/test labels are byte-identical to s11.
for ds in CARRYOVER:
    rows = load_examples(S11 / ds)
    n = _write_dataset_chunks(rows, ds, S12 / ds, pipe_cfg.chunk_size)
    print(f"[{ds}] carried {n} rows verbatim from s11", flush=True)

# 2) nlm-chem: fresh ingestion (parse BioC -> tier dedup -> process -> chunks).
#    apply_weak_bridge is a no-op (nlm-chem not in WEAK_BRIDGE_DATASETS);
#    dataset_mask=(0,0,0,1) supervises CHEM_OR_MAT only.
report = ingest(nlm_sources, S12, pipe_cfg, label_maps=label_maps, n_proc=4)
print(f"[nlm-chem] ingested: docs_in={report.n_docs_in} "
      f"kept={report.n_docs_kept} examples={report.n_examples}", flush=True)

# 2b) nlm-chem negative-flooding guard: cap the ZERO-SPAN train rows. NLM-Chem
#     is ~52% empty on train (rows with no CHEM_OR_MAT span). Left unfiltered,
#     those rows inject pure CHEM_OR_MAT negatives that drown the positive
#     supervision and bias the MentionnessHead toward "no entity" — the same
#     failure mode _filter_sofc_rows() fixes for sofc-exp (~97% empty). Keep EVERY
#     span-bearing train row + a deterministic 1:3 subsample of the empty train
#     rows (sofc-exp precedent, tuned to NLM-Chem's milder emptiness). val/test
#     stay untouched (honest eval on the natural distribution); carryover is
#     unaffected. Only zero-span rows are dropped, so span counts — and thus the
#     class_weight suggestion — are unchanged.
_nl_rows = load_examples(S12 / "nlm-chem")
_nl_train_span = [r for r in _nl_rows
                  if r["split"] == "train" and any(r["span_labels"])]
_nl_train_empty = [r for r in _nl_rows
                   if r["split"] == "train" and not any(r["span_labels"])]
_nl_holdout = [r for r in _nl_rows if r["split"] != "train"]
_nl_keep = min(len(_nl_train_empty), len(_nl_train_span) // 3)  # 1 empty per 3 span rows
_nl_sampled = random.Random(42).sample(
    sorted(_nl_train_empty, key=lambda r: r["id"]), _nl_keep)
_nl_kept = _nl_train_span + _nl_sampled + _nl_holdout
shutil.rmtree(S12 / "nlm-chem")
_nl_n = _write_dataset_chunks(_nl_kept, "nlm-chem", S12 / "nlm-chem", pipe_cfg.chunk_size)
print(f"[nlm-chem] empty-train cap: span={len(_nl_train_span)} "
      f"empty {len(_nl_train_empty)} -> {_nl_keep} (1:3) "
      f"holdout={len(_nl_holdout)} kept_total={_nl_n}", flush=True)

# 3) conflicts: carry s11's report verbatim. nlm-chem is a single clean source
#    (ingest() wrote an nlm-chem-only conflicts.json, which we replace).
shutil.copyfile(S11 / "conflicts.json", S12 / "conflicts.json")

# 4) snapshot metadata + class_weight suggestion over the COMBINED snapshot.
all_rows = load_examples(S12)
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
    "built_from": S11.name,
    "interventions": {
        "nlm_chem_ingestion_s12": {
            "source": "BC7-NLMChem-corpus_v2 (CC0)",
            "label_map": {"CHEMICAL": ("CHEM_OR_MAT",)},
            "dataset_mask": list(dataset_mask("nlm-chem")),
            "weak_bridge": "disabled (inorganic-keyword rule misfires on this vocab)",
        },
        "original5_carried_verbatim_from_s11": ORIGINAL5,
        "biomaterials_carried_verbatim_from_s11": True,
        "schema_bump": "11->12",
    },
    "class_weight_suggestion": dict(zip(CLASSES, class_weight)),
    "class_weight_train_span_counts": {cls: train_totals.get(cls, 0) for cls in CLASSES},
}
(S12 / "snapshot_meta.json").write_text(
    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"[meta] schema={SNAPSHOT_SCHEMA} total={len(all_rows)} per_dataset={per_ds}", flush=True)
print(f"[meta] splits={json.dumps(splits)}", flush=True)
print(f"[class_weight] train span counts: "
      f"{ {cls: train_totals.get(cls, 0) for cls in CLASSES} }", flush=True)
print(f"[class_weight] suggestion (inv-sqrt, mean 1, clamp [0.5, 2.0]): "
      f"{','.join(str(w) for w in class_weight)}", flush=True)

# 5) invariant check: carried original5 + biomaterials val/test rows must be
#    byte-identical to s11 (the scientific comparison stays honest).
def _row_sig(r: dict) -> str:
    return json.dumps({k: r[k] for k in sorted(r)}, sort_keys=True, default=str)

mismatches = []
for ds in CARRYOVER:
    s11_vt = sorted(_row_sig(r) for r in load_examples(S11 / ds)
                    if r["split"] in ("val", "test"))
    s12_vt = sorted(_row_sig(r) for r in load_examples(S12 / ds)
                    if r["split"] in ("val", "test"))
    ok = s11_vt == s12_vt
    print(f"[verify] {ds} val/test byte-identical to s11: {ok} "
          f"({len(s12_vt)} rows)", flush=True)
    if not ok:
        mismatches.append(ds)
if mismatches:
    raise RuntimeError(f"val/test NOT byte-identical for: {mismatches}")

print(f"\nS12 snapshot ready: {S12}", flush=True)