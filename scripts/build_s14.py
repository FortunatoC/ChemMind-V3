"""Build the s14 snapshot: V3.6 carryover of s13 + the polydb-organic restamp.

s14 = the seven s13 datasets (original5 + biomaterials + nlm-chem) carried
VERBATIM — val/test byte-identical to s13 so the 1:1 scientific comparison
stays honest — PLUS ``polydb-organic`` carried from s13 with its per-row
``tier_weight`` restamped to the current taxonomy value (0.4 -> 0.3).

V3.6 Lever 3: polydb-organic ORGANIC-only silver was dragging the shared
backbone's ORGANIC channel off biomaterials (V3.5 biomaterials ORGANIC 0.904
vs 0.947 in V3.4). Down-weighting it (0.3) + training with
``--oversample biomaterials=2`` restores the balance. No new data is downloaded
or mined: polydb-organic rows are identical to s13 except the loss weight, and
val/test of the seven carried datasets are untouched (zero test leakage).

Schema bump 13 -> 14. Run on CPU (data-only; no training):
    uv run --no-sync python scripts/build_s14.py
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
sys.path.insert(0, str(REPO / "scripts"))
from chemmind.config import PipelineConfig
from chemmind.ingestion.pipeline import _write_dataset_chunks, load_examples
from chemmind.ingestion.weak_bridge import count_span_classes
from chemmind.taxonomy import CLASSES, dataset_mask, tier_weight
from check_edge_cases import check_snapshot
from measure_lmax_recovery import measure_snapshot

S13 = REPO / "data/processed/s13_2026.12.26_1b4dff"
ORIGINAL5 = ["bc5cdr", "chemu", "matscholar", "polymerabstracts", "sofc-exp"]
CARRYOVER = ORIGINAL5 + ["biomaterials", "nlm-chem"]
RESTAMP = "polydb-organic"
SCHEMA = 14

if not S13.exists():
    raise SystemExit(f"error: s13 snapshot not found: {S13}")

pipe_cfg = PipelineConfig()
# Deterministic s14 directory name (schema + the single restamp source).
payload = json.dumps(
    {
        "schema": SCHEMA,
        "pipe_cfg": pipe_cfg.to_dict(),
        "sources": [{"dataset": RESTAMP, "fmt": "s13-carryover-tierweight-restamp"}],
        "label_maps": {},
    },
    sort_keys=True,
)
digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:6]
S14 = (REPO / "data/processed"
       / f"s{SCHEMA}_{date.today().strftime('%Y.%m.%d')}_{digest}")
if S14.exists():
    print(f"[warn] removing existing {S14} (rebuild)", flush=True)
    shutil.rmtree(S14)
S14.mkdir(parents=True, exist_ok=True)
print(f"S14 = {S14} (schema {SCHEMA})", flush=True)

# 1) carry the seven s13 datasets VERBATIM (val/test byte-identical to s13).
for ds in CARRYOVER:
    rows = load_examples(S13 / ds)
    n = _write_dataset_chunks(rows, ds, S14 / ds, pipe_cfg.chunk_size)
    print(f"[{ds}] carried {n} rows verbatim from s13", flush=True)

# 2) polydb-organic: carry from s13, restamp per-row tier_weight -> taxonomy.
new_w = tier_weight(RESTAMP)
old_w = None
rows = load_examples(S13 / RESTAMP)
restamped = 0
for r in rows:
    if old_w is None:
        old_w = r.get("tier_weight")
    if r.get("tier_weight") != new_w:
        r["tier_weight"] = new_w
        restamped += 1
n = _write_dataset_chunks(rows, RESTAMP, S14 / RESTAMP, pipe_cfg.chunk_size)
print(f"[{RESTAMP}] carried {n} rows from s13; restamped tier_weight "
      f"{old_w} -> {new_w} on {restamped} rows", flush=True)

# 3) conflicts: carry s13's report verbatim (the restamp adds no conflicts).
shutil.copyfile(S13 / "conflicts.json", S14 / "conflicts.json")

# 4) snapshot metadata + class_weight over the combined snapshot.
all_rows = load_examples(S14)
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
    "built_from": S13.name,
    "interventions": {
        "carryover_verbatim_from_s13": CARRYOVER,
        RESTAMP: {
            "action": "s13 carryover + per-row tier_weight restamp (no re-mining)",
            "tier_weight_from": old_w,
            "tier_weight_to": new_w,
            "restamped_rows": restamped,
            "dataset_mask": list(dataset_mask(RESTAMP)),
            "rationale": ("V3.6 Lever 3: polydb-organic ORGANIC-only silver dragged "
                          "the shared backbone ORGANIC off biomaterials; down-weight "
                          "+ train with --oversample biomaterials=2"),
            "mention_excluded": True,
        },
        "schema_bump": "13->14",
        "v36_levers": {
            "l_max": 12,
            "ssl": "scripts/pretrain_ssl.py + chemmind-train --init-backbone",
            "polyabs_adapter_vectorized": True,
        },
    },
    "class_weight_suggestion": dict(zip(CLASSES, class_weight)),
    "class_weight_train_span_counts": {cls: train_totals.get(cls, 0) for cls in CLASSES},
}
(S14 / "snapshot_meta.json").write_text(
    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"[meta] schema={SCHEMA} total={len(all_rows)} per_dataset={per_ds}", flush=True)
print(f"[meta] splits={json.dumps(splits)}", flush=True)
print(f"[class_weight] train span counts: "
      f"{ {cls: train_totals.get(cls, 0) for cls in CLASSES} }", flush=True)
print(f"[class_weight] suggestion (inv-sqrt, mean 1, clamp [0.5, 2.0]): "
      f"{','.join(str(w) for w in class_weight)}", flush=True)

# 5) invariants: carried val/test byte-identical to s13; polydb-organic identical
#    to s13 except the restamped tier_weight.
def _row_sig(r: dict, drop: tuple[str, ...] = ()) -> str:
    body = {k: v for k, v in r.items() if k not in drop}
    return json.dumps({k: body[k] for k in sorted(body)}, sort_keys=True, default=str)

mismatches = []
for ds in CARRYOVER:
    s13_vt = sorted(_row_sig(r) for r in load_examples(S13 / ds)
                    if r["split"] in ("val", "test"))
    s14_vt = sorted(_row_sig(r) for r in load_examples(S14 / ds)
                    if r["split"] in ("val", "test"))
    ok = s13_vt == s14_vt
    print(f"[verify] {ds} val/test byte-identical to s13: {ok} ({len(s14_vt)} rows)",
          flush=True)
    if not ok:
        mismatches.append(ds)

s13_po = sorted(_row_sig(r, drop=("tier_weight",)) for r in load_examples(S13 / RESTAMP))
s14_po = sorted(_row_sig(r, drop=("tier_weight",)) for r in load_examples(S14 / RESTAMP))
po_ok = s13_po == s14_po
print(f"[verify] {RESTAMP} rows identical to s13 except tier_weight: {po_ok} "
      f"({len(s14_po)} rows)", flush=True)
if mismatches or not po_ok:
    raise RuntimeError(f"carryover invariant violated: mismatches={mismatches} "
                       f"po_ok={po_ok}")

# 6) V3.6 measurements: L>8 vs L>12 recovery (L_max=12) + edge-case checks.
lmax = measure_snapshot(S14, "train")
edge = check_snapshot(S14)
tot = {k: sum(d[k] for d in lmax.values())
       for k in ("total", "gt_old", "recovered", "extreme")}
recov_pct = 100.0 * tot["recovered"] / tot["gt_old"] if tot["gt_old"] else 0.0
print(f"[lmax] train L>8={tot['gt_old']} recovered(8<L<=12)={tot['recovered']} "
      f"({recov_pct:.1f}%) still L>12={tot['extreme']}", flush=True)
for ds, d in sorted(lmax.items()):
    rp = 100.0 * d["recovered"] / d["gt_old"] if d["gt_old"] else 0.0
    print(f"       {ds:<18} L>8={d['gt_old']:>5} recov={d['recovered']:>5} "
          f"({rp:5.1f}%) L>12={d['extreme']:>5}", flush=True)
print(f"[edge] {json.dumps(edge)}", flush=True)

# 7) verification report artifact.
report = {
    "schema": SCHEMA,
    "snapshot": S14.name,
    "built_from": S13.name,
    "restamp": {"dataset": RESTAMP, "tier_weight_from": old_w,
                "tier_weight_to": new_w, "restamped_rows": restamped},
    "per_dataset_rows": per_ds,
    "splits": splits,
    "class_weight_suggestion": dict(zip(CLASSES, class_weight)),
    "class_weight_train_span_counts": {cls: train_totals.get(cls, 0) for cls in CLASSES},
    "lmax_recovery_train": lmax,
    "lmax_recovery_total": tot,
    "lmax_recovery_pct": round(recov_pct, 1),
    "edge_checks": edge,
}
(REPO / "reports" / "s14_carryover_report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
)
print("[report] wrote reports/s14_carryover_report.json", flush=True)
print(f"\nS14 snapshot ready: {S14}", flush=True)