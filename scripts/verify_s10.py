#!/usr/bin/env python3
"""Verify the V3.3.0 (s10) deliverable on the local checkout — read-only.

Runs the full pre-training acceptance checklist and prints PASS/FAIL per check
(exits non-zero if any fails). Covers:

  * Task 4 architecture: 5 ID-CNN blocks (1,2,4,2,1) + MHSA (nhead=4),
    param budget (16.92M total / 12.8M hash / ~4.12M backbone), and
    backward-compat (the V3.2.0 release loads strictly with use_mhsa=False).
  * s10 snapshot integrity: schema 10, 23867 rows, per-dataset/splits == s9.
  * Task 3c: no negative token_starts in s10 (s9 had 13625 such rows).
  * Task 1: ORGANIC train spans 3344 -> 4075; other classes unchanged.
  * Comparability: original5 val/test span_labels identical s9 vs s10.
  * Task 3a: alginate sub-span hard-negatives carry parent span_ignored
    (77 sub-spans, 0 of the old contradictory empty-ignored kind).

Snapshot paths are pinned to the current s9/s10 builds. Read-only: writes
nothing. Usage: uv run --no-sync python scripts/verify_s10.py
"""
import json
import sys
from pathlib import Path

REPO = Path("/home/pc/Documenti/Workspace/ChemMind-V3")
sys.path.insert(0, str(REPO))
from chemmind.model import ChemMindNet, count_parameters
from chemmind.cli.predict import load_model_and_config
from chemmind.ingestion.pipeline import load_examples

S9 = REPO / "data/processed/s9_2026.12.24_6419ad"
S10 = REPO / "data/processed/s10_2026.12.24_fa11fa"
ORIG5 = {"bc5cdr", "chemu", "matscholar", "polymerabstracts", "sofc-exp"}

fails: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS" if cond else "FAIL"), "-", name, ("" if cond else f"<< {detail}"))
    if not cond:
        fails.append(name)


# --- Task 4: architecture -------------------------------------------------
net = ChemMindNet()
total = count_parameters(net)
ht = net.subword.embedding.weight.numel()
check("arch: 5 ID-CNN blocks (1,2,4,2,1)",
      len(net.context.blocks) == 5 and net.config.dilations == (1, 2, 4, 2, 1))
check("arch: MHSA layer on (nhead=4)", net.mhsa is not None and net.config.mhsa_heads == 4)
check("arch: param budget 16.92M total / 12.8M hash",
      total == 16_921_861 and ht == 12_800_000,
      f"total={total} hash={ht} backbone={total - ht}")
m, st = load_model_and_config(REPO / "artifacts/releases/current/model.pt")
check("backward-compat: V3.2.0 -> use_mhsa=False, 4 blocks",
      m.config.use_mhsa is False and len(m.context.blocks) == 4)
try:
    m.load_state_dict(st)  # strict
    check("backward-compat: strict load OK", True)
except Exception as e:  # noqa: BLE001
    check("backward-compat: strict load OK", False, str(e))

# --- s10 snapshot integrity ------------------------------------------------
meta10 = json.loads((S10 / "snapshot_meta.json").read_text())
meta9 = json.loads((S9 / "snapshot_meta.json").read_text())
check("s10: schema == 10", meta10["schema"] == 10, str(meta10["schema"]))
check("s10: 23867 rows", meta10["n_examples"] == 23867, str(meta10["n_examples"]))
check("s10: per_dataset == s9", meta9["per_dataset_rows"] == meta10["per_dataset_rows"])
check("s10: splits == s9", meta9["splits"] == meta10["splits"])
s9_rows, s10_rows = load_examples(S9), load_examples(S10)

# --- Task 3c: token offsets ------------------------------------------------
neg10 = sum(1 for r in s10_rows if any(x < 0 for x in (r.get("token_starts") or [])))
neg9 = sum(1 for r in s9_rows if any(x < 0 for x in (r.get("token_starts") or [])))
check("3c: token_starts >= 0 in s10", neg10 == 0, f"s9_neg={neg9} s10_neg={neg10}")

# --- Task 1: ORGANIC bridge expansion -------------------------------------
c9 = meta9.get("class_weight_train_span_counts", {})
c10 = meta10.get("class_weight_train_span_counts", {})
check("1: ORGANIC train 3344 -> 4075",
      c9.get("ORGANIC") == 3344 and c10.get("ORGANIC") == 4075,
      f"{c9.get('ORGANIC')} -> {c10.get('ORGANIC')}")
check("1: INORGANIC/POLYMER/CHEM_OR_MAT unchanged",
      all(c9.get(k) == c10.get(k) for k in ("INORGANIC", "POLYMER", "CHEM_OR_MAT")))

# --- comparability: val/test labels identical s9 vs s10 -------------------
idx9 = {(r["dataset"], r["split"], r["id"]): r for r in s9_rows}
checked = mm = miss = 0
for r in s10_rows:
    ds, sp = r["dataset"], r["split"]
    if ds not in ORIG5 or sp == "train":
        continue
    r9 = idx9.get((ds, sp, r["id"]))
    if r9 is None:
        miss += 1
        continue
    checked += 1
    if [list(x) for x in r9["span_labels"]] != [list(x) for x in r["span_labels"]]:
        mm += 1
check("cmp: original5 val/test labels identical", mm == 0 and miss == 0,
      f"checked={checked} mismatch={mm} missing={miss}")

# --- Task 3a: alginate sub-span hard-negatives ----------------------------
bio = [r for r in s10_rows if r["dataset"] == "biomaterials"]
sub_neg = old_bug = standalone = 0
for r in bio:
    for j, s in enumerate(r.get("span_surfaces") or []):
        if s.strip().lower() != "alginate":
            continue
        lab, ig = r["span_labels"][j], r["span_ignored"][j]
        if lab:
            standalone += 1
        elif ig:
            sub_neg += 1
        else:
            old_bug += 1
check("3a: alginate sub-span hard-negatives", sub_neg == 77 and old_bug == 0,
      f"sub_neg={sub_neg} old_bug={old_bug} standalone={standalone}")

print()
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)