"""Held-out per-dataset breakdown + ORGANIC threshold sensitivity (V3.2.0 eval).

Check 1: per-dataset TEST metrics (all datasets in the snapshot) + the
``original5`` aggregate (everything except ``biomaterials``) for the 1:1
comparison against the s7 baseline. ORGANIC on test is measured only where
ORGANIC is supervised (``class_mask``=1): polymerabstracts + biomaterials —
bc5cdr/chemu/matscholar/sofc-exp val/test carry CHEM_OR_MAT-only gold.

Check 2: ORGANIC ``tau`` sensitivity on VAL and TEST at
[0.35, 0.45, 0.55, 0.65, 0.80] (other classes kept at their calib values),
to separate "calibration chose a too-high ORGANIC threshold" from
"training lost ORGANIC capacity".

One forward pass per split; every sweep is numpy-only over the collected
arrays. Read-only: writes nothing except the optional ``--out`` JSON.

Usage:
    uv run --no-sync python scripts/eval_holdout_test.py --run runs/<ts>_full
    uv run --no-sync python scripts/eval_holdout_test.py --run runs/<ts>_full --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import torch

from chemmind.checkpoint import read_json, torch_load
from chemmind.cli.common import bootstrap, latest_run_dir
from chemmind.config import ModelConfig, TrainConfig
from chemmind.decoding import decode_threshold
from chemmind.ingestion.pipeline import load_examples
from chemmind.metrics import span_f1
from chemmind.model.network import ChemMindNet
from chemmind.training.data import ExampleStore, make_dataloader
from chemmind.taxonomy import CLASS_TO_INDEX, CLASSES, POLYABS_DATASETS

TAU_GRID_ORGANIC = (0.35, 0.45, 0.55, 0.65, 0.80)
CALIB_ORGANIC = "ORGANIC"
# The original 5 datasets — the scientific 1:1 baseline. Excludes the V3.2
# biomaterials add-on AND the V3.4 nlm-chem add-on, so the aggregate stays a
# clean comparison across s11 (original5+biomaterials) and s12 (+nlm-chem).
ORIGINAL5_DATASETS = frozenset(
    {"bc5cdr", "chemu", "matscholar", "polymerabstracts", "sofc-exp"}
)


def _org_ignored_spans(row):
    """(start, end) token spans whose ORGANIC label is ignored for this example
    (e.g. polymerabstracts MONOMER spans, stamped ORGANIC-ignored at ingest).
    Drives the check-1b lenient metric."""
    ign = row.get("span_ignored") or []
    out = set()
    for j, (ts, te) in enumerate(zip(row["span_starts"], row["span_ends"])):
        if j < len(ign) and "ORGANIC" in ign[j]:
            out.add((int(ts), int(te)))
    return out


def _collect_tagged(model, model_cfg, loader, device, rows):
    """Forward ``loader`` once; keep per-example logits/golds/masks plus the
    source dataset tag (shuffle=False preserves row order)."""
    model.eval()
    items: list[dict] = []
    idx = 0
    with torch.no_grad():
        for batch in loader:
            n = len(batch["gold_triples"])
            moved = {
                k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()
            }
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                # V3.5: route polyabs rows through the PolyabsAdapter (the batch
                # carries polyabs_mask from collate); no-op for V3.4.0 checkpoints.
                out = model(moved["buckets"], moved["byte_ids"], moved["seq_len"], None,
                            polyabs_mask=moved.get("polyabs_mask"))
            items.append(
                {
                    "logits": out.span_logits.detach().float().cpu().numpy(),
                    "span_mask": out.span_mask.cpu().numpy(),
                    "seq_len": moved["seq_len"].cpu().numpy(),
                    "golds": moved["gold_triples"],
                    "class_mask": moved["class_mask"].cpu().numpy(),
                    "datasets": [rows[idx + j]["dataset"] for j in range(n)],
                    "org_ignored": [_org_ignored_spans(rows[idx + j]) for j in range(n)],
                }
            )
            idx += n
    if idx != len(rows):
        raise RuntimeError(f"loader yielded {idx} examples, expected {len(rows)}")
    return items


def _decode_tagged(items, temperature, tau, l_max, tau_polyabs=None, polyabs_names=None):
    """Decode + collect (dataset, pred, gold, class_mask) per example.

    V3.5: when ``tau_polyabs`` is given, examples whose dataset is in
    ``polyabs_names`` are decoded at the polyabs thresholds (schema-specific
    tau_ORGANIC); the rest decode at ``tau``.
    """
    t = np.asarray(temperature, dtype=np.float32)
    names = polyabs_names if polyabs_names is not None else frozenset()
    tagged: list[tuple[str, frozenset, frozenset, np.ndarray]] = []
    for item in items:
        x = np.clip(item["logits"] / t, np.float32(-50.0), np.float32(50.0))
        probs = (1.0 / (1.0 + np.exp(-x))).astype(np.float32)
        per_example = decode_threshold(probs, item["span_mask"], item["seq_len"], l_max, tau)
        need_poly = tau_polyabs is not None and any(d in names for d in item["datasets"])
        per_example_poly = (
            decode_threshold(probs, item["span_mask"], item["seq_len"], l_max, tau_polyabs)
            if need_poly else None
        )
        for j, ents in enumerate(per_example):
            ds = item["datasets"][j]
            use = (per_example_poly[j]
                   if (per_example_poly is not None and ds in names) else ents)
            tagged.append(
                (
                    ds,
                    frozenset((e.start, e.end, e.label) for e in use),
                    item["golds"][j],
                    item["class_mask"][j],
                )
            )
    return tagged


def _f1_of(tagged):
    res = span_f1([t[1] for t in tagged], [t[2] for t in tagged], [t[3] for t in tagged])
    return res


def _load_run(args):
    bootstrap()
    run_dir = args.run
    if run_dir is None:
        best = latest_run_dir(args.run_root, "best_val.pt")
        if best is None:
            raise SystemExit("error: no run with best_val.pt under --run-root")
        run_dir = best.parent
    run_dir = Path(run_dir)
    weights = run_dir / "best_val.pt"
    calib_path = run_dir / "calib.json"
    if not weights.exists() or not calib_path.exists():
        raise SystemExit(f"error: {run_dir} needs best_val.pt + calib.json "
                         "(run chemmind-calibrate first)")
    meta = read_json(run_dir / "meta.json")
    data = Path(meta["data_snapshot"])
    calib = read_json(calib_path)
    tau = np.zeros(len(CLASSES), dtype=np.float32)
    for cls, value in calib.get("thresholds", {}).items():
        if cls in CLASS_TO_INDEX:
            tau[CLASS_TO_INDEX[cls]] = float(value)
    # V3.5: schema-specific tau — polyabs rows decode at thresholds_polyabs;
    # old calib.json (no such key) falls back to the general thresholds.
    tau_polyabs = tau.copy()
    for cls, value in calib.get("thresholds_polyabs", {}).items():
        if cls in CLASS_TO_INDEX:
            tau_polyabs[CLASS_TO_INDEX[cls]] = float(value)
    temperature = calib.get("temperature", 1.0)
    model_cfg = ModelConfig.from_dict(meta.get("model_cfg", {}) or {})
    model = ChemMindNet(model_cfg)
    model.load_state_dict(torch_load(weights)["model"])
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    return run_dir, data, model, model_cfg, device, temperature, tau, tau_polyabs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval_holdout_test",
        description="Per-dataset held-out breakdown + ORGANIC tau sensitivity.",
    )
    parser.add_argument("--run", type=Path, default=None,
                        help="run dir (default: latest with best_val.pt)")
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, default=None,
                        help="optional JSON output path")
    args = parser.parse_args(argv)

    run_dir, data, model, model_cfg, device, temperature, tau_calib, tau_polyabs_calib = _load_run(args)
    rows = load_examples(data)
    val_rows = [r for r in rows if r.get("split") == "val"]
    test_rows = [r for r in rows if r.get("split") == "test"]
    print(f"run={run_dir} snapshot={data} device={device}")
    print(f"val rows={len(val_rows)}  test rows={len(test_rows)}")

    train_cfg = TrainConfig(batch_size=args.batch_size, num_workers=0, device=device)
    dataset_ids = {k: int(v) for k, v in read_json(run_dir / "meta.json")["dataset_ids"].items()}
    l_max = model_cfg.l_max

    def collect(rs):
        loader = make_dataloader(ExampleStore(rs), model_cfg, train_cfg, dataset_ids,
                                 shuffle=False, num_workers=0)
        return _collect_tagged(model, model_cfg, loader, device, rs)

    test_items = collect(test_rows)
    val_items = collect(val_rows)

    # ---- check 1: per-dataset TEST breakdown at calib (T, tau) -------------
    tagged_test = _decode_tagged(test_items, temperature, tau_calib, l_max,
                                 tau_polyabs_calib, POLYABS_DATASETS)
    groups: dict[str, list] = defaultdict(list)
    for rec in tagged_test:
        groups[rec[0]].append(rec)
    overall = _f1_of(tagged_test)
    original5 = _f1_of([r for r in tagged_test if r[0] in ORIGINAL5_DATASETS])
    report: dict = {
        "run": str(run_dir),
        "snapshot": str(data),
        "device": device,
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "check1": {
            "overall": overall,
            "original5": original5,
            "per_dataset": {},
        },
        "check2": {"val": {}, "test": {}},
    }
    print("\n== CHECK 1: per-dataset TEST (calibrated T/tau) ==")
    print(f"overall (all datasets): macro_f1={overall['macro_f1']:.4f}  "
          + "  ".join(f"{c}={overall['per_class'][c]['f1']:.4f}" for c in CLASSES))
    print(f"original5 aggregate:    macro_f1={original5['macro_f1']:.4f}  "
          + "  ".join(f"{c}={original5['per_class'][c]['f1']:.4f}" for c in CLASSES)
          + "   (s7 1:1 baseline: 0.5025)")
    for ds in sorted(groups):
        res = _f1_of(groups[ds])
        n = len(groups[ds])
        report["check1"]["per_dataset"][ds] = {"n_rows": n, **res}
        print(f"\n  {ds} (n={n}): macro_f1={res['macro_f1']:.4f}")
        for c in CLASSES:
            pc = res["per_class"][c]
            print(f"    {c:12s} F1={pc['f1']:.4f} P={pc['precision']:.4f} "
                  f"R={pc['recall']:.4f} tp={pc['tp']} fp={pc['fp']} fn={pc['fn']}")

    # ---- check 1b: polymerabstracts ORGANIC dual metric (MONOMER-lenient) ----
    # polymerabstracts stamps MONOMER spans ORGANIC-ignored at ingest, so a
    # predicted ORGANIC on a MONOMER span is a strict-mode FP but should not be
    # penalized (the annotation deliberately withheld ORGANIC). Report both.
    org_i = CLASS_TO_INDEX[CALIB_ORGANIC]
    org_ignored_flat = [oi for item in test_items for oi in item["org_ignored"]]
    assert len(org_ignored_flat) == len(tagged_test)
    strict = {"tp": 0, "fp": 0, "fn": 0}
    lenient = {"tp": 0, "fp": 0, "fn": 0}
    for rec, org_ign in zip(tagged_test, org_ignored_flat):
        if rec[0] != "polymerabstracts" or float(rec[3][org_i]) != 1.0:
            continue
        gold_o = {(s, e) for (s, e, lbl) in rec[2] if lbl == CALIB_ORGANIC}
        pred_strict = {(s, e) for (s, e, lbl) in rec[1] if lbl == CALIB_ORGANIC}
        pred_lenient = {se for se in pred_strict if se not in org_ign}
        strict["tp"] += len(pred_strict & gold_o)
        strict["fp"] += len(pred_strict - gold_o)
        strict["fn"] += len(gold_o - pred_strict)
        lenient["tp"] += len(pred_lenient & gold_o)
        lenient["fp"] += len(pred_lenient - gold_o)
        lenient["fn"] += len(gold_o - pred_lenient)

    def _prf1b(d):
        p = d["tp"] / (d["tp"] + d["fp"]) if (d["tp"] + d["fp"]) else 0.0
        r = d["tp"] / (d["tp"] + d["fn"]) if (d["tp"] + d["fn"]) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return {"precision": p, "recall": r, "f1": f, **d}

    report["check1b"] = {
        "polymerabstracts_organic_strict": _prf1b(strict),
        "polymerabstracts_organic_lenient": _prf1b(lenient),
    }
    ss, ls = _prf1b(strict), _prf1b(lenient)
    print("\n== CHECK 1b: polymerabstracts ORGANIC dual metric ==")
    print(f"  strict (MONOMER ORGANIC pred = FP):      P={ss['precision']:.4f} "
          f"R={ss['recall']:.4f} F1={ss['f1']:.4f}  "
          f"tp={strict['tp']} fp={strict['fp']} fn={strict['fn']}")
    print(f"  lenient (MONOMER ORGANIC-ignored != FP): P={ls['precision']:.4f} "
          f"R={ls['recall']:.4f} F1={ls['f1']:.4f}  "
          f"tp={lenient['tp']} fp={lenient['fp']} fn={lenient['fn']}")

    # ---- check 2: ORGANIC tau sweep on VAL and TEST ------------------------
    org_idx = CLASS_TO_INDEX[CALIB_ORGANIC]
    print(f"\n== CHECK 2: ORGANIC tau sensitivity (calib tau={tau_calib[org_idx]:.2f}) ==")
    for split_name, items in (("val", val_items), ("test", test_items)):
        report["check2"][split_name] = {}
        print(f"\n  [{split_name}]")
        print(f"  {'tau':>5s} | {'ORG F1':>7s} {'P':>6s} {'R':>6s} {'tp':>4s} {'fp':>4s} "
              f"{'fn':>4s} | {'macro':>7s}")
        for tau_org in TAU_GRID_ORGANIC:
            tau_s = tau_calib.copy()
            tau_s[org_idx] = float(tau_org)
            tau_poly_s = tau_polyabs_calib.copy()
            tau_poly_s[org_idx] = float(tau_org)
            tagged = _decode_tagged(items, temperature, tau_s, l_max,
                                    tau_poly_s, POLYABS_DATASETS)
            res = _f1_of(tagged)
            pc = res["per_class"][CALIB_ORGANIC]
            marker = " <- calib" if abs(tau_org - tau_calib[org_idx]) < 1e-9 else ""
            print(f"  {tau_org:5.2f} | {pc['f1']:7.4f} {pc['precision']:6.4f} "
                  f"{pc['recall']:6.4f} {pc['tp']:4d} {pc['fp']:4d} {pc['fn']:4d} "
                  f"| {res['macro_f1']:7.4f}{marker}")
            report["check2"][split_name][f"{tau_org:.2f}"] = {
                "organic": pc, "macro_f1": res["macro_f1"],
            }
        # gold ORGANIC span count on this split (supervised rows only)
        n_gold = sum(
            len({(s, e) for (s, e, lbl) in g if lbl == CALIB_ORGANIC})
            for rec in _decode_tagged(items, temperature, tau_calib, l_max)
            for g in [rec[2]]
            if float(rec[3][org_idx]) == 1.0
        )
        print(f"  gold ORGANIC spans (supervised rows): {n_gold}")
        report["check2"][split_name]["gold_organic_spans"] = n_gold

    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())