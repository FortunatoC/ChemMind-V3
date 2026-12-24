"""``eval_holdout_test.py`` — unbiased final evaluation on the held-out test split.

The test split is stamped at ingestion time (document-level hash split, schema>=4)
and is never used for training or calibration. This script loads a run's
``best_val.pt`` + ``calib.json`` (T_c/tau_c tuned on the *validation* split),
decodes the **test** split with the per-class-occupancy resolver, and reports
per-class P/R/F1 + masked BCE NLL — the final quality-gate numbers.

Run (from the repo root, after ``chemmind-train`` + ``chemmind-calibrate``)::

    uv run --env-file .env --no-sync python scripts/eval_holdout_test.py \
        --run runs/<ts>_full --device cuda

Decoding + metrics reuse :mod:`chemmind.calibration` internals so the test
numbers are produced by exactly the same resolver / span_f1 / NLL masking as
calibration — only the split and the fixed (T_c, tau_c) differ.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Reused from calibration so test metrics match calibration's decode/metric path.
from chemmind.calibration import _class_nll_at, _result_at, collect_val_arrays
from chemmind.checkpoint import atomic_write_json, read_json, torch_load
from chemmind.cli.common import bootstrap
from chemmind.config import ModelConfig, TrainConfig
from chemmind.ingestion.pipeline import load_examples
from chemmind.model.network import ChemMindNet
from chemmind.taxonomy import CLASSES
from chemmind.training.data import ExampleStore, make_dataloader, split_by_column


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval-holdout-test",
        description="Per-class P/R/F1 + NLL of the calibrated model on the held-out "
                    "test split (stamped at ingest; never trained on or calibrated on).",
    )
    parser.add_argument("--run", type=Path, required=True,
                        help="run dir containing best_val.pt, calib.json, meta.json")
    parser.add_argument("--data", type=Path, default=None,
                        help="snapshot dir (default: run meta.json data_snapshot)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, default=None,
                        help="optional path to write the JSON result")
    args = parser.parse_args(argv)

    bootstrap()
    run_dir = args.run
    meta_path = run_dir / "meta.json"
    if not meta_path.exists():
        print(f"error: missing {meta_path}", file=sys.stderr)
        return 2
    meta = read_json(meta_path)
    data = args.data or Path(meta["data_snapshot"])

    weights = run_dir / "best_val.pt"
    calib_path = run_dir / "calib.json"
    for path in (weights, calib_path):
        if not path.exists():
            print(f"error: missing {path} — run chemmind-train + chemmind-calibrate first",
                  file=sys.stderr)
            return 2
    calib = read_json(calib_path)

    rows = load_examples(data)
    if not rows:
        print(f"error: no examples in {data}", file=sys.stderr)
        return 2
    _train, _val, test_rows = split_by_column(rows)
    if not test_rows:
        print("error: snapshot has no test split "
              "(needs schema>=4 and test_fraction>0 at ingest)", file=sys.stderr)
        return 2

    model_cfg = (ModelConfig.from_dict(meta["model_cfg"])
                 if "model_cfg" in meta else ModelConfig())
    dataset_ids = {k: int(v) for k, v in meta["dataset_ids"].items()}

    model = ChemMindNet(model_cfg)
    model.load_state_dict(torch_load(weights)["model"])

    train_cfg = TrainConfig(batch_size=args.batch_size, num_workers=0, device=args.device)
    test_loader = make_dataloader(
        ExampleStore(test_rows), model_cfg, train_cfg, dataset_ids,
        shuffle=False, num_workers=0,
    )
    device = train_cfg.resolved_device()
    model = model.to(device)

    batches = collect_val_arrays(model, model_cfg, test_loader, device)
    temperature = calib["temperature"]  # per-class T_c (list of len(CLASSES))
    tau = np.array([calib["thresholds"][cls] for cls in CLASSES], dtype=np.float32)

    f1 = _result_at(batches, temperature, tau, model_cfg.l_max)
    nll = {CLASSES[c]: _class_nll_at(batches, temperature, c)
           for c in range(len(CLASSES))}

    per_class: dict[str, dict] = {}
    for cls in CLASSES:
        pc = f1["per_class"][cls]
        per_class[cls] = {
            "precision": pc["precision"],
            "recall": pc["recall"],
            "f1": pc["f1"],
            "tp": pc["tp"],
            "fp": pc["fp"],
            "fn": pc["fn"],
            "nll": nll[cls],
        }

    # Per-dataset breakdown: identical decode/metric path, rows filtered by
    # dataset. The test split is stamped at ingest and never trained/calibrated
    # on, so these are unbiased per-source numbers.
    per_ds: dict[str, dict] = {}
    by_ds: dict[str, list] = {}
    for r in test_rows:
        by_ds.setdefault(r["dataset"], []).append(r)
    for ds_name in sorted(by_ds):
        ds_loader = make_dataloader(
            ExampleStore(by_ds[ds_name]), model_cfg, train_cfg, dataset_ids,
            shuffle=False, num_workers=0,
        )
        ds_batches = collect_val_arrays(model, model_cfg, ds_loader, device)
        ds_f1 = _result_at(ds_batches, temperature, tau, model_cfg.l_max)
        per_ds[ds_name] = {
            "n_rows": len(by_ds[ds_name]),
            "macro_f1": ds_f1["macro_f1"],
            "per_class": {
                cls: {
                    "f1": ds_f1["per_class"][cls]["f1"],
                    "precision": ds_f1["per_class"][cls]["precision"],
                    "recall": ds_f1["per_class"][cls]["recall"],
                }
                for cls in CLASSES
            },
        }

    result = {
        "run": str(run_dir),
        "snapshot": str(data),
        "n_test_rows": len(test_rows),
        "calibration": {
            "temperature": temperature,
            "thresholds": calib["thresholds"],
        },
        "test": {
            "per_class": per_class,
            "macro_f1": f1["macro_f1"],
        },
        "per_dataset": per_ds,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out:
        atomic_write_json(result, args.out)
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())