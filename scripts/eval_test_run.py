"""Evaluate a trained run's ``best_val.pt`` on the snapshot's held-out TEST
split with the run's ``calib.json`` parameters (per-class temperature +
thresholds), writing ``<run>/test_eval.json`` — the format ``scripts/
package_release.py`` consumes for ``metrics_test``.

This is a read-only evaluation tool: it never trains, never modifies the run
except for the output JSON, and works on any snapshot with a ``split`` column.

Usage:
    uv run --no-sync python scripts/eval_test_run.py runs/<ts>_full
    uv run --no-sync python scripts/eval_test_run.py --run runs/<ts>_full --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import torch

from chemmind.calibration import _result_at, collect_val_arrays
from chemmind.checkpoint import read_json, torch_load
from chemmind.cli.common import bootstrap, latest_run_dir
from chemmind.config import ModelConfig, TrainConfig
from chemmind.ingestion.pipeline import load_examples
from chemmind.model.network import ChemMindNet
from chemmind.training.data import ExampleStore, make_dataloader
from chemmind.taxonomy import CLASS_TO_INDEX, CLASSES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval_test_run",
        description="Evaluate a run's best_val.pt on the snapshot test split (calibrated).",
    )
    parser.add_argument("--run", type=Path, default=None,
                        help="run dir (default: latest with best_val.pt under --run-root)")
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, default=None,
                        help="output JSON (default: <run>/test_eval.json)")
    args = parser.parse_args(argv)

    bootstrap()
    run_dir = args.run
    if run_dir is None:
        best = latest_run_dir(args.run_root, "best_val.pt")
        if best is None:
            print("error: no run with best_val.pt under --run-root", file=sys.stderr)
            return 2
        run_dir = best.parent
    run_dir = Path(run_dir)
    weights = run_dir / "best_val.pt"
    if not weights.exists():
        print(f"error: no best_val.pt in {run_dir}", file=sys.stderr)
        return 2
    calib_path = run_dir / "calib.json"
    if not calib_path.exists():
        print(f"error: run not calibrated ({calib_path} missing); "
              "run chemmind-calibrate first", file=sys.stderr)
        return 2

    meta = read_json(run_dir / "meta.json")
    data = Path(meta["data_snapshot"])
    rows = [r for r in load_examples(data) if r.get("split") == "test"]
    if not rows:
        print(f"error: no test-split rows in {data}", file=sys.stderr)
        return 2

    model_cfg = ModelConfig.from_dict(meta.get("model_cfg", {}) or {})
    model = ChemMindNet(model_cfg)
    model.load_state_dict(torch_load(weights)["model"])
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    train_cfg = TrainConfig(batch_size=args.batch_size, num_workers=0, device=device)
    loader = make_dataloader(
        ExampleStore(rows), model_cfg, train_cfg,
        {k: int(v) for k, v in meta["dataset_ids"].items()},
        shuffle=False, num_workers=0,
    )
    batches = collect_val_arrays(model, model_cfg, loader, device)

    calib = read_json(calib_path)
    tau = np.zeros(len(CLASSES), dtype=np.float32)
    for cls, value in calib.get("thresholds", {}).items():
        if cls in CLASS_TO_INDEX:
            tau[CLASS_TO_INDEX[cls]] = float(value)
    result = _result_at(batches, calib.get("temperature", 1.0), tau, model_cfg.l_max)

    out = {
        "run": str(run_dir),
        "snapshot": str(data),
        "n_test_rows": len(rows),
        "calibration": {
            "temperature": calib.get("temperature"),
            "thresholds": calib.get("thresholds"),
        },
        "test": {"per_class": result["per_class"], "macro_f1": result["macro_f1"]},
    }
    out_path = args.out or (run_dir / "test_eval.json")
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(out_path), **out}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())