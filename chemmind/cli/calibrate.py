"""``chemmind-calibrate`` — optimize temperature ``T_c`` and thresholds ``tau_c``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from chemmind.calibration import calibrate, write_calibration
from chemmind.checkpoint import read_json, torch_load
from chemmind.cli.common import bootstrap, latest_run_dir
from chemmind.config import ModelConfig, TrainConfig
from chemmind.ingestion.pipeline import load_examples
from chemmind.model.network import ChemMindNet
from chemmind.taxonomy import POLYABS_DATASETS
from chemmind.training.data import (
    ExampleStore,
    build_dataset_ids,
    make_dataloader,
    split_for_training,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chemmind-calibrate",
        description="Calibrate T_c/tau_c on the run's validation split; writes calib.json.",
    )
    parser.add_argument("--run", type=Path, default=None, help="run dir (default: latest)")
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=None,
                        help="snapshot dir (default: from run meta.json)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max-examples", type=int, default=0,
                        help="cap val examples for calibration (0 = full validation set)")
    parser.add_argument("--f-beta", type=float, default=1.0,
                        help="F-beta weight for tau selection (1.0 = F1; >1 favours "
                             "recall, <1 favours precision)")
    parser.add_argument("--balance-datasets", action="store_true",
                        help="maximize the unweighted mean of per-dataset val "
                             "F-beta for each class (datasets that supervise the "
                             "class) instead of pooled val F-beta")
    parser.add_argument("--out", type=Path, default=None,
                        help="output calib.json (default: <run>/calib.json)")
    args = parser.parse_args(argv)

    bootstrap()
    run_dir = args.run
    if run_dir is None:
        best = latest_run_dir(args.run_root, "best_val.pt")
        if best is None:
            print("error: no run found under run-root", file=sys.stderr)
            return 2
        run_dir = best.parent
    meta = read_json(run_dir / "meta.json")
    data = args.data or Path(meta["data_snapshot"])

    rows = load_examples(data)
    if not rows:
        print(f"error: no examples in {data}", file=sys.stderr)
        return 2
    val_ratio = float(meta.get("val_ratio", 0.0) or 0.0)
    _, val_rows = split_for_training(rows, val_ratio, int(meta.get("seed", 42)))
    dataset_ids = {k: int(v) for k, v in meta["dataset_ids"].items()}
    # V3.5: schema-specific tau — dataset ids routed through the PolyabsAdapter
    # (polymerabstracts + polydb-organic) get their own thresholds_polyabs.
    polyabs_ids = {dataset_ids[name] for name in POLYABS_DATASETS if name in dataset_ids}
    model_cfg = ModelConfig.from_dict(meta.get("model_cfg", {})) if "model_cfg" in meta else ModelConfig()

    weights = run_dir / "best_val.pt"
    if not weights.exists():
        weights = run_dir / "last_resume.pt"
    model = ChemMindNet(model_cfg)
    model.load_state_dict(torch_load(weights)["model"])

    train_cfg = TrainConfig(batch_size=64, num_workers=0, device=args.device)
    val_loader = make_dataloader(
        ExampleStore(val_rows), model_cfg, train_cfg, dataset_ids, shuffle=False, num_workers=0
    )
    device = train_cfg.resolved_device()
    model = model.to(device)  # weights must sit on the same device as the batches
    result = calibrate(model, model_cfg, val_loader, device,
                       max_examples=args.max_examples or None, f_beta=args.f_beta,
                       balance_datasets=args.balance_datasets,
                       polyabs_dataset_ids=polyabs_ids or None)
    out = args.out or (run_dir / "calib.json")
    write_calibration(result, out)
    print(json.dumps({"calib_path": str(out), **result}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())