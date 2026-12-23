"""``chemmind-retrain`` — automated pipeline: mode trigger, train, calibrate,
quality gate, atomic release deploy (spec §3).
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

from chemmind.calibration import calibrate, write_calibration
from chemmind.checkpoint import atomic_write_json, read_json, torch_load
from chemmind.cli.common import bootstrap, latest_run_dir, parse_source_spec  # noqa: F401
from chemmind.config import ModelConfig, TrainConfig
from chemmind.ingestion.pipeline import load_examples
from chemmind.model.network import ChemMindNet
from chemmind.release import build_release, load_current_manifest
from chemmind.retrain import RetrainPolicy, decide_mode, quality_gate
from chemmind.taxonomy import CLASSES
from chemmind.text import SOLVENT_STOPWORDS
from chemmind.training.data import (
    ExampleStore,
    build_dataset_ids,
    make_dataloader,
    split_for_training,
)
from chemmind.training.replay import ExperienceReplayBuffer, build_replay_rows
from chemmind.training.trainer import Trainer


def _quick_eval_current_f1(
    model_path: Path, rows: list[dict], seed: int, val_ratio: float, device: str
) -> float | None:
    """Evaluate the currently deployed model on the NEW snapshot's val split."""
    try:
        ckpt = torch_load(model_path)
        model_cfg = ModelConfig.from_dict(ckpt.get("config", {}).get("model", {}))
        model = ChemMindNet(model_cfg)
        model.load_state_dict(ckpt["model"])
        _, val_rows = split_for_training(rows, val_ratio, seed)
        dataset_ids = build_dataset_ids(rows)
        train_cfg = TrainConfig(batch_size=64, num_workers=0, device=device)
        val_loader = make_dataloader(
            ExampleStore(val_rows), model_cfg, train_cfg, dataset_ids, shuffle=False,
            num_workers=0,
        )
        trainer = Trainer(
            model, model_cfg, train_cfg, ExampleStore(val_rows), ExampleStore(val_rows),
            dataset_ids, Path(".") / "_retrain_quick_eval", device=device,
        )
        return float(trainer.evaluate()["macro_f1"])
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chemmind-retrain",
        description="Automated retrain cycle with quality gate and atomic deploy.",
    )
    parser.add_argument("--data", type=Path, required=True, help="processed snapshot dir")
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--mode", choices=["auto", "full", "fine-tune"], default="auto")
    parser.add_argument("--tol-f1", type=float, default=0.01)
    parser.add_argument("--tol-nll", type=float, default=0.05)
    parser.add_argument("--stable-k", type=int, default=3)
    parser.add_argument("--lexicon-changed", action="store_true",
                        help="tokenizer/stoplist/class schema changed -> force full")
    parser.add_argument("--replay", type=Path, default=None)
    parser.add_argument("--replay-ratio", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--ft-lr", type=float, default=2e-4)
    parser.add_argument("--val-ratio", type=float, default=0.0,
                        help="0 = ingestion-stamped split column (default); "
                        ">0 = seeded random split override")
    parser.add_argument("--pos-weight", default=None,
                        help="comma-separated per-class positive-term weights "
                        "(ORGANIC,INORGANIC,POLYMER,CHEM_OR_MAT), keep >= 1.0, e.g. 1,1,1.5,1.5")
    parser.add_argument("--class-weight", default=None,
                        help="comma-separated per-class weights applied to BOTH loss "
                        "terms (class rebalancing), e.g. 1.71,1.45,0.59,0.26")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-calib-examples", type=int, default=512)
    parser.add_argument("--no-deploy", action="store_true")
    args = parser.parse_args(argv)

    bootstrap(args.seed)
    import chemmind

    policy = RetrainPolicy(f1_drop_tol=args.tol_f1, nll_rise_tol=args.tol_nll,
                           stable_k=args.stable_k)
    state_path = args.artifacts / "retrain_state.json"
    state = read_json(state_path) if state_path.exists() else {"stable_streak": 0,
                                                                "last_val_f1": None}
    prev_manifest = load_current_manifest(args.artifacts)
    prev_metrics = prev_manifest.get("metrics_val") if prev_manifest else None

    rows = load_examples(args.data)
    if not rows:
        print(f"error: no examples in {args.data}", file=sys.stderr)
        return 2
    pos_weight = None
    if args.pos_weight:
        pos_weight = tuple(float(x) for x in args.pos_weight.split(","))
        if len(pos_weight) != 4:
            print("error: --pos-weight needs exactly 4 values", file=sys.stderr)
            return 2
    class_weight = None
    if args.class_weight:
        class_weight = tuple(float(x) for x in args.class_weight.split(","))
        if len(class_weight) != 4:
            print("error: --class-weight needs exactly 4 values", file=sys.stderr)
            return 2
    train_rows, val_rows = split_for_training(rows, args.val_ratio, args.seed)
    dataset_ids = build_dataset_ids(rows)

    # -- mode trigger (spec §3 step 2) --
    mode = args.mode
    if mode == "auto":
        if prev_manifest is None or args.lexicon_changed:
            mode = "full"
        else:
            current_model = args.artifacts / "releases" / "current" / "model.pt"
            new_f1 = (
                _quick_eval_current_f1(current_model, rows, args.seed, args.val_ratio,
                                       args.device)
                if current_model.exists()
                else None
            )
            mode = decide_mode(
                has_prev=True,
                prev_metrics=prev_metrics,
                new_val_f1=new_f1,
                lexicon_changed=args.lexicon_changed,
                stable_streak=int(state.get("stable_streak", 0)),
                policy=policy,
            )

    # -- training --
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr if mode == "full" else args.ft_lr,
        ft_lr=args.ft_lr,
        val_ratio=args.val_ratio,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        pos_weight=pos_weight,
        class_weight=class_weight,
    )
    if args.replay is not None and args.replay.exists():
        buffer = ExperienceReplayBuffer(args.replay)
        train_rows = build_replay_rows(train_rows, buffer, args.replay_ratio, args.seed)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.run_root / f"{stamp}_retrain_{mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        {
            "mode": mode,
            "data_snapshot": str(args.data),
            "created": stamp,
            "train_cfg": train_cfg.to_dict(),
            "n_train": len(train_rows),
            "n_val": len(val_rows),
            "dataset_ids": dataset_ids,
            "seed": args.seed,
            "val_ratio": args.val_ratio,
            "model_cfg": ModelConfig().to_dict(),
        },
        run_dir / "meta.json",
    )

    model_cfg = ModelConfig()
    model = ChemMindNet(model_cfg)
    if mode == "fine-tune":
        source = args.artifacts / "releases" / "current" / "model.pt"
        if not source.exists():
            source = latest_run_dir(args.run_root, "best_val.pt")
        if source is not None and source.exists():
            model.load_state_dict(torch_load(source)["model"])

    trainer = Trainer(
        model, model_cfg, train_cfg,
        ExampleStore(train_rows), ExampleStore(val_rows),
        dataset_ids, run_dir, device=train_cfg.resolved_device(),
    )
    result = trainer.train()
    final = result["final"]
    metrics_val = {
        "macro_f1": final["macro_f1"],
        "nll": final["nll"],
        "per_class": final["per_class"],
    }

    # -- calibration --
    val_loader = make_dataloader(
        ExampleStore(val_rows), model_cfg, train_cfg, dataset_ids, shuffle=False,
        num_workers=0,
    )
    calib = calibrate(
        trainer.model, model_cfg, val_loader, trainer.device,
        max_examples=args.max_calib_examples,
    )
    write_calibration(calib, run_dir / "calib.json")

    # -- quality gate + deploy (spec §3 step 5) --
    passed = quality_gate(metrics_val, prev_metrics, policy)
    deployed = False
    release_name = None
    if passed and not args.no_deploy:
        stoplist_path = run_dir / "stoplist.txt"
        stoplist_path.write_text("\n".join(sorted(SOLVENT_STOPWORDS)) + "\n", encoding="utf-8")
        rel_dir = build_release(
            artifacts_dir=args.artifacts,
            code_version=chemmind.__version__,
            model_path=run_dir / "best_val.pt",
            calib_path=run_dir / "calib.json",
            stoplist_path=stoplist_path,
            data_snapshot=str(args.data),
            taxonomy=list(CLASSES),
            metrics_val=metrics_val,
        )
        deployed = True
        release_name = rel_dir.name

    # -- cycle state for the next trigger decision --
    delta = (
        abs(metrics_val["macro_f1"] - float(prev_metrics["macro_f1"]))
        if prev_metrics
        else None
    )
    if delta is not None and delta <= policy.f1_drop_tol:
        state["stable_streak"] = int(state.get("stable_streak", 0)) + 1
    else:
        state["stable_streak"] = 0
    state["last_val_f1"] = metrics_val["macro_f1"]
    atomic_write_json(state, state_path)

    print(json.dumps({
        "mode": mode,
        "run_dir": str(run_dir),
        "metrics_val": metrics_val,
        "calibrated": {"temperature": calib["temperature"], "thresholds": calib["thresholds"]},
        "quality_gate_passed": passed,
        "deployed": deployed,
        "release": release_name,
        "prev_metrics": prev_metrics,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())