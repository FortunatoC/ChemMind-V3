"""``chemmind-train`` — full retrain or fine-tune with atomic checkpoints."""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

from chemmind.cli.common import bootstrap, latest_run_dir, resume_compatibility_issue
from chemmind.checkpoint import atomic_write_json, torch_load
from chemmind.config import TrainConfig, build_model_cfg
from chemmind.ingestion.pipeline import load_examples
from chemmind.model.network import ChemMindNet
from chemmind.training.data import (
    ExampleStore,
    build_dataset_ids,
    oversample_rows,
    split_for_training,
)
from chemmind.training.replay import ExperienceReplayBuffer, build_replay_rows
from chemmind.training.trainer import Trainer, load_init_backbone


def resolve_mode(args_mode: str, run_root: Path, resume: str = "auto") -> str:
    if args_mode != "auto":
        return args_mode
    if resume == "none":
        # --resume none starts from random weights: fine-tune's low ft_lr would
        # crawl from scratch (bug: runs/20261225_013630_fine-tune). Resolve to full.
        return "full"
    return "fine-tune" if latest_run_dir(run_root, "best_val.pt") else "full"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chemmind-train",
        description="Train ChemMind V3 on a processed snapshot.",
    )
    parser.add_argument("--data", type=Path, required=True, help="processed snapshot dir")
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--mode", choices=["auto", "full", "fine-tune"], default="auto")
    parser.add_argument("--resume", default="auto",
                        help="auto | none | path to last_resume.pt (full state resume)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--lr-backbone", type=float, default=None,
                        help="V3.8 differential LR: with --init-backbone, the SSL "
                             "backbone (subword./char_cnn./context./mhsa.) trains at "
                             "this lr while fresh heads use --lr (e.g. --lr 2e-3 "
                             "--lr-backbone 1e-3). Omit -> single LR group (V3.6/V3.7).")
    parser.add_argument("--ft-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01,
                        help="AdamW weight decay (default 0.01)")
    parser.add_argument("--val-ratio", type=float, default=0.0,
                        help="0 = ingestion-stamped split column (default); "
                        ">0 = seeded random split override")
    parser.add_argument("--pos-weight", default=None,
                        help="comma-separated per-class positive-term weights "
                        "(ORGANIC,INORGANIC,POLYMER,CHEM_OR_MAT), keep >= 1.0, e.g. 1,1,1.5,1.5")
    parser.add_argument("--class-weight", default=None,
                        help="comma-separated per-class weights applied to BOTH loss "
                        "terms (class rebalancing), e.g. 1.71,1.45,0.59,0.26")
    parser.add_argument("--gamma-pos", type=float, default=None,
                        help="asymmetric focal: positive-term exponent (1-p)^gamma_pos; "
                        "default falls back to focal_gamma=2.0. Lower (<2) damps hard "
                        "positives less, lifting recall (e.g. 0.5)")
    parser.add_argument("--gamma-neg", type=float, default=None,
                        help="asymmetric focal: negative-term exponent p^gamma_neg; "
                        "default falls back to focal_gamma=2.0")
    parser.add_argument("--hard-neg-weight", type=float, default=1.0,
                        help="scalar multiplier on the negative loss term (pos/neg "
                             "balance; 1.0 = unchanged, <1.0 reduces negative dominance)")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="V3.10: label smoothing eps for the span focal loss, "
                             "y_s = y*(1-eps) + 0.5*eps (0.0 = off; default. Keeps "
                             "class_mask/span_ignored zeroed, so no gradient there).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--early-stopping-patience", type=int, default=7,
                        help="stop after this many epochs without val_macro_f1_swept "
                             "improvement (tie-break: lower val_nll); <= 0 disables")
    parser.add_argument("--ema-decay", type=float, default=0.0,
                        help="V3.9 in-run EMA of trainable weights (warmup "
                             "min(decay,(1+step)/(10+step))); the better of raw-vs-EMA "
                             "weights (swept macro-F1, lower NLL) is deployed as "
                             "best_val.pt. 0.0 = off; V3.9.0 uses 0.998.")
    parser.add_argument("--replay", type=Path, default=None,
                        help="experience replay history parquet")
    parser.add_argument("--replay-ratio", type=float, default=0.3)
    parser.add_argument("--oversample", default=None,
                        help="train-split oversampling, e.g. 'polymerabstracts=3' "
                             "(comma-separated); duplicates those datasets' train "
                             "rows to stabilise rare-class gradients")
    parser.add_argument("--no-mhsa", action="store_true",
                        help="disable the V3.3.0 MHSA layer (V3.2.0 backbone ablation)")
    parser.add_argument("--dilations", default=None,
                        help="comma-separated ID-CNN dilations, e.g. '1,2,4,1' for the "
                             "V3.2-V3.7 4-block backbone; default keeps ModelConfig's "
                             "1,2,4,8,1,2,4,1 (V3.8 8-block)")
    parser.add_argument("--use-polyabs-head", action="store_true",
                        help="V3.5: add the residual PolyabsAdapter head (ORGANIC "
                             "decoupling for polymerabstracts + polydb-organic). "
                             "Zero-init identity at start; train on polyabs rows.")
    parser.add_argument("--span-bottleneck", type=int, default=None, metavar="WIDTH",
                        help="V3.10: replace the dense spans.interaction Conv2d"
                             "(528,528,k=3) with a residual bottleneck "
                             "Conv2d(d,W,1)->GELU->Conv2d(W,W,3)->GELU->Conv2d(W,d,1)"
                             " + residual (e.g. 192: ~1.96M fewer params, ~56%% of "
                             "the V3.8 backbone). Omit -> dense conv (V3.8 default, "
                             "strict-load compatible).")
    parser.add_argument("--span-interaction", choices=["dense", "bottleneck", "dwsep"],
                        default="dense",
                        help="V3.10: spans.interaction block. dense = Conv2d(528,528,3) "
                            "(V3.0-V3.8 default); bottleneck = residual SpanBottleneck "
                            "(needs --span-bottleneck WIDTH); dwsep = depthwise-separable "
                            "Conv2d(528,528,3,groups=528)->GELU->Conv2d(528,528,1) + residual "
                            "(~284k params, no rank bottleneck on the 528 span channels). "
                            "A bare --span-bottleneck (no --span-interaction) still selects "
                            "bottleneck (back-compat with b192/b256 configs).")
    parser.add_argument("--span-interior-dim", type=int, default=0, metavar="DIM",
                        help="V3.10 Phase 2: interior span mean-pooling. 0 (default) keeps "
                            "the span feature [h_start;h_end;emb_L] byte-identical (strict "
                            "load); >0 (e.g. 64) appends GELU(Linear(d_h,DIM)(mean(h[start:"
                            "start+L]))) via an ONNX-safe prefix-sum, so d_span grows by DIM.")
    parser.add_argument("--use-preln-mhsa", action="store_true",
                        help="V3.10 Phase 2: add the clean Pre-LN MHSA layer with "
                             "zero-init residual gates (separate mhsa_preln slot). "
                             "Identity at step 0 => zero shock on an SSL-init "
                             "backbone; the layer trains up from identity.")
    parser.add_argument("--mhsa-ffn-dim", type=int, default=1024, metavar="DIM",
                        help="V3.10 Phase 2: Pre-LN MHSA FFN width (d_h -> DIM -> "
                             "d_h, GELU). 1024 (4*d_h) is the ~16.21M / "
                             "-1.07M-vs-V3.8.0 candidate; 0 = attention only.")
    parser.add_argument("--init-backbone", default=None, metavar="PATH",
                        help="V3.6: initialise the backbone (subword/char_cnn/context/"
                             "mhsa) from an SSL pretrain state_dict "
                             "(scripts/pretrain_ssl.py --out). Intended with "
                             "--mode full --resume none; task heads train from "
                             "scratch. Keys missing or shape-mismatched are skipped.")
    args = parser.parse_args(argv)

    bootstrap(args.seed)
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
    oversample: dict[str, int] = {}
    if args.oversample:
        for part in args.oversample.split(","):
            name, _, n = part.partition("=")
            oversample[name.strip()] = int(n)
    if oversample:
        train_rows = oversample_rows(train_rows, oversample)
    dataset_ids = build_dataset_ids(rows)

    model_cfg = build_model_cfg(args.no_mhsa, args.dilations, args.use_polyabs_head,
                                args.span_bottleneck, args.span_interaction,
                                args.span_interior_dim,
                                mhsa_pre_ln=args.use_preln_mhsa,
                                mhsa_ffn_dim=args.mhsa_ffn_dim)

    mode = resolve_mode(args.mode, args.run_root, args.resume)
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr if mode == "full" else args.ft_lr,
        ft_lr=args.ft_lr,
        lr_backbone=args.lr_backbone,
        weight_decay=args.weight_decay,
        val_ratio=args.val_ratio,
        seed=args.seed,
        save_every_steps=args.save_every,
        num_workers=args.num_workers,
        device=args.device,
        pos_weight=pos_weight,
        class_weight=class_weight,
        focal_gamma_pos=args.gamma_pos,
        focal_gamma_neg=args.gamma_neg,
        hard_neg_weight=args.hard_neg_weight,
        label_smoothing=args.label_smoothing,
        early_stopping_patience=args.early_stopping_patience,
        ema_decay=args.ema_decay,
    )
    if args.replay is not None and args.replay.exists():
        buffer = ExperienceReplayBuffer(args.replay)
        train_rows = build_replay_rows(train_rows, buffer, args.replay_ratio, args.seed)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.run_root / f"{stamp}_{mode}"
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
            "split_mode": "random" if args.val_ratio > 0 else "column",
            "oversample": oversample,
            "model_cfg": model_cfg.to_dict(),
        },
        run_dir / "meta.json",
    )

    model = ChemMindNet(model_cfg)

    if args.lr_backbone is not None and args.init_backbone is None:
        print("warning: --lr-backbone without --init-backbone: the backbone is "
              "random-init, so differential LR only splits the learning rate "
              "(still valid, but the SSL-preservation rationale does not apply)",
              file=sys.stderr)

    if args.init_backbone is not None:
        bb_path = Path(args.init_backbone)
        if not bb_path.exists():
            print(f"error: --init-backbone not found: {bb_path}", file=sys.stderr)
            return 2
        bb = torch_load(bb_path)
        if isinstance(bb, dict) and isinstance(bb.get("model"), dict):
            bb = bb["model"]  # tolerate a full checkpoint payload
        loaded, skipped, zeroed = load_init_backbone(model, bb)
        msg = f"init-backbone: loaded {loaded} backbone tensors from {bb_path}"
        if zeroed:
            msg += f"; zero-init identity blocks {zeroed} (deeper than backbone)"
        if skipped:
            msg += f"; skipped {len(skipped)} (missing/shape): {skipped[:5]}"
        print(msg)

    resume_path = None
    if args.resume == "none":
        pass
    elif args.resume == "auto":
        if mode == "fine-tune":
            # Fine-tuning restarts from best_val.pt weights with reduced lr.
            best = latest_run_dir(args.run_root, "best_val.pt")
            if best is not None:
                model.load_state_dict(torch_load(best)["model"])
        else:
            # Safety: only resume a checkpoint trained on the CURRENT dataset
            # (same snapshot + schema). Otherwise a stale run from another
            # snapshot silently skips training (bug: runs/20261223_210703_full
            # resumed an s2 epoch-25 checkpoint and produced no metrics).
            candidate = latest_run_dir(args.run_root, "last_resume.pt")
            if candidate is not None:
                issue = resume_compatibility_issue(candidate, args.data)
                if issue is None:
                    resume_path = candidate
                else:
                    print(f"warning: not resuming — {issue}; training from scratch",
                          file=sys.stderr)
    else:
        candidate = Path(args.resume)
        issue = resume_compatibility_issue(candidate, args.data)
        if issue is not None:
            print(f"error: refusing to resume incompatible checkpoint — {issue}",
                  file=sys.stderr)
            return 2
        resume_path = candidate

    trainer = Trainer(
        model,
        model_cfg,
        train_cfg,
        ExampleStore(train_rows),
        ExampleStore(val_rows),
        dataset_ids,
        run_dir,
        device=train_cfg.resolved_device(),
        resume_path=resume_path,
    )
    result = trainer.train()
    print(json.dumps({
        "run_dir": str(run_dir),
        "mode": mode,
        "best_macro_f1": result["best_metric"],
        "final": result["final"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())