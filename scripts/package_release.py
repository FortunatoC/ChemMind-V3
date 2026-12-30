"""Package a trained+calibrated run into an official release under artifacts/releases/.

Reuses ``chemmind.release.build_release`` (atomic ``current`` symlink; manifest with
code_version / git_commit / uv_lock_sha256 / data_snapshot / taxonomy / metrics_val /
metrics_test / deterministic). The quality gate is NOT re-run here — package a run
you have already validated (``chemmind-retrain`` is the gated end-to-end cycle).

Usage (from the repo root):
    uv run --env-file .env --no-sync python scripts/package_release.py \
        --run runs/20261223_210717_full
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import chemmind
import torch
from chemmind.checkpoint import read_json, torch_load
from chemmind.cli.common import latest_run_dir
from chemmind.release import build_release, deployed_release_checkpoint
from chemmind.taxonomy import CLASSES
from chemmind.text import SOLVENT_STOPWORDS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="package-release",
        description="Promote a run's best_val.pt + calib.json into artifacts/releases/.",
    )
    parser.add_argument(
        "--run", type=Path, default=None,
        help="run dir with best_val.pt + calib.json + meta.json "
             "(default: latest run under --run-root with best_val.pt)",
    )
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--code-version", default=None,
                        help="default: chemmind.__version__")
    parser.add_argument("--ssl-backbone", action="store_true",
                        help="mark the release backbone as SSL-pretrained "
                             "(the run was trained with --init-backbone)")
    parser.add_argument("--golden200-strict", type=float, default=None)
    parser.add_argument("--golden200-relaxed", type=float, default=None)
    parser.add_argument("--golden200-macro", type=float, default=None)
    parser.add_argument("--release-note", default=None)
    args = parser.parse_args(argv)

    run_dir = args.run
    if run_dir is None:
        best = latest_run_dir(args.run_root, "best_val.pt")
        if best is None:
            print("error: no run with best_val.pt under --run-root", file=sys.stderr)
            return 2
        run_dir = best.parent
    run_dir = Path(run_dir)

    required = ["best_val.pt", "calib.json", "meta.json"]
    missing = [name for name in required if not (run_dir / name).exists()]
    if missing:
        print(f"error: {run_dir} missing {missing}", file=sys.stderr)
        return 2

    meta = read_json(run_dir / "meta.json")
    data_snapshot = meta.get("data_snapshot")
    if not data_snapshot:
        print("error: run meta.json has no data_snapshot", file=sys.stderr)
        return 2

    calib = read_json(run_dir / "calib.json")
    metrics_val = calib.get("metrics")
    if not metrics_val:
        print("error: calib.json has no 'metrics' block", file=sys.stderr)
        return 2

    metrics_test = None
    test_eval_path = run_dir / "test_eval.json"
    if test_eval_path.exists():
        metrics_test = read_json(test_eval_path).get("test")
    else:
        print(f"warning: {test_eval_path} missing; release will have no metrics_test",
              file=sys.stderr)

    code_version = args.code_version or chemmind.__version__

    # Solvent stoplist (sorted, one per line) — same convention as chemmind-retrain.
    stoplist_path = run_dir / "stoplist.txt"
    stoplist_path.write_text("\n".join(sorted(SOLVENT_STOPWORDS)) + "\n", encoding="utf-8")

    # Release model.pt = deployed weights only. best_val.pt carries the EMA/raw
    # training shadows redundantly (best_weights="ema" -> model IS the EMA set);
    # strip them so the release ships ~1x the model size, not the 3-set checkpoint.
    ckpt = torch_load(run_dir / "best_val.pt")
    clean_ckpt = deployed_release_checkpoint(ckpt)

    # Extended manifest (V3.8.0+): eval results + model/training metadata that
    # are not part of the base build_release manifest. Eval numbers
    # (golden-200, ssl-backbone, release note) come from args; the rest from
    # the run artifacts (holdout_eval.json, meta.json, deployed state_dict).
    extra = {}
    holdout_path = run_dir / "holdout_eval.json"
    if holdout_path.exists():
        check1 = read_json(holdout_path).get("check1", {})
        o5 = check1.get("original5", {}).get("macro_f1")
        if o5 is not None:
            extra["original5"] = {"macro_f1": round(o5, 4)}
        overall = check1.get("overall", {}).get("macro_f1")
        if overall is not None:
            extra["overall"] = {"macro_f1": round(overall, 4)}
    train_cfg = meta.get("train_cfg", {})
    if train_cfg.get("ema_decay"):
        extra["ema_decay"] = train_cfg["ema_decay"]
    model_cfg = meta.get("model_cfg", {})
    if model_cfg.get("l_max") is not None:
        extra["l_max"] = model_cfg["l_max"]
    if model_cfg.get("span_bottleneck") is not None:
        extra["span_bottleneck"] = model_cfg["span_bottleneck"]
    if model_cfg.get("span_interior_dim") is not None:
        extra["span_interior_dim"] = model_cfg["span_interior_dim"]
    if args.ssl_backbone:
        extra["ssl_backbone"] = True
    for _key, _val in (("golden200_strict", args.golden200_strict),
                       ("golden200_relaxed", args.golden200_relaxed),
                       ("golden200_macro", args.golden200_macro)):
        if _val is not None:
            extra[_key] = _val
    if args.release_note:
        extra["release_note"] = args.release_note
    if isinstance(clean_ckpt, dict):
        if clean_ckpt.get("best_weights"):
            extra["best_weights"] = clean_ckpt["best_weights"]
        _sd = clean_ckpt.get("model")
        if isinstance(_sd, dict):
            _total = sum(v.numel() for v in _sd.values() if torch.is_tensor(v))
            _emb = sum(v.numel() for k, v in _sd.items()
                       if k.startswith("subword.embedding") and torch.is_tensor(v))
            extra["total_params"] = int(_total)
            extra["backbone_params"] = int(_total - _emb)

    fd, clean_path_str = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    clean_path = Path(clean_path_str)
    torch.save(clean_ckpt, clean_path)
    try:
        rel_dir = build_release(
            artifacts_dir=args.artifacts,
            code_version=code_version,
            model_path=clean_path,
            calib_path=run_dir / "calib.json",
            stoplist_path=stoplist_path,
            data_snapshot=data_snapshot,
            taxonomy=list(CLASSES),
            metrics_val=metrics_val,
            metrics_test=metrics_test,
            extra=extra,
        )
    finally:
        clean_path.unlink(missing_ok=True)
    manifest = read_json(rel_dir / "manifest.json")
    print(json.dumps({
        "release": rel_dir.name,
        "release_dir": str(rel_dir),
        "current": str(args.artifacts / "releases" / "current"),
        "code_version": manifest["code_version"],
        "git_commit": manifest["git_commit"],
        "uv_lock_sha256": manifest["uv_lock_sha256"],
        "data_snapshot": manifest["data_snapshot"],
        "metrics_val": {"macro_f1": metrics_val.get("macro_f1"),
                        "nll": metrics_val.get("nll")},
        "metrics_test": ({"macro_f1": metrics_test.get("macro_f1")}
                         if metrics_test else None),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())