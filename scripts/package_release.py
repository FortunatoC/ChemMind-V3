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
import sys
from pathlib import Path

import chemmind
from chemmind.checkpoint import read_json
from chemmind.cli.common import latest_run_dir
from chemmind.release import build_release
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

    rel_dir = build_release(
        artifacts_dir=args.artifacts,
        code_version=code_version,
        model_path=run_dir / "best_val.pt",
        calib_path=run_dir / "calib.json",
        stoplist_path=stoplist_path,
        data_snapshot=data_snapshot,
        taxonomy=list(CLASSES),
        metrics_val=metrics_val,
        metrics_test=metrics_test,
    )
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