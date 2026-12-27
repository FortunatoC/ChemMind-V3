"""Release packaging (spec conventions): ``artifacts/releases/<name>/`` + atomic
``current`` symlink. A release is only built after the quality gate passes.

Name: ``v<CODE_SEMVER>+d<YYYYMMDD>.<SEQ>`` (SEQ per day, 2 digits).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from chemmind.checkpoint import atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def uv_lock_sha256() -> str:
    lock = REPO_ROOT / "uv.lock"
    if not lock.exists():
        return "missing"
    return hashlib.sha256(lock.read_bytes()).hexdigest()


def next_release_name(releases_dir: Path, code_version: str) -> str:
    import datetime

    day = datetime.date.today().strftime("%Y%m%d")
    prefix = f"v{code_version}+d{day}."
    max_seq = 0
    if releases_dir.exists():
        for entry in os.listdir(releases_dir):
            if entry.startswith(prefix):
                try:
                    max_seq = max(max_seq, int(entry.rsplit(".", 1)[-1]))
                except ValueError:
                    continue
    return f"{prefix}{max_seq + 1:02d}"


# Keys kept in a release model.pt: the deployed weights ("model") + run
# metadata. The EMA/raw training shadows ("ema", "raw", "raw_metrics",
# "ema_metrics") are best_val.pt internals and are stripped, so a release
# ships ~1x the model size instead of the full 3-set checkpoint.
_RELEASE_CKPT_KEEP = (
    "format", "model", "config", "epoch", "step", "best_metric",
    "best_swept", "best_nll", "rng", "metrics", "best_weights",
)


def deployed_release_checkpoint(ckpt):
    """Reduce a training checkpoint to its release form: deployed weights only.

    ``best_val.pt`` carries ``model`` (the deployed weights — the EMA set when
    ``best_weights == "ema"``, since _save_best writes the winner into
    ``model``) plus ``ema``/``raw`` shadow state_dicts and ``raw_metrics``/
    ``ema_metrics`` for the in-run raw-vs-EMA comparison. A release ships only
    the deployed weight set, so the shadows are stripped here.

    Non-checkpoint inputs (not a dict, or no ``model`` key) pass through
    unchanged so ``build_release`` can still copy them verbatim.
    """
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        return ckpt
    return {k: ckpt[k] for k in _RELEASE_CKPT_KEEP if k in ckpt}


def build_release(
    artifacts_dir: str | Path,
    code_version: str,
    model_path: str | Path,
    calib_path: str | Path,
    stoplist_path: str | Path,
    data_snapshot: str,
    taxonomy: list[str],
    metrics_val: dict,
    metrics_test: dict | None = None,
    extra: dict | None = None,
) -> Path:
    """Copy model/calib/stoplist into a new release dir, write manifest.json and
    flip the ``current`` symlink atomically (tmp symlink -> os.replace)."""
    artifacts_dir = Path(artifacts_dir)
    releases_dir = artifacts_dir / "releases"
    releases_dir.mkdir(parents=True, exist_ok=True)
    name = next_release_name(releases_dir, code_version)
    rel_dir = releases_dir / name
    rel_dir.mkdir()

    shutil.copyfile(model_path, rel_dir / "model.pt")
    shutil.copyfile(calib_path, rel_dir / "calib.json")
    shutil.copyfile(stoplist_path, rel_dir / "stoplist.txt")

    manifest = {
        "release": name,
        "model_release": name,  # downstream alias (V3.1); same identifier as "release"
        "code_version": code_version,
        "git_commit": git_commit(),
        "uv_lock_sha256": uv_lock_sha256(),
        "data_snapshot": str(data_snapshot),
        "taxonomy": list(taxonomy),
        "metrics_val": metrics_val,
        "deterministic": True,
        "created": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
    }
    if metrics_test is not None:
        manifest["metrics_test"] = metrics_test
    if extra:
        manifest.update(extra)
    atomic_write_json(manifest, rel_dir / "manifest.json")

    tmp_link = releases_dir / ".current.tmp"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    os.symlink(name, tmp_link)  # relative target: resolves inside releases/
    os.replace(tmp_link, releases_dir / "current")
    return rel_dir


def load_current_manifest(artifacts_dir: str | Path) -> dict | None:
    manifest_path = Path(artifacts_dir) / "releases" / "current" / "manifest.json"
    if not manifest_path.exists():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))