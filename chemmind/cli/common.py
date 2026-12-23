"""Shared CLI bootstrap: determinism, thread policy, spec-string parsing."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from chemmind.checkpoint import read_json
from chemmind.ingestion.pipeline import SourceSpec


def bootstrap(seed: int = 42) -> None:
    """Deterministic RNGs/kernels + inference thread policy (spec §2).

    Must run before model creation / CUDA init. DataLoader workers reset to
    1 thread each via ``worker_init_fn``.
    """
    from chemmind.determinism import enable_determinism

    enable_determinism(seed)
    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))


def parse_source_spec(spec: str) -> SourceSpec:
    """``dataset:fmt:path`` (local adapter) or ``dataset:hf:repo_id`` (network)."""
    parts = spec.split(":", 2)
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError(
            f"invalid --source {spec!r}; expected 'dataset:fmt:path' or 'dataset:hf:repo_id'"
        )
    dataset, kind, value = parts
    if kind == "hf":
        return SourceSpec(dataset=dataset, fmt="hf", hf_repo=value)
    return SourceSpec(dataset=dataset, fmt=kind, path=value)


def parse_label_maps(specs: list[str] | None) -> dict[str, dict[str, tuple[str, ...]]]:
    """``DATASET:RAW=CLASS1,CLASS2;RAW2=CLASS3`` per --label-map flag."""
    out: dict[str, dict[str, tuple[str, ...]]] = {}
    for spec in specs or []:
        if ":" not in spec:
            raise argparse.ArgumentTypeError(
                f"invalid --label-map {spec!r}; expected 'DATASET:RAW=CLASS,...'"
            )
        dataset, rest = spec.split(":", 1)
        mapping = out.setdefault(dataset.strip().lower(), {})
        for entry in rest.split(";"):
            entry = entry.strip()
            if not entry:
                continue
            if "=" not in entry:
                raise argparse.ArgumentTypeError(
                    f"invalid --label-map entry {entry!r}; expected 'RAW=CLASS,CLASS'"
                )
            raw, classes = entry.split("=", 1)
            mapping[raw.strip().upper()] = tuple(
                c.strip().upper() for c in classes.split(",") if c.strip()
            )
    return out


def latest_run_dir(run_root: str | Path, pattern: str = "best_val.pt") -> Path | None:
    """Most recent ``**/pattern`` under run_root by mtime (resume helper)."""
    run_root = Path(run_root)
    if not run_root.exists():
        return None
    candidates = list(run_root.rglob(pattern))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _snapshot_schema(snapshot: str | Path) -> int | None:
    """``schema`` recorded in a processed snapshot's ``snapshot_meta.json`` (or None)."""
    meta_path = Path(snapshot) / "snapshot_meta.json"
    if not meta_path.exists():
        return None
    try:
        return read_json(meta_path).get("schema")
    except Exception:
        return None


def resume_compatibility_issue(
    resume_ckpt: str | Path, current_snapshot: str | Path
) -> str | None:
    """Why the run owning ``resume_ckpt`` must NOT be resumed on ``current_snapshot``.

    Returns ``None`` when the candidate checkpoint was trained on exactly the
    current dataset (same snapshot path AND same schema); otherwise a
    human-readable reason. Fail-safe: a missing/unreadable candidate ``meta.json``
    counts as incompatible, so an unverifiable checkpoint is never resumed.
    """
    resume_ckpt = Path(resume_ckpt)
    meta_path = resume_ckpt.parent / "meta.json"
    if not meta_path.exists():
        return (
            f"candidate run {resume_ckpt.parent.name!r} has no meta.json; "
            "cannot verify its dataset"
        )
    try:
        meta = read_json(meta_path)
    except Exception as exc:
        return f"cannot read candidate meta.json: {exc}"
    cand_snap = meta.get("data_snapshot")
    if not cand_snap:
        return "candidate meta.json has no data_snapshot"
    if Path(cand_snap).resolve() != Path(current_snapshot).resolve():
        return (
            f"checkpoint was trained on snapshot {cand_snap!r}, "
            f"current dataset is {str(current_snapshot)!r}"
        )
    cand_schema = _snapshot_schema(Path(cand_snap))
    cur_schema = _snapshot_schema(Path(current_snapshot))
    if cand_schema is not None and cur_schema is not None and cand_schema != cur_schema:
        return (
            f"schema mismatch: checkpoint snapshot schema={cand_schema}, "
            f"current schema={cur_schema}"
        )
    return None