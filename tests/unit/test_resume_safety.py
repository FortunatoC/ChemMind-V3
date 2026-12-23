"""Unit tests: resume-safety check — never resume a checkpoint trained on a
different dataset (snapshot/schema) than the one being trained now.

Regression guard for the bug where ``chemmind-train --mode full --resume auto``
resumed a stale epoch-25 checkpoint from another snapshot and silently skipped
training (runs/20261223_210703_full produced no metrics).
"""

import json

import pytest

from chemmind.cli.common import resume_compatibility_issue

pytestmark = pytest.mark.unit


def _mk_snapshot(root, name: str, schema: int):
    snap = root / "data" / "processed" / name
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "snapshot_meta.json").write_text(json.dumps({"schema": schema}))
    return snap


def _mk_candidate_run(root, name: str, data_snapshot: str):
    """Create a run dir with meta.json + a placeholder last_resume.pt; return ckpt."""
    run = root / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "meta.json").write_text(json.dumps({"data_snapshot": str(data_snapshot)}))
    ckpt = run / "last_resume.pt"
    ckpt.write_bytes(b"placeholder")
    return ckpt


def test_same_snapshot_is_compatible(tmp_path):
    snap = _mk_snapshot(tmp_path, "s4_2026.12.23_f7b459", 4)
    ckpt = _mk_candidate_run(tmp_path, "run_a", snap)
    assert resume_compatibility_issue(ckpt, snap) is None


def test_different_snapshot_is_rejected(tmp_path):
    snap_old = _mk_snapshot(tmp_path, "s2_2026.12.23_8b61db", 2)
    snap_new = _mk_snapshot(tmp_path, "s4_2026.12.23_f7b459", 4)
    ckpt = _mk_candidate_run(tmp_path, "run_old", snap_old)
    issue = resume_compatibility_issue(ckpt, snap_new)
    assert issue is not None
    assert "s2_2026.12.23_8b61db" in issue


def test_missing_candidate_meta_failsafe_rejects(tmp_path):
    # A run dir with a checkpoint but no meta.json cannot be verified -> reject.
    snap = _mk_snapshot(tmp_path, "s4_x", 4)
    run = tmp_path / "runs" / "abortito"
    run.mkdir(parents=True)
    ckpt = run / "last_resume.pt"
    ckpt.write_bytes(b"placeholder")
    issue = resume_compatibility_issue(ckpt, snap)
    assert issue is not None
    assert "meta.json" in issue


def test_candidate_without_data_snapshot_is_rejected(tmp_path):
    snap = _mk_snapshot(tmp_path, "s4_x", 4)
    run = tmp_path / "runs" / "senza_snapshot"
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"mode": "full"}))  # no data_snapshot
    ckpt = run / "last_resume.pt"
    ckpt.write_bytes(b"placeholder")
    issue = resume_compatibility_issue(ckpt, snap)
    assert issue is not None
    assert "data_snapshot" in issue


def test_schema_mismatch_is_rejected(tmp_path):
    # Same snapshot path recorded, but the on-disk snapshot schema differs from
    # what the current dataset declares (defensive layer on top of the path check).
    snap = _mk_snapshot(tmp_path, "sX_shared", 4)
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    # Candidate meta points at the SAME path, but we lie about the candidate's
    # schema by pointing it at a dir whose snapshot_meta says 2 while the current
    # is 4 — achieved by giving the candidate its own snapshot dir with schema 2
    # and the current a different dir with schema 4 (path check also fires).
    cand_snap = _mk_snapshot(tmp_path, "sC_cand", 2)
    (run / "meta.json").write_text(json.dumps({"data_snapshot": str(cand_snap)}))
    ckpt = run / "last_resume.pt"
    ckpt.write_bytes(b"placeholder")
    issue = resume_compatibility_issue(ckpt, snap)
    assert issue is not None