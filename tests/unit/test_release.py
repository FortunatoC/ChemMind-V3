"""Unit tests: release naming + atomic deploy manifest."""

import json

import pytest

from chemmind.release import build_release, load_current_manifest, next_release_name

pytestmark = pytest.mark.unit


def _mk_files(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"ckpt")
    calib = tmp_path / "calib.json"
    calib.write_text("{}")
    stop = tmp_path / "stoplist.txt"
    stop.write_text("ethanol\n")
    return model, calib, stop


def test_next_release_name_increments_per_day(tmp_path):
    rel = tmp_path / "releases"
    name1 = next_release_name(rel, "3.0.0")
    (rel / name1).mkdir(parents=True)
    name2 = next_release_name(rel, "3.0.0")
    assert name2 != name1
    assert int(name2.rsplit(".", 1)[-1]) == int(name1.rsplit(".", 1)[-1]) + 1


def test_build_release_manifest_and_symlink(tmp_path):
    artifacts = tmp_path / "artifacts"
    model, calib, stop = _mk_files(tmp_path)
    rel = build_release(
        artifacts, "3.0.0", model, calib, stop,
        data_snapshot="s1_2026.12.23_aaaaaa",
        taxonomy=["ORGANIC", "INORGANIC", "POLYMER", "CHEM_OR_MAT"],
        metrics_val={"macro_f1": 0.5, "nll": 0.2},
    )
    manifest = json.loads((rel / "manifest.json").read_text())
    assert manifest["code_version"] == "3.0.0"
    assert manifest["deterministic"] is True
    assert manifest["uv_lock_sha256"] != "missing"  # uv.lock tracked in repo
    assert manifest["data_snapshot"] == "s1_2026.12.23_aaaaaa"
    assert manifest["metrics_val"]["macro_f1"] == 0.5
    assert (rel / "model.pt").exists()
    assert (rel / "calib.json").exists()
    assert (rel / "stoplist.txt").exists()
    current = artifacts / "releases" / "current"
    assert current.is_symlink()
    assert current.resolve().name == rel.name
    assert load_current_manifest(artifacts)["release"] == rel.name


def test_load_current_manifest_missing(tmp_path):
    assert load_current_manifest(tmp_path) is None