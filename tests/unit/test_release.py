"""Unit tests: release naming + atomic deploy manifest."""

import json

import pytest

from chemmind.release import (
    build_release,
    deployed_release_checkpoint,
    load_current_manifest,
    next_release_name,
)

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


def test_build_release_extra_manifest_fields(tmp_path):
    artifacts = tmp_path / "artifacts"
    model, calib, stop = _mk_files(tmp_path)
    rel = build_release(
        artifacts, "3.8.0", model, calib, stop,
        data_snapshot="s14_2026.12.26_3142fc",
        taxonomy=["ORGANIC", "INORGANIC", "POLYMER", "CHEM_OR_MAT"],
        metrics_val={"macro_f1": 0.85, "nll": 0.004},
        extra={
            "original5": {"macro_f1": 0.5553},
            "golden200_strict": 0.7856,
            "golden200_relaxed": 0.8352,
            "golden200_macro": 0.6583,
            "ema_decay": 0.998,
            "best_weights": "ema",
            "ssl_backbone": True,
            "l_max": 12,
            "total_params": 17280777,
            "backbone_params": 4480777,
        },
    )
    manifest = json.loads((rel / "manifest.json").read_text())
    assert manifest["original5"] == {"macro_f1": 0.5553}
    assert manifest["golden200_strict"] == 0.7856
    assert manifest["golden200_relaxed"] == 0.8352
    assert manifest["golden200_macro"] == 0.6583
    assert manifest["ema_decay"] == 0.998
    assert manifest["best_weights"] == "ema"
    assert manifest["ssl_backbone"] is True
    assert manifest["l_max"] == 12
    assert manifest["total_params"] == 17280777
    assert manifest["backbone_params"] == 4480777
    # base fields still present alongside the extras
    assert manifest["code_version"] == "3.8.0"
    assert manifest["deterministic"] is True
    assert manifest["metrics_val"]["macro_f1"] == 0.85


def test_deployed_release_checkpoint_strips_shadows():
    ckpt = {
        "format": "chemmind", "model": {"w": "deployed"}, "config": {"x": 1},
        "epoch": 13, "step": 100, "best_metric": 0.85, "best_swept": 0.856,
        "best_nll": 0.004, "rng": None, "metrics": {"macro_f1": 0.85},
        "best_weights": "ema",
        "ema": {"w": "ema"}, "raw": {"w": "raw"},
        "raw_metrics": {"macro_f1": 0.84}, "ema_metrics": {"macro_f1": 0.856},
    }
    clean = deployed_release_checkpoint(ckpt)
    # shadows stripped
    for shadow in ("ema", "raw", "raw_metrics", "ema_metrics"):
        assert shadow not in clean
    # deployed weights + provenance + metadata kept
    assert clean["model"] == {"w": "deployed"}
    assert clean["best_weights"] == "ema"
    assert clean["config"] == {"x": 1}
    assert clean["metrics"] == {"macro_f1": 0.85}
    # non-checkpoint passthrough (build_release can still copyfile it)
    assert deployed_release_checkpoint("raw bytes") == "raw bytes"
    assert deployed_release_checkpoint({"no_model": 1}) == {"no_model": 1}
    # non-EMA checkpoint (no shadows) passes through unchanged in content
    plain = {"format": "chemmind", "model": {"w": 1}, "config": {}}
    assert deployed_release_checkpoint(plain) == plain


def test_load_current_manifest_missing(tmp_path):
    assert load_current_manifest(tmp_path) is None