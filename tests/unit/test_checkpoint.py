"""Unit tests: atomic checkpoint primitives."""

from pathlib import Path

import pytest
import torch

from chemmind.checkpoint import (
    atomic_torch_save,
    atomic_write_json,
    read_json,
    torch_load,
)

pytestmark = pytest.mark.unit


def test_atomic_json_roundtrip(tmp_path):
    p = tmp_path / "sub" / "calib.json"
    atomic_write_json({"a": 1, "b": [2, 3]}, p)
    assert read_json(p) == {"a": 1, "b": [2, 3]}
    assert not list(tmp_path.rglob("*.tmp*"))


def test_atomic_json_overwrite_leaves_single_file(tmp_path):
    p = tmp_path / "x.json"
    atomic_write_json({"v": 1}, p)
    atomic_write_json({"v": 2}, p)
    assert read_json(p)["v"] == 2
    assert len(list(tmp_path.iterdir())) == 1


def test_atomic_torch_save_roundtrip(tmp_path):
    p = tmp_path / "ckpt.pt"
    payload = {"model": {"w": torch.tensor([1.0, 2.0])}, "epoch": 3}
    atomic_torch_save(payload, p)
    loaded = torch_load(p)
    assert loaded["epoch"] == 3
    assert torch.equal(loaded["model"]["w"], torch.tensor([1.0, 2.0]))
    assert not list(tmp_path.glob("*.tmp*"))


def test_torch_load_accepts_map_location(tmp_path):
    # CPU tensors must load without a GPU present (weights_only path).
    p = tmp_path / "t.pt"
    atomic_torch_save({"x": torch.ones(2)}, p)
    loaded = torch_load(p, map_location="cpu")
    assert torch.equal(loaded["x"], torch.ones(2))