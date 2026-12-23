"""Unit tests: experience replay buffer + row mixing."""

import pytest

from chemmind.training.replay import ExperienceReplayBuffer, build_replay_rows

pytestmark = pytest.mark.unit


def test_build_replay_rows_ratio_and_determinism(tmp_path, row_factory):
    new = [row_factory([f"w{i}", "x", "y", "z", "q"]) for i in range(10)]
    buf = ExperienceReplayBuffer(tmp_path / "hist.parquet")
    buf.add_rows([row_factory([f"h{i}", "a", "b", "c", "d"]) for i in range(50)])
    mixed1 = build_replay_rows(new, buf, ratio=0.3, seed=7)
    mixed2 = build_replay_rows(new, buf, ratio=0.3, seed=7)
    assert [r["id"] for r in mixed1] == [r["id"] for r in mixed2]
    n_hist = int(round(10 * 0.3 / 0.7))  # 4
    assert len(mixed1) == 10 + n_hist
    assert mixed1[:10] == new  # new rows first, replay appended


def test_build_replay_rows_zero_ratio_returns_new_only(tmp_path, row_factory):
    new = [row_factory(["a", "b", "c"])]
    buf = ExperienceReplayBuffer(tmp_path / "h.parquet")
    assert build_replay_rows(new, buf, ratio=0.0) == new


def test_build_replay_rows_empty_buffer(tmp_path, row_factory):
    new = [row_factory(["a", "b", "c"])]
    buf = ExperienceReplayBuffer(tmp_path / "h.parquet")
    mixed = build_replay_rows(new, buf, ratio=0.5, seed=1)
    assert mixed == new


def test_buffer_roundtrip(tmp_path, row_factory):
    p = tmp_path / "h.parquet"
    buf = ExperienceReplayBuffer(p)
    rows = [row_factory(["a", "b", "c", "d", "e"]) for _ in range(3)]
    buf.add_rows(rows)
    buf.save()
    buf2 = ExperienceReplayBuffer(p)
    assert len(buf2) == 3
    assert [r["id"] for r in buf2.rows] == [r["id"] for r in rows]


def test_buffer_caps_at_capacity(tmp_path, row_factory):
    p = tmp_path / "h.parquet"
    buf = ExperienceReplayBuffer(p, capacity=5)
    buf.add_rows([row_factory(["a", "b", "c", "d", "e"]) for _ in range(8)])
    assert len(buf) == 5
    buf.save()
    assert len(ExperienceReplayBuffer(p)) == 5