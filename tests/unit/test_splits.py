"""Unit tests: deterministic document-level hash split + split plumbing."""

import pytest

from chemmind.config import PipelineConfig
from chemmind.ingestion.pipeline import _doc_split
from chemmind.training.data import oversample_rows, split_by_column, split_for_training

pytestmark = pytest.mark.unit


def test_doc_split_deterministic():
    cfg = PipelineConfig()
    assert _doc_split("polymerabstracts", "Polymer X abstract.", cfg) == \
        _doc_split("polymerabstracts", "Polymer X abstract.", cfg)


def test_doc_split_quota_extremes():
    full = PipelineConfig(val_fraction=1.0, val_fraction_overrides={},
                          test_fraction=0.0, test_fraction_overrides={})
    none = PipelineConfig(val_fraction=0.0, val_fraction_overrides={},
                          test_fraction=0.0, test_fraction_overrides={})
    assert _doc_split("any", "text", full) == "val"
    assert _doc_split("any", "text", none) == "train"


def test_doc_split_override_per_dataset():
    cfg = PipelineConfig(val_fraction=0.0, val_fraction_overrides={"ds": 1.0},
                         test_fraction=0.0, test_fraction_overrides={})
    assert _doc_split("ds", "t", cfg) == "val"
    assert _doc_split("other", "t", cfg) == "train"


def test_doc_split_normalization_insensitive():
    # case + unicode folding happen before hashing
    cfg = PipelineConfig()
    assert _doc_split("d", "Fe₃O₄ paper", cfg) == _doc_split("d", "fe3o4 paper", cfg)


def test_split_by_column_defaults_missing_to_train():
    rows = [{"split": "train"}, {"split": "val"}, {"id": "x"}]
    train, val, test = split_by_column(rows)
    assert (len(train), len(val), len(test)) == (2, 1, 0)


def test_split_by_column_three_way():
    rows = [
        {"split": "train"}, {"split": "train"},
        {"split": "val"},
        {"split": "test"}, {"split": "test"},
    ]
    train, val, test = split_by_column(rows)
    assert (len(train), len(val), len(test)) == (2, 1, 2)


def test_split_for_training_excludes_test_rows():
    # held-out test rows must never enter train or val, in either mode
    rows = [
        {"split": "train"}, {"split": "val"},
        {"split": "test"}, {"split": "test"},
    ]
    tr, va = split_for_training(rows, 0.0, 42)  # column mode
    assert (len(tr), len(va)) == (1, 1)
    tr2, va2 = split_for_training(rows, 0.5, 42)  # random mode: pool excludes test
    assert len(tr2) + len(va2) == 2


def test_split_for_training_modes():
    rows = [{"split": "val"}, {"split": "train"}, {"split": "train"}]
    tr, va = split_for_training(rows, 0.0, 42)  # stamped column
    assert (len(tr), len(va)) == (2, 1)
    tr2, va2 = split_for_training(rows, 0.5, 42)  # random override: round(3*0.5)=2 val
    assert (len(tr2), len(va2)) == (1, 2)


def test_doc_split_test_quota():
    # test_frac=1.0 (val 0) -> every document lands in the held-out test split
    cfg = PipelineConfig(val_fraction=0.0, val_fraction_overrides={},
                         test_fraction=1.0, test_fraction_overrides={})
    assert _doc_split("any", "text", cfg) == "test"


def test_oversample_rows_duplicates_target_dataset():
    rows = [
        {"id": "a", "dataset": "polymerabstracts"},
        {"id": "b", "dataset": "chemu"},
        {"id": "c", "dataset": "polymerabstracts"},
    ]
    out = oversample_rows(rows, {"polymerabstracts": 3})
    assert len(out) == 7  # 2 polymerabstracts x3 + 1 chemu x1
    assert sum(r["dataset"] == "polymerabstracts" for r in out) == 6
    assert sum(r["dataset"] == "chemu" for r in out) == 1


def test_oversample_rows_factor_one_is_noop():
    rows = [{"id": "a", "dataset": "x"}, {"id": "b", "dataset": "y"}]
    assert len(oversample_rows(rows, {})) == 2
    assert len(oversample_rows(rows, {"x": 1})) == 2