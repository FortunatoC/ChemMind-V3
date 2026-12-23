"""Unit tests: config dataclass JSON-safe round-trips."""

import json

import pytest

from chemmind.config import TrainConfig

pytestmark = pytest.mark.unit


def test_train_config_weight_round_trip():
    cfg = TrainConfig(pos_weight=(1.5, 1.5, 1.0, 1.0),
                      class_weight=(1.71, 1.45, 0.59, 0.26))
    d = cfg.to_dict()
    json.dumps(d)  # must be JSON-serializable (lists, not tuples)
    assert d["pos_weight"] == [1.5, 1.5, 1.0, 1.0]
    assert d["class_weight"] == [1.71, 1.45, 0.59, 0.26]
    back = TrainConfig.from_dict(d)
    assert back.pos_weight == (1.5, 1.5, 1.0, 1.0)
    assert back.class_weight == (1.71, 1.45, 0.59, 0.26)


def test_train_config_weights_default_none():
    cfg = TrainConfig()
    assert cfg.pos_weight is None
    assert cfg.class_weight is None
    d = cfg.to_dict()
    assert d["pos_weight"] is None
    assert d["class_weight"] is None
    back = TrainConfig.from_dict(d)
    assert back.pos_weight is None
    assert back.class_weight is None