"""Unit tests: V3.3 / schema-s10 registration (taxonomy, config, snapshot name)."""

import pytest

from chemmind.config import PipelineConfig, TrainConfig
from chemmind.ingestion.pipeline import SourceSpec, snapshot_name
from chemmind.taxonomy import DATASET_MASKS, SOURCE_TIER_WEIGHTS, dataset_mask, tier_weight

pytestmark = pytest.mark.unit


def test_biomaterials_tier_and_mask():
    assert SOURCE_TIER_WEIGHTS["biomaterials"] == 0.5
    assert tier_weight("Biomaterials") == 0.5
    assert DATASET_MASKS["biomaterials"] == (1, 1, 1, 1)
    assert dataset_mask("biomaterials") == (1, 1, 1, 1)


def test_snapshot_name_schema10():
    src = [SourceSpec("biomaterials", "biomaterials", hf_repo="lamm-mit/x")]
    assert snapshot_name(PipelineConfig(), src, {}).startswith("s10_")


def test_biomaterials_split_overrides_70_15_15():
    cfg = PipelineConfig()
    assert cfg.val_fraction_overrides["biomaterials"] == 0.15
    assert cfg.test_fraction_overrides["biomaterials"] == 0.15


def test_early_stopping_patience_default_and_roundtrip():
    cfg = TrainConfig()
    assert cfg.early_stopping_patience == 7
    d = cfg.to_dict()
    assert d["early_stopping_patience"] == 7
    assert TrainConfig.from_dict(d).early_stopping_patience == 7