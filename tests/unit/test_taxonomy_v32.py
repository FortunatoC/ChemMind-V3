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


def test_snapshot_name_schema12():
    src = [SourceSpec("biomaterials", "biomaterials", hf_repo="lamm-mit/x")]
    assert snapshot_name(PipelineConfig(), src, {}).startswith("s12_")


def test_nlm_chem_supervision_mask():
    # V3.4 / s12: nlm-chem supervises CHEM_OR_MAT only (mask (0,0,0,1)); the
    # weak-bridge promoter is deliberately NOT enabled (its inorganic-keyword
    # rule misfires on NLM-Chem's surfactant / dye / organophosphate vocab).
    assert dataset_mask("nlm-chem") == (0, 0, 0, 1)
    assert DATASET_MASKS["nlm-chem"] == (0, 0, 0, 1)
    from chemmind.ingestion.weak_bridge import ORGANIC_SOURCES, WEAK_BRIDGE_DATASETS
    assert "nlm-chem" not in WEAK_BRIDGE_DATASETS
    assert "nlm-chem" not in ORGANIC_SOURCES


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