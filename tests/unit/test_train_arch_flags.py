"""Unit tests: ModelConfig defaults are the proven V3.2.0 backbone
(4 ID-CNN blocks [1,2,4,1], no MHSA); MHSA stays optional and the
chemmind-train ablation flags still reproduce/override it."""

import pytest

from chemmind.config import ModelConfig, build_model_cfg
from chemmind.model import ChemMindNet

pytestmark = pytest.mark.unit


def test_defaults_are_v32_backbone():
    cfg = build_model_cfg()
    assert cfg == ModelConfig()
    assert cfg.use_mhsa is False
    assert cfg.dilations == (1, 2, 4, 1)


def test_default_network_no_mhsa_4_blocks():
    net = ChemMindNet(ModelConfig())
    assert net.mhsa is None
    assert len(net.context.blocks) == 4
    assert net.config.dilations == (1, 2, 4, 1)


def test_ablation_flags_reproduce_default():
    # --no-mhsa --dilations 1,2,4,1 now equals the default backbone.
    cfg = build_model_cfg(no_mhsa=True, dilations="1,2,4,1")
    assert cfg == ModelConfig()
    assert cfg.use_mhsa is False
    assert cfg.dilations == (1, 2, 4, 1)


def test_dilations_override_keeps_default_no_mhsa():
    cfg = build_model_cfg(dilations="1,2,4,2,1")
    assert cfg.dilations == (1, 2, 4, 2, 1)
    assert cfg.use_mhsa is False  # default kept (MHSA off)


def test_mhsa_still_optional():
    # MHSA code remains available (future: Pre-LN + low lr); default is off.
    net = ChemMindNet(ModelConfig(use_mhsa=True))
    assert net.mhsa is not None