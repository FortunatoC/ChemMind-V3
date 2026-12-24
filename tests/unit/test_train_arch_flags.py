"""Unit tests: chemmind-train architecture-ablation flags (--no-mhsa/--dilations).

Single-variable ablation support: ``build_model_cfg`` maps the CLI overrides onto
a ModelConfig without touching the V3.3.0 defaults, and the resulting network is
the V3.2.0 4-block / no-MHSA backbone (or the default 5-block + MHSA).
"""

import pytest

from chemmind.config import ModelConfig, build_model_cfg
from chemmind.model import ChemMindNet

pytestmark = pytest.mark.unit


def test_defaults_unchanged():
    cfg = build_model_cfg()
    assert cfg == ModelConfig()
    assert cfg.use_mhsa is True
    assert cfg.dilations == (1, 2, 4, 2, 1)


def test_v32_backbone_config():
    cfg = build_model_cfg(no_mhsa=True, dilations="1,2,4,1")
    assert cfg.use_mhsa is False
    assert cfg.dilations == (1, 2, 4, 1)


def test_v32_backbone_network():
    net = ChemMindNet(build_model_cfg(no_mhsa=True, dilations="1,2,4,1"))
    assert net.mhsa is None
    assert len(net.context.blocks) == 4
    assert net.config.dilations == (1, 2, 4, 1)


def test_default_network_has_mhsa_5_blocks():
    net = ChemMindNet(ModelConfig())
    assert net.mhsa is not None
    assert len(net.context.blocks) == 5


def test_dilations_only_keeps_mhsa():
    cfg = build_model_cfg(dilations="1,2,4,1")
    assert cfg.use_mhsa is True
    assert cfg.dilations == (1, 2, 4, 1)