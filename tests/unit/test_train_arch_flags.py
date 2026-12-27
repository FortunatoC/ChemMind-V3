"""Unit tests: ModelConfig defaults are the V3.8 backbone
(8 ID-CNN blocks [1,2,4,8,1,2,4,1], CharCNN k=(2,3,4,5), d_c=128, no MHSA);
MHSA stays optional and the chemmind-train ablation flags still override it."""

import pytest

from chemmind.config import ModelConfig, build_model_cfg
from chemmind.model import ChemMindNet

pytestmark = pytest.mark.unit


def test_defaults_are_v38_backbone():
    cfg = build_model_cfg()
    assert cfg == ModelConfig()
    assert cfg.use_mhsa is False
    assert cfg.dilations == (1, 2, 4, 8, 1, 2, 4, 1)
    assert cfg.char_kernels == (2, 3, 4, 5)
    assert cfg.d_c == 128


def test_default_network_no_mhsa_8_blocks():
    net = ChemMindNet(ModelConfig())
    assert net.mhsa is None
    assert len(net.context.blocks) == 8
    # Conv1d.dilation is a 1-tuple -> [0]
    assert [b.conv.dilation[0] for b in net.context.blocks] == [1, 2, 4, 8, 1, 2, 4, 1]
    assert net.config.dilations == (1, 2, 4, 8, 1, 2, 4, 1)


def test_ablation_flags_reproduce_v32_backbone():
    # --no-mhsa --dilations 1,2,4,1 reproduces the V3.2-V3.7 4-block backbone
    # (no longer the default: V3.8 defaults to 8 blocks).
    cfg = build_model_cfg(no_mhsa=True, dilations="1,2,4,1")
    assert cfg.use_mhsa is False
    assert cfg.dilations == (1, 2, 4, 1)
    assert cfg != ModelConfig()


def test_dilations_override_keeps_default_no_mhsa():
    cfg = build_model_cfg(dilations="1,2,4,2,1")
    assert cfg.dilations == (1, 2, 4, 2, 1)
    assert cfg.use_mhsa is False  # default kept (MHSA off)


def test_mhsa_still_optional():
    # MHSA code remains available (future: Pre-LN + low lr); default is off.
    net = ChemMindNet(ModelConfig(use_mhsa=True))
    assert net.mhsa is not None