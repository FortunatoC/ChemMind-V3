"""Unit tests: partial ``--init-backbone`` load when the model is DEEPER than the
pretrained backbone (Candidato #2: 10 ID-CNN blocks from the 8-block ``ssl_v38``).

``load_init_backbone`` loads every name+shape-matching tensor (``strict=False``)
and — when ``zero_unseen_blocks`` — zeroes the ``conv`` of ``context.blocks`` the
backbone does not have, so each extra residual block is the **identity** at step 0
(the SSL backbone stays undisturbed). An 8-block model + 8-block backbone has no
unseen block => nothing zeroed (v3.8.0 behaviour unchanged).
"""

from __future__ import annotations

import pytest
import torch

from chemmind.config import ModelConfig, build_model_cfg
from chemmind.model import ChemMindNet
from chemmind.training.trainer import BACKBONE_PREFIXES, load_init_backbone

pytestmark = pytest.mark.unit

DILATIONS_10 = "1,2,4,8,1,2,4,8,2,1"


def _backbone_subset(model: ChemMindNet) -> dict:
    """Backbone-prefixed tensors of ``model`` (stands in for the 8-block SSL
    backbone: subword + char_cnn + context, 44 tensors at the default dims)."""
    return {k: v.clone() for k, v in model.state_dict().items()
            if k.startswith(BACKBONE_PREFIXES)}


def _is_zero(net: ChemMindNet, key: str) -> bool:
    return int(torch.count_nonzero(net.state_dict()[key])) == 0


def test_build_model_cfg_10_blocks():
    cfg = build_model_cfg(dilations=DILATIONS_10)
    assert len(cfg.dilations) == 10
    assert len(ChemMindNet(cfg).context.blocks) == 10


def test_partial_load_10blk_zeroes_unseen():
    bb = _backbone_subset(ChemMindNet(ModelConfig()))          # 8-block backbone
    net10 = ChemMindNet(build_model_cfg(dilations=DILATIONS_10)).eval()
    loaded, skipped, zeroed = load_init_backbone(net10, bb)
    assert loaded == len(bb)                                    # all match name+shape
    assert skipped == []
    assert zeroed == [8, 9]                                     # the two extra blocks
    assert _is_zero(net10, "context.blocks.8.conv.weight")
    assert _is_zero(net10, "context.blocks.8.conv.bias")
    assert _is_zero(net10, "context.blocks.9.conv.weight")
    assert _is_zero(net10, "context.blocks.9.conv.bias")
    # the 8 shared blocks kept the backbone weights (not zeroed)
    assert not _is_zero(net10, "context.blocks.0.conv.weight")


def test_zeroed_extra_blocks_are_identity():
    # The zeroed extra blocks (8, 9) must be the IDENTITY: running all 10 blocks
    # gives the same context output as running the first 8 only. Dilation-agnostic
    # (tests the zero-init residual identity, independent of the dilation schedule).
    cfg10 = build_model_cfg(dilations=DILATIONS_10)
    net10 = ChemMindNet(cfg10).eval()
    load_init_backbone(net10, _backbone_subset(ChemMindNet(ModelConfig())))
    x = torch.randn(2, 7, cfg10.d_in)
    with torch.no_grad():
        ctx = net10.context
        h = ctx.input_proj(x).transpose(1, 2)
        for blk in ctx.blocks[:8]:
            h = blk(h)
        assert torch.allclose(ctx(x), h.transpose(1, 2), atol=1e-6)


def test_zero_unseen_disabled_leaves_random():
    bb = _backbone_subset(ChemMindNet(ModelConfig()))
    net10 = ChemMindNet(build_model_cfg(dilations=DILATIONS_10)).eval()
    torch.manual_seed(0)
    loaded, _, zeroed = load_init_backbone(net10, bb, zero_unseen_blocks=False)
    assert loaded == len(bb)
    assert zeroed == []
    assert not _is_zero(net10, "context.blocks.8.conv.weight")


def test_v380_8blk_unchanged_no_zeroing():
    # backward-compat: an 8-block model + 8-block backbone has NO unseen block =>
    # nothing zeroed, nothing skipped (pre-change behaviour, byte-identical load).
    net8 = ChemMindNet(ModelConfig()).eval()
    loaded, skipped, zeroed = load_init_backbone(net8, _backbone_subset(net8))
    assert loaded == 44
    assert skipped == []
    assert zeroed == []