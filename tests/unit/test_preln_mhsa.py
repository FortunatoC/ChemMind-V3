"""V3.10 Phase 2 — Pre-LN MHSA with zero-init residual gate(s).

Pins the contract that makes the layer safe on an SSL-init backbone: gate=0 =>
the block is the IDENTITY (step-0 forward == b192int), yet gradients still flow
through the gates so it trains up from identity. Separate ``mhsa_preln`` slot =>
pre-V3.10 checkpoints/configs load strictly.
"""
from dataclasses import replace

import pytest
import torch

from chemmind.config import ModelConfig, build_model_cfg
from chemmind.export.onnx_view import ExportChemMindNet
from chemmind.model.context import PreLNAttentionBlock
from chemmind.model.network import ChemMindNet

pytestmark = pytest.mark.unit


def _small_cfg(**kw):
    base = dict(num_buckets=2000, d_w=32, d_c=24, d_h=64, len_emb_dim=8, l_max=8,
                span_bottleneck=32, span_interior_dim=16, use_polyabs_head=True)
    base.update(kw)
    return ModelConfig(**base)


def _inputs(cfg, b=2, t=10, s=8, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(1, cfg.num_buckets, (b, t, s), generator=g),
            torch.randint(1, 257, (b, t, cfg.max_bytes), generator=g),
            torch.randint(1, t + 1, (b,), generator=g),
            torch.zeros(b, dtype=torch.bool))


def test_preln_identity_at_init():
    torch.manual_seed(0)
    blk = PreLNAttentionBlock(64, nhead=4, dropout=0.0, ffn_dim=128,
                              zero_init_gate=True).eval()
    h = torch.randn(2, 7, 64)
    with torch.no_grad():
        assert torch.allclose(blk(h), h, atol=1e-6)  # gate=0 => identity


def test_preln_gate_receives_gradient():
    torch.manual_seed(0)
    blk = PreLNAttentionBlock(64, nhead=4, dropout=0.0, ffn_dim=128,
                              zero_init_gate=True)
    blk(torch.randn(2, 7, 64)).sum().backward()
    # gates start at 0 but dL/dgate != 0 (attn/FFN output is non-zero)
    assert blk.gate_attn.grad is not None and blk.gate_ffn.grad is not None
    assert float(blk.gate_attn.grad.abs()) > 0.0
    assert float(blk.gate_ffn.grad.abs()) > 0.0


def test_preln_nonzero_gate_changes_output():
    torch.manual_seed(0)
    blk = PreLNAttentionBlock(64, nhead=4, dropout=0.0, ffn_dim=128,
                              zero_init_gate=True).eval()
    with torch.no_grad():
        blk.gate_attn.fill_(1.0)
        blk.gate_ffn.fill_(1.0)
    h = torch.randn(2, 7, 64)
    with torch.no_grad():
        assert not torch.allclose(blk(h), h, atol=1e-3)  # gate=1 => active


def test_preln_ffn_dim_zero_is_attention_only():
    torch.manual_seed(0)
    blk = PreLNAttentionBlock(64, nhead=4, dropout=0.0, ffn_dim=0,
                              zero_init_gate=True).eval()
    assert not hasattr(blk, "ffn")
    h = torch.randn(2, 7, 64)
    with torch.no_grad():
        assert torch.allclose(blk(h), h, atol=1e-6)


def test_preln_nhead_must_divide_d_model():
    with pytest.raises(ValueError):
        PreLNAttentionBlock(64, nhead=5)  # 64 % 5 != 0


def test_config_preln_defaults_and_backcompat():
    cfg = ModelConfig.from_dict({"d_h": 256, "l_max": 8})  # old dict, no mhsa keys
    assert cfg.mhsa_pre_ln is False
    assert cfg.mhsa_zero_init_gate is True
    assert cfg.mhsa_ffn_dim == 1024


def test_build_model_cfg_preln():
    cfg = build_model_cfg(use_polyabs_head=True, span_bottleneck=192,
                          span_interior_dim=64, mhsa_pre_ln=True)
    assert cfg.mhsa_pre_ln is True and cfg.mhsa_ffn_dim == 1024
    assert build_model_cfg(mhsa_pre_ln=True, mhsa_ffn_dim=0).mhsa_ffn_dim == 0


def test_model_preln_slot_and_step0_identity():
    torch.manual_seed(0)
    net_b = ChemMindNet(_small_cfg()).eval()
    net_p = ChemMindNet(replace(_small_cfg(), mhsa_pre_ln=True, mhsa_ffn_dim=128)).eval()
    assert net_b.mhsa_preln is None and net_p.mhsa_preln is not None
    # sync shared weights; mhsa_preln is absent from net_b => stays gate=0
    net_p.load_state_dict(net_b.state_dict(), strict=False)
    buckets, byte_ids, seq_len, mask = _inputs(net_b.config)
    with torch.no_grad():
        ob = net_b(buckets, byte_ids, seq_len, None, polyabs_mask=mask)
        op = net_p(buckets, byte_ids, seq_len, None, polyabs_mask=mask)
    assert torch.allclose(ob.span_logits, op.span_logits, atol=1e-6)
    assert torch.allclose(ob.mention_logits, op.mention_logits, atol=1e-6)
    assert torch.equal(ob.span_mask, op.span_mask)


def test_export_view_loads_preln_strict():
    torch.manual_seed(0)
    net = ChemMindNet(_small_cfg(mhsa_pre_ln=True, mhsa_ffn_dim=128)).eval()
    view = ExportChemMindNet.from_chemmind(net)  # strict=True by parameter name
    assert view.mhsa_preln is not None