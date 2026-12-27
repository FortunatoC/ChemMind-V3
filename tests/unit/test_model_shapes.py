"""Unit tests: model forward shapes, span validity, train/eval bias, param budget."""

import torch
import pytest

from chemmind.config import ModelConfig
from chemmind.model import ChemMindNet, count_parameters

pytestmark = pytest.mark.unit


def _batch(cfg, b=2, t=10):
    torch.manual_seed(0)
    buckets = torch.randint(1, cfg.num_buckets, (b, t, 6))
    byte_ids = torch.randint(1, 257, (b, t, cfg.max_bytes))
    buckets[1, t // 2:] = 0
    byte_ids[1, t // 2:] = 0
    seq_len = torch.tensor([t, t // 2])
    return buckets, byte_ids, seq_len


def test_forward_shapes(tiny_model_cfg):
    net = ChemMindNet(tiny_model_cfg).eval()
    buckets, byte_ids, seq_len = _batch(tiny_model_cfg)
    with torch.no_grad():
        out = net(buckets, byte_ids, seq_len, None)
    k = 10 * tiny_model_cfg.l_max
    assert out.span_logits.shape == (2, k, tiny_model_cfg.num_classes)
    assert out.span_mask.shape == (2, k)
    assert out.mention_logits.shape == (2, 10, 1)


def test_span_mask_respects_seq_len(tiny_model_cfg):
    net = ChemMindNet(tiny_model_cfg).eval()
    buckets, byte_ids, seq_len = _batch(tiny_model_cfg)
    with torch.no_grad():
        out = net(buckets, byte_ids, seq_len, None)
    t, l = 10, tiny_model_cfg.l_max
    m0 = out.span_mask[0].reshape(t, l)
    m1 = out.span_mask[1].reshape(t, l)
    # validity: t + length - 1 < seq_len (seq_len=10 for row 0)
    assert bool(m0[0, 0])                 # unigram at t=0
    # longest span (length l) fits iff start + l - 1 < 10, i.e. start < 11 - l
    assert bool(m0[10 - l, l - 1])        # start=10-l: (10-l)+l-1 = 9 < 10
    assert not bool(m0[11 - l, l - 1])    # start=11-l: 10 >= 10 -> overflow
    assert bool(m1[:5, 0].all())          # unigrams valid for seq_len 5
    assert not bool(m1[5:, 0].any())
    assert not bool(m1[:, l - 1].any())   # longest spans: start+l-1 < 5 impossible


def test_dataset_bias_active_only_in_train_mode(tiny_model_cfg):
    net = ChemMindNet(tiny_model_cfg)
    buckets, byte_ids, seq_len = _batch(tiny_model_cfg)
    ds = torch.tensor([0, 1])
    net.train()
    with torch.no_grad():
        a = net(buckets, byte_ids, seq_len, ds)
        b = net(buckets, byte_ids, seq_len, None)
    assert not torch.allclose(a.span_logits, b.span_logits)
    net.eval()
    with torch.no_grad():
        c = net(buckets, byte_ids, seq_len, ds)
        d = net(buckets, byte_ids, seq_len, None)
    assert torch.allclose(c.span_logits, d.span_logits)


def test_char_encoding_is_case_sensitive(tiny_model_cfg):
    net = ChemMindNet(tiny_model_cfg).eval()
    up = torch.zeros((1, 1, tiny_model_cfg.max_bytes), dtype=torch.long)
    up[0, 0, :4] = torch.tensor([84, 105, 79, 50])   # "TiO2"
    lo = up.clone()
    lo[0, 0, :4] = torch.tensor([116, 105, 79, 50])  # "tiO2"
    with torch.no_grad():
        h_up = net.char_cnn(up)
        h_lo = net.char_cnn(lo)
    assert not torch.allclose(h_up, h_lo)


def test_spec_param_count_within_budget():
    # Explicit spec dims win over the stale "~1.5-4M" estimate (ADR-4).
    n = count_parameters(ChemMindNet())
    assert 10_000_000 < n < 25_000_000


def test_v33_arch_5_blocks_and_mhsa():
    # V3.3.0 architecture (5 ID-CNN blocks [1,2,4,2,1] + MHSA) stays
    # constructible but is NOT the default (default = V3.2.0 4-block no-MHSA).
    cfg = ModelConfig(use_mhsa=True, dilations=(1, 2, 4, 2, 1))
    assert cfg.dilations == (1, 2, 4, 2, 1)
    assert cfg.use_mhsa is True and cfg.mhsa_heads == 4
    net = ChemMindNet(cfg)
    assert len(net.context.blocks) == 5
    assert net.mhsa is not None


def test_v33_param_budget_backbone_vs_hash():
    # User budget: "~4.7M backbone + 12.8M hash table". The backbone excludes
    # the subword hash embedding (num_buckets * d_w = 100k * 128 = 12.8M), kept
    # whole to avoid chemical subword collisions.
    net = ChemMindNet()
    total = count_parameters(net)
    hash_table = net.subword.embedding.weight.numel()
    backbone = total - hash_table
    assert hash_table == 100_000 * 128  # 12.8M hash table, NOT reduced
    assert 3_000_000 < backbone < 6_000_000  # backbone (V3.8: 8 blocks, no MHSA)
    assert 10_000_000 < total < 25_000_000


def test_pre_v33_config_disables_mhsa():
    # A pre-V3.3.0 config dict (no `use_mhsa` key) must disable MHSA and use
    # its own 4 dilations, so V3.2.0 release weights load under strict
    # state_dict (the biomaterials protection pass depends on this).
    old = {"d_w": 128, "d_c": 96, "d_h": 256, "dilations": [1, 2, 4, 1],
           "l_max": 8, "len_emb_dim": 16, "num_buckets": 100_000}
    cfg = ModelConfig.from_dict(old)
    assert cfg.use_mhsa is False
    assert cfg.dilations == (1, 2, 4, 1)
    net = ChemMindNet(cfg)
    assert net.mhsa is None
    assert len(net.context.blocks) == 4


def test_arch_config_roundtrip():
    cfg = ModelConfig()
    d = cfg.to_dict()
    assert d["dilations"] == [1, 2, 4, 8, 1, 2, 4, 1]  # V3.8 8-block default
    assert d["char_kernels"] == [2, 3, 4, 5]
    assert d["use_mhsa"] is False and d["mhsa_heads"] == 4
    assert ModelConfig.from_dict(d) == cfg


def test_char_cnn_out_proj_forces_dc():
    # d_c=24 (3*8): Identity, output exactly d_c. d_c=128 (not divisible by 3):
    # 3*(128//3)=126 -> out_proj Linear(126,128) forces exactly d_c.
    from chemmind.model.char_cnn import ByteCharCNN
    x = torch.randint(1, 257, (2, 5, 24))
    assert ByteCharCNN(d_c=24)(x).shape == (2, 5, 24)
    assert ByteCharCNN(d_c=128)(x).shape == (2, 5, 128)