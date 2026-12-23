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