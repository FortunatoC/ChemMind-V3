"""Unit tests: V3.10 Phase 2 — interior span mean-pooling (``span_interior_dim``).

``span_interior_dim > 0`` (e.g. 64) appends to each span feature the projected
exact interior mean ``GELU(Linear(d_h, D)(mean(h[start:start+L])))``, computed via
an ONNX-safe prefix-sum (``interior_span_mean``), so ``d_span`` grows
``2*d_h + len_emb_dim -> 2*d_h + len_emb_dim + D``. The default ``0`` keeps the
span feature byte-identical to V3.0-V3.10 (strict load). The export view reuses
the SAME prefix-sum + projection => identical parameter names, strict load, ONNX
parity (requires the optional export group).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from chemmind.config import ModelConfig, build_model_cfg
from chemmind.export.onnx_view import ExportChemMindNet, export_onnx
from chemmind.export.parity import ort_forward, torch_forward
from chemmind.model import ChemMindNet, count_parameters
from chemmind.model.spans import interior_span_mean

pytestmark = pytest.mark.unit

LOGIT_TOL = 1e-4


def _batch(cfg, b=2, t=12, s=6, seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "buckets": torch.randint(1, cfg.num_buckets, (b, t, s), generator=g),
        "byte_ids": torch.randint(1, 257, (b, t, cfg.max_bytes), generator=g),
        "seq_len": torch.randint(1, t + 1, (b,), generator=g),
    }


def _ref_interior_mean(h, l_max):
    """Reference loop: ``out[:, s, i] = mean(h[:, s:s+i+1])`` on fillable cells."""
    b, t, d = h.shape
    out = h.new_zeros((b, t, l_max, d))
    for i in range(l_max):
        length = i + 1
        for s in range(t):
            if s + length <= t:
                out[:, s, i] = h[:, s:s + length].mean(dim=1)
    return out


def _fillable_mask(b, t, l_max):
    m = torch.zeros(b, t, l_max, dtype=torch.bool)
    for i in range(l_max):
        for s in range(t):
            if s + (i + 1) <= t:
                m[:, s, i] = True
    return m


# --- prefix-sum vs reference loop ---


def test_interior_mean_matches_loop():
    torch.manual_seed(0)
    for (B, T, D, L) in [(2, 12, 32, 6), (1, 16, 16, 8), (3, 10, 8, 5)]:
        h = torch.randn(B, T, D)
        got, ref = interior_span_mean(h, L), _ref_interior_mean(h, L)
        mask = _fillable_mask(B, T, L)
        # float32 cumsum order: ~1e-6, not bitwise; fillable cells only.
        assert torch.allclose(got[mask], ref[mask], atol=1e-5)


def test_interior_mean_L1_equals_h_start():
    # L=1 span is the single token h[start] => pool == h_start (float32 order).
    torch.manual_seed(1)
    h = torch.randn(2, 12, 32)
    got = interior_span_mean(h, 8)
    assert torch.allclose(got[:, :, 0], h, atol=1e-5)


def test_interior_mean_L2_is_pair_mean():
    torch.manual_seed(2)
    h, T = torch.randn(2, 12, 16), 12
    got = interior_span_mean(h, 6)
    for s in range(T - 1):  # fillable: s + 2 <= T
        assert torch.allclose(got[:, s, 1], (h[:, s] + h[:, s + 1]) / 2, atol=1e-5)


# --- config + back-compat ---


def test_default_span_interior_dim_is_zero():
    assert build_model_cfg().span_interior_dim == 0
    base = ModelConfig()
    assert base.d_span == 2 * base.d_h + base.len_emb_dim


def test_from_dict_old_cfg_defaults_interior_zero():
    # pre-Phase-2 dicts (V3.0-V3.10, b192/b256/dwsep): no span_interior_dim key
    # -> 0 -> d_span byte-identical => strict load unchanged.
    old = {"d_w": 128, "d_c": 128, "d_h": 256, "len_emb_dim": 16, "l_max": 12,
           "use_polyabs_head": True, "span_bottleneck": 192}
    cfg = ModelConfig.from_dict(old)
    assert cfg.span_interior_dim == 0
    assert cfg.d_span == 528


def test_build_model_cfg_span_interior_dim():
    assert build_model_cfg(span_interior_dim=64).span_interior_dim == 64
    assert build_model_cfg().span_interior_dim == 0


def test_interior_zero_has_no_proj(tiny_model_cfg):
    net = ChemMindNet(tiny_model_cfg)
    assert not hasattr(net.spans, "interior_proj")
    assert not any("interior" in k for k in net.state_dict())
    assert net.spans.d_span == 2 * tiny_model_cfg.d_h + tiny_model_cfg.len_emb_dim


def test_interior_on_d_span_cascade(tiny_model_cfg):
    D = 16
    cfg = replace(tiny_model_cfg, span_interior_dim=D)
    net = ChemMindNet(cfg)
    base = 2 * tiny_model_cfg.d_h + tiny_model_cfg.len_emb_dim
    assert cfg.d_span == base + D
    assert net.spans.d_span == base + D
    assert net.classifier.fc1.in_features == base + D  # reads d_span dynamically
    assert net.spans.interior_proj.in_features == tiny_model_cfg.d_h
    assert net.spans.interior_proj.out_features == D


def test_interior_param_count(tiny_model_cfg):
    D = 16
    net_on = ChemMindNet(replace(tiny_model_cfg, span_interior_dim=D))
    off = count_parameters(ChemMindNet(tiny_model_cfg))
    on = count_parameters(net_on)
    assert on > off
    interior = sum(p.numel() for n, p in net_on.spans.named_parameters()
                   if n.startswith("interior_proj"))
    assert interior == tiny_model_cfg.d_h * D + D


# --- forward / backward / padding ---


def test_interior_forward_shapes(tiny_model_cfg):
    cfg = replace(tiny_model_cfg, span_interior_dim=16)
    net = ChemMindNet(cfg).eval()
    batch = _batch(cfg)
    out = net(batch["buckets"], batch["byte_ids"], batch["seq_len"], None)
    b, t = batch["buckets"].shape[0], batch["buckets"].shape[1]
    assert out.span_logits.shape == (b, t * cfg.l_max, cfg.num_classes)
    assert out.span_mask.shape == (b, t * cfg.l_max)
    assert torch.isfinite(out.span_logits).all()


def test_interior_backward_flows(tiny_model_cfg):
    cfg = replace(tiny_model_cfg, span_interior_dim=16)
    net = ChemMindNet(cfg)
    net.train()
    batch = _batch(cfg)
    out = net(batch["buckets"], batch["byte_ids"], batch["seq_len"], None)
    out.span_logits.sum().backward()
    g = dict(net.named_parameters())["spans.interior_proj.weight"].grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


def test_interior_padding_masked(tiny_model_cfg):
    # A padded row (seq_len < T): span (start, L) valid iff start + (L-1) < seq_len.
    # Interior pooling must not leak padding into the mask or the logits.
    cfg = replace(tiny_model_cfg, span_interior_dim=16)
    net = ChemMindNet(cfg).eval()
    B, T, S = 2, 12, 6
    g = torch.Generator().manual_seed(3)
    buckets = torch.randint(1, cfg.num_buckets, (B, T, S), generator=g)
    byte_ids = torch.randint(1, 257, (B, T, cfg.max_bytes), generator=g)
    seq_len = torch.tensor([T, T - 4])
    out = net(buckets, byte_ids, seq_len, None)
    mask, l = out.span_mask, cfg.l_max
    for b_idx, sl in enumerate([T, T - 4]):
        for start in range(T):
            for i in range(l):  # i = L - 1
                valid = (start + i) < sl
                assert bool(mask[b_idx, start * l + i]) == valid
    assert torch.isfinite(out.span_logits).all()


# --- export view + ONNX parity ---


def test_interior_strict_load_into_export_view(tiny_model_cfg):
    cfg = replace(tiny_model_cfg, span_interior_dim=16, span_bottleneck=32)
    net = ChemMindNet(cfg).eval()
    view = ExportChemMindNet.from_chemmind(net)  # strict=True by param name
    assert hasattr(view.spans, "interior_proj")
    assert view.spans.d_span == cfg.d_span


def test_interior_onnx_parity(tiny_model_cfg, tmp_path):
    ort = pytest.importorskip("onnxruntime", reason="export group not installed")
    pytest.importorskip("onnx")
    cfg = replace(tiny_model_cfg, span_interior_dim=16, span_bottleneck=32)
    net = ChemMindNet(cfg).eval()
    onnx_path = tmp_path / "interior.onnx"
    export_onnx(ExportChemMindNet.from_chemmind(net), onnx_path)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    for (b, t, s, seed) in [(2, 12, 6, 7), (1, 16, 8, 11)]:
        batch = _batch(cfg, b=b, t=t, s=s, seed=seed)
        for polyabs in (False, True):
            tl, tm, tmn = torch_forward(net, batch, polyabs)
            ol, om, omn = ort_forward(sess, batch, polyabs)
            assert float(np.abs(tl - ol).max()) < LOGIT_TOL
            assert float(np.abs(tmn - omn).max()) < LOGIT_TOL
            assert np.array_equal(tm, om)