"""Unit tests: V3.10 depthwise-separable span interaction (SpanDepthwiseSeparable).

``span_interaction="dwsep"`` swaps the dense ``Conv2d(d,d,k=3)`` for a residual
depthwise-separable block (``Conv2d(d,d,3,groups=d) -> GELU -> Conv2d(d,d,1)`` +
residual): ~284k params at d_span=528 (vs 2.51M dense) with **no** rank bottleneck
on the span channels. The default ``"dense"`` and the legacy ``span_bottleneck``
width both keep byte-identical V3.0-V3.8 / b192-b256 behaviour (strict load).
The export view reuses the SAME module => identical parameter names, strict load,
ONNX parity (requires the optional export group).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from chemmind.config import ModelConfig, build_model_cfg
from chemmind.export.onnx_view import ExportChemMindNet, export_onnx
from chemmind.export.parity import ort_forward, torch_forward
from chemmind.model import ChemMindNet, count_parameters
from chemmind.model.spans import (
    SpanBottleneck,
    SpanDepthwiseSeparable,
    build_span_interaction,
)

pytestmark = pytest.mark.unit

LOGIT_TOL = 1e-4


def _batch(cfg, b=2, t=12, s=6, seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "buckets": torch.randint(1, cfg.num_buckets, (b, t, s), generator=g),
        "byte_ids": torch.randint(1, 257, (b, t, cfg.max_bytes), generator=g),
        "seq_len": torch.randint(1, t + 1, (b,), generator=g),
    }


# --- resolution + back-compat ---


def test_build_span_interaction_resolution():
    assert isinstance(build_span_interaction(136, "dense", None), nn.Conv2d)
    assert isinstance(build_span_interaction(136, "bottleneck", 32), SpanBottleneck)
    assert isinstance(build_span_interaction(136, "dwsep", None), SpanDepthwiseSeparable)
    # back-compat: a non-None span_bottleneck (b192/b256 cfgs) wins over "dense"
    assert isinstance(build_span_interaction(136, "dense", 192), SpanBottleneck)
    with pytest.raises(ValueError):
        build_span_interaction(136, "bottleneck", None)  # bottleneck needs a width
    with pytest.raises(ValueError):
        build_span_interaction(136, "bogus", None)


def test_default_span_interaction_is_dense(tiny_model_cfg):
    assert build_model_cfg().span_interaction == "dense"
    # tiny_model_cfg carries the defaults (span_interaction="dense",
    # span_bottleneck=None) => the dense V3.8 Conv2d interaction.
    net = ChemMindNet(tiny_model_cfg)
    assert isinstance(net.spans.interaction, nn.Conv2d)
    assert not isinstance(net.spans.interaction, SpanDepthwiseSeparable)


def test_from_dict_old_cfg_defaults_dense():
    # pre-span_interaction dicts (V3.0-V3.8, b192/b256) keep loading: no
    # span_interaction key -> "dense"; a span_bottleneck key still -> bottleneck.
    old = {"d_w": 128, "d_c": 128, "d_h": 256, "len_emb_dim": 16, "l_max": 12}
    assert ModelConfig.from_dict(old).span_interaction == "dense"
    b = ModelConfig.from_dict({**old, "span_bottleneck": 192})
    assert b.span_bottleneck == 192 and b.span_interaction == "dense"
    assert isinstance(ChemMindNet(b).spans.interaction, SpanBottleneck)


def test_build_model_cfg_span_interaction():
    assert build_model_cfg(span_interaction="dwsep").span_interaction == "dwsep"
    b = build_model_cfg(span_interaction="bottleneck", span_bottleneck=192)
    assert b.span_interaction == "bottleneck" and b.span_bottleneck == 192


# --- dwsep structure + param reduction ---


def test_dwsep_uses_depthwise_separable(tiny_model_cfg):
    cfg = replace(tiny_model_cfg, span_interaction="dwsep")
    net = ChemMindNet(cfg)
    assert isinstance(net.spans.interaction, SpanDepthwiseSeparable)
    keys = set(net.state_dict())
    for sub in ("depthwise", "pointwise"):
        assert f"spans.interaction.{sub}.weight" in keys
        assert f"spans.interaction.{sub}.bias" in keys
    # depthwise is grouped: weight (d, 1, 3, 3), groups == d_span (136 for tiny)
    assert net.spans.interaction.depthwise.weight.shape == (136, 1, 3, 3)
    assert net.spans.interaction.depthwise.groups == 136


def test_dwsep_reduces_params(tiny_model_cfg):
    # tiny d_span=136. dense Conv2d(136,136,3) = 136*136*9 + 136 = 166_600;
    # dwsep = depthwise (136*9 + 136 = 1_360) + pointwise (136*136 + 136 = 18_632)
    # = 19_992. Only spans.interaction differs between the two.
    dense = count_parameters(ChemMindNet(tiny_model_cfg))
    dw = count_parameters(ChemMindNet(replace(tiny_model_cfg, span_interaction="dwsep")))
    assert dense - dw == 166_600 - 19_992 == 146_608


def test_dwsep_forward_shapes(tiny_model_cfg):
    cfg = replace(tiny_model_cfg, span_interaction="dwsep")
    net = ChemMindNet(cfg).eval()
    batch = _batch(cfg)
    with torch.no_grad():
        out = net(batch["buckets"], batch["byte_ids"], batch["seq_len"], None)
    b, t = batch["buckets"].shape[:2]
    assert out.span_logits.shape == (b, t * cfg.l_max, cfg.num_classes)
    assert out.span_mask.shape == (b, t * cfg.l_max)
    assert out.mention_logits.shape == (b, t, 1)
    assert torch.isfinite(out.span_logits).all()


def test_dwsep_backward_flows(tiny_model_cfg):
    cfg = replace(tiny_model_cfg, span_interaction="dwsep")
    net = ChemMindNet(cfg)
    net.train()
    batch = _batch(cfg)
    out = net(batch["buckets"], batch["byte_ids"], batch["seq_len"], None)
    out.span_logits.sum().backward()
    named = dict(net.named_parameters())
    for name in ("spans.interaction.depthwise.weight",
                 "spans.interaction.pointwise.weight"):
        g = named[name].grad
        assert g is not None
        assert torch.isfinite(g).all()
        assert g.abs().sum() > 0


# --- export view mirrors dwsep (strict param-name match) ---


def test_dwsep_strict_load_into_export_view(tiny_model_cfg):
    cfg = replace(tiny_model_cfg, span_interaction="dwsep")
    net = ChemMindNet(cfg).eval()
    view = ExportChemMindNet.from_chemmind(net)  # strict=True by param name
    assert isinstance(view.spans.interaction, SpanDepthwiseSeparable)


# --- ONNX parity (requires the optional export group) ---


def test_dwsep_onnx_parity(tiny_model_cfg, tmp_path):
    ort = pytest.importorskip("onnxruntime", reason="export group not installed")
    pytest.importorskip("onnx")

    cfg = replace(tiny_model_cfg, span_interaction="dwsep")
    net = ChemMindNet(cfg).eval()
    onnx_path = tmp_path / "dwsep.onnx"
    export_onnx(ExportChemMindNet.from_chemmind(net), onnx_path)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    batch = _batch(cfg, b=2, t=12, s=6, seed=7)
    tl, tm, tmn = torch_forward(net, batch, polyabs=False)
    ol, om, omn = ort_forward(sess, batch, polyabs=False)
    assert float(np.abs(tl - ol).max()) < LOGIT_TOL
    assert float(np.abs(tmn - omn).max()) < LOGIT_TOL
    assert np.array_equal(tm, om)