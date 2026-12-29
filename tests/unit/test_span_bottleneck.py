"""Unit tests: V3.10 span-interaction bottleneck (SpanBottleneck) + back-compat.

``span_bottleneck=None`` keeps the dense ``Conv2d(528,528,k=3)`` (byte-identical
V3.0-V3.8 => strict state_dict load of old checkpoints / SSL ``--init-backbone``);
a width swaps in the residual :class:`SpanBottleneck`
(``Conv2d(d,W,1) -> GELU -> Conv2d(W,W,3) -> GELU -> Conv2d(W,d,1)`` + residual),
cutting the interaction params. The export view reuses the SAME module, so
parameter names match and a release state_dict loads ``strict=True``; ONNX
parity is verified at the bottom (requires the optional export group).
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
from chemmind.model.spans import SpanBottleneck

pytestmark = pytest.mark.unit

LOGIT_TOL = 1e-4


def _batch(cfg, b=2, t=12, s=6, seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "buckets": torch.randint(1, cfg.num_buckets, (b, t, s), generator=g),
        "byte_ids": torch.randint(1, 257, (b, t, cfg.max_bytes), generator=g),
        "seq_len": torch.randint(1, t + 1, (b,), generator=g),
    }


# --- back-compat: span_bottleneck=None keeps the dense V3.8 interaction ---


def test_none_keeps_dense_conv2d(tiny_model_cfg):
    net = ChemMindNet(tiny_model_cfg)  # default span_bottleneck=None
    assert isinstance(net.spans.interaction, nn.Conv2d)
    assert not isinstance(net.spans.interaction, SpanBottleneck)
    keys = set(net.state_dict())
    assert {"spans.interaction.weight", "spans.interaction.bias"} <= keys
    assert not any(k.startswith("spans.interaction.reduce") for k in keys)


def test_from_dict_old_cfg_no_bottleneck():
    # A pre-V3.10 config dict (no span_bottleneck key) -> None (dense conv), so
    # V3.0-V3.8 checkpoints/configs keep loading strictly.
    old = {
        "d_w": 128, "d_c": 128, "d_h": 256, "len_emb_dim": 16, "l_max": 12,
        "dilations": [1, 2, 4, 8, 1, 2, 4, 1], "char_kernels": [2, 3, 4, 5],
    }
    assert ModelConfig.from_dict(old).span_bottleneck is None


def test_build_model_cfg_span_bottleneck():
    assert build_model_cfg().span_bottleneck is None
    assert build_model_cfg(span_bottleneck=192).span_bottleneck == 192


# --- bottleneck structure + param reduction ---


def test_bottleneck_uses_span_bottleneck(tiny_model_cfg):
    cfg = replace(tiny_model_cfg, span_bottleneck=32)
    net = ChemMindNet(cfg)
    assert isinstance(net.spans.interaction, SpanBottleneck)
    keys = set(net.state_dict())
    for sub in ("reduce", "mid", "expand"):
        assert f"spans.interaction.{sub}.weight" in keys
        assert f"spans.interaction.{sub}.bias" in keys


def test_bottleneck_reduces_params(tiny_model_cfg):
    # tiny: d_span = 2*64+8 = 136. dense interaction Conv2d(136,136,3) =
    # 136*136*9 + 136 = 166_600; bottleneck(32) = reduce 4_384 + mid 9_248 +
    # expand 4_488 = 18_120. Only spans.interaction differs between the two.
    dense = count_parameters(ChemMindNet(tiny_model_cfg))
    bn = count_parameters(ChemMindNet(replace(tiny_model_cfg, span_bottleneck=32)))
    assert dense - bn == 166_600 - 18_120 == 148_480


def test_bottleneck_forward_shapes(tiny_model_cfg):
    cfg = replace(tiny_model_cfg, span_bottleneck=32)
    net = ChemMindNet(cfg).eval()
    batch = _batch(cfg)
    with torch.no_grad():
        out = net(batch["buckets"], batch["byte_ids"], batch["seq_len"], None)
    b, t = batch["buckets"].shape[:2]
    assert out.span_logits.shape == (b, t * cfg.l_max, cfg.num_classes)
    assert out.span_mask.shape == (b, t * cfg.l_max)
    assert out.mention_logits.shape == (b, t, 1)
    assert torch.isfinite(out.span_logits).all()


# --- export view mirrors the bottleneck (strict param-name match) ---


def test_v38_strict_load_into_export_view(tiny_model_cfg):
    # bottleneck=None: training state_dict loads strict=True into the view
    # (V3.8 back-compat: identical parameter names).
    net = ChemMindNet(tiny_model_cfg).eval()
    assert ExportChemMindNet.from_chemmind(net) is not None


def test_bottleneck_strict_load_into_export_view(tiny_model_cfg):
    # bottleneck=32: the view reuses SpanBottleneck => same param names, strict.
    cfg = replace(tiny_model_cfg, span_bottleneck=32)
    net = ChemMindNet(cfg).eval()
    view = ExportChemMindNet.from_chemmind(net)
    assert isinstance(view.spans.interaction, SpanBottleneck)


# --- ONNX parity (requires the optional export group) ---


def test_bottleneck_onnx_parity(tiny_model_cfg, tmp_path):
    ort = pytest.importorskip("onnxruntime", reason="export group not installed")
    pytest.importorskip("onnx")

    cfg = replace(tiny_model_cfg, span_bottleneck=32)
    net = ChemMindNet(cfg).eval()
    onnx_path = tmp_path / "bottleneck.onnx"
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