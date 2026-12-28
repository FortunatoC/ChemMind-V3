"""Parity: PyTorch (release) vs safetensors vs ONNX Runtime CPU — export bundle.

Covers the V3.8.0 HF-bundle contract (``chemmind/export/onnx_view.py``):
bitwise safetensors round-trip, logit parity across variable batch/seq/subwords/
bytes (incl. long sequences), both general and polyabs schemas, identical
entities on the 6 control sentences and the golden-200, and an on-the-fly
latency report (ONNX Runtime vs PyTorch CPU, golden-200, batch=1).

Requires the optional ``export`` group (``uv sync --group export``) and a
packaged release under ``artifacts/releases/current``; skips otherwise so the
unit gate stays green on minimal installs and fresh clones.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ort = pytest.importorskip(
    "onnxruntime", reason="optional 'export' group not installed (uv sync --group export)"
)
pytest.importorskip("safetensors")
pytest.importorskip("onnx")

import torch

from safetensors.torch import load_file, save_file

from chemmind.checkpoint import read_json, torch_load
from chemmind.config import ModelConfig
from chemmind.export.onnx_view import ExportChemMindNet, export_onnx
from chemmind.export.parity import (
    build_tau,
    compare_preds,
    decode_preds,
    ort_forward,
    sentence_batch,
    torch_forward,
)
from chemmind.model.network import ChemMindNet
from chemmind.taxonomy import POLYABS_DATASETS

REPO = Path(__file__).resolve().parents[2]
RELEASE = REPO / "artifacts" / "releases" / "current"
GOLDEN = REPO / "data" / "benchmarks" / "pareto_golden_200.jsonl"
CONTROLS = REPO / "data" / "control_sentences.jsonl"

LOGIT_TOL = 1e-4

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        not (RELEASE.exists() and GOLDEN.exists() and CONTROLS.exists()),
        reason="release/benchmark fixtures are machine-local",
    ),
]


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """Hermetic export of the current release: safetensors + ONNX session.

    Exports once per module from ``artifacts/releases/current`` (no dependence
    on a previously written bundle); everything runs on CPU float32.
    """
    ckpt = torch_load(RELEASE / "model.pt")
    config = ModelConfig.from_dict(ckpt["config"]["model"])
    net = ChemMindNet(config)
    net.load_state_dict(ckpt["model"])
    net.eval()

    tmp = tmp_path_factory.mktemp("hf_bundle")
    sd_path = tmp / "model.safetensors"
    sd = {k: v.detach().to(torch.float32).contiguous() for k, v in ckpt["model"].items()}
    save_file(sd, str(sd_path), metadata={"format": "pt"})
    net_st = ChemMindNet(config)
    net_st.load_state_dict(load_file(str(sd_path)))
    net_st.eval()

    onnx_path = tmp / "model.onnx"
    export_onnx(ExportChemMindNet.from_chemmind(net), onnx_path)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    temperature, tau, tau_polyabs = build_tau(read_json(RELEASE / "calib.json"))
    return SimpleNamespace(
        net=net, net_st=net_st, sess=sess, config=config, sd=sd,
        temperature=temperature, tau=tau, tau_polyabs=tau_polyabs,
    )


def _random_batch(cfg: ModelConfig, b: int, t: int, s: int, w: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "buckets": torch.randint(1, cfg.num_buckets, (b, t, s), generator=g),
        "byte_ids": torch.randint(1, 257, (b, t, w), generator=g),
        "seq_len": torch.randint(1, t + 1, (b,), generator=g),
    }


def test_safetensors_roundtrip_bitwise(bundle):
    """model.safetensors reloads bitwise-identical to the release state_dict."""
    cfg = bundle.config
    assert all(v.dtype == torch.float32 for v in bundle.sd.values())
    batch = _random_batch(cfg, 3, 24, 11, cfg.max_bytes, seed=7)
    mask = torch.tensor([True, False, True])
    with torch.no_grad():
        a = bundle.net(batch["buckets"], batch["byte_ids"], batch["seq_len"], None,
                       polyabs_mask=mask)
        b = bundle.net_st(batch["buckets"], batch["byte_ids"], batch["seq_len"], None,
                          polyabs_mask=mask)
    assert torch.equal(a.span_logits, b.span_logits)
    assert torch.equal(a.span_mask, b.span_mask)
    assert torch.equal(a.mention_logits, b.mention_logits)


# (B, T, S, W): includes T < l_max, long T (127/256), heavy padding, W < max_bytes.
SHAPE_CASES = [
    (1, 8, 6, 24),
    (1, 31, 13, 24),
    (4, 16, 24, 24),
    (4, 64, 13, 24),
    (2, 127, 6, 24),
    (1, 256, 24, 24),
    (3, 20, 9, 12),
]


@pytest.mark.parametrize("b,t,s,w", SHAPE_CASES)
def test_logits_parity_variable_shapes(bundle, b, t, s, w):
    """PyTorch vs ONNX Runtime: max |Δlogit| < 1e-4 on variable-size batches."""
    batch = _random_batch(bundle.config, b, t, s, w, seed=1000 + 100 * b + t)
    tl, tm, tmn = torch_forward(bundle.net, batch, polyabs=False)
    ol, om, omn = ort_forward(bundle.sess, batch, polyabs=False)
    assert float(np.abs(tl - ol).max()) < LOGIT_TOL
    assert float(np.abs(tmn - omn).max()) < LOGIT_TOL
    assert np.array_equal(tm, om)


def test_polyabs_schema_parity(bundle):
    """General + polyabs schemas: mask input selects the adapter residual.

    All-False (general), all-True (polyabs) and mixed masks; the trained
    adapter must actually change polyabs rows (non-vacuity), and the ORT graph
    must compose row-wise exactly (masked rows == all-True rows).
    """
    cfg = bundle.config
    batch = _random_batch(cfg, 4, 37, 9, cfg.max_bytes, seed=99)
    batch["seq_len"] = torch.tensor([37, 30, 37, 12])
    regimes = {
        "general": torch.zeros(4, dtype=torch.bool),
        "polyabs": torch.ones(4, dtype=torch.bool),
        "mixed": torch.tensor([True, False, True, False]),
    }
    torch_outs, ort_outs = {}, {}
    for name, mask in regimes.items():
        with torch.no_grad():
            out = bundle.net(batch["buckets"], batch["byte_ids"], batch["seq_len"], None,
                             polyabs_mask=mask)
        feed = {
            "buckets": batch["buckets"].numpy(),
            "byte_ids": batch["byte_ids"].numpy(),
            "seq_len": batch["seq_len"].numpy(),
            "polyabs_mask": mask.numpy(),
        }
        ol, om, _ = bundle.sess.run(None, feed)
        assert float(np.abs(out.span_logits.numpy() - ol).max()) < LOGIT_TOL
        assert np.array_equal(out.span_mask.numpy(), om)
        torch_outs[name] = out.span_logits.numpy()
        ort_outs[name] = ol
    # non-vacuity: the trained adapter changes polyabs rows vs general
    assert float(np.abs(torch_outs["polyabs"] - torch_outs["general"]).max()) > 1e-6
    # ORT structural composition: masked rows == all-True rows, others == general
    sel = np.array([True, False, True, False])
    assert np.array_equal(ort_outs["mixed"][sel], ort_outs["polyabs"][sel])
    assert np.array_equal(ort_outs["mixed"][~sel], ort_outs["general"][~sel])


def test_control_sentences_parity(bundle):
    """The 6 control sentences: identical entities/labels, PyTorch vs ONNX Runtime."""
    cfg = bundle.config
    records = [json.loads(line)
               for line in CONTROLS.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 6
    for i, rec in enumerate(records):
        sb = sentence_batch(rec["text"], cfg)
        tl, tm, _ = torch_forward(bundle.net, sb["batch"], False)
        ol, om, _ = ort_forward(bundle.sess, sb["batch"], False)
        assert float(np.abs(tl - ol).max()) < LOGIT_TOL
        kw = dict(temperature=bundle.temperature, tau=bundle.tau, l_max=cfg.l_max)
        seq_len = sb["batch"]["seq_len"].numpy()
        pt = decode_preds(sb["text"], sb["row"]["token_starts"], sb["row"]["token_ends"],
                          tl, tm, seq_len, **kw)
        po = decode_preds(sb["text"], sb["row"]["token_starts"], sb["row"]["token_ends"],
                          ol, om, seq_len, **kw)
        assert compare_preds(pt, po) == [], f"control sentence {i}: {rec['text'][:60]!r}"


@pytest.mark.slow
def test_golden200_parity(bundle):
    """Golden-200 (canonical decode incl. polyabs routing): identical predictions."""
    cfg = bundle.config
    records = [json.loads(line)
               for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 200
    for rec in records:
        use_polyabs = rec.get("dataset") in POLYABS_DATASETS
        tau_use = bundle.tau_polyabs if use_polyabs else bundle.tau
        sb = sentence_batch(rec["text"], cfg)
        tl, tm, _ = torch_forward(bundle.net, sb["batch"], use_polyabs)
        ol, om, _ = ort_forward(bundle.sess, sb["batch"], use_polyabs)
        kw = dict(temperature=bundle.temperature, tau=tau_use, l_max=cfg.l_max)
        seq_len = sb["batch"]["seq_len"].numpy()
        pt = decode_preds(sb["text"], sb["row"]["token_starts"], sb["row"]["token_ends"],
                          tl, tm, seq_len, **kw)
        po = decode_preds(sb["text"], sb["row"]["token_starts"], sb["row"]["token_ends"],
                          ol, om, seq_len, **kw)
        diffs = compare_preds(pt, po)
        if diffs:
            pytest.fail(f"golden record {rec['id']} ({rec.get('dataset')}): {diffs[:3]}")


@pytest.mark.slow
def test_latency_report(bundle):
    """On-the-fly p50/p95 ms/sentence: model.onnx (ORT CPU) vs PyTorch CPU.

    Protocol mirrors ``reports/pareto_bench_v380_cpu.json`` (batch1_ms):
    golden-200 sentences, one forward per sentence, warmup excluded. No hard
    assert on absolute numbers (machine-dependent) — the comparison is printed
    for the release report; sanity asserts only.
    """
    cfg = bundle.config
    records = [json.loads(line)
               for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    batches = [sentence_batch(r["text"], cfg)["batch"] for r in records]

    for _ in range(10):  # warmup, excluded
        torch_forward(bundle.net, batches[0], False)
        ort_forward(bundle.sess, batches[0], False)

    def timed(fn):
        out = []
        for batch in batches:
            t0 = time.perf_counter()
            fn(batch)
            out.append((time.perf_counter() - t0) * 1e3)
        return out

    t_ms = timed(lambda b: torch_forward(bundle.net, b, False))
    o_ms = timed(lambda b: ort_forward(bundle.sess, b, False))

    def p50p95(xs):
        return float(np.percentile(xs, 50)), float(np.percentile(xs, 95))

    tp50, tp95 = p50p95(t_ms)
    op50, op95 = p50p95(o_ms)
    print(f"\nlatency golden-200 (B=1, n={len(batches)}, warmup excluded, model-only):")
    print(f"  PyTorch CPU  : p50 {tp50:.2f} ms  p95 {tp95:.2f} ms")
    print(f"  ONNX Runtime : p50 {op50:.2f} ms  p95 {op95:.2f} ms")
    ref = REPO / "reports" / "pareto_bench_v380_cpu.json"
    if ref.exists():
        entry = next(r for r in read_json(ref).get("releases", [])
                     if r.get("release", "").startswith("v3.8.0"))
        b1 = entry["latency"]["batch1_ms"]
        print(f"  reference (pareto_bench_v380_cpu): p50 {b1['p50']:.2f} ms  p95 {b1['p95']:.2f} ms")
    assert tp50 > 0 and op50 > 0
    assert np.isfinite(tp50) and np.isfinite(op50)