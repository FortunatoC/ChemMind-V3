"""Unit tests for the V3.7 SSL pre-training script (scripts/pretrain_ssl.py).

Covers: subword masking shapes, chunked-head == unchunked CE (loss AND grads —
the V3.6 OOM-fix regression), bf16 autocast numeric stability on CPU, the
train-loss plateau early-stop helper, and the curve JSON writer. No data files
are touched: everything runs on synthetic tensors.
"""
import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.unit


def _load_ssl():
    spec = importlib.util.spec_from_file_location(
        "pretrain_ssl_mod", REPO / "scripts" / "pretrain_ssl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ssl = _load_ssl()


def _small_net(cfg):
    from chemmind.model.network import ChemMindNet
    net = ChemMindNet(cfg).eval()
    head = nn.Linear(cfg.d_h, cfg.num_buckets).eval()
    opt = torch.optim.SGD(list(net.parameters()) + list(head.parameters()), lr=0.0)
    return net, head, opt


@pytest.fixture()
def small_setup():
    from chemmind.config import ModelConfig
    cfg = ModelConfig(num_buckets=2000, d_w=32, d_c=24, d_h=64, l_max=12)
    torch.manual_seed(0)
    net, head, opt = _small_net(cfg)
    B, T, S = 8, 32, 4
    buckets = torch.randint(1, cfg.num_buckets, (B, T, S))  # all real slots
    byte_ids = torch.randint(0, 257, (B, T, cfg.max_bytes))
    return cfg, net, head, opt, buckets, byte_ids


def _grads(net, head):
    out = {f"net.{n}": p.grad.detach().clone()
           for n, p in net.named_parameters() if p.grad is not None}
    out.update({f"head.{n}": p.grad.detach().clone()
                for n, p in head.named_parameters() if p.grad is not None})
    return out


def test_mask_subwords_shapes(small_setup):
    cfg, net, head, opt, buckets, byte_ids = small_setup
    torch.manual_seed(7)
    masked, mask, targets = ssl._mask_subwords(buckets, 0.15)
    real = buckets > 0
    assert mask.dtype == torch.bool
    assert bool((mask & ~real).sum() == 0)                    # padding never masked
    assert targets.numel() == int(mask.sum())
    assert bool((masked[mask] == 0).all())                    # masked slots zeroed
    assert bool((masked[~mask] == buckets[~mask]).all())      # rest untouched


def test_ssl_step_none_when_nothing_masked(small_setup):
    cfg, net, head, opt, buckets, byte_ids = small_setup
    zero_buckets = torch.zeros_like(buckets)  # all padding -> no real slots
    assert ssl.ssl_step(net, head, opt, zero_buckets, byte_ids, 0.15) is None


def test_ssl_step_chunked_equals_unchunked(small_setup, monkeypatch):
    # The V3.6 OOM fix chunked the 100k-wide head; the chunked gradient
    # accumulation must stay bit-comparable to a single full-batch CE.
    cfg, net, head, opt, buckets, byte_ids = small_setup
    monkeypatch.setattr(ssl, "_SSL_HEAD_CHUNK", 64)  # force multiple chunks
    torch.manual_seed(42)
    loss_chunked = ssl.ssl_step(net, head, opt, buckets, byte_ids, 0.15)
    g_chunked = _grads(net, head)
    # unchunked reference, same seed -> same mask
    net.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    torch.manual_seed(42)
    masked, mask, targets = ssl._mask_subwords(buckets, 0.15)
    n = int(mask.sum())
    assert n > 64  # the reference really spans multiple chunks too
    h = net.encode(masked, byte_ids)
    b_idx, t_idx, _ = torch.nonzero(mask, as_tuple=True)
    ref_loss = F.cross_entropy(head(h[b_idx, t_idx]), targets)
    ref_loss.backward()
    g_ref = _grads(net, head)
    assert loss_chunked is not None
    assert abs(loss_chunked - float(ref_loss.detach())) < 1e-4
    assert set(g_chunked) == set(g_ref)
    max_gd = max((g_chunked[k] - g_ref[k]).abs().max().item() for k in g_chunked)
    assert max_gd < 1e-4
    assert all(torch.isfinite(v).all().item() for v in g_chunked.values())


def test_ssl_step_amp_bf16_stable_on_cpu(small_setup):
    # bf16 autocast on CPU: loss must stay close to fp32 and grads finite
    # (CE itself is cast up to fp32 inside ssl_step; bf16 needs no scaler).
    cfg, net, head, opt, buckets, byte_ids = small_setup
    torch.manual_seed(11)
    loss_fp32 = ssl.ssl_step(net, head, opt, buckets, byte_ids, 0.15, amp=False)
    torch.manual_seed(0)
    net2, head2, opt2 = _small_net(cfg)
    net2.load_state_dict(net.state_dict())
    head2.load_state_dict(head.state_dict())
    torch.manual_seed(11)  # same mask as the fp32 run
    loss_bf16 = ssl.ssl_step(net2, head2, opt2, buckets, byte_ids, 0.15, amp=True)
    assert loss_fp32 is not None and loss_bf16 is not None
    rel = abs(loss_bf16 - loss_fp32) / max(abs(loss_fp32), 1e-9)
    assert rel < 0.10, f"bf16 loss rel diff {rel:.4f} too large"
    for p in net2.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all().item()
    for p in head2.parameters():
        assert torch.isfinite(p.grad).all().item()


def test_plateau_reached():
    assert ssl._plateau_reached([3.0, 2.99, 2.985, 2.984], 2, 0.015) is True
    assert ssl._plateau_reached([3.0, 2.5, 2.0, 1.99], 2, 0.015) is False
    assert ssl._plateau_reached([3.0, 2.99], 2, 0.015) is False  # too few epochs
    assert ssl._plateau_reached([], 2, 0.015) is False
    assert ssl._plateau_reached([3.0, 2.9, 2.8], 0, 0.015) is False  # disabled
    # improvement exactly == delta is NOT a plateau (strict <)
    assert ssl._plateau_reached([3.0, 2.985, 2.97, 2.955], 2, 0.015) is False


def test_write_curve(tmp_path):
    args = Namespace(
        data="snap", corpus=None, out=tmp_path / "ssl_backbone.pt", device="cpu",
        epochs=12, batch_size=64, mask_rate=0.15, lr=3e-4, weight_decay=0.01,
        seed=42, amp="auto", early_stopping_patience=2, plateau_delta=0.015,
    )
    entries = [{"epoch": 1, "loss": 7.19, "seconds": 81.0, "batches": 100}]
    p = tmp_path / "ssl_backbone_curve.json"
    ssl._write_curve(p, entries, True, args)
    payload = json.loads(p.read_text(encoding="utf-8"))
    assert payload["stopped_early"] is True
    assert payload["epochs"] == entries
    assert payload["config"]["epochs"] == 12
    assert payload["config"]["amp"] == "auto"
    assert payload["config"]["plateau_delta"] == 0.015
    assert payload["config"]["corpus"] == "None"


def test_load_corpus_rows(tmp_path):
    import pandas as pd

    from chemmind.config import ModelConfig

    df = pd.DataFrame(
        {
            "id": ["ssl:0", "ssl:1"],
            "source": ["s14-train", "bio-materials-60K"],
            "text": ["hello world foo", "second sentence here"],
            "tokens": [["hello", "world", "foo"], ["second", "sentence", "here"]],
        }
    )
    p = tmp_path / "corpus.parquet"
    df.to_parquet(p, index=False)
    cfg = ModelConfig(num_buckets=2000, d_w=32, d_c=24, d_h=64)
    rows, skipped = ssl.load_corpus_rows(p, cfg)
    assert skipped == 0
    assert len(rows) == 2
    assert rows[0]["dataset"] == "ssl-corpus"
    assert rows[0]["tokens"] == ["hello", "world", "foo"]
    assert len(rows[0]["buckets"]) == 3
    assert len(rows[0]["byte_ids"]) == 3
    assert rows[0]["span_starts"] == []
    # tokenizer-drift guard: stored tokens that no longer match are skipped
    df2 = pd.DataFrame(
        {"id": ["x"], "source": ["s"], "text": ["alpha beta"], "tokens": [["gamma"]]}
    )
    p2 = tmp_path / "drift.parquet"
    df2.to_parquet(p2, index=False)
    rows2, skipped2 = ssl.load_corpus_rows(p2, cfg)
    assert rows2 == [] and skipped2 == 1