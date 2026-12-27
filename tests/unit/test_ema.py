"""Unit tests: V3.9 in-run EMA.

Covers: warmup decay schedule ``min(decay, (1+step)/(10+step))``; raw-vs-EMA
best-weight selection; dual raw/EMA validation logging; best_val.pt deploying
the winning weights while keeping both shadows; EMA off -> no shadow; resume
restoring the EMA shadow.
"""

import json

import pytest
import torch

from chemmind.checkpoint import torch_load
from chemmind.config import TrainConfig
from chemmind.model.network import ChemMindNet
from chemmind.training.data import ExampleStore
from chemmind.training.trainer import (
    Trainer,
    _ema_effective_decay,
    _pick_best_weights,
)

pytestmark = pytest.mark.unit


def _row(tokens, spans, dataset="d1", rid="r"):
    return {
        "id": rid,
        "dataset": dataset,
        "text": " ".join(tokens),
        "char_offset": 0,
        "tokens": tokens,
        "token_starts": list(range(len(tokens))),
        "token_ends": list(range(1, len(tokens) + 1)),
        "buckets": [[1, 2] for _ in tokens],
        "byte_ids": [[65] for _ in tokens],
        "span_starts": [s for s, _, _ in spans],
        "span_ends": [e for _, e, _ in spans],
        "span_labels": [lbls for _, _, lbls in spans],
        "span_ignored": [[] for _ in spans],
        "tier_weight": 0.5,
        "dataset_mask": [1, 1, 1, 1],
    }


def _rows():
    return [
        _row(["zinc", "oxide", "nanoparticles"], [(0, 2, ["INORGANIC"])], rid="r0"),
        _row(["poly", "lactic", "acid"], [(0, 2, ["POLYMER"])], rid="r1"),
        _row(["cisplatin", "and", "doxorubicin"], [(0, 1, ["ORGANIC"])], rid="r2"),
        _row(["titanium", "dioxide"], [(0, 1, ["INORGANIC"])], rid="r3"),
    ]


def _mk_trainer(tmp_path, tiny_model_cfg, ema_decay, epochs=1):
    model = ChemMindNet(tiny_model_cfg)
    cfg = TrainConfig(
        epochs=epochs,
        ema_decay=ema_decay,
        num_workers=0,
        device="cpu",
        batch_size=2,
        save_every_steps=10_000,
        early_stopping_patience=0,
    )
    store = ExampleStore(_rows())
    return Trainer(
        model, tiny_model_cfg, cfg, store, store, {"d1": 0},
        run_dir=tmp_path / "run",
    )


def test_ema_effective_decay_warmup():
    # step 0: warmup (1+0)/(10+0) = 0.1 < decay -> eff 0.1 (fast tracking, not
    # anchored to the random init)
    assert _ema_effective_decay(0.998, 0) == pytest.approx(0.1)
    # monotonically non-decreasing toward decay
    effs = [_ema_effective_decay(0.998, s) for s in range(0, 300)]
    assert all(b >= a for a, b in zip(effs, effs[1:]))
    # converges to decay for large step
    assert _ema_effective_decay(0.998, 100_000) == pytest.approx(0.998)
    # decay 0 -> EMA off
    assert _ema_effective_decay(0.0, 5) == 0.0
    # warmup caps below decay only early; once warmup >= decay, eff == decay
    assert _ema_effective_decay(0.5, 0) == pytest.approx(0.1)
    assert _ema_effective_decay(0.5, 100) == pytest.approx(0.5)


def test_pick_best_weights():
    raw = {"macro_f1_swept": 0.5, "nll": 0.3}
    # EMA off -> raw
    assert _pick_best_weights(raw, None) == ("raw", raw)
    # EMA better swept -> ema
    assert _pick_best_weights(raw, {"macro_f1_swept": 0.6, "nll": 0.3})[0] == "ema"
    # raw better swept -> raw
    assert _pick_best_weights(raw, {"macro_f1_swept": 0.4, "nll": 0.3})[0] == "raw"
    # tie swept, lower nll wins -> ema
    assert _pick_best_weights(raw, {"macro_f1_swept": 0.5, "nll": 0.2})[0] == "ema"
    assert _pick_best_weights(raw, {"macro_f1_swept": 0.5, "nll": 0.4})[0] == "raw"


def test_ema_train_dual_validation_and_checkpoint(tmp_path, tiny_model_cfg):
    trainer = _mk_trainer(tmp_path, tiny_model_cfg, ema_decay=0.5, epochs=1)
    assert trainer.ema_model is not None
    trainer.train()
    run_dir = tmp_path / "run"
    # metrics.jsonl logs both raw and EMA swept F1 / NLL + the winning side
    rec = json.loads(
        (run_dir / "metrics.jsonl").read_text().strip().splitlines()[-1]
    )
    assert "raw_macro_f1_swept" in rec and "ema_macro_f1_swept" in rec
    assert rec["best_weights"] in ("raw", "ema")
    # best_val.pt deploys the winner under "model" and keeps both shadows
    ck = torch_load(run_dir / "best_val.pt")
    assert "model" in ck and "raw" in ck and "ema" in ck
    assert ck["best_weights"] in ("raw", "ema")
    assert "raw_metrics" in ck and "ema_metrics" in ck
    # EMA shadow diverged from the live weights (update ran) and is finite
    model_p = next(trainer.model.parameters())
    ema_p = next(trainer.ema_model.parameters())
    assert torch.isfinite(ema_p).all()
    assert not torch.allclose(model_p, ema_p)


def test_ema_off_no_shadow(tmp_path, tiny_model_cfg):
    trainer = _mk_trainer(tmp_path, tiny_model_cfg, ema_decay=0.0, epochs=1)
    assert trainer.ema_model is None
    trainer.train()
    ck = torch_load(tmp_path / "run" / "best_val.pt")
    # no EMA state shadows when off (raw_metrics metadata may still be present)
    assert "ema" not in ck and "raw" not in ck
    rec = json.loads(
        (tmp_path / "run" / "metrics.jsonl").read_text().strip().splitlines()[-1]
    )
    assert "ema_macro_f1_swept" not in rec


def test_ema_resume_restores_shadow(tmp_path, tiny_model_cfg):
    trainer = _mk_trainer(tmp_path, tiny_model_cfg, ema_decay=0.5, epochs=1)
    trainer.train()
    resume_path = tmp_path / "run" / "last_resume.pt"
    saved = torch_load(resume_path)
    assert "ema" in saved and "raw" in saved
    # fresh trainer resumes -> EMA shadow + live weights restored from ckpt
    resumed = _mk_trainer(tmp_path, tiny_model_cfg, ema_decay=0.5, epochs=1)
    resumed._load_resume(resume_path)
    assert resumed.ema_model is not None
    resumed_ema = resumed.ema_model.state_dict()
    assert set(resumed_ema) == set(saved["ema"])
    for k in saved["ema"]:
        assert torch.allclose(resumed_ema[k], saved["ema"][k])