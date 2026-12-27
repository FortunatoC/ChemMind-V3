"""Unit tests: V3.2 swept validation criterion + early stopping.

Covers: ``macro_f1_swept`` / ``swept_thresholds`` / ``swept_per_class`` on
validation; best_val selection = swept macro-F1 with lower-NLL tie-break;
early stopping after ``early_stopping_patience`` epochs without improvement;
resume restoring ``best_swept`` / ``best_nll``.
"""

from unittest import mock

import pytest

from chemmind.config import TrainConfig
from chemmind.model.network import ChemMindNet
from chemmind.training.data import ExampleStore
from chemmind.training.trainer import SWEEP_THRESHOLDS, Trainer

pytestmark = pytest.mark.unit


def _row(tokens, spans, dataset="d1"):
    return {
        "id": "r",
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
        "span_labels": [l for _, _, l in spans],
        "span_ignored": [[] for _ in spans],
        "tier_weight": 0.5,
        "dataset_mask": [1, 1, 1, 1],
    }


def _mk_trainer(tmp_path, tiny_model_cfg, rows, epochs=2, patience=7):
    model = ChemMindNet(tiny_model_cfg)
    cfg = TrainConfig(
        epochs=epochs,
        early_stopping_patience=patience,
        num_workers=0,
        device="cpu",
        batch_size=2,
        save_every_steps=10_000,
    )
    store = ExampleStore(rows)
    return Trainer(model, tiny_model_cfg, cfg, store, store, {"d1": 0},
                   run_dir=tmp_path / "run")


def _metrics(swept, nll):
    return {
        "epoch": 0,
        "macro_f1": 0.5,
        "macro_f1_swept": swept,
        "swept_thresholds": {},
        "swept_per_class": {},
        "nll": nll,
        "avg_train_loss": 0.1,
        "epoch_seconds": 0.0,
        "per_class": {},
    }


def test_evaluate_returns_swept_metrics(tmp_path, tiny_model_cfg):
    rows = [
        _row(["collagen", "scaffold"], [(0, 1, ["CHEM_OR_MAT", "POLYMER"])]),
        _row(["titanium", "dioxide"], [(0, 1, ["CHEM_OR_MAT", "INORGANIC"])]),
    ]
    trainer = _mk_trainer(tmp_path, tiny_model_cfg, rows, epochs=1)
    m = trainer.evaluate()
    assert "macro_f1_swept" in m and "nll" in m and "macro_f1" in m
    assert set(m["swept_thresholds"]) == {
        "ORGANIC", "INORGANIC", "POLYMER", "CHEM_OR_MAT",
    }
    assert all(t in SWEEP_THRESHOLDS for t in m["swept_thresholds"].values())
    assert set(m["swept_per_class"]) == set(m["swept_thresholds"])
    expected = sum(m["swept_per_class"].values()) / len(m["swept_per_class"])
    assert m["macro_f1_swept"] == pytest.approx(expected)


def test_best_selection_uses_swept_with_nll_tiebreak(tmp_path, tiny_model_cfg):
    rows = [_row(["a"], [(0, 1, ["CHEM_OR_MAT"])])]
    trainer = _mk_trainer(tmp_path, tiny_model_cfg, rows, epochs=4, patience=0)
    # epoch0: first best. epoch1: EQUAL swept, lower nll -> tie-break saves.
    # epoch2: worse swept -> no save. epoch3: better swept -> save.
    seq = [_metrics(0.30, 0.50), _metrics(0.30, 0.40),
           _metrics(0.29, 0.10), _metrics(0.31, 0.90)]
    saved: list[tuple[float, float]] = []
    real_save = trainer._save_best

    def spy(metrics, *args, **kwargs):
        saved.append((metrics["macro_f1_swept"], metrics["nll"]))
        real_save(metrics, *args, **kwargs)

    with mock.patch.object(trainer, "_validate", side_effect=seq), \
            mock.patch.object(trainer, "_train_epoch", return_value=0.0), \
            mock.patch.object(trainer, "_save_best", side_effect=spy):
        result = trainer.train()
    assert saved == [(0.30, 0.50), (0.30, 0.40), (0.31, 0.90)]
    assert result["best_metric"] == pytest.approx(0.31)
    assert result["best_swept"] == pytest.approx(0.31)
    assert result["best_nll"] == pytest.approx(0.90)
    assert result["early_stopped"] is False


def test_early_stopping_halts_after_patience(tmp_path, tiny_model_cfg):
    rows = [_row(["a"], [(0, 1, ["CHEM_OR_MAT"])])]
    trainer = _mk_trainer(tmp_path, tiny_model_cfg, rows, epochs=8, patience=2)
    flat = [_metrics(0.30, 0.50)] * 8
    with mock.patch.object(trainer, "_validate", side_effect=flat), \
            mock.patch.object(trainer, "_train_epoch", return_value=0.0):
        result = trainer.train()
    assert result["early_stopped"] is True
    assert result["epochs_without_improvement"] == 2
    lines = (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 3  # epoch0 improves; epochs 1-2 do not -> stop


def test_patience_zero_disables_early_stopping(tmp_path, tiny_model_cfg):
    rows = [_row(["a"], [(0, 1, ["CHEM_OR_MAT"])])]
    trainer = _mk_trainer(tmp_path, tiny_model_cfg, rows, epochs=3, patience=0)
    flat = [_metrics(0.30, 0.50)] * 3
    with mock.patch.object(trainer, "_validate", side_effect=flat), \
            mock.patch.object(trainer, "_train_epoch", return_value=0.0):
        result = trainer.train()
    assert result["early_stopped"] is False
    lines = (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 3


def test_resume_restores_best_swept_and_nll(tmp_path, tiny_model_cfg):
    rows = [_row(["a"], [(0, 1, ["CHEM_OR_MAT"])])]
    trainer = _mk_trainer(tmp_path, tiny_model_cfg, rows, epochs=1, patience=0)
    with mock.patch.object(trainer, "_validate", side_effect=[_metrics(0.42, 0.33)]), \
            mock.patch.object(trainer, "_train_epoch", return_value=0.0):
        result = trainer.train()
    assert result["best_swept"] == pytest.approx(0.42)

    trainer2 = _mk_trainer(tmp_path, tiny_model_cfg, rows, epochs=2, patience=0)
    trainer2._load_resume(tmp_path / "run" / "last_resume.pt")
    assert trainer2.best_swept == pytest.approx(result["best_swept"])
    assert trainer2.best_nll == pytest.approx(result["best_nll"])
    assert trainer2.epoch == 1