"""Unit tests: calibration against a stub model with separable logits."""

import numpy as np
import pytest
import torch

from chemmind import calibration
from chemmind.calibration import calibrate
from chemmind.config import ModelConfig
from chemmind.model.network import SpanOutput

pytestmark = pytest.mark.unit

L = 3
C = 4


class StubModel:
    """Returns precomputed outputs; eval() is a no-op."""

    def __init__(self, out):
        self.out = out

    def eval(self):
        return self

    def __call__(self, buckets, byte_ids, seq_len, dataset_id, polyabs_mask=None):
        return self.out


def _batch_and_model():
    # One example, 3 tokens; gold span (0,1) INORGANIC; separable logits.
    t = 3
    k = t * L
    logits = torch.full((1, k, C), -8.0)
    logits[0, 0, 1] = 8.0  # INORGANIC = CLASS_TO_INDEX 1
    span_mask = torch.zeros((1, k), dtype=torch.bool)
    for tt in range(t):
        for length in range(1, L + 1):
            if tt + length - 1 < t:
                span_mask[0, tt * L + (length - 1)] = True
    out = SpanOutput(
        span_logits=logits,
        span_mask=span_mask,
        mention_logits=torch.zeros((1, t, 1)),
        l_max=L,
        t=t,
    )
    span_targets = torch.zeros((1, k, C), dtype=torch.float32)
    span_targets[0, 0, 1] = 1.0  # gold (0,1) INORGANIC (class index 1)
    batch = {
        "buckets": torch.zeros((1, t, 2), dtype=torch.long),
        "byte_ids": torch.zeros((1, t, 8), dtype=torch.long),
        "seq_len": torch.tensor([t]),
        "span_targets": span_targets,
        "span_valid": span_mask,
        "class_mask": torch.ones((1, C), dtype=torch.float32),
        "gold_triples": [frozenset({(0, 1, "INORGANIC")})],
    }
    return StubModel(out), [batch]


def test_calibration_recovers_perfect_f1_on_separable_logits():
    model, loader = _batch_and_model()
    cfg = ModelConfig(l_max=L, num_classes=C)
    result = calibrate(model, cfg, loader, device="cpu", max_examples=8)
    # INORGANIC recovered perfectly; macro over 4 classes = 1/4.
    assert result["metrics"]["per_class"]["INORGANIC"]["f1"] == 1.0
    assert abs(result["metrics"]["macro_f1"] - 0.25) < 1e-9
    assert isinstance(result["temperature"], list)
    assert len(result["temperature"]) == C
    assert all(t > 0 for t in result["temperature"])
    assert set(result["thresholds"]) == {"ORGANIC", "INORGANIC", "POLYMER", "CHEM_OR_MAT"}
    # NLL is computed at the calibrated temperature (regression: was always None)
    assert isinstance(result["metrics"]["nll"], float)
    assert result["metrics"]["nll"] >= 0.0


# --- s9: rare-class tau guard --------------------------------------------------


def _fake_result_fn(recall_ok_below, f1_fn, precision=0.40):
    """``_result_at`` stub keyed on the probed tau[0] (class ORGANIC)."""
    def _fake(batches, temperature, tau, l_max):
        t = float(tau[0])
        return {
            "per_class": {
                "ORGANIC": {
                    "f1": f1_fn(t),
                    "recall": 0.40 if t <= recall_ok_below else 0.05,
                    "precision": precision,
                }
            },
            "macro_f1": 0.0,
        }
    return _fake


def test_class_val_positives_counts_supervised_rows_only():
    batches = [
        {
            "class_mask": np.array([[1.0, 0, 0, 0], [0.0, 0, 0, 0]]),
            "golds": [
                frozenset({(0, 1, "ORGANIC"), (2, 3, "ORGANIC")}),
                frozenset({(0, 1, "ORGANIC")}),  # mask 0 -> skipped
            ],
        }
    ]
    assert calibration._class_val_positives(batches, 0) == 2


def test_best_tau_rare_capped_and_recall_floor(monkeypatch):
    grid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    # F1 peaks at the extreme 0.9, but recall >= 0.25 only up to 0.5.
    monkeypatch.setattr(
        calibration, "_result_at",
        _fake_result_fn(0.5, lambda t: 0.20 + 0.10 * t if t <= 0.5 else 0.10 + 0.90 * t),
    )
    monkeypatch.setattr(calibration, "_class_val_positives", lambda b, c: 50)
    tau = np.full(4, 0.5, dtype=np.float32)
    sel = calibration._best_tau_for_class([], np.ones(4), 0, grid, 8, tau)
    # rare (50 < 100): cap 0.65 excludes 0.7/0.9; feasible (recall >= 0.25)
    # = {0.1, 0.3, 0.5}; best F1 among them -> 0.5
    assert sel == 0.5


def test_best_tau_rare_without_feasible_candidates_uses_cap(monkeypatch):
    grid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    monkeypatch.setattr(
        calibration, "_result_at",
        _fake_result_fn(0.0, lambda t: 0.20 + 0.10 * t),  # recall 0.05 everywhere
    )
    monkeypatch.setattr(calibration, "_class_val_positives", lambda b, c: 99)
    tau = np.full(4, 0.5, dtype=np.float32)
    sel = calibration._best_tau_for_class([], np.ones(4), 0, grid, 8, tau)
    # no candidate reaches the recall floor -> best F1 under the 0.65 cap
    assert sel == 0.5


def test_best_tau_non_rare_unrestricted(monkeypatch):
    grid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    monkeypatch.setattr(
        calibration, "_result_at",
        _fake_result_fn(0.5, lambda t: 0.20 + 0.10 * t if t <= 0.5 else 0.10 + 0.90 * t),
    )
    monkeypatch.setattr(calibration, "_class_val_positives", lambda b, c: 500)
    tau = np.full(4, 0.5, dtype=np.float32)
    sel = calibration._best_tau_for_class([], np.ones(4), 0, grid, 8, tau)
    # not rare: no cap, no floor -> global F1 max at 0.9
    assert sel == 0.9


def test_best_tau_ties_resolve_to_lower_tau(monkeypatch):
    grid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    monkeypatch.setattr(
        calibration, "_result_at",
        _fake_result_fn(0.5, lambda t: 0.30),  # flat F1
    )
    monkeypatch.setattr(calibration, "_class_val_positives", lambda b, c: 50)
    tau = np.full(4, 0.5, dtype=np.float32)
    sel = calibration._best_tau_for_class([], np.ones(4), 0, grid, 8, tau)
    assert sel == 0.1  # first maximum in ascending grid order


# --- V3.4: F-beta tau selection -------------------------------------------------


def test_best_tau_fbeta_prefers_recall_at_beta_two(monkeypatch):
    # Precision falls / recall rises with tau. F1 (beta=1) peaks at 0.5, but
    # F-beta (beta=2, recall-weighted) peaks later at 0.7 -> a different tau.
    grid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])

    def _fake(batches, temperature, tau, l_max):
        t = float(tau[0])
        p = 1.0 - 0.9 * t
        r = 0.2 + 0.6 * t
        f1 = 2 * p * r / (p + r)
        return {"per_class": {"ORGANIC": {"precision": p, "recall": r, "f1": f1}},
                "macro_f1": 0.0}

    monkeypatch.setattr(calibration, "_result_at", _fake)
    monkeypatch.setattr(calibration, "_class_val_positives", lambda b, c: 500)
    tau = np.full(4, 0.5, dtype=np.float32)
    sel_f1 = calibration._best_tau_for_class([], np.ones(4), 0, grid, 8, tau, 1.0)
    sel_f2 = calibration._best_tau_for_class([], np.ones(4), 0, grid, 8, tau, 2.0)
    assert sel_f1 == 0.5  # F1 peak
    assert sel_f2 == 0.7  # F-beta (beta=2) peak, recall-weighted
    assert sel_f1 != sel_f2


def test_calibrate_reports_f_beta_and_per_class_fbeta():
    # The stub model runs end-to-end at beta=2; metrics record the objective.
    model, loader = _batch_and_model()
    cfg = ModelConfig(l_max=L, num_classes=C)
    result = calibrate(model, cfg, loader, device="cpu", max_examples=8, f_beta=2.0)
    assert result["metrics"]["f_beta"] == 2.0
    assert "macro_fbeta" in result["metrics"]
    assert "fbeta" in result["metrics"]["per_class"]["INORGANIC"]
    # beta=1 default keeps the legacy F1 reporting intact (fbeta == f1).
    result1 = calibrate(model, cfg, loader, device="cpu", max_examples=8)
    assert result1["metrics"]["f_beta"] == 1.0
    ic = result1["metrics"]["per_class"]["INORGANIC"]
    assert ic["fbeta"] == ic["f1"]

# --- V3.4: --balance-datasets tau objective -----------------------------------


def test_balance_datasets_tau_uses_unweighted_per_dataset_mean(monkeypatch):
    # Two val datasets both supervise ORGANIC. Dataset 0 has 10 positives with
    # high logits + 10 negatives with low logits; dataset 1 has 1 positive with
    # the same low logit. Pooled F1 is dominated by dataset 0 and picks tau=0.5
    # (dropping dataset 1's single positive); the balanced mean weights both
    # datasets equally and picks tau=0.3 (recovering dataset 1).
    l_max, num_classes, t, k = 1, 4, 1, 1

    def _make_batch(dataset_id, logit, positive):
        span_targets = torch.zeros((1, k, num_classes), dtype=torch.float32)
        golds = [frozenset()]
        if positive:
            span_targets[0, 0, 0] = 1.0  # ORGANIC
            golds = [frozenset({(0, 1, "ORGANIC")})]
        logits = torch.full((1, k, num_classes), -8.0)
        logits[0, 0, 0] = logit
        out = SpanOutput(
            span_logits=logits,
            span_mask=torch.ones((1, k), dtype=torch.bool),
            mention_logits=torch.zeros((1, t, 1)),
            l_max=l_max,
            t=t,
        )
        batch = {
            "buckets": torch.zeros((1, t, 2), dtype=torch.long),
            "byte_ids": torch.zeros((1, t, 8), dtype=torch.long),
            "seq_len": torch.tensor([t]),
            "span_targets": span_targets,
            "span_valid": torch.ones((1, k), dtype=torch.bool),
            "class_mask": torch.ones((1, num_classes), dtype=torch.float32),
            "dataset_id": torch.tensor([dataset_id], dtype=torch.long),
            "gold_triples": golds,
        }
        return batch, out

    specs = [(0, 4.0, True)] * 10 + [(0, -0.4, False)] * 10 + [(1, -0.4, True)]
    pairs = [_make_batch(*s) for s in specs]
    batches = [b for b, _ in pairs]
    outputs = [o for _, o in pairs]

    class SeqStubModel:
        def __init__(self, outs):
            self._it = iter(outs)

        def eval(self):
            return self

        def __call__(self, buckets, byte_ids, seq_len, dataset_id, polyabs_mask=None):
            return next(self._it)

    cfg = ModelConfig(l_max=l_max, num_classes=num_classes)
    monkeypatch.setattr(calibration, "_class_val_positives", lambda b, c: 500)
    grid = np.array([0.3, 0.5])
    pooled = calibrate(
        SeqStubModel(outputs), cfg, batches, device="cpu",
        t_grid=np.array([1.0]), tau_grid=grid, f_beta=1.0,
    )
    balanced = calibrate(
        SeqStubModel(outputs), cfg, batches, device="cpu",
        t_grid=np.array([1.0]), tau_grid=grid, f_beta=1.0,
        balance_datasets=True,
    )
    assert pooled["thresholds"]["ORGANIC"] == pytest.approx(0.5)
    assert balanced["thresholds"]["ORGANIC"] == pytest.approx(0.3)
    assert pooled["metrics"]["balance_datasets"] is False
    assert balanced["metrics"]["balance_datasets"] is True
