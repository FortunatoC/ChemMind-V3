"""Unit tests: calibration against a stub model with separable logits."""

import pytest
import torch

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

    def __call__(self, buckets, byte_ids, seq_len, dataset_id):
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