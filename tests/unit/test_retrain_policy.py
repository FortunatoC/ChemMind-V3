"""Unit tests: retrain mode trigger + quality gate (spec section 3)."""

import pytest

from chemmind.retrain import MODE_FINE_TUNE, MODE_FULL, RetrainPolicy, decide_mode, quality_gate

pytestmark = pytest.mark.unit

P = RetrainPolicy(f1_drop_tol=0.01, nll_rise_tol=0.05, stable_k=3)
PREV = {"macro_f1": 0.80, "nll": 0.30}


def _decide(**kw):
    base = dict(
        has_prev=True, prev_metrics=PREV, new_val_f1=0.80,
        lexicon_changed=False, stable_streak=0, policy=P,
    )
    base.update(kw)
    return decide_mode(**base)


def test_no_prev_triggers_full():
    assert _decide(has_prev=False, prev_metrics=None, new_val_f1=None) == MODE_FULL


def test_lexicon_change_forces_full():
    assert _decide(lexicon_changed=True, new_val_f1=0.85) == MODE_FULL


def test_drop_beyond_tolerance_triggers_full():
    # 0.80 -> 0.75 is a 0.05 drop, beyond the 0.01 tolerance
    assert _decide(new_val_f1=0.75) == MODE_FULL


def test_stable_performance_with_long_enough_streak_fine_tunes():
    assert _decide(new_val_f1=0.805, stable_streak=3) == MODE_FINE_TUNE


def test_stable_performance_short_streak_stays_full():
    assert _decide(new_val_f1=0.805, stable_streak=2) == MODE_FULL


def test_missing_new_f1_triggers_full():
    assert _decide(new_val_f1=None) == MODE_FULL


def test_quality_gate_boundaries():
    # exactly at tolerance -> pass (>= / <=)
    assert quality_gate({"macro_f1": 0.79, "nll": 0.35}, PREV, P) is True
    # just beyond -> fail
    assert quality_gate({"macro_f1": 0.789, "nll": 0.35}, PREV, P) is False
    assert quality_gate({"macro_f1": 0.80, "nll": 0.351}, PREV, P) is False
    # improvement passes
    assert quality_gate({"macro_f1": 0.90, "nll": 0.10}, PREV, P) is True


def test_quality_gate_first_run_always_passes():
    assert quality_gate({"macro_f1": 0.0, "nll": 9.9}, None, P) is True