"""Retrain policy + quality gate (spec §3 steps 2 and 5).

Mode selection:
- **full**: first cycle, lexicon/schema change, or degradation beyond tolerance.
- **fine-tune**: ΔF1_val stable within tolerance for ``stable_k`` consecutive cycles.

Quality gate (deploy only if): ``F1_val >= F1_prev - tol`` AND
``NLL_val <= NLL_prev + tol``. No previous release -> first release promotes.
"""

from __future__ import annotations

from dataclasses import dataclass

MODE_FULL = "full"
MODE_FINE_TUNE = "fine-tune"


@dataclass(frozen=True)
class RetrainPolicy:
    f1_drop_tol: float = 0.01
    nll_rise_tol: float = 0.05
    stable_k: int = 3


def decide_mode(
    has_prev: bool,
    prev_metrics: dict | None,
    new_val_f1: float | None,
    lexicon_changed: bool,
    stable_streak: int,
    policy: RetrainPolicy,
) -> str:
    if not has_prev or prev_metrics is None or new_val_f1 is None or lexicon_changed:
        return MODE_FULL
    delta_f1 = new_val_f1 - float(prev_metrics.get("macro_f1", 0.0))
    if delta_f1 < -policy.f1_drop_tol:
        return MODE_FULL  # degradation beyond tolerance -> full retrain
    if abs(delta_f1) <= policy.f1_drop_tol and stable_streak >= policy.stable_k:
        return MODE_FINE_TUNE
    return MODE_FULL


def quality_gate(metrics: dict, prev_metrics: dict | None, policy: RetrainPolicy) -> bool:
    """Promote only when F1 holds within tolerance and NLL does not rise."""
    if prev_metrics is None:
        return True
    f1_ok = float(metrics["macro_f1"]) >= float(prev_metrics["macro_f1"]) - policy.f1_drop_tol
    nll_ok = float(metrics["nll"]) <= float(prev_metrics["nll"]) + policy.nll_rise_tol
    return bool(f1_ok and nll_ok)