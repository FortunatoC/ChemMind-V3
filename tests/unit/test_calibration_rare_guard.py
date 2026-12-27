"""V3.7 rare-class tau guard: precision-collapse rejection (s9 extension).

Reproduces the V3.6.0 calibration bug exactly: the recall-floor-only guard
admitted tau=0.20 (val F1 0.1117, P 0.071, 144 FP) over tau=0.65 (val F1
0.1493, P 0.200, 20 FP) for polyabs ORGANIC, pinning a catastrophic-precision
threshold. The V3.7 guard must reject the collapse and select 0.65.
"""
import numpy as np
import pytest

from chemmind import calibration

pytestmark = pytest.mark.unit


def test_exact_v360_sweep_selects_065():
    # (tau, f_beta, recall, precision) from the V3.6.0 polyabs-ORGANIC val sweep
    scored = [
        (0.05, 0.0500, 0.400, 0.030),
        (0.20, 0.1117, 0.262, 0.071),
        (0.35, 0.1311, 0.190, 0.100),
        (0.50, 0.1149, 0.119, 0.111),
        (0.65, 0.1493, 0.119, 0.200),
    ]
    # the OLD guard (recall floor only) would have pinned 0.20:
    old_feasible = [s for s in scored if s[2] >= calibration.RARE_RECALL_FLOOR]
    assert max(old_feasible, key=lambda s: s[1])[0] == 0.20
    # the V3.7 guard rejects it (P 0.071 < 0.10 AND F1 0.1117 < 0.1493 - 0.02)
    out = calibration._apply_rare_guard(scored, rare=True)
    assert max(out, key=lambda s: s[1])[0] == 0.65


def test_guard_still_prefers_low_tau_when_f1_close():
    # normal s9 case: low tau keeps the recall floor AND comparable F1 + P
    scored = [
        (0.20, 0.500, 0.600, 0.450),
        (0.65, 0.490, 0.300, 0.600),
    ]
    out = calibration._apply_rare_guard(scored, rare=True)
    assert max(out, key=lambda s: s[1])[0] == 0.20


def test_guard_falls_back_when_nothing_feasible():
    # every candidate fails a guard condition -> unfiltered (best F1 under cap)
    scored = [
        (0.20, 0.300, 0.500, 0.050),  # precision collapse
        (0.65, 0.100, 0.050, 0.900),  # recall below floor
    ]
    out = calibration._apply_rare_guard(scored, rare=True)
    assert out == scored
    assert max(out, key=lambda s: s[1])[0] == 0.20


def test_non_rare_bypasses_guard():
    scored = [
        (0.20, 0.300, 0.500, 0.050),
        (0.90, 0.400, 0.100, 0.900),
    ]
    assert calibration._apply_rare_guard(scored, rare=False) == scored


def _synthetic_batches(l_max=2, t_tokens=48):
    """Rare ORGANIC class (8 gold spans) where low tau drowns the class in
    junk FPs at 0.62 probability (precision collapse) and tau=0.65 is the only
    sane threshold. Probabilities sit >= 0.02 away from every grid point."""
    num_classes = len(calibration.CLASSES)
    c = calibration.CLASSES.index("ORGANIC")
    k = t_tokens * l_max
    logits = np.full((1, k, num_classes), -10.0, dtype=np.float32)

    def logit(p):
        return float(np.log(p / (1.0 - p)))

    gold = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15)]
    for i, (s, e) in enumerate(gold):
        p = 0.70 if i < 2 else 0.52  # 2 high-prob, 6 mid-prob golds
        logits[0, s * l_max + (e - s - 1), c] = logit(p)
    for tok in range(16, t_tokens):  # 32 junk length-1 spans @ 0.62
        logits[0, tok * l_max + 0, c] = logit(0.62)
    span_mask = np.zeros((1, k), dtype=bool)
    for start in range(t_tokens):
        for ln in range(1, l_max + 1):
            if start + ln <= t_tokens:
                span_mask[0, start * l_max + (ln - 1)] = True
    class_mask = np.ones((1, num_classes), dtype=np.float32)
    golds = [frozenset((s, e, "ORGANIC") for s, e in gold)]
    return [{
        "logits": logits,
        "span_mask": span_mask,
        "seq_len": np.asarray([t_tokens]),
        "golds": golds,
        "class_mask": class_mask,
    }]


def test_best_tau_end_to_end_precision_collapse():
    batches = _synthetic_batches()
    grid = np.arange(0.05, 0.951, 0.05)
    tau_base = np.full(len(calibration.CLASSES), 0.5, dtype=np.float32)
    sel = calibration._best_tau_for_class(
        batches, np.ones(len(calibration.CLASSES), dtype=np.float32),
        calibration.CLASSES.index("ORGANIC"), grid, 2, tau_base,
    )
    # tau <= 0.50: F1 0.333 (P 0.20, R 1.0) but 32 junk FPs; tau 0.55/0.60:
    # F1 0.095 (P 0.059); tau 0.65: F1 0.40 (P 1.0, R 0.25) — the unique
    # survivor of the V3.7 guard. The OLD recall-floor-only guard would have
    # returned 0.05 (best F1 among all recall-feasible candidates).
    assert sel == pytest.approx(0.65, abs=1e-6)