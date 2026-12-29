"""V3.10 val-conditioned rare-class tau fallback (``RARE_TAU_EXT``).

When a rare class's guard FALLS BACK (no capped candidate meets the recall /
precision / F1 floors), the search extends to ``(RARE_TAU_CAP, RARE_TAU_EXT]``
and a tau above the cap is accepted ONLY if the global pooled val macro F1
strictly improves vs the capped choice. These tests pin: the extension range,
the fell-back detector, and the accept/reject decision (``_choose_val_conditioned_tau``).
"""
import numpy as np
import pytest

from chemmind import calibration

pytestmark = pytest.mark.unit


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


def _detail(tau=0.5, rare=False, fell_back=False, ext=None):
    return {"tau": tau, "rare": rare, "fell_back": fell_back, "ext": ext or []}


def test_rare_tau_ext_constant():
    assert calibration.RARE_TAU_EXT == 0.80
    assert calibration.RARE_TAU_EXT > calibration.RARE_TAU_CAP


def test_best_tau_detail_fell_back_and_ext_range(monkeypatch):
    grid = np.array([0.1, 0.3, 0.5, 0.7, 0.75, 0.8, 0.9])
    # recall 0.05 everywhere -> no feasible capped candidate -> guard falls back
    monkeypatch.setattr(
        calibration, "_result_at",
        _fake_result_fn(0.0, lambda t: 0.20 + 0.10 * t),
    )
    monkeypatch.setattr(calibration, "_class_val_positives", lambda b, c: 99)
    tau = np.full(4, 0.5, dtype=np.float32)
    d = calibration._best_tau_for_class([], np.ones(4), 0, grid, 8, tau,
                                        return_detail=True)
    assert d["rare"] is True
    assert d["fell_back"] is True
    assert d["tau"] == 0.5  # best F1 under the 0.65 cap
    # extension explores ONLY (cap, EXT]: 0.7/0.75/0.8 in, 0.9 out
    assert [s[0] for s in d["ext"]] == [0.7, 0.75, 0.8]


def test_best_tau_detail_no_fallback_when_feasible(monkeypatch):
    grid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    # recall >= 0.25 up to 0.5 -> a feasible capped candidate exists
    monkeypatch.setattr(
        calibration, "_result_at",
        _fake_result_fn(0.5, lambda t: 0.20 + 0.10 * t if t <= 0.5
                        else 0.10 + 0.90 * t),
    )
    monkeypatch.setattr(calibration, "_class_val_positives", lambda b, c: 50)
    tau = np.full(4, 0.5, dtype=np.float32)
    d = calibration._best_tau_for_class([], np.ones(4), 0, grid, 8, tau,
                                        return_detail=True)
    assert d["rare"] is True
    assert d["fell_back"] is False
    assert d["ext"] == []
    assert d["tau"] == 0.5


def test_best_tau_detail_non_rare_no_ext(monkeypatch):
    grid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    monkeypatch.setattr(
        calibration, "_result_at",
        _fake_result_fn(0.0, lambda t: 0.20 + 0.10 * t),
    )
    monkeypatch.setattr(calibration, "_class_val_positives", lambda b, c: 500)
    tau = np.full(4, 0.5, dtype=np.float32)
    d = calibration._best_tau_for_class([], np.ones(4), 0, grid, 8, tau,
                                        return_detail=True)
    assert d["rare"] is False
    assert d["fell_back"] is False
    assert d["ext"] == []
    assert d["tau"] == 0.9  # non-rare: no cap -> best F1 over the whole grid


def test_choose_ext_accepts_when_macro_improves():
    tau = np.array([0.35, 0.5, 0.5, 0.5], dtype=np.float32)
    gen_detail = [_detail(0.35, True, True, [(0.70, 0.55, 0.3, 0.6)]),
                  _detail(), _detail(), _detail()]
    capped = {"macro_f1": 0.60}

    def fake(tau_g, tau_p):
        return {"macro_f1": 0.65 if abs(tau_g[0] - 0.70) < 1e-6 else 0.60}

    tau_o, tau_po, applied, ext_map, res = calibration._choose_val_conditioned_tau(
        tau, None, gen_detail, None, capped, fake)
    assert applied is True
    assert tau_o[0] == pytest.approx(0.70)
    assert ext_map == {"gen.ORGANIC": 0.70}
    assert res["macro_f1"] == 0.65


def test_choose_ext_rejects_when_not_improves():
    tau = np.array([0.35, 0.5, 0.5, 0.5], dtype=np.float32)
    gen_detail = [_detail(0.35, True, True, [(0.70, 0.55, 0.3, 0.6)]),
                  _detail(), _detail(), _detail()]
    capped = {"macro_f1": 0.60}

    def fake(tau_g, tau_p):  # extension does NOT improve pooled macro F1
        return {"macro_f1": 0.58}

    tau_o, tau_po, applied, ext_map, res = calibration._choose_val_conditioned_tau(
        tau, None, gen_detail, None, capped, fake)
    assert applied is False
    assert tau_o[0] == pytest.approx(0.35)  # capped choice kept
    assert ext_map == {}
    assert res is capped


def test_choose_ext_no_opts_returns_capped():
    tau = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    gen_detail = [_detail(), _detail(), _detail(), _detail()]  # nobody fell back
    capped = {"macro_f1": 0.60}
    called = []

    def fake(tau_g, tau_p):
        called.append(1)
        return {"macro_f1": 0.60}

    tau_o, tau_po, applied, ext_map, res = calibration._choose_val_conditioned_tau(
        tau, None, gen_detail, None, capped, fake)
    assert applied is False
    assert ext_map == {}
    assert res is capped
    assert called == []  # the extension was never even evaluated


def test_choose_ext_polyabs_slot():
    tau = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    tau_p = np.array([0.35, 0.5, 0.5, 0.5], dtype=np.float32)
    poly_detail = [_detail(), _detail(), _detail(),
                   _detail(0.35, True, True, [(0.75, 0.55, 0.3, 0.6)])]
    capped = {"macro_f1": 0.60}

    def fake(tau_g, tau_pp):
        improved = tau_pp is not None and abs(tau_pp[3] - 0.75) < 1e-6
        return {"macro_f1": 0.66 if improved else 0.60}

    tau_o, tau_po, applied, ext_map, res = calibration._choose_val_conditioned_tau(
        tau, tau_p, [], poly_detail, capped, fake)
    assert applied is True
    assert tau_po[3] == pytest.approx(0.75)  # polyabs slot extended
    assert tau_o[3] == pytest.approx(0.5)    # general slot untouched
    assert ext_map == {"polyabs.CHEM_OR_MAT": 0.75}