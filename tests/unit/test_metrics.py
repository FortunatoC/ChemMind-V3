"""Unit tests: span F1 + masked BCE NLL."""

import numpy as np
import pytest

from chemmind.metrics import bce_nll, fbeta_score, span_f1

pytestmark = pytest.mark.unit


def test_span_f1_hand_computed():
    golds = [frozenset({(0, 1, "INORGANIC"), (2, 3, "POLYMER")})]
    preds = [frozenset({(0, 1, "INORGANIC"), (5, 6, "ORGANIC")})]
    res = span_f1(preds, golds)
    assert res["per_class"]["INORGANIC"]["f1"] == 1.0
    # predicted ORGANIC span has no gold counterpart -> precision 0, recall 0
    assert res["per_class"]["ORGANIC"]["precision"] == 0.0
    assert res["per_class"]["ORGANIC"]["recall"] == 0.0
    assert res["per_class"]["POLYMER"]["recall"] == 0.0
    # macro over all 4 classes: (1 + 0 + 0 + 0) / 4
    assert abs(res["macro_f1"] - 0.25) < 1e-9


def test_fbeta_score_beta_one_is_f1():
    # beta=1 reproduces the F1 harmonic mean.
    assert fbeta_score(0.6, 0.4, 1.0) == pytest.approx(2 * 0.6 * 0.4 / (0.6 + 0.4))
    assert fbeta_score(1.0, 1.0, 1.0) == 1.0
    assert fbeta_score(0.0, 0.0, 1.0) == 0.0


def test_fbeta_score_weights_recall_for_beta_above_one():
    # beta=2 must prefer the higher-recall pair even at lower precision.
    assert fbeta_score(0.3, 0.9, 2.0) > fbeta_score(0.9, 0.2, 2.0)
    # ... and the reverse for beta<1 (precision-weighted).
    assert fbeta_score(0.9, 0.2, 0.5) > fbeta_score(0.3, 0.9, 0.5)


def test_fbeta_score_matches_span_f1():
    # fbeta_score(P, R, 1) equals span_f1's f1 for the same predictions.
    golds = [frozenset({(0, 1, "INORGANIC"), (1, 2, "INORGANIC")})]
    preds = [frozenset({(0, 1, "INORGANIC"), (2, 3, "INORGANIC")})]
    pc = span_f1(preds, golds)["per_class"]["INORGANIC"]
    assert fbeta_score(pc["precision"], pc["recall"], 1.0) == pytest.approx(pc["f1"])


def test_span_f1_empty_both_sides():
    res = span_f1([frozenset()], [frozenset()])
    assert res["macro_f1"] == 0.0
    assert res["per_class"]["ORGANIC"] == {
        "precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": 0,
    }

def test_span_f1_class_mask_excludes_unsupervised_class():
    # Row 0 (polymerabstracts-like): ORGANIC supervised, prediction correct.
    # Row 1 (materials-only, class_mask[ORGANIC]=0): the model still emits an
    # ORGANIC span, but that class is out of scope -> NOT a false positive.
    predictions = [
        frozenset({(0, 1, "ORGANIC")}),
        frozenset({(0, 1, "ORGANIC")}),
    ]
    golds = [
        frozenset({(0, 1, "ORGANIC")}),
        frozenset(),
    ]
    class_masks = [
        np.array([1, 0, 0, 0]),  # row 0: ORGANIC supervised
        np.array([0, 0, 0, 1]),  # row 1: CHEM_OR_MAT only
    ]
    unmasked = span_f1(predictions, golds)
    assert unmasked["per_class"]["ORGANIC"]["fp"] == 1
    assert unmasked["per_class"]["ORGANIC"]["precision"] == 0.5  # tp=1, fp=1
    masked = span_f1(predictions, golds, class_masks)
    assert masked["per_class"]["ORGANIC"]["tp"] == 1
    assert masked["per_class"]["ORGANIC"]["fp"] == 0
    assert masked["per_class"]["ORGANIC"]["precision"] == 1.0
    assert masked["per_class"]["ORGANIC"]["f1"] == 1.0


def test_bce_nll_class_mask_excludes_unsupervised_class():
    # Class 1 is confidently wrong (target 0, p~0.993). Masking it out must drop
    # the NLL to the class-0-only value log(2) (p=0.5, target 0).
    logits = np.array([[[0.0, 5.0]]], dtype=np.float32)
    targets = np.array([[[0.0, 0.0]]], dtype=np.float32)
    mask = np.ones((1, 1), dtype=bool)
    unmasked = bce_nll(logits, targets, mask)
    masked = bce_nll(logits, targets, mask, class_mask=np.array([[1, 0]]))
    assert masked < unmasked
    assert masked == pytest.approx(float(np.log(2.0)), abs=1e-6)


def test_span_f1_partial_overlap():
    # gold {(0,1)}, pred {(0,1),(1,2)} same class -> P=0.5, R=1.0, F1=2/3
    golds = [frozenset({(0, 1, "ORGANIC")})]
    preds = [frozenset({(0, 1, "ORGANIC"), (1, 2, "ORGANIC")})]
    res = span_f1(preds, golds)
    p = res["per_class"]["ORGANIC"]["precision"]
    r = res["per_class"]["ORGANIC"]["recall"]
    assert abs(p - 0.5) < 1e-9 and abs(r - 1.0) < 1e-9
    assert abs(res["per_class"]["ORGANIC"]["f1"] - 2 / 3) < 1e-9


def test_bce_nll_at_half_probability():
    logits = np.zeros((1, 2, 1), dtype=np.float64)  # sigmoid(0) = 0.5
    targets = np.array([[[1.0], [0.0]]])
    mask_all = np.array([[True, True]])
    # NLL = -log(0.5) = ln 2 for either target at p=0.5
    assert abs(bce_nll(logits, targets, mask_all) - np.log(2)) < 1e-9


def test_bce_nll_ignores_masked_positions():
    logits = np.zeros((1, 2, 1), dtype=np.float64)
    targets = np.array([[[1.0], [0.0]]])
    mask_one = np.array([[True, False]])
    # only position 0 (target 1, p=0.5) counts -> ln 2
    assert abs(bce_nll(logits, targets, mask_one) - np.log(2)) < 1e-9


def test_bce_nll_confident_correct_is_low():
    logits = np.full((1, 1, 1), 10.0)  # p ~ 1
    targets = np.array([[[1.0]]])
    mask = np.array([[True]])
    assert bce_nll(logits, targets, mask) < 1e-3