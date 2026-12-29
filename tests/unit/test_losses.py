"""Unit tests: masked focal span loss + mention BCE."""

import pytest
import torch
import torch.nn.functional as F

from chemmind.training.losses import masked_focal_loss, mention_bce_loss

pytestmark = pytest.mark.unit


def _inputs():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 4)
    targets = torch.zeros(2, 6, 4)
    targets[0, 0, 1] = 1.0
    targets[1, 3, 2] = 1.0
    mask = torch.ones(2, 6, dtype=torch.bool)
    return logits, targets, mask


def test_focal_zero_when_all_spans_masked():
    logits, targets, _ = _inputs()
    loss = masked_focal_loss(logits, targets, torch.zeros(2, 6, dtype=torch.bool))
    assert loss.item() == 0.0


def test_focal_perfect_prediction_beats_random():
    logits, targets, mask = _inputs()
    perfect = torch.where(targets > 0.5,
                          torch.full_like(logits, 6.0),
                          torch.full_like(logits, -6.0))
    loss_perfect = masked_focal_loss(perfect, targets, mask).item()
    loss_random = masked_focal_loss(torch.randn_like(logits) * 3.0, targets, mask).item()
    assert loss_perfect < loss_random


def test_focal_example_weights_selectively_zero():
    logits, targets, mask = _inputs()
    base = masked_focal_loss(logits, targets, mask)
    weighted = masked_focal_loss(logits, targets, mask,
                                 example_weights=torch.tensor([1.0, 0.0]))
    only_first = masked_focal_loss(logits[:1], targets[:1], mask[:1])
    assert torch.allclose(weighted, only_first, atol=1e-6)
    assert not torch.allclose(base, weighted)


def test_focal_gamma_downweights_confident_corrects():
    # alpha-weighted focal: confident-correct should contribute less than CE would.
    logits = torch.tensor([[[-6.0, 6.0]]])   # very confident correct for class 1
    targets = torch.tensor([[[0.0, 1.0]]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    focal = masked_focal_loss(logits, targets, mask).item()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="mean").item()
    assert focal < ce


def test_mention_bce_masked_matches_manual_mean():
    torch.manual_seed(1)
    logits = torch.randn(1, 4, 1)
    targets = torch.zeros(1, 4)
    targets[0, 1] = 1.0
    full_mask = torch.ones(1, 4, dtype=torch.bool)
    masked = torch.tensor([[True, False, True, True]])
    l_full = mention_bce_loss(logits, targets, full_mask).item()
    l_masked = mention_bce_loss(logits, targets, masked).item()
    assert not torch.allclose(torch.tensor(l_full), torch.tensor(l_masked))
    # manual: mean of BCE over kept positions {0, 2, 3}
    expected = sum(
        F.binary_cross_entropy_with_logits(
            logits[0, i], targets[0, i].unsqueeze(0), reduction="mean"
        ).item()
        for i in (0, 2, 3)
    ) / 3.0
    assert abs(l_masked - expected) < 1e-5


def test_mention_bce_zero_when_all_masked():
    logits = torch.randn(1, 3, 1)
    targets = torch.zeros(1, 3)
    loss = mention_bce_loss(logits, targets, torch.zeros(1, 3, dtype=torch.bool))
    assert loss.item() == 0.0


def test_focal_pos_weight_upweights_class():
    logits, targets, mask = _inputs()
    base = masked_focal_loss(logits, targets, mask)
    pw = torch.tensor([1.0, 1.0, 4.0, 1.0])
    weighted = masked_focal_loss(logits, targets, mask, pos_weight=pw)
    assert weighted.item() > base.item()  # class-2 positive term scaled x4


def test_focal_pos_weight_ones_equals_base():
    logits, targets, mask = _inputs()
    assert torch.allclose(
        masked_focal_loss(logits, targets, mask, pos_weight=torch.ones(4)),
        masked_focal_loss(logits, targets, mask),
    )


def test_focal_class_weight_uniform_scales_loss():
    # A uniform class_weight w scales BOTH terms of every class -> loss * w.
    logits, targets, mask = _inputs()
    base = masked_focal_loss(logits, targets, mask)
    scaled = masked_focal_loss(logits, targets, mask, class_weight=torch.full((4,), 2.0))
    assert torch.allclose(scaled, base * 2.0, atol=1e-6)


def test_focal_class_weight_touches_negative_term():
    # pos_weight only moves the positive term; class_weight also moves the
    # negative term (distinguishes the two vectors).
    logits = torch.zeros(1, 3, 4)  # p = 0.5 everywhere
    targets = torch.zeros(1, 3, 4)  # all-negative batch
    mask = torch.ones(1, 3, dtype=torch.bool)
    base = masked_focal_loss(logits, targets, mask)
    # pos_weight on an all-negative batch changes nothing
    pw = masked_focal_loss(logits, targets, mask,
                           pos_weight=torch.tensor([1.0, 1.0, 1.0, 5.0]))
    assert torch.allclose(base, pw)
    # class_weight up-weights the class-3 negative term -> loss increases
    cw = masked_focal_loss(logits, targets, mask,
                           class_weight=torch.tensor([1.0, 1.0, 1.0, 3.0]))
    assert cw.item() > base.item()


def test_focal_class_weight_and_pos_weight_compose():
    # class_weight scales the whole class term; pos_weight adds an extra boost
    # on the positive term only (here both target class 2, which has a positive).
    logits, targets, mask = _inputs()
    cw = torch.tensor([1.0, 1.0, 2.0, 1.0])
    pw = torch.tensor([1.0, 1.0, 2.0, 1.0])
    both = masked_focal_loss(logits, targets, mask, class_weight=cw, pos_weight=pw)
    cw_only = masked_focal_loss(logits, targets, mask, class_weight=cw)
    assert both.item() > cw_only.item()


def test_focal_class_mask_removes_supervision():
    logits, targets, mask = _inputs()
    cm = torch.ones(2, 4)
    cm[:, 2] = 0.0
    masked = masked_focal_loss(logits, targets, mask, class_mask=cm)
    base = masked_focal_loss(logits, targets, mask)
    assert not torch.allclose(masked, base)
    # zeroing a whole example's supervision lowers the masked mean
    cm2 = torch.ones(2, 4)
    cm2[1, :] = 0.0
    only0 = masked_focal_loss(logits, targets, mask, class_mask=cm2)
    assert only0.item() < base.item()


def test_focal_span_class_ignore_all_zero_loss():
    # ignoring every (span, class) pair zeroes all per-element terms -> loss 0
    logits, targets, mask = _inputs()
    ignore = torch.ones(2, 6, 4, dtype=torch.bool)
    loss = masked_focal_loss(logits, targets, mask, span_class_ignore=ignore)
    assert loss.item() == 0.0


def test_focal_span_class_ignore_changes_loss():
    logits, targets, mask = _inputs()
    base = masked_focal_loss(logits, targets, mask)
    ignore = torch.zeros(2, 6, 4, dtype=torch.bool)
    ignore[0, 0, 1] = True  # remove the only positive of example 0 (both terms)
    ignored = masked_focal_loss(logits, targets, mask, span_class_ignore=ignore)
    assert not torch.allclose(ignored, base)


def test_focal_gamma_pos_neg_default_matches_gamma():
    # gamma_pos=gamma_neg=2.0 explicitly must equal the symmetric gamma=2.0 default.
    logits, targets, mask = _inputs()
    base = masked_focal_loss(logits, targets, mask)
    sym = masked_focal_loss(logits, targets, mask, gamma_pos=2.0, gamma_neg=2.0)
    assert torch.allclose(base, sym, atol=1e-6)


def test_focal_asymmetric_gamma_changes_loss():
    logits, targets, mask = _inputs()
    base = masked_focal_loss(logits, targets, mask)
    asym = masked_focal_loss(logits, targets, mask, gamma_pos=0.5, gamma_neg=2.0)
    assert not torch.allclose(base, asym)


def test_focal_gamma_pos_lifts_hard_positive():
    # Hard positive (low p): a LOWER gamma_pos damps it less -> larger loss,
    # since (1-p)^gamma_pos is larger for smaller gamma_pos when p is small.
    logits = torch.tensor([[[-2.0]]])   # p = sigmoid(-2) ~ 0.12 (hard positive)
    targets = torch.tensor([[[1.0]]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    low = masked_focal_loss(logits, targets, mask, gamma_pos=0.5).item()
    high = masked_focal_loss(logits, targets, mask, gamma_pos=2.0).item()
    assert low > high


def test_focal_hard_neg_weight_scales_negative_term():
    # Pure-negative batch: loss is the negative term only -> scales linearly.
    logits = torch.zeros(1, 3, 4)       # p = 0.5 everywhere
    targets = torch.zeros(1, 3, 4)      # all negative
    mask = torch.ones(1, 3, dtype=torch.bool)
    base = masked_focal_loss(logits, targets, mask)
    doubled = masked_focal_loss(logits, targets, mask, hard_neg_weight=2.0)
    assert torch.allclose(doubled, base * 2.0, atol=1e-6)


def test_focal_hard_neg_weight_ignores_positive_term():
    # All-positive batch: only the positive term contributes -> hard_neg_weight
    # (which scales the negative term only) leaves the loss unchanged.
    logits = torch.zeros(1, 3, 4)
    targets = torch.ones(1, 3, 4)       # all positive
    mask = torch.ones(1, 3, dtype=torch.bool)
    base = masked_focal_loss(logits, targets, mask)
    scaled = masked_focal_loss(logits, targets, mask, hard_neg_weight=3.0)
    assert torch.allclose(base, scaled, atol=1e-6)


def test_focal_label_smoothing_zero_is_identity():
    logits, targets, mask = _inputs()
    base = masked_focal_loss(logits, targets, mask)
    zero = masked_focal_loss(logits, targets, mask, label_smoothing=0.0)
    assert torch.allclose(base, zero, atol=1e-6)


def test_focal_label_smoothing_changes_loss():
    logits, targets, mask = _inputs()
    base = masked_focal_loss(logits, targets, mask)
    smoothed = masked_focal_loss(logits, targets, mask, label_smoothing=0.1)
    assert not torch.allclose(base, smoothed)


def test_focal_label_smoothing_matches_manual_formula():
    # y_s = y*(1-eps) + 0.5*eps applied to targets == label_smoothing=eps.
    logits, targets, mask = _inputs()
    eps = 0.1
    targets_s = targets * (1.0 - eps) + 0.5 * eps
    manual = masked_focal_loss(logits, targets_s, mask)
    via_kw = masked_focal_loss(logits, targets, mask, label_smoothing=eps)
    assert torch.allclose(manual, via_kw, atol=1e-6)


def test_focal_label_smoothing_respects_span_class_ignore():
    # ignoring every (span, class) pair zeroes the loss for ANY eps: smoothing
    # never leaks gradient through ignored entries.
    logits, targets, mask = _inputs()
    ignore = torch.ones(2, 6, 4, dtype=torch.bool)
    loss = masked_focal_loss(logits, targets, mask,
                             span_class_ignore=ignore, label_smoothing=0.1)
    assert loss.item() == 0.0


def test_focal_label_smoothing_respects_class_mask():
    # a fully class-masked batch contributes nothing for ANY eps (the mask wins
    # over smoothing).
    logits, targets, mask = _inputs()
    cm = torch.zeros(2, 4)  # mask every class of every example
    loss = masked_focal_loss(logits, targets, mask, class_mask=cm, label_smoothing=0.1)
    assert loss.item() == 0.0