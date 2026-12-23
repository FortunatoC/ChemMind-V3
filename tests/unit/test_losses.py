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