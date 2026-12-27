"""V3.8 differential LR: --lr-backbone splits AdamW into backbone/head groups
and OneCycleLR gets the matching per-group max_lr list."""

import pytest
import torch

from chemmind.config import ModelConfig, TrainConfig
from chemmind.model import ChemMindNet
from chemmind.training.trainer import (
    BACKBONE_PREFIXES,
    build_optimizer,
    scheduler_max_lr,
)

pytestmark = pytest.mark.unit


@pytest.fixture()
def tiny_net():
    cfg = ModelConfig(num_buckets=2000, d_w=32, d_c=24, d_h=64, len_emb_dim=8,
                      l_max=8, use_polyabs_head=True)
    return ChemMindNet(cfg)


def test_trainconfig_lr_backbone_roundtrip():
    tc = TrainConfig(lr=2e-3, lr_backbone=1e-3)
    d = tc.to_dict()
    assert d["lr_backbone"] == 1e-3
    assert TrainConfig.from_dict(d).lr_backbone == 1e-3
    # pre-V3.8 checkpoint dicts carry no lr_backbone -> None (single group)
    old = {k: v for k, v in TrainConfig().to_dict().items() if k != "lr_backbone"}
    assert TrainConfig.from_dict(old).lr_backbone is None


def test_single_group_when_unset(tiny_net):
    tc = TrainConfig(lr=2e-3)
    opt = build_optimizer(tiny_net, tc, "cpu")
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["lr"] == pytest.approx(2e-3)
    assert scheduler_max_lr(tc) == pytest.approx(2e-3)


def test_two_groups_differential_lr(tiny_net):
    tc = TrainConfig(lr=2e-3, lr_backbone=1e-3)
    opt = build_optimizer(tiny_net, tc, "cpu")
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)
    assert opt.param_groups[1]["lr"] == pytest.approx(2e-3)
    # the split covers every parameter exactly once ...
    g0 = {id(p) for p in opt.param_groups[0]["params"]}
    g1 = {id(p) for p in opt.param_groups[1]["params"]}
    allp = {id(p) for p in tiny_net.parameters()}
    assert g0 | g1 == allp
    assert not (g0 & g1)
    # ... and group 0 is exactly the SSL backbone prefixes
    bb = {id(p) for n, p in tiny_net.named_parameters()
          if n.startswith(BACKBONE_PREFIXES)}
    assert g0 == bb
    assert scheduler_max_lr(tc) == [pytest.approx(1e-3), pytest.approx(2e-3)]


def test_onecycle_group_max_lr(tiny_net):
    tc = TrainConfig(lr=2e-3, lr_backbone=1e-3)
    opt = build_optimizer(tiny_net, tc, "cpu")
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=scheduler_max_lr(tc), total_steps=10
    )
    for _ in range(10):
        opt.step()  # no grads -> no-op, but keeps the step() order warning-free
        sched.step()
    # OneCycle scales every group by the same multiplier: the 2:1 head:backbone
    # ratio is preserved through the whole schedule.
    lrs = [g["lr"] for g in opt.param_groups]
    assert lrs[1] / lrs[0] == pytest.approx(2.0, rel=1e-6)