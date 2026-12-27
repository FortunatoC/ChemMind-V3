"""V3.8 backbone: 8 ID-CNN blocks (1,2,4,8,1,2,4,1), CharCNN k=(2,3,4,5) with
d_c=128 (32*4 exact -> Identity proj), and strict back-compat for V3.0-V3.7
checkpoint configs (char_kernels/dilations backfilled in from_dict)."""

from pathlib import Path

import pytest
import torch

from chemmind.config import ModelConfig
from chemmind.model import ChemMindNet
from chemmind.model.network import count_parameters

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]


def test_v38_defaults():
    cfg = ModelConfig()
    assert cfg.d_c == 128
    assert cfg.char_kernels == (2, 3, 4, 5)
    assert cfg.dilations == (1, 2, 4, 8, 1, 2, 4, 1)
    # untouched by V3.8
    assert cfg.num_buckets == 100_000
    assert cfg.d_w == 128
    assert cfg.d_h == 256
    assert cfg.l_max == 12
    assert cfg.use_mhsa is False


def test_v38_structure():
    net = ChemMindNet(ModelConfig())
    assert len(net.context.blocks) == 8
    # Conv1d.dilation is a 1-tuple -> [0]
    assert [b.conv.dilation[0] for b in net.context.blocks] == [1, 2, 4, 8, 1, 2, 4, 1]
    assert len(net.char_cnn.convs) == 4
    assert [c.kernel_size[0] for c in net.char_cnn.convs] == [2, 3, 4, 5]
    assert net.char_cnn.embedding.embedding_dim == 32  # 128 // 4 kernels
    assert isinstance(net.char_cnn.out_proj, torch.nn.Identity)  # 32*4 == 128 exact
    assert net.mhsa is None


def test_v38_param_budget():
    net = ChemMindNet(ModelConfig())
    total = count_parameters(net)
    subword = sum(p.numel() for n, p in net.named_parameters()
                  if n.startswith("subword."))
    # V3.8 targets: total ~17.3M (V3.6: 16.5M; +4 ID blocks + wider CharCNN),
    # non-subword (char+context+heads) ~4.5M.
    assert 17.0e6 < total < 17.6e6
    assert 4.3e6 < total - subword < 4.8e6


def test_forward_shape_v38():
    cfg = ModelConfig(num_buckets=2000, d_w=32, d_c=24, d_h=64, len_emb_dim=8, l_max=8)
    net = ChemMindNet(cfg).eval()
    B, T = 2, 20
    buckets = torch.randint(1, 2000, (B, T, 4))
    byte_ids = torch.randint(0, 257, (B, T, cfg.max_bytes))
    seq_len = torch.full((B,), T, dtype=torch.long)
    out = net(buckets, byte_ids, seq_len, None)
    assert out.span_logits.shape == (B, T * 8, 4)
    assert out.mention_logits.shape == (B, T, 1)


def test_from_dict_backfills_pre_v38():
    # V3.2-V3.7 style dict: has dilations, NO char_kernels.
    old = {"d_w": 128, "d_c": 96, "d_h": 256, "dilations": [1, 2, 4, 1],
           "l_max": 12, "use_mhsa": False, "use_polyabs_head": True}
    cfg = ModelConfig.from_dict(old)
    assert cfg.char_kernels == (2, 3, 4)  # backfilled legacy schedule
    assert cfg.d_c == 96
    assert cfg.dilations == (1, 2, 4, 1)
    net = ChemMindNet(cfg)
    assert len(net.context.blocks) == 4
    assert len(net.char_cnn.convs) == 3
    assert net.char_cnn.embedding.embedding_dim == 32  # 96 // 3


def test_from_dict_bare_pins_v32_shape():
    # Bare pre-V3.2 state dict: no dilations/l_max/use_mhsa/char_kernels.
    cfg = ModelConfig.from_dict({"d_w": 128, "d_c": 96, "d_h": 256})
    assert cfg.dilations == (1, 2, 4, 1)
    assert cfg.l_max == 8
    assert cfg.use_mhsa is False
    assert cfg.char_kernels == (2, 3, 4)


def test_v36_release_strict_load():
    path = REPO / "artifacts/releases/v3.6.0+d20261227.01/model.pt"
    if not path.exists():
        pytest.skip("v3.6.0 release not present on this machine")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ck["config"]["model"])
    assert cfg.char_kernels == (2, 3, 4)
    assert cfg.d_c == 96
    net = ChemMindNet(cfg)
    net.load_state_dict(ck["model"], strict=True)  # V3.6 weights load strictly