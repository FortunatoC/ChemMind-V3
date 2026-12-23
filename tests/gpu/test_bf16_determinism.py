"""GPU tests: bf16 autocast behaviour and bit-exact determinism on CUDA.

These REQUIRE an NVIDIA GPU (spec: RTX 4060) and FAIL LOUDLY without one —
the G4 gate contract is "gpu suite passes on the RTX 4060", so a silent skip
would be a false completion. On CPU-only machines run the rest of the suite
with ``pytest -m "not gpu"``.
"""

import os

import pytest
import torch

pytestmark = pytest.mark.gpu

TINY = dict(num_buckets=2000, d_w=32, d_c=24, d_h=64, len_emb_dim=8)


@pytest.fixture(autouse=True)
def _cuda_required():
    if not torch.cuda.is_available():
        pytest.fail(
            "GPU suite requires a CUDA device (spec: RTX 4060); "
            "deselect with -m 'not gpu' on CPU-only machines",
            pytrace=False,
        )


def _inputs(device, b=2, t=8, seed=7):
    torch.manual_seed(seed)
    buckets = torch.randint(1, TINY["num_buckets"], (b, t, 6)).to(device)
    byte_ids = torch.randint(1, 257, (b, t, 24)).to(device)
    seq_len = torch.tensor([t, t - 2]).to(device)
    return buckets, byte_ids, seq_len


def test_bf16_autocast_forward_produces_bf16_finite_outputs():
    from chemmind.config import ModelConfig
    from chemmind.model import ChemMindNet

    cfg = ModelConfig(**TINY)
    net = ChemMindNet(cfg).cuda()
    buckets, byte_ids, seq_len = _inputs("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(buckets, byte_ids, seq_len, None)
    assert out.span_logits.dtype == torch.bfloat16
    assert out.mention_logits.dtype == torch.bfloat16
    assert torch.isfinite(out.span_logits.float()).all()
    assert torch.isfinite(out.mention_logits.float()).all()


def test_training_step_is_bit_exact_under_determinism():
    """Identical seeded init + data -> identical loss bit-for-bit."""
    from chemmind.config import ModelConfig
    from chemmind.determinism import enable_determinism
    from chemmind.model import ChemMindNet
    from chemmind.training.losses import masked_focal_loss

    def one_step() -> torch.Tensor:
        enable_determinism(42)
        torch.manual_seed(42)
        net = ChemMindNet(ModelConfig(**TINY)).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, fused=True)
        torch.manual_seed(7)
        buckets, byte_ids, seq_len = _inputs("cuda")
        torch.manual_seed(11)
        k = 8 * 6
        targets = torch.zeros(2, k, 4).cuda()
        targets[0, 0, 1] = 1.0
        targets[1, 5, 2] = 1.0
        net.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(buckets, byte_ids, seq_len, None)
            loss = masked_focal_loss(out.span_logits, targets, out.span_mask)
        # backward OUTSIDE autocast (spec/ADR-6)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    l1 = one_step()
    l2 = one_step()
    assert torch.equal(l1, l2), f"non-deterministic CUDA step: {l1.item()} vs {l2.item()}"


def test_deterministic_flag_blocks_nondeterministic_ops():
    # The session fixture ran enable_determinism before any CUDA init; the
    # cuBLAS workspace config must be present and deterministic algos on.
    from chemmind.determinism import enable_determinism

    enable_determinism(1)  # idempotent re-seed
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    assert torch.are_deterministic_algorithms_enabled()