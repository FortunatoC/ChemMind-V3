"""Unit tests: SubwordHashEncoder masked mean pooling (output + gradients)."""

import pytest
import torch

from chemmind.model.subword import SubwordHashEncoder

pytestmark = pytest.mark.unit


def _reference_forward(enc: SubwordHashEncoder, buckets: torch.Tensor) -> torch.Tensor:
    emb = enc.embedding(buckets)  # (B, T, S, D)
    mask = (buckets != 0).unsqueeze(-1).to(emb.dtype)  # (B, T, S, 1)
    summed = (emb * mask).sum(dim=2)
    counts = mask.sum(dim=2).clamp(min=1.0)
    return enc.dropout(summed / counts)


def test_matches_dense_masked_mean_output_and_grads():
    torch.manual_seed(0)
    enc = SubwordHashEncoder(num_buckets=50, d_w=8, dropout=0.0)
    ref = SubwordHashEncoder(num_buckets=50, d_w=8, dropout=0.0)
    ref.load_state_dict(enc.state_dict())

    buckets = torch.randint(1, 50, (3, 5, 6))
    buckets[0, 2, 3:] = 0
    buckets[1, :, :] = 0  # padding-only row -> zero pooled vector
    buckets[2, 4, :] = 0

    out = enc(buckets)
    expected = _reference_forward(ref, buckets)
    assert out.shape == (3, 5, 8)
    assert torch.allclose(out, expected, atol=1e-6)

    out.sum().backward()
    expected.sum().backward()
    assert torch.allclose(
        enc.embedding.weight.grad, ref.embedding.weight.grad, atol=1e-6
    )
