"""Unit tests: deterministic Numba DP resolver + threshold decoder + pruning."""

import numpy as np
import pytest

from chemmind.decoding import (
    decode_disjoint,
    decode_threshold,
    dp_disjoint_reference,
    prune_spans_by_mention,
)

pytestmark = pytest.mark.unit

L = 3  # small l_max for tests
C = 4


def _geometry(seq_len: np.ndarray):
    t = int(seq_len.max())
    k = t * L
    mask = np.zeros((len(seq_len), k), dtype=bool)
    for b, n in enumerate(seq_len):
        for tt in range(int(n)):
            for length in range(1, L + 1):
                if tt + length - 1 < n:
                    mask[b, tt * L + (length - 1)] = True
    return k, mask


def test_dp_matches_numpy_reference_random():
    rng = np.random.default_rng(7)
    seq_len = np.array([7, 4])
    k, mask = _geometry(seq_len)
    probs = (rng.random((2, k, C)).astype(np.float32) * mask[:, :, None])
    assert decode_disjoint(probs, mask, seq_len, L) == dp_disjoint_reference(
        probs, mask, seq_len, L
    )


def test_dp_decoder_breaks_ties_deterministically():
    # All-zero scores: every DP step ties (span vs skip). Documented rule:
    # skip wins; the result must be identical across repeated runs.
    seq_len = np.array([3])
    k, mask = _geometry(seq_len)
    probs = np.zeros((1, k, C), dtype=np.float32)
    reference = dp_disjoint_reference(probs, mask, seq_len, L)
    for _ in range(5):
        out = decode_disjoint(probs, mask, seq_len, L)
        assert out == reference
    assert out[0] == []  # tie -> skip -> no entity


def test_dp_prefers_higher_score_span():
    seq_len = np.array([2])
    k, mask = _geometry(seq_len)
    probs = np.zeros((1, k, C), dtype=np.float32)
    probs[0, 0 * L + 0, 1] = 0.9  # span (0,1) INORGANIC
    out = decode_disjoint(probs, mask, seq_len, L)
    labels = {e.label for e in out[0]}
    assert "INORGANIC" in labels


def test_threshold_resolves_overlaps_by_score():
    seq_len = np.array([4])
    k, mask = _geometry(seq_len)
    probs = np.zeros((1, k, C), dtype=np.float32)
    probs[0, 0 * L + 1, 0] = 0.95  # span (0,2), length 2
    probs[0, 1 * L + 0, 0] = 0.90  # span (1,2), length 1 (overlaps)
    taus = np.full(C, 0.5, dtype=np.float32)
    out = decode_threshold(probs, mask, seq_len, L, taus)
    spans = [(e.start, e.end) for e in out[0] if e.label == "ORGANIC"]
    assert spans == [(0, 2)]  # higher score kept, overlap dropped


def test_threshold_deterministic_across_calls():
    rng = np.random.default_rng(3)
    seq_len = np.array([6, 3])
    k, mask = _geometry(seq_len)
    probs = rng.random((2, k, C)).astype(np.float32)
    taus = np.full(C, 0.6, dtype=np.float32)
    assert decode_threshold(probs, mask, seq_len, L, taus) == decode_threshold(
        probs, mask, seq_len, L, taus
    )


def test_prune_spans_by_mention_drops_low_mean():
    seq_len = np.array([3])
    k, mask = _geometry(seq_len)
    mention = np.array([[0.9, 0.1, 0.1]], dtype=np.float32)
    pruned = prune_spans_by_mention(mask, mention, L, 0.5)
    # span starting at token 0 (length 1): mean 0.9 >= 0.5 -> kept
    assert pruned[0, 0] == mask[0, 0]
    # span starting at token 1 (length 1): mean 0.1 < 0.5 -> dropped
    assert not pruned[0, 1]
    # invalid spans stay False
    assert not pruned[0, 2] or not mask[0, 2]