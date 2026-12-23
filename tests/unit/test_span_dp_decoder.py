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


def test_threshold_multilabel_cross_class_not_blocked():
    # Per-class occupancy (multi-label): spans of DIFFERENT classes may share
    # tokens. A single shared occupancy array would drop the later class's span;
    # per-class occ[c] keeps both -- classes are not mutually exclusive (a
    # composite can be ORGANIC + INORGANIC on the same tokens).
    seq_len = np.array([3])
    k, mask = _geometry(seq_len)
    probs = np.zeros((1, k, C), dtype=np.float32)
    probs[0, 0 * L + 0, 0] = 0.9  # ORGANIC   span (0,1)
    probs[0, 0 * L + 0, 1] = 0.8  # INORGANIC span (0,1) -- same tokens
    taus = np.full(C, 0.5, dtype=np.float32)
    out = decode_threshold(probs, mask, seq_len, L, taus)
    by_label: dict[str, list] = {}
    for e in out[0]:
        by_label.setdefault(e.label, []).append((e.start, e.end))
    assert by_label.get("ORGANIC") == [(0, 1)]
    assert by_label.get("INORGANIC") == [(0, 1)]


def test_threshold_per_class_occupancy_within_and_cross():
    # Within a class the greedy (score desc) pass still drops overlapping
    # lower-score candidates; across classes each occ[c] is independent, so
    # POLYMER/ORGANIC-style firing never blocks another class's span.
    seq_len = np.array([4])
    k, mask = _geometry(seq_len)
    probs = np.zeros((1, k, C), dtype=np.float32)
    probs[0, 0 * L + 1, 0] = 0.95  # ORGANIC   span (0,2)
    probs[0, 1 * L + 0, 0] = 0.90  # ORGANIC   span (1,2) overlaps (0,2)
    probs[0, 0 * L + 0, 1] = 0.85  # INORGANIC span (0,1) on the same tokens
    taus = np.full(C, 0.5, dtype=np.float32)
    out = decode_threshold(probs, mask, seq_len, L, taus)
    organic = sorted((e.start, e.end) for e in out[0] if e.label == "ORGANIC")
    inorganic = sorted((e.start, e.end) for e in out[0] if e.label == "INORGANIC")
    assert organic == [(0, 2)]    # within-class: higher score kept, overlap dropped
    assert inorganic == [(0, 1)]  # cross-class: not blocked by ORGANIC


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