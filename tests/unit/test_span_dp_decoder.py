"""Unit tests: deterministic Numba DP resolver + threshold decoder + pruning."""

import numpy as np
import pytest

from chemmind.decoding import (
    Entity,
    decode_disjoint,
    decode_threshold,
    dp_disjoint_reference,
    logits_to_probs,
    merge_adjacent_entities,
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


def test_logits_to_probs_no_overflow_extreme_logits():
    import warnings

    import torch

    # (B=1, K=2, C=4): extremes that overflow float32 exp, plus a sane 0.0.
    logits = torch.tensor(
        [[[-200.0, 200.0, -1e9, 1e9], [-88.0, 88.0, 0.0, -0.0]]],
        dtype=torch.float32,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # overflow -> error
        probs = logits_to_probs(logits, 1.0)
    arr = np.asarray(probs)
    assert arr.dtype == np.float32
    assert not np.isnan(arr).any()
    assert np.all((arr >= 0.0) & (arr <= 1.0))
    # saturated extremes; the clip keeps sigmoid(-200)~0 and sigmoid(200)~1
    assert arr[0, 0, 0] == pytest.approx(0.0, abs=1e-6)
    assert arr[0, 0, 1] == pytest.approx(1.0, abs=1e-6)
    assert arr[0, 1, 2] == pytest.approx(0.5, abs=1e-6)  # sigmoid(0) sanity


# --- V3.6 opt-in post-decode adjacent-merge (extreme IUPAC macrocycles) -----
def test_merge_adjacent_same_label_contiguous():
    # A long IUPAC name decoded as contiguous same-label fragments reassembles
    # into one entity; the merged score is the run maximum.
    ents = [
        Entity(0, 4, "ORGANIC", 0.6),
        Entity(4, 8, "ORGANIC", 0.9),
        Entity(8, 12, "ORGANIC", 0.7),
    ]
    assert merge_adjacent_entities(ents) == [Entity(0, 12, "ORGANIC", 0.9)]


def test_merge_adjacent_gapped_not_merged():
    # A gap (token 4 uncovered) breaks the run: the two entities stay separate.
    ents = [
        Entity(0, 4, "ORGANIC", 0.6),
        Entity(5, 8, "ORGANIC", 0.9),
    ]
    assert merge_adjacent_entities(ents) == ents


def test_merge_adjacent_different_label_not_merged():
    # Contiguous but different labels never merge (only identical labels do).
    ents = [
        Entity(0, 4, "ORGANIC", 0.6),
        Entity(4, 8, "INORGANIC", 0.9),
    ]
    assert merge_adjacent_entities(ents) == ents


def test_merge_adjacent_multilabel_overlap_preserved():
    # ORGANIC + CHEM_OR_MAT on the SAME tokens (multi-label composite) both
    # survive: they are not a contiguous same-label run.
    ents = [
        Entity(0, 4, "CHEM_OR_MAT", 0.8),
        Entity(0, 4, "ORGANIC", 0.7),
    ]
    out = merge_adjacent_entities(ents)
    assert len(out) == 2
    assert out == sorted(ents, key=lambda e: (e.start, e.end, e.label))


def test_merge_adjacent_chain_unsorted_and_idempotent():
    # Unsorted input is handled; a >=2 fragment chain collapses to one span and
    # re-merging is a no-op.
    ents = [
        Entity(8, 12, "POLYMER", 0.5),
        Entity(0, 4, "POLYMER", 0.7),
        Entity(4, 8, "POLYMER", 0.9),
    ]
    out = merge_adjacent_entities(ents)
    assert out == [Entity(0, 12, "POLYMER", 0.9)]
    assert merge_adjacent_entities(out) == out


def test_merge_adjacent_empty_and_single():
    assert merge_adjacent_entities([]) == []
    single = [Entity(0, 3, "ORGANIC", 0.5)]
    assert merge_adjacent_entities(single) == single