"""Deterministic CPU decoding (Numba nogil DP + threshold resolver)."""

from chemmind.decoding.resolver import (
    Entity,
    decode,
    decode_disjoint,
    decode_threshold,
    dp_disjoint_reference,
    logits_to_probs,
    merge_adjacent_entities,
    merge_iupac_entities,
    prune_spans_by_mention,
)

__all__ = [
    "Entity",
    "decode",
    "decode_disjoint",
    "decode_threshold",
    "dp_disjoint_reference",
    "logits_to_probs",
    "merge_adjacent_entities",
    "merge_iupac_entities",
    "prune_spans_by_mention",
]