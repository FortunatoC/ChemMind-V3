"""Per-token feature precomputation for ingestion (spec §1 phase 1a, CPU precalc)."""

from __future__ import annotations

from collections.abc import Sequence

from chemmind.text.hashing import token_buckets, token_to_byte_ids
from chemmind.text.tokenize import Token


def token_features(
    tokens: Sequence[Token],
    num_buckets: int,
    max_bytes: int,
    min_subword: int = 3,
    max_subword: int = 6,
) -> tuple[list[list[int]], list[list[int]]]:
    """Return (buckets, byte_ids) per token. Buckets: list of 1..num_buckets-1.
    Byte ids: 1..256, truncated to ``max_bytes``."""
    buckets = [token_buckets(t.text, num_buckets, min_subword, max_subword) for t in tokens]
    byte_ids = [token_to_byte_ids(t.text, max_bytes) for t in tokens]
    return buckets, byte_ids