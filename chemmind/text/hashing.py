"""Deterministic subword hashing (spec §1 phase 1a).

xxh64 over 3-6 char subwords mapped onto a fixed bucket space. xxh64 is stable
across processes and platforms, so features precomputed in ingestion never drift.
Bucket 0 is reserved for padding; real buckets are 1..num_buckets-1.
"""

from __future__ import annotations

import xxhash

DEFAULT_NUM_BUCKETS = 100_000
DEFAULT_MIN_SUBWORD = 3
DEFAULT_MAX_SUBWORD = 6


def subwords(token: str, min_len: int = DEFAULT_MIN_SUBWORD, max_len: int = DEFAULT_MAX_SUBWORD) -> list[str]:
    """Char n-grams of length min_len..max_len; tokens shorter than min_len
    contribute themselves as a single subword."""
    if len(token) < min_len:
        return [token]
    out: list[str] = []
    for n in range(min_len, max_len + 1):
        if n > len(token):
            break
        for i in range(len(token) - n + 1):
            out.append(token[i : i + n])
    return out


def hash_subword(sw: str, num_buckets: int = DEFAULT_NUM_BUCKETS) -> int:
    """Deterministic bucket in 1..num_buckets-1 (0 reserved for padding)."""
    digest = xxhash.xxh64(sw.encode("utf-8")).intdigest()
    return int(digest % (num_buckets - 1)) + 1


def token_buckets(
    token: str,
    num_buckets: int = DEFAULT_NUM_BUCKETS,
    min_len: int = DEFAULT_MIN_SUBWORD,
    max_len: int = DEFAULT_MAX_SUBWORD,
) -> list[int]:
    return [hash_subword(sw, num_buckets) for sw in subwords(token, min_len, max_len)]


def token_to_byte_ids(token: str, max_bytes: int = 24) -> list[int]:
    """UTF-8 bytes of ``token`` truncated to ``max_bytes``, shifted to 1..256
    (0 reserved for padding). Case-sensitive by construction (spec §1 phase 1b)."""
    raw = token.encode("utf-8")[:max_bytes]
    return [b + 1 for b in raw]