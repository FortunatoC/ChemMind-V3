"""Deduplication: exact hash + MinHash near-duplicate detection (spec §3 step 1).

MinHash over token 3-gram shingles: one stable xxh64 base hash per unique
shingle, then a deterministic odd-multiplier mixing family per signature row.
Signatures are built in shingle blocks to cap memory; everything is deterministic
(sorted shingles, fixed coefficients), so cached dedup decisions never drift.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import xxhash

from chemmind.ingestion.adapters import RawDoc
from chemmind.text import normalize_unicode, tokenize

_U64_MAX = np.iinfo(np.uint64).max
_SHINGLE_N = 3
_BLOCK = 65_536  # unique shingles per table block (~64 MB at 128 hashes)


def exact_hash(text: str) -> str:
    return hashlib.sha256(normalize_unicode(text.strip()).encode("utf-8")).hexdigest()


def _shingles(text: str, n: int = _SHINGLE_N) -> set[str]:
    tokens = [t.text for t in tokenize(text)]
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _coefficients(h: int) -> tuple[int, int]:
    """Deterministic (a, b) mixing coefficients per signature row; a is odd."""
    a = (0x9E3779B97F4A7C15 * (h + 1)) | 1
    b = 0xD1B54A32D192ED03 * (h + 1)
    return a & _U64_MAX, b & _U64_MAX


def minhash_signatures(texts: Sequence[str], num_hashes: int = 128) -> np.ndarray:
    """(n_docs, num_hashes) uint64 signature matrix."""
    shingle_sets = [_shingles(t) for t in texts]
    unique = sorted({s for sh in shingle_sets for s in sh})
    index = {s: i for i, s in enumerate(unique)}
    # Seed with max so per-block minima ACCUMULATE across blocks. Seeding 0 and
    # overwriting (the old behaviour) left a doc's signature as its LAST block's
    # min only, which depends on the global shingle index space: adding any doc
    # shifted those indices and changed signatures, falsely flagging unrelated
    # docs as near-dups (254 valid local docs lost in the first s5 build).
    sig = np.full((len(texts), num_hashes), _U64_MAX, dtype=np.uint64)

    for block_start in range(0, len(unique), _BLOCK):
        block = unique[block_start : block_start + _BLOCK]
        base = np.fromiter(
            (xxhash.xxh64(s.encode("utf-8")).intdigest() for s in block),
            dtype=np.uint64,
            count=len(block),
        )
        # Map global shingle indices -> block-local column indices.
        for doc_i, shingles in enumerate(shingle_sets):
            block_end = block_start + len(block)
            local = [index[s] - block_start for s in shingles
                     if block_start <= index[s] < block_end]
            if not local:
                continue
            cols = np.fromiter(local, dtype=np.int64, count=len(local))
            base_cols = base[cols]
            for h in range(num_hashes):
                a, b = _coefficients(h)
                block_min = (base_cols * np.uint64(a) + np.uint64(b)).min()
                if block_min < sig[doc_i, h]:
                    sig[doc_i, h] = block_min

    # Docs with no shingles keep the all-max sentinel from init (never matches).
    return sig


def estimated_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.mean(sig_a == sig_b))


def dedup_docs(
    docs: Sequence[RawDoc],
    threshold: float = 0.8,
    num_hashes: int = 128,
) -> list[RawDoc]:
    """Drop exact duplicates and near-duplicates (estimated Jaccard >= threshold).

    Callers pass docs already ordered by source tier, so the KEPT copy is the
    highest-quality occurrence. Quadratic in kept docs — fine up to ~100k.
    """
    sigs = minhash_signatures([d.text for d in docs], num_hashes=num_hashes)
    kept: list[RawDoc] = []
    kept_sigs: list[np.ndarray] = []
    seen_exact: set[str] = set()
    for i, doc in enumerate(docs):
        h = exact_hash(doc.text)
        if h in seen_exact:
            continue
        sig = sigs[i]
        if any(np.mean(sig == kept_sig) >= threshold for kept_sig in kept_sigs):
            continue
        seen_exact.add(h)
        kept.append(doc)
        kept_sigs.append(sig)
    return kept