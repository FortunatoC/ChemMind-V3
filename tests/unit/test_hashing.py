"""Unit tests: subword hashing (pinned literals = cross-process stability guard)."""

import pytest

from chemmind.text.hashing import (
    hash_subword,
    subwords,
    token_buckets,
    token_to_byte_ids,
)

pytestmark = pytest.mark.unit


def test_subword_ngram_counts():
    # "polymer" (len 7): lengths 3..6 -> 5+4+3+2 = 14 grams.
    assert len(subwords("polymer")) == 14
    assert subwords("Ti") == ["Ti"]  # shorter than min length -> whole token


def test_hash_literals_are_stable():
    # xxh64 is deterministic across processes/platforms; pinning guards regressions.
    assert hash_subword("abc") == 4411
    assert token_buckets("TiO2") == [22482, 49161, 98710]


def test_buckets_reserve_padding_zero():
    buckets = token_buckets("polystyrene", num_buckets=1000)
    assert buckets  # non-empty
    assert all(1 <= b <= 999 for b in buckets)


def test_byte_ids_shifted_and_truncated():
    assert token_to_byte_ids("TiO2") == [85, 106, 80, 51]
    assert token_to_byte_ids("TiO2", max_bytes=2) == [85, 106]
    # all values in 1..256 (0 reserved for padding)
    assert all(1 <= v <= 256 for v in token_to_byte_ids("Fe3O4"))


def test_unicode_token_bytes_use_utf8():
    ids = token_to_byte_ids("χ")  # U+03C7 -> utf-8 CF 87 -> +1 shift
    assert ids == [0xCF + 1, 0x87 + 1]