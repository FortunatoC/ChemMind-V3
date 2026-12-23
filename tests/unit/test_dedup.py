"""Unit tests: exact + minhash dedup."""

import pytest

from chemmind.ingestion.adapters import RawDoc
from chemmind.ingestion.dedup import (
    dedup_docs,
    estimated_jaccard,
    exact_hash,
    minhash_signatures,
)

pytestmark = pytest.mark.unit


def _doc(text: str, dataset: str = "d") -> RawDoc:
    return RawDoc(text=text, dataset=dataset)


def test_exact_duplicate_removed():
    docs = [_doc("TiO2 nanoparticles were made."), _doc("TiO2 nanoparticles were made.")]
    assert len(dedup_docs(docs)) == 1


def test_near_duplicate_removed_above_threshold():
    base = " ".join(f"w{i}" for i in range(20))
    variant = base.replace("w10", "x10")  # 1 token changed -> Jaccard ~0.83
    kept = dedup_docs([_doc(base), _doc(variant)], threshold=0.8)
    assert len(kept) == 1


def test_distinct_docs_kept():
    kept = dedup_docs(
        [_doc("TiO2 made."), _doc("polystyrene melted slowly.")], threshold=0.8
    )
    assert len(kept) == 2


def test_first_occurrence_kept_in_tier_order():
    # The caller sorts tier-descending; dedup must keep the FIRST (highest tier) copy.
    docs = [_doc("same text here now", "tier1"), _doc("same text here now", "tier3")]
    kept = dedup_docs(docs, threshold=0.8)
    assert len(kept) == 1
    assert kept[0].dataset == "tier1"


def test_minhash_identical_texts_full_similarity():
    sigs = minhash_signatures(["a b c d e f", "a b c d e f"], num_hashes=32)
    assert estimated_jaccard(sigs[0], sigs[1]) == 1.0


def test_minhash_disjoint_texts_zero_similarity():
    sigs = minhash_signatures(["a b c d e f", "x y z u v w"], num_hashes=32)
    assert estimated_jaccard(sigs[0], sigs[1]) == 0.0


def test_exact_hash_differs_for_distinct():
    assert exact_hash("abc") != exact_hash("abd")
    assert exact_hash("abc") == exact_hash("abc")