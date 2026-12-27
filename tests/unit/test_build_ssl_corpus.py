"""Leak-free dedup for the V3.8 SSL corpus builder (scripts/build_ssl_corpus.py).

Proves the purity rule: exact + MinHash (128 hashes, Jaccard >= 0.7) exclusion
against held-out surfaces; unrelated text survives.
"""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load_mod():
    spec = importlib.util.spec_from_file_location(
        "build_ssl_corpus_mod", REPO / "scripts" / "build_ssl_corpus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ssl_corpus = _load_mod()

pytestmark = pytest.mark.unit


def test_banding_params_match_spec():
    assert ssl_corpus.NUM_HASHES == 128
    assert ssl_corpus.BANDS * ssl_corpus.ROWS_PER_BAND == ssl_corpus.NUM_HASHES
    assert ssl_corpus.DEDUP_THRESHOLD == 0.7
    assert ssl_corpus.MAX_TOKENS == 256


def test_exact_and_near_dup_excluded_distinct_kept():
    exclusion = [
        "the mitochondria is the powerhouse of the cell and produces ATP through "
        "oxidative phosphorylation in aerobic organisms across all tissues",
        "hydroxyapatite scaffolds loaded with graphene oxide showed enhanced "
        "mechanical properties in repeated in vitro trials this year",
    ]
    candidates = [
        # exact duplicate of exclusion[0]
        ("s14-train", exclusion[0], ["tok"]),
        # exclusion[0] + two extra words -> 3-shingle Jaccard ~0.88 -> near-dup
        ("s14-train", exclusion[0] + " and organs", ["tok"]),
        # unrelated text -> kept
        ("bio-materials-60K",
         "quantum dot lasers enable long distance optical communication networks",
         ["tok"]),
    ]
    kept, stats = ssl_corpus.dedup_against(candidates, exclusion)
    assert [k[0] for k in kept] == ["bio-materials-60K"]
    assert stats["s14-train"]["collected"] == 2
    assert stats["s14-train"]["excluded_exact"] == 1
    assert stats["s14-train"]["excluded_near"] == 1
    assert stats["bio-materials-60K"]["kept"] == 1


def test_apply_caps_deterministic():
    cands = [("a", f"text {i}", ["t"]) for i in range(10)]
    cands += [("b", "x", ["t"])] * 3
    caps = {"a": 4}
    k1, s1 = ssl_corpus.apply_caps(cands, caps, seed=42)
    k2, s2 = ssl_corpus.apply_caps(cands, caps, seed=42)
    assert [c[1] for c in k1] == [c[1] for c in k2]
    assert len([c for c in k1 if c[0] == "a"]) == 4
    assert len([c for c in k1 if c[0] == "b"]) == 3  # uncapped source passes
    assert s1 == {"a": {"from": 10, "to": 4}}
    assert s1 == s2
    k3, _ = ssl_corpus.apply_caps(cands, caps, seed=7)
    assert len([c for c in k3 if c[0] == "a"]) == 4
    # no caps -> passthrough, empty stats
    k4, s4 = ssl_corpus.apply_caps(cands, {}, seed=1)
    assert len(k4) == 13 and s4 == {}


def test_pieces_length_filter():
    short = "zinc oxide nanoparticles were synthesized by co precipitation."
    out = ssl_corpus._pieces(short)
    assert len(out) == 1
    text, toks = out[0]
    assert text == short  # already normalized (no change for this text)
    assert 0 < len(toks) <= ssl_corpus.MAX_TOKENS

    # >MAX_TOKENS with no sentence breaks -> the single long piece is dropped
    long_no_break = "word " * (ssl_corpus.MAX_TOKENS + 50)
    assert ssl_corpus._pieces(long_no_break) == []

    # >MAX_TOKENS with sentence breaks -> clean pieces kept (80 x ~6 words
    # ~ 500 tokens total, so the whole text exceeds MAX_TOKENS and must split;
    # sentence breaks require the capital-letter cue, as in real text)
    long_split = (
        ". ".join(f"Sentence number {i} about materials science" for i in range(80))
        + "."
    )
    pieces = ssl_corpus._pieces(long_split)
    assert len(pieces) >= 2
    assert all(len(toks) <= ssl_corpus.MAX_TOKENS for _, toks in pieces)