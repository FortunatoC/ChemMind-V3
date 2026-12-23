"""Unit tests: chemical tokenizer."""

import pytest

from chemmind.text.tokenize import SOLVENT_STOPWORDS, is_solvent_stopword, tokenize

pytestmark = pytest.mark.unit

FORMULAS = ["TiO2", "Fe3O4", "(NH4)2SO4", "SO4^2-", "Ca2+", "H2O", "C60"]


@pytest.mark.parametrize("formula", FORMULAS)
def test_formula_is_single_token(formula):
    tokens = tokenize(f"Sample {formula} here")
    assert formula in [t.text for t in tokens]


def test_capitalised_word_not_split_as_formula():
    # "Ti" inside "Titanium" must not trigger the formula pattern (lookahead).
    texts = [t.text for t in tokenize("Titanium dioxide and The polymer")]
    assert "Titanium" in texts
    assert "The" in texts
    assert "Ti" not in texts


def test_offsets_absolute_and_reconstructible():
    text = "TiO2 nanoparticles were made."
    tokens = tokenize(text)
    for tok in tokens:
        assert text[tok.start: tok.end] == tok.text
    for a, b in zip(tokens, tokens[1:]):
        assert a.end <= b.start  # ordered, non-overlapping


def test_no_lowercasing():
    texts = [t.text for t in tokenize("Ethanol THF DMSO")]
    assert texts[:3] == ["Ethanol", "THF", "DMSO"]


def test_hyphenated_word_single_token():
    assert any(t.text == "cell-like" for t in tokenize("a cell-like structure"))


def test_solvent_stopword_detection():
    assert is_solvent_stopword("ethanol")
    assert is_solvent_stopword("THF")
    assert is_solvent_stopword("Ethanol")  # case-insensitive
    assert not is_solvent_stopword("TiO2")
    assert not is_solvent_stopword("polystyrene")
    assert {"ethanol", "thf", "dmso", "chloroform"} <= SOLVENT_STOPWORDS