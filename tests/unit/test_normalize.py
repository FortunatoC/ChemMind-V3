"""Unit tests: unicode normalization and sentence splitting."""

import pytest

from chemmind.text.normalize import normalize_unicode, split_sentences

pytestmark = pytest.mark.unit


def test_subscript_digits_normalised():
    assert normalize_unicode("Fe₃O₄") == "Fe3O4"


def test_superscript_digits_and_signs_normalised():
    assert normalize_unicode("Ca²⁺") == "Ca2+"
    assert normalize_unicode("10⁻⁷ M") == "10-7 M"
    assert normalize_unicode("SO₄^2−") == "SO4^2-"


def test_never_lowercases():
    # Spec: case is signal (TiO2 != tio2); normalization must not touch case.
    assert normalize_unicode("TiO2 ETHANOL") == "TiO2 ETHANOL"


def test_split_sentences_offsets_reconstruct_text():
    text = "Polymer A. It melts. Fe3O4!"
    sents = split_sentences(text)
    assert [s.text for s in sents] == ["Polymer A.", "It melts.", "Fe3O4!"]
    assert [s.char_offset for s in sents] == [0, 11, 21]
    for s in sents:
        assert text[s.char_offset: s.char_offset + len(s.text)] == s.text


def test_split_sentences_breaks_on_newline():
    sents = split_sentences("Line one.\nLine two.")
    assert [s.text for s in sents] == ["Line one.", "Line two."]
    assert sents[1].char_offset == 10


def test_split_sentences_skips_whitespace_only_pieces():
    # Whitespace-only pieces are dropped; kept sentences preserve their raw
    # slice so char_offset stays exact (text[off:off+len] == sent.text).
    text = "  \n  First.  \n"
    sents = split_sentences(text)
    assert len(sents) == 1
    assert sents[0].text.strip() == "First."
    assert text[sents[0].char_offset: sents[0].char_offset + len(sents[0].text)] == sents[0].text