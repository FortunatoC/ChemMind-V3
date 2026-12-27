"""Unit tests for the V3.7 opt-in IUPAC post-decode merge (resolver).

The merge is post-decode only: base tokenization is NEVER touched. These tests
pin the user-facing invariants: English conjunctions ("and"/"or"/"in"/"with"/
"of") and "/" between distinct materials never merge; chemical connectors
(brackets/hyphens/commas/digits/lone stereo) do; whitespace-only gaps stay
separate ("zinc oxide" / "curcumin alginate").
"""
import pytest

from chemmind.decoding import merge_iupac_entities  # public export
from chemmind.decoding.resolver import (
    Entity,
    _iupac_gap_mergeable,
    _iupac_labels_compatible,
)

pytestmark = pytest.mark.unit


def _ents(*specs):
    return [Entity(s, e, lbl, sc) for (s, e, lbl, sc) in specs]


def _cspans(text, *surfaces):
    """Char (start, end) of each surface, found left-to-right."""
    spans = []
    lo = 0
    for s in surfaces:
        i = text.index(s, lo)
        spans.append((i, i + len(s)))
        lo = i + len(s)
    return spans


# --- gap rule -------------------------------------------------------------------

@pytest.mark.parametrize("gap,expected", [
    # English words / separators: NEVER mergeable
    (" and ", False), (" or ", False), (" of ", False), (" in ", False),
    (" with ", False), ("/", False), ("and", False), ("of", False),
    ("'s ", False), ("RR", False), ("R and S", False), ("R S", False),
    # whitespace-adjacent brackets/commas: name (ABBREV) / "X, Y" lists
    (" (", False), (", ", False), ("( ", False), (" )", False),
    (" (R)- ", False), (" , ", False),
    # whitespace-only: no connector char -> no merge (conservative)
    (" ", False), ("  ", False), ("", False),
    # chemical connectors: mergeable
    ("(", True), (")", True), ("[", True), ("]", True), ("-", True),
    (" - ", True), ("'", True), (" 2 ", True), ("(R)-", True),
    (" R ", True), ("S", True), ("-–—", True), ("2,6(", True),
    ("(2S,3S)-", True), ("-(", True),
])
def test_gap_mergeable(gap, expected):
    assert _iupac_gap_mergeable(gap) is expected


def test_labels_compatible():
    assert _iupac_labels_compatible("CHEM_OR_MAT", "CHEM_OR_MAT") == "CHEM_OR_MAT"
    assert _iupac_labels_compatible("POLYMER", "POLYMER") == "POLYMER"
    assert _iupac_labels_compatible("CHEM_OR_MAT", "POLYMER") == "CHEM_OR_MAT"
    assert _iupac_labels_compatible("ORGANIC", "CHEM_OR_MAT") == "CHEM_OR_MAT"
    # two DIFFERENT concrete classes never merge (composite golds are per-component)
    assert _iupac_labels_compatible("ORGANIC", "INORGANIC") is None
    assert _iupac_labels_compatible("POLYMER", "ORGANIC") is None


# --- never-merge invariants (control-sentence cases) ----------------------------

def test_never_merge_doxorubicin_and_cisplatin():
    text = "Doxorubicin and cisplatin encapsulated in PLA-PEG micelles."
    ents = _ents((0, 1, "CHEM_OR_MAT", 0.9), (2, 3, "CHEM_OR_MAT", 0.8))
    out = merge_iupac_entities(ents, _cspans(text, "Doxorubicin", "cisplatin"), text)
    assert len(out) == 2
    assert [(e.start, e.end) for e in out] == [(0, 1), (2, 3)]


def test_never_merge_pcl_slash_gelatin():
    text = "PCL/gelatin electrospun nanofibers."
    ents = _ents((0, 1, "POLYMER", 0.9), (2, 3, "POLYMER", 0.8))
    out = merge_iupac_entities(ents, _cspans(text, "PCL", "gelatin"), text)
    assert len(out) == 2


def test_never_merge_whitespace_only():
    text = "zinc oxide and curcumin alginate beads"
    ents = _ents((0, 1, "INORGANIC", 0.9), (2, 3, "INORGANIC", 0.7),
                 (4, 5, "CHEM_OR_MAT", 0.8), (5, 6, "CHEM_OR_MAT", 0.6))
    spans = _cspans(text, "zinc", "oxide", "curcumin", "alginate")
    out = merge_iupac_entities(ents, spans, text)
    assert len(out) == 4


@pytest.mark.parametrize("conj", ["of", "in", "with", "or", "and"])
def test_never_merge_english_connectives(conj):
    text = f"extract {conj} cinchona"
    ents = _ents((0, 1, "CHEM_OR_MAT", 0.9), (2, 3, "CHEM_OR_MAT", 0.8))
    out = merge_iupac_entities(ents, _cspans(text, "extract", "cinchona"), text)
    assert len(out) == 2, conj


def test_never_merge_across_sentence_period():
    # "." is NOT a connector: a period-only gap must not fuse two sentences
    text = "zinc oxide. Iron filings"
    ents = _ents((0, 1, "INORGANIC", 0.9), (3, 4, "INORGANIC", 0.8))
    out = merge_iupac_entities(ents, _cspans(text, "oxide", "Iron"), text)
    assert len(out) == 2


# --- merge cases ----------------------------------------------------------------

def test_merge_parenthesis_gap():
    # fragment boundary skips the "(" token: gap is exactly "("
    text = "films of poly(lactic-co-glycolic acid) here"
    ents = _ents((1, 2, "CHEM_OR_MAT", 0.7), (2, 4, "CHEM_OR_MAT", 0.6))
    spans = _cspans(text, "poly", "lactic-co-glycolic acid)")
    out = merge_iupac_entities(ents, spans, text)
    assert len(out) == 1
    assert out[0] == Entity(1, 4, "CHEM_OR_MAT", 0.7)


def test_merge_hyphen_gap():
    text = "poly(vinyl-co-vinylalcohol) resin"
    ents = _ents((0, 2, "POLYMER", 0.5), (2, 4, "POLYMER", 0.6))
    spans = _cspans(text, "poly(vinyl", "co-vinylalcohol)")
    out = merge_iupac_entities(ents, spans, text)
    assert len(out) == 1
    assert out[0].label == "POLYMER" and out[0].score == 0.6


def test_merge_stereo_single_char():
    # a lone stereo descriptor (R/S/E/Z/N/O) between fragments qualifies
    text = "ligand R configuration"
    ents = _ents((0, 1, "CHEM_OR_MAT", 0.9), (2, 3, "CHEM_OR_MAT", 0.8))
    out = merge_iupac_entities(ents, _cspans(text, "ligand", "configuration"), text)
    assert len(out) == 1


def test_never_merge_parenthetical_abbreviation():
    # "... diacrylate" + "PEGDA" (bracket token skipped): the gap " (" has a
    # whitespace-adjacent bracket -> name + abbreviation stay DISTINCT (they
    # are separate golds in polymerabstracts/bc5cdr).
    text = "poly(ethylene glycol) diacrylate (PEGDA) evaluated"
    ents = _ents((2, 4, "POLYMER", 0.8), (4, 5, "CHEM_OR_MAT", 0.9))
    spans = _cspans(text, "diacrylate", "PEGDA")
    out = merge_iupac_entities(ents, spans, text)
    assert len(out) == 2


def test_never_merge_comma_list():
    # "strontium hexaferrite, Fe12O19Sr": comma list of distinct materials
    text = "strontium hexaferrite, Fe12O19Sr prepared"
    ents = _ents((0, 2, "CHEM_OR_MAT", 0.9), (3, 4, "CHEM_OR_MAT", 0.8))
    spans = _cspans(text, "strontium hexaferrite", "Fe12O19Sr")
    out = merge_iupac_entities(ents, spans, text)
    assert len(out) == 2


def test_labels_com_with_class_merges_to_com():
    text = "x - y"
    ents = _ents((0, 1, "CHEM_OR_MAT", 0.9), (2, 3, "POLYMER", 0.8))
    out = merge_iupac_entities(ents, _cspans(text, "x", "y"), text)
    assert len(out) == 1 and out[0].label == "CHEM_OR_MAT"


def test_different_concrete_classes_never_merge():
    text = "collagen - hydroxyapatite"
    ents = _ents((0, 1, "POLYMER", 0.9), (2, 3, "INORGANIC", 0.8))
    out = merge_iupac_entities(ents, _cspans(text, "collagen", "hydroxyapatite"), text)
    assert len(out) == 2


def test_overlap_multilabel_preserved():
    # same-token multi-label (ORGANIC + CHEM_OR_MAT) must stay separate
    text = "cisplatin compound"
    ents = _ents((0, 1, "ORGANIC", 0.9), (0, 1, "CHEM_OR_MAT", 0.8))
    spans = [(0, 9), (0, 9)]  # both entities cover "cisplatin"
    out = merge_iupac_entities(ents, spans, text)
    assert len(out) == 2


def test_empty_gap_left_to_merge_adjacent():
    # contiguous fragments (empty text gap) are merge_adjacent_entities's job
    text = "ab"
    ents = _ents((0, 1, "POLYMER", 0.9), (1, 2, "POLYMER", 0.8))
    out = merge_iupac_entities(ents, _cspans(text, "a", "b"), text)
    assert len(out) == 2


def test_max_gap_chars_cap():
    text = "x" + "," * 10 + "y"
    ents = _ents((0, 1, "POLYMER", 0.9), (2, 3, "POLYMER", 0.8))
    spans = _cspans(text, "x", "y")
    assert len(merge_iupac_entities(ents, spans, text)) == 2  # default cap 8
    out = merge_iupac_entities(ents, spans, text, max_gap_chars=12)
    assert len(out) == 1


def test_unsorted_input_and_score_max():
    text = "a-b c"
    ents = _ents((2, 3, "POLYMER", 0.4), (0, 1, "POLYMER", 0.9))
    spans = [(2, 3), (0, 1)]  # aligned by index: ents[0]="b", ents[1]="a"
    out = merge_iupac_entities(ents, spans, text)
    assert len(out) == 1
    assert out[0] == Entity(0, 3, "POLYMER", 0.9)


def test_idempotent():
    # chain of three fragments joined by connector gaps "-(" and ")-"
    text = "A-(B)-C films"
    ents = _ents((0, 1, "CHEM_OR_MAT", 0.9), (1, 2, "CHEM_OR_MAT", 0.8),
                 (2, 3, "CHEM_OR_MAT", 0.7))
    spans = [(0, 1), (3, 4), (6, 7)]  # "A", "B", "C"
    once = merge_iupac_entities(ents, spans, text)
    assert len(once) == 1
    assert once[0] == Entity(0, 3, "CHEM_OR_MAT", 0.9)
    twice = merge_iupac_entities(once, [(0, 7)], text)
    assert twice == once


def test_single_and_empty_passthrough():
    assert merge_iupac_entities([], [], "x") == []
    e = Entity(0, 1, "POLYMER", 0.5)
    assert merge_iupac_entities([e], [(0, 1)], "x") == [e]