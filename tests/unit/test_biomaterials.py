"""Unit tests: token-direct biomaterials adapter (V3.2 / schema s8).

Covers: token-stream dictionary matching (single-word, multi-word, hyphen-
joined ``PLA-``/``PEG``, single-token composites), exact token indices,
per-category labels/ignored, V3.1.0 protection spans (all-class ignored,
score threshold, dictionary/stopword exclusion), deterministic hash split,
control-sentence exclusion, T<=256 filter, dedup, row schema fields.
"""

import pytest

from chemmind.config import PipelineConfig
from chemmind.ingestion.biomaterials import (
    ALL_CLASSES,
    _match_terms,
    _span_classes,
    build_biomaterials_rows,
)
from chemmind.ingestion.pipeline import _doc_split
from chemmind.text import tokenize

pytestmark = pytest.mark.unit

_CONTROL = ("Porous collagen-hydroxyapatite composite scaffolds loaded with "
            "TiO2 nanoparticles and PLGA microspheres were crosslinked with "
            "genipin in PBS.")


def _no_predictions(text):
    return []


def _pred(surface, start, end, score=0.9, label="CHEM_OR_MAT"):
    return {"start": start, "end": end, "surface": surface, "score": score,
            "label": label}


# --- token-stream matching ---------------------------------------------------


def test_match_single_word():
    tokens = tokenize("Collagen scaffolds form.")
    assert _match_terms(tokens) == [(0, 1, "collagen")]


def test_match_multiword_term():
    tokens = tokenize("Sodium alginate beads were formed.")
    assert _match_terms(tokens) == [(0, 2, "sodium alginate")]


def test_match_composite_single_token():
    # The tokenizer keeps lowercase hyphenated composites as ONE token.
    tokens = tokenize("collagen-hydroxyapatite scaffolds.")
    assert _match_terms(tokens) == [(0, 1, "collagen-hydroxyapatite")]
    labels, ignored = _span_classes("collagen-hydroxyapatite")
    assert labels == {"CHEM_OR_MAT", "POLYMER", "INORGANIC"}  # coherent union
    assert ignored == {"ORGANIC"}  # weak-bridge curates collagen as ORGANIC


def test_match_hyphen_split_acronym():
    # "PLA-PEG" tokenizes as ["PLA-", "PEG"] -> hyphen-joined re-match.
    tokens = tokenize("PLA-PEG micelles formed.")
    assert [t.text for t in tokens[:2]] == ["PLA-", "PEG"]
    assert _match_terms(tokens) == [(0, 2, "pla-peg")]


def test_match_alloy_ti6al4v():
    tokens = tokenize("Ti-6Al-4V alloys were tested.")
    matches = _match_terms(tokens)
    assert matches == [(0, 5, "ti-6al-4v")]
    labels, _ = _span_classes("ti-6al-4v")
    assert labels == {"CHEM_OR_MAT", "INORGANIC"}


def test_match_overlap_longest_wins():
    # "sodium alginate" (2 tokens) beats the nested single "alginate".
    tokens = tokenize("sodium alginate solution")
    assert _match_terms(tokens) == [(0, 2, "sodium alginate")]


# --- row building ------------------------------------------------------------


def test_row_exact_token_indices_and_labels():
    text = "Collagen scaffolds were crosslinked with genipin in PBS."
    rows = build_biomaterials_rows([text], _no_predictions)
    assert len(rows) == 1
    row = rows[0]
    tokens = tokenize(text)
    by_surface = {s: j for j, s in enumerate(row["span_surfaces"])}
    # collagen -> token 0; genipin -> its exact token index
    assert row["span_starts"][by_surface["Collagen"]] == 0
    assert row["span_ends"][by_surface["Collagen"]] == 1
    gi = next(i for i, t in enumerate(tokens) if t.text == "genipin")
    assert row["span_starts"][by_surface["genipin"]] == gi
    assert row["span_ends"][by_surface["genipin"]] == gi + 1
    labels = dict(zip(row["span_surfaces"], row["span_labels"]))
    ignored = dict(zip(row["span_surfaces"], row["span_ignored"]))
    assert labels["Collagen"] == ["CHEM_OR_MAT", "POLYMER"]
    assert ignored["Collagen"] == ["ORGANIC"]
    assert labels["genipin"] == ["CHEM_OR_MAT", "ORGANIC"]
    assert ignored["genipin"] == []


def test_row_schema_fields():
    rows = build_biomaterials_rows(
        ["Hydroxyapatite scaffolds."], _no_predictions
    )
    row = rows[0]
    assert row["id"].startswith("biomaterials:")
    assert row["dataset"] == "biomaterials"
    assert row["tier_weight"] == 0.5
    assert row["dataset_mask"] == [1, 1, 1, 1]
    assert row["split"] in ("train", "val", "test")
    n = len(row["span_starts"])
    assert n == len(row["span_ends"]) == len(row["span_labels"]) \
        == len(row["span_ignored"]) == len(row["span_surfaces"])
    assert row["span_labels"][0] == ["CHEM_OR_MAT", "INORGANIC"]
    assert row["span_ignored"][0] == []


def test_predictor_is_required():
    with pytest.raises(ValueError, match="release predictor"):
        build_biomaterials_rows(["Collagen scaffolds."], None)


# --- V3.1.0 false-negative protection ----------------------------------------


def test_protection_span_all_classes_ignored():
    text = "Collagen scaffolds loaded with penicillin."
    tokens = tokenize(text)
    pen = next(t for t in tokens if t.text == "penicillin")
    fake = lambda t: [_pred("penicillin", pen.start, pen.end, score=0.6)]
    rows = build_biomaterials_rows([text], fake)
    assert len(rows) == 1
    row = rows[0]
    j = row["span_surfaces"].index("penicillin")
    assert row["span_labels"][j] == []  # hard negative ...
    assert row["span_ignored"][j] == sorted(ALL_CLASSES)  # ... zero gradient
    # the dictionary span is still there with its own supervision
    k = row["span_surfaces"].index("Collagen")
    assert row["span_labels"][k] == ["CHEM_OR_MAT", "POLYMER"]


def test_protection_score_threshold():
    text = "Collagen scaffolds loaded with penicillin."
    tokens = tokenize(text)
    pen = next(t for t in tokens if t.text == "penicillin")
    low = lambda t: [_pred("penicillin", pen.start, pen.end, score=0.44)]
    rows = build_biomaterials_rows([text], low)
    assert "penicillin" not in rows[0]["span_surfaces"]
    at = lambda t: [_pred("penicillin", pen.start, pen.end, score=0.45)]
    rows = build_biomaterials_rows([text], at)
    assert "penicillin" in rows[0]["span_surfaces"]


def test_protection_skips_dictionary_and_stopword_surfaces():
    text = "Collagen scaffolds in water."
    tokens = tokenize(text)
    col = next(t for t in tokens if t.text == "Collagen")
    wat = next(t for t in tokens if t.text == "water")
    fake = lambda t: [
        _pred("Collagen", col.start, col.end, score=0.9),   # dictionary span
        _pred("water", wat.start, wat.end, score=0.9),      # solvent stopword
    ]
    rows = build_biomaterials_rows([text], fake)
    assert rows[0]["span_surfaces"] == ["Collagen"]  # no protection spans


# --- selection: split / control exclusion / cap / dedup ----------------------


def test_split_matches_pipeline_hash_and_is_deterministic():
    cfg = PipelineConfig()
    texts = [f"Sentence {i} with collagen and hydroxyapatite." for i in range(12)]
    rows_a = build_biomaterials_rows(texts, _no_predictions, pipe_cfg=cfg)
    rows_b = build_biomaterials_rows(texts, _no_predictions, pipe_cfg=cfg)
    assert len(rows_a) == 12
    assert [r["split"] for r in rows_a] == [r["split"] for r in rows_b]
    # the split hashes the ORIGINAL sentence (same rule as the pipeline);
    # row ids carry the source doc/sentence indices.
    for i, text in enumerate(texts):
        row = next(r for r in rows_a if r["id"] == f"biomaterials:{i}:0:0")
        assert row["split"] == _doc_split("biomaterials", text, cfg)
    assert {r["split"] for r in rows_a} <= {"train", "val", "test"}


def test_control_sentences_excluded():
    near = _CONTROL.replace("Porous ", "", 1)  # token Jaccard >= 0.8
    rows = build_biomaterials_rows(
        [_CONTROL, near, "Plain collagen scaffolds with hydroxyapatite."],
        _no_predictions,
        control_texts=[_CONTROL],
    )
    assert len(rows) == 1
    # row text is the token join (pipeline convention)
    assert rows[0]["text"].startswith("Plain collagen scaffolds with hydroxyapatite")


def test_too_long_sentence_dropped():
    text = "collagen " + "scaffold " * 300  # T = 301 > t_max = 256
    stats: dict = {}
    rows = build_biomaterials_rows([text], _no_predictions, stats_out=stats)
    assert rows == []
    assert stats["too_long_dropped"] == 1


def test_duplicate_sentences_deduped():
    text = "Collagen and gelatin hydrogels formed."
    rows = build_biomaterials_rows([text, "Other doc. " + text], _no_predictions)
    assert len(rows) == 1


def test_max_sentences_cap():
    texts = [f"Sentence {i} with collagen." for i in range(10)]
    rows = build_biomaterials_rows(texts, _no_predictions, max_sentences=4)
    assert len(rows) == 4