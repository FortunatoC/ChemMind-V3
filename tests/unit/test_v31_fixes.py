"""Unit tests: V3.1 targeted fixes from the V3.0.0 qualitative test.

- PBS buffer added to the solvent stoplist (escaped as POLYMER 0.582 in V3.0.0).
- "/" tokenizer split (PCL/gelatin -> PCL, /, gelatin).
- sofc-exp (open-mixb/sofc-exp) event schema adapter: material roles ->
  CHEM_OR_MAT, device/value roles + event triggers -> NEG hard negatives.
"""

import pytest

from chemmind.ingestion.pipeline import BUILTIN_LABEL_MAPS, _sofc_annotations
from chemmind.text.tokenize import SOLVENT_STOPWORDS, is_solvent_stopword, tokenize

pytestmark = pytest.mark.unit


# --- PBS stoplist -----------------------------------------------------------


def test_pbs_is_solvent_stopword():
    assert is_solvent_stopword("PBS")  # uppercase buffer acronym
    assert is_solvent_stopword("Phosphate Buffered Saline")  # phrase, any case
    assert is_solvent_stopword("phosphate-buffered-saline")
    assert {"pbs", "phosphate buffered saline", "phosphate-buffered-saline"} <= SOLVENT_STOPWORDS


def test_pbs_stopword_spare_lead_sulfide():
    # "PbS" (lead sulfide) lowercases to "pbs" but is a real inorganic material;
    # only the exact uppercase buffer acronym is filtered.
    assert not is_solvent_stopword("PbS")
    assert not is_solvent_stopword("pbs")
    assert not is_solvent_stopword("Pbs")


def test_pbs_stopword_is_whole_surface_only():
    # Only isolated buffer spans are filtered; longer surfaces are never dropped.
    assert not is_solvent_stopword("PBS-co-x")
    assert not is_solvent_stopword("polystyrene")
    assert not is_solvent_stopword("TiO2")


# --- "/" tokenizer split ----------------------------------------------------


def test_slash_splits_into_separate_tokens():
    texts = [t.text for t in tokenize("PCL/gelatin")]
    assert texts == ["PCL", "/", "gelatin"]


def test_slash_token_offsets_reconstructible():
    text = "PCL/gelatin fibers"
    for tok in tokenize(text):
        assert text[tok.start: tok.end] == tok.text


# --- sofc-exp adapter -------------------------------------------------------

_SOFC_OUT = {
    "events": {
        "current experiment": [
            {
                "trigger": {"text": "measured", "start": 0, "end": 8},
                "arguments": [
                    {"role": "anode material", "text": "TiO2", "start": 9, "end": 13},
                    {"role": "device", "text": "symmetric cell", "start": 14, "end": 28},
                    {"role": "working temperature", "text": "800 C", "start": 29, "end": 34},
                ],
            }
        ],
        "previous work": [
            {
                "trigger": {"text": "reported", "start": 40, "end": 48},
                "arguments": [
                    {"role": "fuel used", "text": "hydrogen", "start": 49, "end": 57},
                    {"role": "current density", "text": "200 mA/cm2", "start": 58, "end": 70},
                ],
            }
        ],
    }
}


def test_sofc_material_roles_map_to_chem_or_mat():
    anns = _sofc_annotations(_SOFC_OUT)
    chem = {(s, e) for s, e, lbls in anns if lbls == ("CHEM_OR_MAT",)}
    assert (9, 13) in chem  # anode material
    assert (49, 57) in chem  # fuel used


def test_sofc_device_value_and_trigger_roles_are_neg():
    anns = _sofc_annotations(_SOFC_OUT)
    neg = {(s, e) for s, e, lbls in anns if lbls == ("NEG",)}
    assert (0, 8) in neg  # trigger (experiment verb)
    assert (40, 48) in neg  # trigger
    assert (14, 28) in neg  # device
    assert (29, 34) in neg  # value role
    assert (58, 70) in neg  # value role


def test_sofc_annotations_cover_only_two_raw_labels():
    anns = _sofc_annotations(_SOFC_OUT)
    assert {lbls[0] for _, _, lbls in anns} == {"CHEM_OR_MAT", "NEG"}


def test_sofc_missing_trigger_or_arguments_safe():
    out = {"events": {"future work": [{"arguments": [{"role": "device", "start": 0, "end": 4}]}]}}
    assert _sofc_annotations(out) == [(0, 4, ("NEG",))]
    assert _sofc_annotations({"events": {}}) == []


def test_sofc_builtin_label_map_hard_negative():
    lm = BUILTIN_LABEL_MAPS["sofc-exp"]
    assert lm["CHEM_OR_MAT"] == ("CHEM_OR_MAT",)
    assert lm["NEG"] == ()  # empty class tuple = explicit hard negative