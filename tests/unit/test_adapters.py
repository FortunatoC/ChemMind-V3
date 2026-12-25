"""Unit tests: source adapters against the committed fixtures."""

from pathlib import Path

import pytest

from chemmind.ingestion.adapters import (
    ADAPTERS,
    get_adapter,
    parse_brat_dir,
    parse_bioc_file,
    parse_conll_file,
    parse_jsonl_ner,
    parse_matscholar_json,
)

pytestmark = pytest.mark.unit

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def test_brat_fixture_annotations():
    docs = parse_brat_dir(FIX / "brat")
    assert len(docs) == 1
    doc = docs[0]
    labels = sorted(a.labels[0] for a in doc.annotations)
    assert labels == ["CHEM_OR_MAT", "INORGANIC", "INORGANIC", "ORGANIC", "POLYMER"]
    tio2 = [a for a in doc.annotations if doc.text[a.start: a.end] == "TiO2"]
    assert tio2 and tio2[0].labels == ("INORGANIC",) and tio2[0].start == 0
    # every annotation reconstructs its surface
    for a in doc.annotations:
        assert a.end > a.start


def test_bioc_fixture_annotations():
    docs = parse_bioc_file(FIX / "bioc" / "sample.bioc")
    assert len(docs) == 1
    doc = docs[0]
    surfaces = sorted(doc.text[a.start: a.end] for a in doc.annotations)
    assert surfaces == ["Chloroform", "TiO2"]
    for a in doc.annotations:
        assert a.end > a.start


def test_bioc_pubtator_fixture():
    docs = parse_bioc_file(FIX / "bioc" / "pubtator_sample.bioc")
    assert len(docs) == 1
    doc = docs[0]
    assert doc.text == "Naloxone reverses the antihypertensive effect of clonidine."
    surfaces = sorted(doc.text[a.start : a.end] for a in doc.annotations)
    assert surfaces == ["Naloxone", "clonidine"]
    assert sorted(a.labels[0] for a in doc.annotations) == ["Chemical", "Chemical"]
    for a in doc.annotations:
        assert a.end > a.start


def test_bioc_pubtator_docoffset():
    """BC5CDR stores document-relative <location offset>; the passage <offset>
    must be subtracted so abstract spans land on the chemical, not English words.
    Drift (100) exceeds the anchor window, so subtraction is what fixes it.
    """
    docs = parse_bioc_file(FIX / "bioc" / "pubtator_docoffset.bioc")
    assert len(docs) == 1
    doc = docs[0]
    assert len(doc.annotations) == 1
    a = doc.annotations[0]
    assert doc.text[a.start:a.end] == "benzene"  # passage-local, not doc offset
    assert a.labels == ("Chemical",)


def test_bioc_nlmchem_utf8_multibyte():
    # NLM-Chem (preprocessed encoding="utf8" -> "UTF-8") carries multibyte chars
    # (mu BEFORE the spans, en-dash, u-umlaut). Offsets are CHARACTER offsets,
    # so a byte-offset parser would land these spans on the wrong text. Guards
    # the s12 nlm-chem ingestion path (parse_bioc_file on the fixed BioC).
    docs = parse_bioc_file(FIX / "bioc" / "nlmchem_sample.bioc")
    assert len(docs) == 1
    doc = docs[0]
    surfaces = sorted(doc.text[a.start: a.end] for a in doc.annotations)
    assert surfaces == ["Aspirin", "ibuprofen"]
    for a in doc.annotations:
        assert doc.text[a.start: a.end] in ("Aspirin", "ibuprofen")
        assert a.labels == ("Chemical",)
        assert a.end > a.start


def test_jsonl_ner_fixture():
    docs = parse_jsonl_ner(FIX / "jsonl_ner" / "sample.jsonl")
    assert len(docs) == 2
    doc = docs[0]
    spans = {doc.text[a.start : a.end]: a.labels for a in doc.annotations}
    # consecutive POLYMER tokens merge; type change starts a new span
    assert spans == {"Low-density polyethylene": ("POLYMER",), "MWCNTs": ("ORGANIC",)}
    doc2 = docs[1]
    spans2 = {doc2.text[a.start : a.end]: a.labels for a in doc2.annotations}
    assert spans2 == {"TiO2": ("INORGANIC",), "epoxy": ("POLYMER",)}


def test_conll_fixture_spans():
    docs = parse_conll_file(FIX / "conll" / "sample.conll")
    assert len(docs) == 1
    doc = docs[0]
    spans = {doc.text[a.start: a.end]: a.labels for a in doc.annotations}
    assert set(spans) == {"TiO2", "Fe3O4"}
    assert spans["TiO2"] == ("INORGANIC",)
    assert spans["Fe3O4"] == ("INORGANIC",)


def test_matscholar_fixture():
    docs = parse_matscholar_json(FIX / "matscholar" / "sample.json")
    assert len(docs) == 1
    a = docs[0].annotations[0]
    assert docs[0].text[a.start: a.end] == "Polystyrene"
    assert a.labels == ("POLYMER",)


def test_registry_rejects_unknown_format():
    with pytest.raises(ValueError):
        get_adapter("nope")
    assert {"brat", "bioc", "conll", "matscholar_json", "jsonl_ner", "parquet"} <= set(ADAPTERS)