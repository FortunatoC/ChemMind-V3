"""Unit tests: source adapters against the committed fixtures."""

from pathlib import Path

import pytest

from chemmind.ingestion.adapters import (
    ADAPTERS,
    get_adapter,
    parse_brat_dir,
    parse_bioc_file,
    parse_conll_file,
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
    assert {"brat", "bioc", "conll", "matscholar_json", "parquet"} <= set(ADAPTERS)