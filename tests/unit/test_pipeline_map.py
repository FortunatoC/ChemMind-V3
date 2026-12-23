"""Unit tests: _map_annotations MONOMER -> ORGANIC-ignore stamping (s4_ B2).

polymerabstracts MONOMER spans are organic molecules annotated as CHEM_OR_MAT;
supervising ORGANIC=0 on them is a contradictory negative gradient, so the
pipeline stamps ORGANIC into the span's ignored-class list.
"""

import pytest

from chemmind.ingestion.pipeline import _map_annotations

pytestmark = pytest.mark.unit

_TEXT = "Polystyrene chains form."


def _run(annotations, label_map, dataset="polymerabstracts"):
    stats: dict = {}
    out, _conflicts = _map_annotations(
        _TEXT, annotations, label_map, 0, len(_TEXT), stats, dataset
    )
    return out


def test_monster_span_ignores_organic():
    out = _run([{"start": 0, "end": 11, "labels": ["MONOMER"]}],
               {"MONOMER": ("CHEM_OR_MAT",)})
    assert len(out) == 1
    cs, ce, classes, ignored = out[0]
    assert (cs, ce) == (0, 11)
    assert classes == ("CHEM_OR_MAT",)
    assert ignored == ("ORGANIC",)


def test_non_monster_span_has_no_organic_ignore():
    out = _run([{"start": 0, "end": 11, "labels": ["POLYMER"]}],
               {"POLYMER": ("POLYMER",)})
    cs, ce, classes, ignored = out[0]
    assert classes == ("POLYMER",)
    assert ignored == ()


def test_monster_with_organic_positive_is_not_ignored():
    # If ORGANIC is also a positive label for the span, it must NOT be ignored.
    out = _run([{"start": 0, "end": 11, "labels": ["MONOMER", "ORGANIC"]}],
               {"MONOMER": ("CHEM_OR_MAT",), "ORGANIC": ("ORGANIC",)})
    cs, ce, classes, ignored = out[0]
    assert classes == ("CHEM_OR_MAT", "ORGANIC")
    assert ignored == ()