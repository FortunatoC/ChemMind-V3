"""Unit tests: Weak-Bridge Promoter (V3.1+ / schema s7).

Covers the deterministic classifier (incl. the metal / -platin guard), the
train-only promotion invariant (val/test byte-identical, no input mutation),
the explicit-negative supervision of mutually exclusive classes, the
dataset_mask lift to all-four-active, and the before/after span-class counter.
"""

import pytest

from chemmind.ingestion.weak_bridge import (
    apply_weak_bridge,
    classify_span,
    count_span_classes,
)

pytestmark = pytest.mark.unit


def _row(dataset, split, surfaces, labels, ignored=None, mask=(0, 0, 0, 1)):
    return {
        "dataset": dataset,
        "split": split,
        "span_surfaces": list(surfaces),
        "span_labels": [list(l) for l in labels],
        "span_ignored": [list(l) for l in (ignored or [[] for _ in labels])],
        "dataset_mask": list(mask),
    }


# --- classifier -------------------------------------------------------------


@pytest.mark.parametrize(
    "surface",
    ["TiO2", "ZnO", "Fe3O4", "Al2O3", "SiO2", "Ca3(PO4)2", "MgO", "InGaAs"],
)
def test_classify_inorganic_formula(surface):
    assert classify_span(surface, "matscholar") == "inorganic"


@pytest.mark.parametrize("surface", ["Ti-6Al-4V", "Al-Mg", "Fe-Cr-Ni"])
def test_classify_alloy_inorganic(surface):
    assert classify_span(surface, "matscholar") == "inorganic"


@pytest.mark.parametrize(
    "surface",
    ["calcium phosphate", "zinc oxide", "titanium dioxide", "iron"],
)
def test_classify_inorganic_keyword_or_metal_name(surface):
    assert classify_span(surface, "matscholar") == "inorganic"


@pytest.mark.parametrize(
    "surface",
    ["hydroxyapatite", "graphene oxide", "cisplatin", "magnetite", "YSZ"],
)
def test_classify_curated_inorganic(surface):
    assert classify_span(surface, "matscholar") == "inorganic"


@pytest.mark.parametrize(
    "surface,dataset",
    [
        ("curcumin", "bc5cdr"),
        ("doxorubicin", "chemu"),
        ("collagen", "matscholar"),  # curated = dataset-independent
        ("gelatin", "matscholar"),
        ("genipin", "matscholar"),
        ("C6H12O6", "matscholar"),  # C-H formula = dataset-independent
        ("glucose", "chemu"),  # -ose suffix, organic source
        ("glucose", "bc5cdr"),
    ],
)
def test_classify_organic(surface, dataset):
    assert classify_span(surface, dataset) == "organic"


def test_organic_suffix_gated_to_organic_sources():
    # -ose is unambiguous organic, but suffix evidence only fires on chemu/bc5cdr.
    assert classify_span("glucose", "chemu") == "organic"
    assert classify_span("glucose", "matscholar") == "ambiguous"


@pytest.mark.parametrize(
    "surface,dataset",
    [
        ("PCL/gelatin", "matscholar"),  # composite, no single-substance evidence
        ("PEGDA", "matscholar"),  # acronym, no metal, no suffix
        ("NAC", "bc5cdr"),  # removed from curated -> ambiguous
        ("", "matscholar"),
        ("   ", "matscholar"),
    ],
)
def test_classify_ambiguous(surface, dataset):
    assert classify_span(surface, dataset) == "ambiguous"


def test_classify_contradiction_is_ambiguous():
    # "iron" (metal name) + "glucose" (-ose, bc5cdr) -> both rules fire -> safe.
    assert classify_span("iron glucose", "bc5cdr") == "ambiguous"


def test_curated_priority_over_contradicting_evidence():
    # cisplatin is curated inorganic; suffix/name noise must not flip it.
    assert classify_span("cisplatin", "bc5cdr") == "inorganic"


# --- promotion --------------------------------------------------------------


def test_val_test_rows_are_untouched():
    rows = [
        _row("matscholar", "val", ["TiO2"], [["CHEM_OR_MAT"]]),
        _row("matscholar", "test", ["curcumin"], [["CHEM_OR_MAT"]]),
        _row("bc5cdr", "val", ["doxorubicin"], [["CHEM_OR_MAT"]]),
    ]
    out, stats = apply_weak_bridge(rows)
    # identity: unchanged rows are returned as the very same object
    assert out[0] is rows[0]
    assert out[1] is rows[1]
    assert out[2] is rows[2]
    assert out[0]["span_labels"] == [["CHEM_OR_MAT"]]
    assert stats.get("wb_train_rows", 0) == 0


def test_non_weak_dataset_untouched():
    row = _row("polymerabstracts", "train", ["polystyrene"], [["CHEM_OR_MAT"]])
    out, _ = apply_weak_bridge([row])
    assert out[0] is row
    assert out[0]["span_labels"] == [["CHEM_OR_MAT"]]
    assert out[0]["dataset_mask"] == [0, 0, 0, 1]


def test_hard_negative_row_untouched():
    row = _row("matscholar", "train", ["device"], [[]])  # empty labels = hard negative
    out, _ = apply_weak_bridge([row])
    assert out[0] is row
    assert out[0]["span_labels"] == [[]]


def test_inorganic_promotion_train_only():
    row = _row("matscholar", "train", ["TiO2"], [["CHEM_OR_MAT"]])
    original_labels = [list(l) for l in row["span_labels"]]
    out, stats = apply_weak_bridge([row])
    new = out[0]
    assert new is not row  # copy, original not mutated
    assert row["span_labels"] == original_labels  # input untouched
    assert new["span_labels"] == [["CHEM_OR_MAT", "INORGANIC"]]
    # s7: ORGANIC/POLYMER are explicit 0-negatives, NOT ignored.
    assert new["span_ignored"][0] == []
    assert new["dataset_mask"] == [1, 1, 1, 1]  # all four classes active
    assert stats["wb_inorganic_promoted"] == 1
    assert stats["wb_chem_or_mat_spans"] == 1


def test_organic_promotion_train_only():
    row = _row("bc5cdr", "train", ["curcumin"], [["CHEM_OR_MAT"]])
    out, stats = apply_weak_bridge([row])
    new = out[0]
    assert new["span_labels"] == [["CHEM_OR_MAT", "ORGANIC"]]
    # s7: INORGANIC/POLYMER are explicit 0-negatives, NOT ignored (this is the
    # fix that stops INORGANIC firing on organic drugs like doxorubicin).
    assert new["span_ignored"][0] == []
    assert new["dataset_mask"] == [1, 1, 1, 1]
    assert stats["wb_organic_promoted"] == 1


def test_organic_promotion_supervises_exclusive_negatives():
    """s7 core fix: an ORGANIC-promoted span teaches INORGANIC=0 and POLYMER=0
    as supervised negatives (dataset_mask active, class NOT in span_ignored)."""
    row = _row("bc5cdr", "train", ["doxorubicin"], [["CHEM_OR_MAT"]])
    out, _ = apply_weak_bridge([row])
    new = out[0]
    assert new["dataset_mask"] == [1, 1, 1, 1]
    assert "INORGANIC" not in new["span_ignored"][0]
    assert "POLYMER" not in new["span_ignored"][0]
    assert "ORGANIC" in new["span_labels"][0]


def test_inorganic_promotion_supervises_exclusive_negatives():
    """s7 core fix: an INORGANIC-promoted span teaches ORGANIC=0 and POLYMER=0."""
    row = _row("matscholar", "train", ["Fe3O4"], [["CHEM_OR_MAT"]])
    out, _ = apply_weak_bridge([row])
    new = out[0]
    assert new["dataset_mask"] == [1, 1, 1, 1]
    assert "ORGANIC" not in new["span_ignored"][0]
    assert "POLYMER" not in new["span_ignored"][0]
    assert "INORGANIC" in new["span_labels"][0]


@pytest.mark.parametrize(
    "surface",
    ["cisplatin", "carboplatin", "oxaliplatin", "platinol", "satraplatin",
     "Fe3O4", "TiO2", "Ti-6Al-4V", "magnetite", "zinc oxide"],
)
def test_metal_bearing_surfaces_never_organic(surface):
    """Guard: metal / platinum compounds never classify ORGANIC, so the s7
    explicit INORGANIC=0-on-ORGANIC rule can never mark a metal as non-inorganic."""
    assert classify_span(surface, "bc5cdr") != "organic"
    assert classify_span(surface, "matscholar") != "organic"


def test_ambiguous_span_gets_ignored_not_promoted():
    row = _row("matscholar", "train", ["PCL/gelatin"], [["CHEM_OR_MAT"]])
    out, stats = apply_weak_bridge([row])
    new = out[0]
    assert new["span_labels"] == [["CHEM_OR_MAT"]]  # stays CHEM_OR_MAT only
    assert set(new["span_ignored"][0]) == {"ORGANIC", "INORGANIC"}
    assert new["dataset_mask"] == [1, 1, 1, 1]  # all four active; ORGANIC/INORGANIC ignored per-span
    assert stats["wb_ambiguous"] == 1


def test_no_positive_class_is_ignored():
    """Invariant: a class that is a positive target on a span is never ignored."""
    rows = [
        _row("matscholar", "train", ["TiO2", "curcumin", "PCL/gelatin"],
             [["CHEM_OR_MAT"], ["CHEM_OR_MAT"], ["CHEM_OR_MAT"]]),
    ]
    out, _ = apply_weak_bridge(rows)
    for labels, ignored in zip(out[0]["span_labels"], out[0]["span_ignored"]):
        assert not (set(labels) & set(ignored)), (labels, ignored)


def test_mask_lift_uses_or_semantics():
    """A row that already supervised POLYMER keeps it unmasked after the lift."""
    row = _row("matscholar", "train", ["TiO2"], [["CHEM_OR_MAT"]], mask=(0, 0, 1, 1))
    out, _ = apply_weak_bridge([row])
    assert out[0]["dataset_mask"] == [1, 1, 1, 1]  # OR, never newly masks POLYMER


# --- counter ----------------------------------------------------------------


def test_count_span_classes_per_split():
    rows = [
        {"split": "train", "span_labels": [["CHEM_OR_MAT"], ["ORGANIC"]]},
        {"split": "val", "span_labels": [["CHEM_OR_MAT"]]},
        {"split": "test", "span_labels": [[]]},  # hard negative: no label
    ]
    counts = count_span_classes(rows)
    assert counts["train"]["CHEM_OR_MAT"] == 1
    assert counts["train"]["ORGANIC"] == 1
    assert counts["val"]["CHEM_OR_MAT"] == 1
    assert "ORGANIC" not in counts["val"]
    assert counts.get("test", {}) == {}


# --- V3.2 / s8 expansion: -ite minerals, organic-acid roots, pharma stems ----


@pytest.mark.parametrize(
    "surface",
    ["maghemite", "aragonite", "dolomite", "zeolite", "kaolinite",
     "montmorillonite", "wollastonite", "bioglass", "spinel", "fluorapatite",
     "fluoroapatite", "tricalcium phosphate", "biphasic calcium phosphate"],
)
def test_classify_s8_inorganic_minerals(surface):
    # -ite mineral phases + multi-word ceramic phases: INORGANIC everywhere
    # (multi-word phases ride the curated set; the keyword rule is single-word).
    assert classify_span(surface, "matscholar") == "inorganic"
    assert classify_span(surface, "bc5cdr") == "inorganic"
    assert classify_span(surface, "chemu") == "inorganic"


@pytest.mark.parametrize(
    "surface",
    ["ethyl acetate", "methyl salicylate", "dimethyl phthalate",
     "ethyl butyrate", "methyl methacrylate", "ethyl oxalate",
     "methyl palmitate", "ethyl propionate"],
)
def test_classify_s8_organic_acid_roots(surface):
    # Organic-acid roots (exact word or longer ending) -> ORGANIC on the
    # organic sources only; the generic "-ate" ending stays excluded.
    assert classify_span(surface, "chemu") == "organic"
    assert classify_span(surface, "bc5cdr") == "organic"


@pytest.mark.parametrize(
    "surface",
    ["epirubicin", "erythromycin", "amoxicillin", "atorvastatin",
     "omeprazole", "diazepam", "propranolol", "amlodipine", "losartan",
     "captopril", "thiazole", "gluconolactone", "trimethoxysilane",
     "polydimethylsiloxane"],
)
def test_classify_s8_pharma_stems(surface):
    assert classify_span(surface, "bc5cdr") == "organic"
    assert classify_span(surface, "chemu") == "organic"


def test_roots_and_stems_do_not_fire_outside_organic_sources():
    # Suffix/root/stem evidence is gated to chemu/bc5cdr; elsewhere these
    # surfaces keep their prior verdict (no metal -> ambiguous, never organic).
    assert classify_span("ethyl acetate", "matscholar") == "ambiguous"
    assert classify_span("amoxicillin", "matscholar") == "ambiguous"


@pytest.mark.parametrize(
    "surface",
    ["glutaraldehyde", "resveratrol", "quercetin", "tannic acid",
     "ibuprofen", "dexamethasone", "vancomycin", "gentamicin",
     "tetracycline", "dopamine"],
)
def test_classify_s8_curated_bioactives(surface):
    # Curated bioactives are dataset-independent (whole-surface match).
    assert classify_span(surface, "matscholar") == "organic"
    assert classify_span(surface, "bc5cdr") == "organic"


@pytest.mark.parametrize(
    "surface",
    ["zinc stearate", "magnesium stearate", "calcium acetate",
     "calcium lactate", "sodium benzoate"],
)
def test_metal_salts_of_organic_acids_stay_safe(surface):
    # Metal guard wins: metal carboxylates are never promoted to ORGANIC
    # (ambiguous on organic sources, inorganic-only evidence elsewhere).
    assert classify_span(surface, "bc5cdr") == "ambiguous"
    assert classify_span(surface, "chemu") != "organic"


@pytest.mark.parametrize(
    "surface",
    ["copper sulfate", "sodium nitrate", "calcium carbonate",
     "potassium chloride", "molybdate"],
)
def test_inorganic_ate_salts_untouched(surface):
    # The generic "-ate" exclusion holds: inorganic -ate salts stay INORGANIC.
    assert classify_span(surface, "bc5cdr") == "inorganic"
    assert classify_span(surface, "matscholar") == "inorganic"


def test_mab_antibodies_never_promoted():
    # "-mab" is deliberately NOT a stem: monoclonals stay ambiguous.
    assert classify_span("rituximab", "bc5cdr") == "ambiguous"
    assert classify_span("infliximab", "chemu") != "organic"


def test_platin_guard_preserved_with_new_rules():
    assert classify_span("cisplatin", "bc5cdr") == "inorganic"
    assert classify_span("satraplatin", "chemu") != "organic"