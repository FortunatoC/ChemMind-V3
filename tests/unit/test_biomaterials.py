"""Unit tests: token-direct biomaterials adapter (V3.2 / schema s9).

Covers: token-stream dictionary matching (single-word, multi-word, hyphen-
joined ``PLA-``/``PEG``, single-token composites, term-prefix ``Curcumin-
loaded``), exact token indices, per-category labels/ignored, V3.1.0
protection spans (all-class ignored, score threshold, dictionary/stopword
exclusion), deterministic hash split, control-sentence exclusion, T<=256
filter, dedup, row schema fields, s9 balanced per-term sampling.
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


# --- s9: term-prefix matching -------------------------------------------------


def test_match_term_prefix_single_token():
    # "Curcumin-loaded" is ONE token with a non-term suffix: the term head
    # still supervises (the s8 control sentence 5 matched nothing).
    tokens = tokenize("Curcumin-loaded beads were prepared.")
    assert _match_terms(tokens) == [(0, 1, "curcumin")]


def test_match_term_prefix_non_term_head_unmatched():
    # "sodium" alone is not a term (only "sodium alginate"): no match.
    tokens = tokenize("Sodium-chloride solutions were prepared.")
    assert _match_terms(tokens) == []


# --- s9: balanced per-term sampling -------------------------------------------


def _count_surfaces(rows, surface):
    return sum(1 for r in rows for s in r["span_surfaces"] if s.lower() == surface)


def test_balanced_per_term_budget_caps_common_takes_rare():
    texts = [f"Curcumin assay number {i} was run." for i in range(3)] + \
            [f"Collagen scaffold number {i} was tested." for i in range(30)]
    rows = build_biomaterials_rows(
        texts, _no_predictions, per_term_budget=5, max_sentences=100
    )
    # rare term: pool (3) < budget -> all taken; common term: capped at budget
    assert _count_surfaces(rows, "curcumin") == 3
    assert _count_surfaces(rows, "collagen") == 5


def test_balanced_global_cap():
    texts = [f"Collagen sentence number {i}." for i in range(50)]
    rows = build_biomaterials_rows(
        texts, _no_predictions, per_term_budget=10, max_sentences=7
    )
    assert len(rows) == 7


def test_legacy_mode_is_source_order():
    texts = [f"Curcumin rare {i}." for i in range(3)] + \
            [f"Collagen common {i}." for i in range(10)]
    rows = build_biomaterials_rows(texts, _no_predictions, max_sentences=4)
    assert len(rows) == 4
    # source order: the 3 curcumin sentences first, then the first collagen
    surfaces = [s.lower() for r in rows for s in r["span_surfaces"]]
    assert surfaces.count("curcumin") == 3
    assert surfaces.count("collagen") == 1


def test_balanced_composite_counts_toward_components():
    texts = [
        "collagen-hydroxyapatite scaffolds formed.",   # composite: both terms
        "Hydroxyapatite ceramics were sintered.",      # hydroxyapatite only
        "Collagen films were cast.",                   # collagen only
    ]
    rows = build_biomaterials_rows(
        texts, _no_predictions, per_term_budget=1, max_sentences=10
    )
    # collagen pool: [composite, films]; hydroxyapatite pool: [composite,
    # ceramics]. Term-major (collagen first): composite selected for collagen;
    # hydroxyapatite then takes ceramics (composite already chosen); the
    # collagen budget is spent, so films stay out.
    surfaces = sorted(s.lower() for r in rows for s in r["span_surfaces"])
    assert len(rows) == 2
    assert surfaces == ["collagen-hydroxyapatite", "hydroxyapatite"]


def test_balanced_sentence_selected_once_across_terms():
    texts = ["Collagen and hydroxyapatite scaffolds.", "Gelatin gels formed.", "PCL fibers."]
    rows = build_biomaterials_rows(
        texts, _no_predictions, per_term_budget=5, max_sentences=10
    )
    # sentence 1 pools under two terms but yields a single row
    assert len(rows) == 3
    assert len({r["id"] for r in rows}) == 3


def test_balanced_stats_record_pools_and_selection():
    stats: dict = {}
    texts = [f"Curcumin assay {i}." for i in range(3)] + \
            [f"Collagen scaffold {i}." for i in range(10)]
    build_biomaterials_rows(
        texts, _no_predictions, per_term_budget=5, stats_out=stats
    )
    assert stats["per_term_pool"]["curcumin"] == 3
    assert stats["per_term_pool"]["collagen"] == 10
    assert stats["per_term_selected"]["curcumin"] == 3
    assert stats["per_term_selected"]["collagen"] == 5


# --- s10: V3.3 interventions (task 2a / 3a / 3c) ------------------------------


def test_all_polymer_terms_ignore_organic():
    # Task 2a: every biopolymer term (positive labels {CHEM_OR_MAT, POLYMER})
    # must IGNORE ORGANIC — the weak-bridge curates collagen/gelatin/chitosan/
    # cellulose as ORGANIC on other datasets, so ORGANIC=0 here would
    # contradict that supervision.
    from chemmind.ingestion.biomaterials import BIOMATERIALS_TERMS
    polymer_terms = [t for t, (labels, _ig) in BIOMATERIALS_TERMS.items()
                     if set(labels) == {"CHEM_OR_MAT", "POLYMER"}]
    assert polymer_terms, "no biopolymer terms found"
    for term in polymer_terms:
        _labels, ignored = BIOMATERIALS_TERMS[term]
        assert "ORGANIC" in ignored, f"{term} does not ignore ORGANIC"


def test_subspan_term_component_ignored():
    # Task 3a: "alginate" (L=1) inside the multi-word "sodium alginate" is
    # emitted as an explicit hard-negative span carrying the parent's positive
    # labels in span_ignored -> collate zeroes POLYMER/CHEM_OR_MAT gradient
    # (no contradictory negatives against standalone "alginate" positives).
    rows = build_biomaterials_rows(
        ["Sodium alginate beads were formed."], _no_predictions
    )
    row = rows[0]
    parent = row["span_surfaces"].index("Sodium alginate")
    assert row["span_labels"][parent] == ["CHEM_OR_MAT", "POLYMER"]
    sub = [j for j in range(len(row["span_starts"]))
           if row["span_surfaces"][j].lower().strip("-") == "alginate"
           and row["span_ends"][j] - row["span_starts"][j] == 1]
    assert sub, "no alginate sub-span emitted"
    j = sub[0]
    assert row["span_labels"][j] == []
    assert row["span_ignored"][j] == ["CHEM_OR_MAT", "POLYMER"]


# --- s11: dictionary expansion + protection / gradient verification ----------


def test_s11_new_dictionary_terms_are_clean_positives():
    # s11: GO/MWCNT/carbon-nanotube -> _CERAMIC {CHEM_OR_MAT, INORGANIC};
    # PDA/PVA/PLA -> _POLYMER {CHEM_OR_MAT, POLYMER} + ORGANIC ignored;
    # DOX/bioactives -> _BIOACTIVE {CHEM_OR_MAT, ORGANIC}. All are clean
    # positives (not protection spans, no ignored class on the positive side).
    text = ("The go and mwcnts and carbon nanotubes and pda and "
            "polyvinyl alcohol and polylactic acid and dox and paclitaxel "
            "and metformin samples were analyzed.")
    rows = build_biomaterials_rows([text], _no_predictions)
    row = rows[0]
    surfs = {s.lower(): j for j, s in enumerate(row["span_surfaces"])}
    for term in ("go", "mwcnts", "carbon nanotubes"):
        assert term in surfs, f"{term} not matched"
        j = surfs[term]
        assert set(row["span_labels"][j]) == {"CHEM_OR_MAT", "INORGANIC"}, term
        assert row["span_ignored"][j] == [], term
    for term in ("pda", "polyvinyl alcohol", "polylactic acid"):
        assert term in surfs, f"{term} not matched"
        j = surfs[term]
        assert set(row["span_labels"][j]) == {"CHEM_OR_MAT", "POLYMER"}, term
        assert row["span_ignored"][j] == ["ORGANIC"], term
    for term in ("dox", "paclitaxel", "metformin"):
        assert term in surfs, f"{term} not matched"
        j = surfs[term]
        assert set(row["span_labels"][j]) == {"CHEM_OR_MAT", "ORGANIC"}, term
        assert row["span_ignored"][j] == [], term


def test_s11_protection_unchanged_after_dictionary_additions():
    # s11: expanding the dictionary must NOT regress the V3.1.0 false-negative
    # protection. A prediction that is STILL out of the dictionary (score >=
    # 0.45) keeps span_ignored on ALL four classes; a NEW dictionary term is a
    # clean positive, not a protection span.
    text = "The go and penicillin samples were analyzed."
    tokens = tokenize(text)
    pen = next(t for t in tokens if t.text == "penicillin")
    fake = lambda t: [_pred("penicillin", pen.start, pen.end, score=0.6)]
    rows = build_biomaterials_rows([text], fake)
    row = rows[0]
    j = row["span_surfaces"].index("penicillin")
    assert row["span_labels"][j] == []
    assert row["span_ignored"][j] == sorted(ALL_CLASSES)
    k = row["span_surfaces"].index("go")
    assert set(row["span_labels"][k]) == {"CHEM_OR_MAT", "INORGANIC"}
    assert row["span_ignored"][k] == []


def test_alginate_subspan_zero_gradient_end_to_end():
    # s11 (task 3a): the "alginate" sub-span inside "sodium alginate" is a hard
    # negative carrying the parent's POLYMER/CHEM_OR_MAT in span_ignored.
    # End-to-end: after collate those (span, class) cells get
    # span_class_ignore=True and masked_focal_loss gives them EXACTLY zero
    # gradient (no contradictory negative against standalone "alginate"
    # positives).
    import torch

    from chemmind.taxonomy import CLASS_TO_INDEX
    from chemmind.training.data import collate_fn
    from chemmind.training.losses import masked_focal_loss

    rows = build_biomaterials_rows(
        ["Sodium alginate beads formed."], _no_predictions
    )
    row = rows[0]
    sub = [j for j in range(len(row["span_starts"]))
           if row["span_surfaces"][j].lower().strip("-") == "alginate"
           and row["span_ends"][j] - row["span_starts"][j] == 1]
    assert sub, "no alginate sub-span emitted"
    j = sub[0]
    assert row["span_labels"][j] == []
    assert row["span_ignored"][j] == ["CHEM_OR_MAT", "POLYMER"]

    l_max = max(row["span_ends"][k] - row["span_starts"][k]
                for k in range(len(row["span_starts"])))
    max_bytes = max(len(bb) for bb in row["byte_ids"])
    batch = collate_fn([row], l_max=l_max, max_bytes=max_bytes,
                       dataset_ids={"biomaterials": 0}, num_dataset_biases=4)
    sci = batch["span_class_ignore"]  # (1, T * l_max, C)
    T = len(row["tokens"])
    assert batch["span_targets"].shape[1] == T * l_max
    ts = row["span_starts"][j]
    idx = ts * l_max + (row["span_ends"][j] - ts - 1)
    poly, chem = CLASS_TO_INDEX["POLYMER"], CLASS_TO_INDEX["CHEM_OR_MAT"]
    assert bool(sci[0, idx, poly])
    assert bool(sci[0, idx, chem])

    C = len(CLASS_TO_INDEX)
    logits = torch.zeros(1, batch["span_targets"].shape[1], C,
                         requires_grad=True)
    loss = masked_focal_loss(logits, batch["span_targets"], batch["span_valid"],
                             span_class_ignore=sci)
    loss.backward()
    # ignored (span, class) cells contribute exactly zero gradient ...
    assert logits.grad[0, idx, poly].item() == 0.0
    assert logits.grad[0, idx, chem].item() == 0.0
    # ... while the rest of the batch still trains (parent span is positive).
    assert logits.grad.abs().sum().item() > 0.0


def test_single_token_match_has_no_subspan():
    # Task 3a: single-token matches (te - ts == 1) get no sub-span.
    rows = build_biomaterials_rows(["Collagen scaffolds formed."], _no_predictions)
    assert rows[0]["span_surfaces"] == ["Collagen"]


def test_token_offsets_consistent_and_nonneg():
    # Task 3c: token_starts/token_ends index into the stored normalized text
    # (" ".join(tokens)) and are always >= 0 (the pre-s10 code double-subtracted
    # the sentence offset, yielding negatives).
    text = ("Collagen and sodium alginate scaffolds were crosslinked "
            "with genipin in PBS.")
    rows = build_biomaterials_rows([text], _no_predictions)
    row = rows[0]
    assert row["text"] == " ".join(row["tokens"])
    for s, e, tok in zip(row["token_starts"], row["token_ends"], row["tokens"]):
        assert s >= 0 and e >= 0
        assert row["text"][s:e] == tok