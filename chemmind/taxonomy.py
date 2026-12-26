"""Target taxonomy and source-tier weights (spec §2).

Any non-empty subset of :data:`CLASSES` is a valid multi-label set
(composites like ``ORGANIC + INORGANIC`` are explicitly allowed).
"""

from __future__ import annotations

from collections.abc import Iterable

CLASSES: tuple[str, ...] = ("ORGANIC", "INORGANIC", "POLYMER", "CHEM_OR_MAT")
CLASS_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES: int = len(CLASSES)

# Source-tier loss weights (spec §2, retuned for V3.1 / schema s5). Higher =
# cleaner supervision. polymerabstracts (curated polymer NER) stays Tier 1;
# bc5cdr raised 0.25 -> 0.4 to recover organic drugs (curcumin, doxorubicin,
# cisplatin) for ORGANIC recall; matscholar trimmed 1.0 -> 0.7 to rebalance.
SOURCE_TIER_WEIGHTS: dict[str, float] = {
    "polymerabstracts": 1.0,
    "matscholar": 0.7,
    "sofc-exp": 0.6,
    "chemu": 0.5,
    "bc5cdr": 0.4,
    # V3.4 NLM-Chem drug/chemical NER (CC0, gold-annotated): lowered 0.4 -> 0.2
    # after the first s12 run showed its large CHEM_OR_MAT-only volume driving
    # CHEM_OR_MAT over-prediction and dropping original5 holdout below baseline.
    # The empty-train-row cap in build_s12.py further contains negative flooding.
    "nlm-chem": 0.2,
    # V3.2 biomaterials mini-corpus: curated-dictionary supervision on clean
    # sentences, no weak-bridge noise -> mid tier (spec: source_tier_weight 0.5).
    "biomaterials": 0.5,
    # V3.5 polydb-organic: silver ORGANIC supervision mined from PolyDB-SFT-Open
    # (CC-BY-4.0) polymer components. Silver < gold.
    # V3.6: trimmed 0.4 -> 0.3 — its large ORGANIC-only silver volume was
    # dragging the shared backbone's ORGANIC channel off biomaterials (V3.5
    # biomaterials ORGANIC strict 0.947 -> 0.904). Pair the lower tier with
    # ``--oversample biomaterials=2`` at train time to recover the gap.
    "polydb-organic": 0.3,
}
DEFAULT_TIER_WEIGHT: float = 0.2  # unknown sources (DBs / gazetteers)

# Per-class supervision mask (1 = supervise, 0 = ignore) per dataset: a dataset
# only teaches the classes it annotates; masked classes get no gradient from its
# rows (avoids false-negative supervision, e.g. ORGANIC on materials-only data).
DATASET_MASKS: dict[str, tuple[int, int, int, int]] = {
    "polymerabstracts": (1, 1, 1, 1),  # ORGANIC/INORGANIC/POLYMER + CHEM_OR_MAT (MONOMER)
    "matscholar": (0, 0, 0, 1),        # materials only -> CHEM_OR_MAT
    "chemu": (0, 0, 0, 1),             # reaction chemistry -> CHEM_OR_MAT
    "bc5cdr": (0, 0, 0, 1),            # chemicals only -> CHEM_OR_MAT
    "sofc-exp": (0, 0, 0, 1),          # SOFC materials -> CHEM_OR_MAT (weak-bridge
                                       # promoter may lift ORGANIC/INORGANIC on train)
    "nlm-chem": (0, 0, 0, 1),          # NLM-Chem drug/chemical NER (CC0) -> CHEM_OR_MAT;
                                       # weak-bridge intentionally NOT enabled (its
                                       # inorganic-keyword rule misfires on this vocab)
    # biomaterials rows mix biopolymer / bioceramic / bioactive spans, so all
    # four classes are supervised per row; per-span labels + span_ignored decide
    # the direction (biopolymer spans ignore ORGANIC to stay consistent with the
    # weak-bridge curation of collagen/gelatin/chitosan/cellulose).
    "biomaterials": (1, 1, 1, 1),
    # V3.5 polydb-organic: ORGANIC-only silver supervision (mined organic
    # polymer components); no gradient for INORGANIC/POLYMER/CHEM_OR_MAT.
    "polydb-organic": (1, 0, 0, 0),
}
DEFAULT_DATASET_MASK: tuple[int, int, int, int] = (1, 1, 1, 1)

# V3.5 — datasets whose ORGANIC is handled by the dedicated PolyabsAdapter head
# (a zero-init residual on the shared backbone). For these rows the general
# classifier's ORGANIC channel is detached during training so general-ORGANIC
# (bc5cdr/biomaterials/chemu) and polyabs-ORGANIC never compete for weights.
POLYABS_DATASETS: frozenset[str] = frozenset({"polymerabstracts", "polydb-organic"})

# V3.5 — datasets excluded from the mentionness BCE loss. polydb-organic rows
# carry ORGANIC-only spans; their non-ORGANIC tokens (monomers/matrices present
# in the same PolyDB sentences) would otherwise be trained as mention=0
# negatives and bias the MentionnessHead toward "no entity".
MENTION_EXCLUDED_DATASETS: frozenset[str] = frozenset({"polydb-organic"})


def is_polyabs_dataset(dataset: str) -> bool:
    """True for datasets routed through the PolyabsAdapter ORGANIC head."""
    return dataset.strip().lower() in POLYABS_DATASETS


def mention_excluded(dataset: str) -> bool:
    """True for datasets skipped by the mentionness BCE loss."""
    return dataset.strip().lower() in MENTION_EXCLUDED_DATASETS


def dataset_mask(dataset: str) -> tuple[int, int, int, int]:
    """Per-class supervision mask for a dataset name (case-insensitive)."""
    return DATASET_MASKS.get(dataset.strip().lower(), DEFAULT_DATASET_MASK)


def tier_weight(dataset: str) -> float:
    """Source-tier loss weight for a dataset name (case-insensitive)."""
    return SOURCE_TIER_WEIGHTS.get(dataset.strip().lower(), DEFAULT_TIER_WEIGHT)


def label_to_indices(labels: Iterable[str]) -> list[int]:
    """Map label strings to class indices; raises on unknown labels."""
    out: list[int] = []
    for label in labels:
        key = label.strip().upper()
        if key not in CLASS_TO_INDEX:
            raise ValueError(f"unknown class label: {label!r}")
        idx = CLASS_TO_INDEX[key]
        if idx not in out:
            out.append(idx)
    return sorted(out)


def indices_to_labels(indices: Iterable[int]) -> tuple[str, ...]:
    return tuple(CLASSES[i] for i in sorted(set(indices)))