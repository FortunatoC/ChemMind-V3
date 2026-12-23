"""Target taxonomy and source-tier weights (spec §2).

Any non-empty subset of :data:`CLASSES` is a valid multi-label set
(composites like ``ORGANIC + INORGANIC`` are explicitly allowed).
"""

from __future__ import annotations

from collections.abc import Iterable

CLASSES: tuple[str, ...] = ("ORGANIC", "INORGANIC", "POLYMER", "CHEM_OR_MAT")
CLASS_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES: int = len(CLASSES)

# Tier hierarchy (spec §2): Tier 1 = 1.0, Tier 2 = 0.5, Tier 3 = 0.2-0.3.
TIER1_DATASETS: tuple[str, ...] = ("polymerabstracts", "matscholar")
TIER2_DATASETS: tuple[str, ...] = ("chemu",)
TIER3_DATASETS: tuple[str, ...] = ("bc5cdr",)

SOURCE_TIER_WEIGHTS: dict[str, float] = {
    **{n: 1.0 for n in TIER1_DATASETS},
    **{n: 0.5 for n in TIER2_DATASETS},
    **{n: 0.25 for n in TIER3_DATASETS},
}
DEFAULT_TIER_WEIGHT: float = 0.2  # unknown sources (DBs / gazetteers) -> Tier 3

# Per-class supervision mask (1 = supervise, 0 = ignore) per dataset: a dataset
# only teaches the classes it annotates; masked classes get no gradient from its
# rows (avoids false-negative supervision, e.g. ORGANIC on materials-only data).
DATASET_MASKS: dict[str, tuple[int, int, int, int]] = {
    "polymerabstracts": (1, 1, 1, 1),  # ORGANIC/INORGANIC/POLYMER + CHEM_OR_MAT (MONOMER)
    "matscholar": (0, 0, 0, 1),        # materials only -> CHEM_OR_MAT
    "chemu": (0, 0, 0, 1),             # reaction chemistry -> CHEM_OR_MAT
    "bc5cdr": (0, 0, 0, 1),            # chemicals only -> CHEM_OR_MAT
}
DEFAULT_DATASET_MASK: tuple[int, int, int, int] = (1, 1, 1, 1)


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