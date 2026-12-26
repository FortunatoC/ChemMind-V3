"""Shared test fixtures: fixture paths, tiny model config, example-row factory."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from chemmind.config import ModelConfig

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def tiny_model_cfg() -> ModelConfig:
    """Small dims for fast CPU tests (spec dims are covered separately)."""
    # l_max pinned to 8: the span-mask boundary tests use T=10 and need
    # l_max <= T (prod default is 12, covered by the integration suite).
    return ModelConfig(num_buckets=2000, d_w=32, d_c=24, d_h=64, len_emb_dim=8, l_max=8)


@pytest.fixture
def row_factory():
    """Factory for schema-valid processed example rows."""
    counter = itertools.count()

    def make(tokens: list[str], spans: list[tuple[int, int, list[str]]] | None = None,
             dataset: str = "d1", tier_weight: float = 1.0) -> dict:
        n = len(tokens)
        spans = spans or []
        return {
            "id": f"row-{next(counter)}",
            "dataset": dataset,
            "text": "".join(tokens),
            "char_offset": 0,
            "tokens": list(tokens),
            "token_starts": list(range(n)),
            "token_ends": list(range(1, n + 1)),
            "buckets": [[1, 2] for _ in tokens],
            "byte_ids": [[65] for _ in tokens],
            "span_starts": [s for s, _, _ in spans],
            "span_ends": [e for _, e, _ in spans],
            "span_labels": [lbls for _, _, lbls in spans],
            "tier_weight": tier_weight,
        }

    return make