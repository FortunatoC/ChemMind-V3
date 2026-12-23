"""Experience replay ring buffer (spec §3: 70% new + 30% history).

History rows persist as a parquet shard; sampling is seeded for determinism.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from chemmind.ingestion.pipeline import EXAMPLE_SCHEMA


class ExperienceReplayBuffer:
    def __init__(self, path: str | Path, capacity: int = 50_000):
        self.path = Path(path)
        self.capacity = capacity
        self.rows: list[dict] = []
        if self.path.exists():
            self.rows = pq.read_table(self.path).to_pylist()

    def add_rows(self, rows: Sequence[dict]) -> None:
        self.rows.extend(rows)
        if len(self.rows) > self.capacity:
            self.rows = self.rows[-self.capacity :]

    def sample(self, n: int, rng: np.random.Generator) -> list[dict]:
        if not self.rows or n <= 0:
            return []
        idx = rng.integers(0, len(self.rows), size=n)
        return [self.rows[int(i)] for i in idx]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        batch = pa.RecordBatch.from_pylist(self.rows, schema=EXAMPLE_SCHEMA)
        table = pa.Table.from_batches([batch], schema=EXAMPLE_SCHEMA)
        tmp = self.path.with_name(self.path.name + f".tmp{os.getpid()}")
        pq.write_table(table, tmp)
        os.replace(tmp, self.path)

    def __len__(self) -> int:
        return len(self.rows)


def build_replay_rows(
    new_rows: Sequence[dict],
    buffer: ExperienceReplayBuffer,
    ratio: float = 0.3,
    seed: int = 42,
) -> list[dict]:
    """Mix new data with history so history occupies ``ratio`` of the mixture
    (70/30 by default). Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    if ratio <= 0 or len(new_rows) == 0:
        return list(new_rows)
    n_history = int(round(len(new_rows) * ratio / (1.0 - ratio)))
    history = buffer.sample(n_history, rng)
    return list(new_rows) + history