"""Training data: example store, collate, deterministic split, DataLoader factory.

DataLoader settings per spec §2: ``num_workers=min(8, cpu//2)``,
``multiprocessing_context="spawn"``, ``persistent_workers=True``,
``pin_memory=True`` (when CUDA), ``prefetch_factor=2``, and
``torch.set_num_threads(1)`` inside each worker.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from chemmind.config import ModelConfig, TrainConfig
from chemmind.ingestion.pipeline import load_examples
from chemmind.taxonomy import (
    CLASS_TO_INDEX,
    NUM_CLASSES,
    is_polyabs_dataset,
    mention_excluded,
)


class ExampleStore(Dataset):
    """In-memory row store over processed parquet examples."""

    def __init__(self, rows: Sequence[dict]):
        self.rows = list(rows)

    @classmethod
    def from_snapshot(cls, snapshot_dir: str | Path) -> "ExampleStore":
        return cls(load_examples(snapshot_dir))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


def split_rows(
    rows: Sequence[dict], val_ratio: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """Deterministic train/val split (seeded permutation)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    n_val = int(round(len(rows) * val_ratio))
    val_idx = set(order[:n_val].tolist())
    train = [row for i, row in enumerate(rows) if i not in val_idx]
    val = [row for i, row in enumerate(rows) if i in val_idx]
    return train, val


def split_by_column(
    rows: Sequence[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split by the ingestion-stamped ``split`` column (document-level hash
    split) into (train, val, test). Rows without the column default to train
    (pre-v2 snapshots); the held-out ``test`` split is returned separately and
    must never be trained on or calibrated against."""
    train = [row for row in rows if row.get("split") not in ("val", "test")]
    val = [row for row in rows if row.get("split") == "val"]
    test = [row for row in rows if row.get("split") == "test"]
    return train, val, test


def split_for_training(
    rows: Sequence[dict], val_ratio: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """val_ratio > 0: seeded random split (explicit override);
    val_ratio == 0: ingestion-stamped ``split`` column (default).
    Held-out ``test`` rows are excluded from both returned splits in either
    mode (retrieve the test split via :func:`split_by_column`)."""
    if val_ratio > 0:
        pool = [row for row in rows if row.get("split") != "test"]
        return split_rows(pool, val_ratio, seed)
    train, val, _test = split_by_column(rows)
    return train, val


def oversample_rows(rows: Sequence[dict], factors: dict[str, int]) -> list[dict]:
    """Repeat each row of datasets in ``factors`` (dataset -> integer
    multiplier, e.g. ``{"polymerabstracts": 3}``) ``multiplier`` times. Apply
    to the TRAIN split only (never val/test) to stabilise rare-class gradients.
    """
    out: list[dict] = []
    for row in rows:
        out.append(row)
        for _ in range(factors.get(row.get("dataset", ""), 1) - 1):
            out.append(row)
    return out


def build_dataset_ids(rows: Sequence[dict], extra: Sequence[str] = ()) -> dict[str, int]:
    """Stable name -> bias-table index map (sorted; extra names appended)."""
    names = sorted({row["dataset"] for row in rows} | set(extra))
    return {name: i for i, name in enumerate(names)}


def _gold_triples(row: dict) -> frozenset[tuple[int, int, str]]:
    triples: set[tuple[int, int, str]] = set()
    for ts, te, labels in zip(row["span_starts"], row["span_ends"], row["span_labels"]):
        for label in labels:
            triples.add((int(ts), int(te), label))
    return frozenset(triples)


def _span_overlap_mask(covered: torch.Tensor, l_max: int) -> torch.Tensor:
    """(b, T) token coverage -> (b, T*l_max) bool.

    A candidate span (start, length) is True iff its token range
    [start, start+length) intersects a covered token. Vectorized with
    per-length prefix sums (no Python loop over individual spans).
    """
    b, t = covered.shape
    out = torch.zeros((b, t * l_max), dtype=torch.bool)
    # Exclusive prefix sum: P[:, 0] = 0, P[:, i] = sum(covered[:, :i]), so the
    # window sum over [start, start+length) is P[:, start+length] - P[:, start].
    P = torch.zeros((b, t + 1), dtype=torch.long)
    P[:, 1:] = covered.long().cumsum(dim=1)
    for length in range(1, l_max + 1):
        n_start = t - length + 1
        if n_start <= 0:
            continue
        win = P[:, length : length + n_start] - P[:, :n_start]  # (b, n_start)
        out[:, torch.arange(n_start) * l_max + (length - 1)] = win > 0
    return out


def collate_fn(
    rows: Sequence[dict],
    l_max: int,
    max_bytes: int,
    dataset_ids: dict[str, int],
    num_dataset_biases: int,
) -> dict:
    """Pad a batch to its longest sequence and build span/mention targets.

    Span geometry mirrors the model: ``idx = start * l_max + (length - 1)``,
    valid iff ``start + length - 1 < seq_len``. Gold spans longer than ``l_max``
    cannot be represented by bounded spans: their tokens are excluded from the
    mention loss (``mention_mask``), and candidate spans overlapping them are
    dropped from the span loss (``span_ignore``) so fragments are never trained
    as false negatives.
    """
    b = len(rows)
    t = max(len(row["tokens"]) for row in rows)
    s_max = max((len(bk) for row in rows for bk in row["buckets"]), default=1)

    buckets = torch.zeros((b, t, s_max), dtype=torch.long)
    byte_ids = torch.zeros((b, t, max_bytes), dtype=torch.long)
    seq_len = torch.zeros(b, dtype=torch.long)
    span_targets = torch.zeros((b, t * l_max, NUM_CLASSES), dtype=torch.float32)
    span_class_ignore = torch.zeros((b, t * l_max, NUM_CLASSES), dtype=torch.bool)
    span_valid = torch.zeros((b, t * l_max), dtype=torch.bool)
    mention_targets = torch.zeros((b, t), dtype=torch.float32)
    token_mask = torch.zeros((b, t), dtype=torch.bool)
    long_covered = torch.zeros((b, t), dtype=torch.bool)  # under a gold span with L > l_max
    short_covered = torch.zeros((b, t), dtype=torch.bool)  # under a representable gold span
    weights = torch.zeros(b, dtype=torch.float32)
    class_mask = torch.zeros(b, NUM_CLASSES, dtype=torch.float32)
    dataset_id = torch.zeros(b, dtype=torch.long)
    polyabs_mask = torch.zeros(b, dtype=torch.bool)  # V3.5: adapter-routed rows
    mention_excl = torch.zeros(b, dtype=torch.bool)  # V3.5: mention-loss exclusion
    gold_triples: list[frozenset] = []

    for i, row in enumerate(rows):
        n = len(row["tokens"])
        seq_len[i] = n
        token_mask[i, :n] = True
        for j, bk in enumerate(row["buckets"]):
            buckets[i, j, : len(bk)] = torch.tensor(bk, dtype=torch.long)
        for j, bb in enumerate(row["byte_ids"]):
            byte_ids[i, j, : len(bb)] = torch.tensor(bb, dtype=torch.long)
        weights[i] = float(row["tier_weight"])
        dataset_id[i] = dataset_ids.get(row["dataset"], num_dataset_biases)
        polyabs_mask[i] = is_polyabs_dataset(row["dataset"])
        mention_excl[i] = mention_excluded(row["dataset"])
        dm = row.get("dataset_mask")
        if dm is not None and len(dm) == NUM_CLASSES:
            class_mask[i] = torch.as_tensor(dm, dtype=torch.float32)
        else:
            class_mask[i] = 1.0  # pre-v2 rows: supervise all classes

        span_ignored = row.get("span_ignored")  # list[list[str]] parallel to spans
        for j, (ts, te, labels) in enumerate(
            zip(row["span_starts"], row["span_ends"], row["span_labels"])
        ):
            ts, te = int(ts), int(te)
            ign = (
                span_ignored[j]
                if span_ignored is not None and j < len(span_ignored)
                else []
            )
            if not labels:
                # Explicit hard negative: zero targets, never a mention. Its
                # span_ignored STILL applies (V3.2): biomaterials rows carry
                # V3.1.0-predicted non-dictionary spans with ALL classes ignored
                # -> zero gradient, no false-negative supervision on them.
                length = te - ts
                if 0 < length <= l_max:
                    idx = ts * l_max + (length - 1)
                    for ign_cls in ign:
                        ci = CLASS_TO_INDEX.get(ign_cls)
                        if ci is not None:
                            span_class_ignore[i, idx, ci] = True
                continue
            length = te - ts
            if length > l_max:
                # Unrepresentable long span (e.g. ChEMU IUPAC macrocycle): do not
                # supervise its tokens as mentions; overlapping span candidates are
                # masked below so fragments are not trained as false negatives.
                long_covered[i, ts:te] = True
                continue
            mention_targets[i, ts:te] = 1.0
            short_covered[i, ts:te] = True
            idx = ts * l_max + (length - 1)
            for label in labels:
                span_targets[i, idx, CLASS_TO_INDEX[label]] = 1.0
            for ign_cls in ign:
                ci = CLASS_TO_INDEX.get(ign_cls)
                if ci is not None:
                    span_class_ignore[i, idx, ci] = True

        for t_idx in range(n):
            for l_idx in range(l_max):
                if t_idx + l_idx < n:  # t + (l_idx+1) - 1 < n
                    span_valid[i, t_idx * l_max + l_idx] = True
        gold_triples.append(_gold_triples(row))

    # Tokens whose only coverage is an unrepresentable long span: excluded from
    # mention supervision. Tokens also under a representable short span keep
    # their valid mention positive.
    protected = long_covered & ~short_covered
    # V3.5: mention-excluded datasets (polydb-organic) drop out of the mentionness
    # BCE entirely — their non-ORGANIC tokens (monomers/matrices in the same
    # PolyDB sentences) must not be trained as mention=0 negatives.
    mention_mask = token_mask & ~protected & ~mention_excl.unsqueeze(1)
    # Candidate spans overlapping long-covered tokens that are not themselves
    # gold spans are fragments -> ignore (would otherwise be false negatives).
    has_pos = span_targets.sum(dim=-1) > 0
    span_ignore = _span_overlap_mask(long_covered, l_max) & ~has_pos

    return {
        "buckets": buckets,
        "byte_ids": byte_ids,
        "seq_len": seq_len,
        "span_targets": span_targets,
        "span_valid": span_valid,
        "mention_targets": mention_targets,
        "token_mask": token_mask,
        "mention_mask": mention_mask,
        "span_ignore": span_ignore,
        "span_class_ignore": span_class_ignore,
        "weights": weights,
        "class_mask": class_mask,
        "dataset_id": dataset_id,
        "polyabs_mask": polyabs_mask,
        "gold_triples": gold_triples,
    }


def _worker_init(_wid: int) -> None:
    """DataLoader worker init. Top-level (not nested) so it is picklable under
    ``multiprocessing_context="spawn"``; a nested function raises "Can't get
    local object" when spawn tries to pickle it. Spec: 1 thread per worker."""
    torch.set_num_threads(1)


def make_dataloader(
    store: ExampleStore,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    dataset_ids: dict[str, int],
    shuffle: bool,
    seed: int = 0,
    num_workers: int | None = None,
) -> DataLoader:
    collate = functools.partial(
        collate_fn,
        l_max=model_cfg.l_max,
        max_bytes=model_cfg.max_bytes,
        dataset_ids=dataset_ids,
        num_dataset_biases=model_cfg.num_dataset_biases,
    )
    if len(store) == 0:
        # Empty split (e.g. resume-state probes): no sampler, no workers.
        return DataLoader(store, batch_size=train_cfg.batch_size, shuffle=False,
                          collate_fn=collate, num_workers=0)
    workers = train_cfg.resolved_num_workers() if num_workers is None else num_workers
    use_spawn = workers > 0
    kwargs: dict = {
        "batch_size": train_cfg.batch_size,
        "collate_fn": collate,
        "num_workers": workers,
    }
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
        kwargs["sampler"] = RandomSampler(store, generator=generator)
    else:
        kwargs["shuffle"] = False
    if use_spawn:
        kwargs["multiprocessing_context"] = "spawn"
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
        kwargs["worker_init_fn"] = _worker_init
    kwargs["pin_memory"] = torch.cuda.is_available()
    return DataLoader(store, **kwargs)