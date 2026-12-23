"""Unit tests: collate_fn span indexing / masking / padding invariants."""

import torch
import pytest

from chemmind.training.data import collate_fn

pytestmark = pytest.mark.unit

L = 3  # l_max for tests
C = 4


def _row(tokens, spans, dataset="d1"):
    return {
        "id": "r",
        "dataset": dataset,
        "text": "".join(tokens),
        "char_offset": 0,
        "tokens": tokens,
        "token_starts": list(range(len(tokens))),
        "token_ends": list(range(1, len(tokens) + 1)),
        "buckets": [[1, 2] for _ in tokens],
        "byte_ids": [[65] for _ in tokens],
        "span_starts": [s for s, _, _ in spans],
        "span_ends": [e for _, e, _ in spans],
        "span_labels": [lbls for _, _, lbls in spans],
        "tier_weight": 0.5,
    }


def test_collate_shapes_and_targets():
    rows = [
        _row(["a", "b", "c"], [(0, 1, ["INORGANIC"])]),
        _row(["x", "y"], [(0, 2, ["POLYMER", "CHEM_OR_MAT"])]),
    ]
    batch = collate_fn(rows, l_max=L, max_bytes=8, dataset_ids={"d1": 0},
                       num_dataset_biases=4)
    assert batch["buckets"].shape == (2, 3, 2)
    assert batch["byte_ids"].shape == (2, 3, 8)
    assert torch.equal(batch["seq_len"], torch.tensor([3, 2]))
    assert batch["span_targets"].shape == (2, 3 * L, C)
    # idx = start * l_max + (length - 1)
    st = batch["span_targets"]
    assert st[0, 0 * L + 0, 1] == 1.0  # (0,1) INORGANIC (CLASS_TO_INDEX=1)
    assert st[1, 0 * L + 1, 2] == 1.0  # (0,2) POLYMER composite
    assert st[1, 0 * L + 1, 3] == 1.0  # ... + CHEM_OR_MAT
    assert st.sum().item() == 3.0
    # mention targets: one per token in a gold span (padded to max seq_len 3)
    assert batch["mention_targets"][0].tolist() == [1.0, 0.0, 0.0]
    assert batch["mention_targets"][1].tolist() == [1.0, 1.0, 0.0]
    # token mask respects seq_len; padding is zero
    assert batch["token_mask"][1].tolist() == [True, True, False]
    assert batch["buckets"][1, 2].sum().item() == 0
    assert batch["byte_ids"][1, 2].sum().item() == 0
    assert batch["weights"].tolist() == [0.5, 0.5]
    assert batch["dataset_id"].tolist() == [0, 0]


def test_collate_skips_span_longer_than_lmax():
    rows = [_row(["a", "b", "c", "d"], [(0, 4, ["ORGANIC"])])]  # length 4 > L=3
    batch = collate_fn(rows, l_max=L, max_bytes=8, dataset_ids={},
                       num_dataset_biases=4)
    assert batch["span_targets"].sum().item() == 0.0
    # mention target still covers the gold span tokens
    assert batch["mention_targets"][0].sum().item() == 4.0


def test_collate_unknown_dataset_maps_to_none_row():
    rows = [_row(["a"], [(0, 1, ["ORGANIC"])], dataset="unknown")]
    batch = collate_fn(rows, l_max=L, max_bytes=8, dataset_ids={"d1": 0},
                       num_dataset_biases=4)
    assert batch["dataset_id"].tolist() == [4]  # num_dataset_biases == none-row


def test_collate_hard_negative_zero_target_no_mention():
    rows = [_row(["a", "b", "c"], [(0, 2, []), (2, 3, ["ORGANIC"])])]
    batch = collate_fn(rows, l_max=L, max_bytes=8, dataset_ids={}, num_dataset_biases=4)
    # hard negative (0,2): zero targets everywhere, never a mention
    assert batch["mention_targets"][0].tolist() == [0.0, 0.0, 1.0]
    st = batch["span_targets"]
    assert st.sum().item() == 1.0  # only the ORGANIC span
    assert st[0, 2 * L + 0, 0] == 1.0  # ORGANIC = class index 0


def test_collate_dataset_mask_column():
    row = _row(["a"], [(0, 1, ["CHEM_OR_MAT"])], dataset="matscholar")
    row["dataset_mask"] = [0, 0, 0, 1]
    batch = collate_fn([row], l_max=L, max_bytes=8, dataset_ids={}, num_dataset_biases=4)
    assert batch["class_mask"][0].tolist() == [0.0, 0.0, 0.0, 1.0]
    # missing column -> all ones (pre-v2 rows)
    del row["dataset_mask"]
    batch2 = collate_fn([row], l_max=L, max_bytes=8, dataset_ids={}, num_dataset_biases=4)
    assert batch2["class_mask"][0].tolist() == [1.0, 1.0, 1.0, 1.0]