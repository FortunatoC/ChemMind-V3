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
    # unrepresentable long span: no mention target; its tokens are excluded from
    # mention loss, and every valid span candidate is ignored (a fragment).
    assert batch["mention_targets"][0].sum().item() == 0.0
    assert batch["mention_mask"][0].tolist() == [False] * 4
    valid = batch["span_valid"][0]
    assert bool(batch["span_ignore"][0][valid].all())


def test_collate_nested_short_span_keeps_positive():
    # l_max=3; long span (0,6) len 6 > 3 + nested short span (2,4) len 2 <= 3.
    # The short span is representable: keep its positive target, do not ignore
    # its candidate, do not protect its tokens for the mention loss.
    rows = [_row(["a", "b", "c", "d", "e", "f"],
                 [(0, 6, ["CHEM_OR_MAT"]), (2, 4, ["ORGANIC"])])]
    batch = collate_fn(rows, l_max=L, max_bytes=8, dataset_ids={}, num_dataset_biases=4)
    st = batch["span_targets"]
    assert st[0, 2 * L + 1, 0] == 1.0                   # (2,4) ORGANIC (index 0)
    assert not bool(batch["span_ignore"][0, 2 * L + 1])  # true positive, kept
    assert bool(batch["span_ignore"][0, 0 * L + 1])      # (0,2) long-span fragment
    mm = batch["mention_mask"][0]
    assert bool(mm[2]) and bool(mm[3])                   # nested tokens not protected
    assert not bool(mm[0]) and not bool(mm[5])           # long-only tokens protected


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

def test_worker_init_picklable_for_spawn():
    # make_dataloader sets multiprocessing_context="spawn" when num_workers>0;
    # spawn pickles worker_init_fn, so it must be a top-level function. The old
    # nested def raised "Can't get local object" when a DataLoader worker started.
    import pickle

    from chemmind.training.data import _worker_init

    assert callable(pickle.loads(pickle.dumps(_worker_init)))


def test_collate_span_class_ignore():
    # span_ignored (stamped by the pipeline for MONOMER spans) becomes a
    # per-span, per-class ignore mask consumed by masked_focal_loss.
    row = _row(["a", "b", "c"], [(0, 1, ["CHEM_OR_MAT"])])
    row["span_ignored"] = [["ORGANIC"]]  # parallel to the single span
    batch = collate_fn([row], l_max=L, max_bytes=8, dataset_ids={},
                       num_dataset_biases=4)
    sci = batch["span_class_ignore"]
    assert sci.shape == (1, 3 * L, 4)
    assert bool(sci[0, 0 * L + 0, 0])      # ORGANIC (index 0) ignored on span (0,1)
    assert not bool(sci[0, 0 * L + 0, 3])  # CHEM_OR_MAT itself is not ignored
    assert not bool(sci[0, 1 * L + 0, 0])  # other spans untouched


def test_collate_span_class_ignore_defaults_zero():
    # rows without the span_ignored column (pre-s4 snapshots) -> all False
    rows = [_row(["a", "b", "c"], [(0, 1, ["ORGANIC"])])]
    batch = collate_fn(rows, l_max=L, max_bytes=8, dataset_ids={},
                       num_dataset_biases=4)
    assert not bool(batch["span_class_ignore"].any())


def test_collate_hard_negative_span_ignored_zero_gradient():
    # V3.2: empty-label spans (hard negatives) can carry span_ignored — e.g.
    # biomaterials rows protect V3.1.0-predicted non-dictionary spans. Their
    # (span, class) cells get zero gradient; targets stay zero; no mention.
    row = _row(["a", "b", "c"], [(0, 2, []), (2, 3, ["ORGANIC"])])
    row["span_ignored"] = [["ORGANIC", "INORGANIC", "POLYMER", "CHEM_OR_MAT"], []]
    batch = collate_fn([row], l_max=L, max_bytes=8, dataset_ids={},
                       num_dataset_biases=4)
    sci = batch["span_class_ignore"]
    st = batch["span_targets"]
    idx = 0 * L + 1  # span (0,2): start*l_max + (length-1)
    assert bool(sci[0, idx].all())           # all four classes ignored
    assert st[0, idx].sum().item() == 0.0   # still zero targets
    assert batch["mention_targets"][0].tolist() == [0.0, 0.0, 1.0]
    # the labelled span keeps its positive and is untouched by the ignore
    assert st[0, 2 * L + 0, 0] == 1.0
    assert not bool(sci[0, 2 * L + 0].any())


def test_collate_hard_negative_without_ignore_unchanged():
    # Regression: pre-V3.2 hard negatives (empty ignore list) keep zero
    # span_class_ignore — behaviour identical to before the change.
    row = _row(["a", "b", "c"], [(0, 2, [])])
    row["span_ignored"] = [[]]
    batch = collate_fn([row], l_max=L, max_bytes=8, dataset_ids={},
                       num_dataset_biases=4)
    assert not bool(batch["span_class_ignore"].any())
    assert batch["span_targets"].sum().item() == 0.0


def test_collate_ignored_hard_negative_longer_than_lmax_skipped():
    # Degenerate guard: an ignored span longer than l_max has no span cell ->
    # nothing is written, no crash.
    row = _row(["a", "b", "c", "d"], [(0, 4, [])])  # length 4 > L=3
    row["span_ignored"] = [["ORGANIC"]]
    batch = collate_fn([row], l_max=L, max_bytes=8, dataset_ids={},
                       num_dataset_biases=4)
    assert not bool(batch["span_class_ignore"].any())