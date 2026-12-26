"""Unit tests: V3.5 PolyabsAdapter + schema routing.

Covers the four guarantees the V3.5 track rests on:
1. ``PolyabsAdapter`` is a zero-init identity (V3.4.0 predictions unchanged
   until the adapter is trained) and, once perturbed, actually changes output.
2. Gradient isolation: on polyabs rows the ORGANIC loss trains the adapter, not
   the general ``SpanClassifier`` ORGANIC head (the channel is detached).
3. V3.4.0 backward compat: a pre-V3.5 checkpoint (no adapter keys) strict-loads
   under ``use_polyabs_head=False``; the adapter model carries its own keys.
4. collate routes adapter rows (``polyabs_mask``) and drops mention-mentioned
   datasets (``polydb-organic``) out of the mentionness BCE; MinHash dedup +
   organic classification behave.
"""

from __future__ import annotations

import pytest
import torch

from chemmind.config import ModelConfig
from chemmind.model.network import ChemMindNet
from chemmind.taxonomy import CLASS_TO_INDEX
from chemmind.training.data import collate_fn

pytestmark = pytest.mark.unit

_TINY = dict(num_buckets=2000, d_w=32, d_c=24, d_h=64, len_emb_dim=8)


def _inputs(b=2, t=6, seed=0):
    torch.manual_seed(seed)
    buckets = torch.randint(0, 2000, (b, t, 2))
    byte_ids = torch.randint(0, 256, (b, t, 4))
    seq_len = torch.tensor([t] * b)
    return buckets, byte_ids, seq_len


# --------------------------------------------------------------------------
# 1. PolyabsAdapter: zero-init identity + live residual
# --------------------------------------------------------------------------
def test_polyabs_adapter_zero_init_is_identity():
    """fc2 zero-init => residual is exactly 0 => polyabs rows decode identically
    to the general path (V3.4.0 predictions preserved until trained)."""
    cfg = ModelConfig(use_polyabs_head=True, **_TINY)
    net = ChemMindNet(cfg).eval()
    assert net.polyabs_head is not None
    buckets, byte_ids, seq_len = _inputs()
    poly = torch.ones(2, dtype=torch.bool)
    with torch.no_grad():
        out_poly = net(buckets, byte_ids, seq_len, None, polyabs_mask=poly)
        out_gen = net(buckets, byte_ids, seq_len, None, polyabs_mask=None)
    assert torch.allclose(out_poly.span_logits, out_gen.span_logits, atol=1e-6)


def test_polyabs_adapter_live_residual_changes_output():
    """Once fc2 is non-zero the residual is applied to polyabs rows (the adapter
    is not dead weight); the general path is untouched."""
    cfg = ModelConfig(use_polyabs_head=True, **_TINY)
    net = ChemMindNet(cfg).eval()
    buckets, byte_ids, seq_len = _inputs()
    poly = torch.ones(2, dtype=torch.bool)
    assert net.polyabs_head is not None
    with torch.no_grad():
        out_gen = net(buckets, byte_ids, seq_len, None, polyabs_mask=None)
        torch.nn.init.normal_(net.polyabs_head.fc2.weight, std=0.1)
        out_poly = net(buckets, byte_ids, seq_len, None, polyabs_mask=poly)
    assert not torch.allclose(out_poly.span_logits, out_gen.span_logits, atol=1e-6)


def test_polyabs_vectorized_branch_matches_all_rows_formula():
    """V3.6 runs the adapter on polyabs rows ONLY (index_select -> scatter). With
    a NON-zero adapter in eval mode this must be numerically identical to the
    V3.5 formula (adapter on all rows, residual masked by ``row``)."""
    cfg = ModelConfig(use_polyabs_head=True, **_TINY)
    net = ChemMindNet(cfg).eval()
    torch.nn.init.normal_(net.polyabs_head.fc2.weight, std=0.1)  # live adapter
    buckets, byte_ids, seq_len = _inputs(b=3, t=6)
    poly = torch.tensor([True, False, True])
    org = CLASS_TO_INDEX["ORGANIC"]
    with torch.no_grad():
        out = net(buckets, byte_ids, seq_len, None, polyabs_mask=poly)
        # Manual V3.5 reference: adapter on ALL rows, then mask by ``row``.
        h = net.encode(buckets, byte_ids)
        span_feats, _ = net.spans(h, seq_len, None)
        span_logits = net.classifier(span_feats)
        residual = net.polyabs_head(span_feats)
        row = poly.view(-1, 1, 1)
        gen_org = torch.where(row, span_logits[..., org:org + 1].detach(),
                              span_logits[..., org:org + 1])
        base = torch.cat([span_logits[..., :org], gen_org,
                          span_logits[..., org + 1:]], dim=-1)
        expected = base + residual * row.to(residual.dtype)
    assert torch.allclose(out.span_logits, expected, atol=1e-6)


# --------------------------------------------------------------------------
# 2. Gradient isolation: ORGANIC loss on polyabs rows hits the adapter only
# --------------------------------------------------------------------------
def test_polyabs_detach_isolates_organic_gradient():
    cfg = ModelConfig(use_polyabs_head=True, **_TINY)
    net = ChemMindNet(cfg)
    net.zero_grad(set_to_none=True)
    buckets, byte_ids, seq_len = _inputs()
    poly = torch.ones(2, dtype=torch.bool)  # every row routed through adapter
    out = net(buckets, byte_ids, seq_len, None, polyabs_mask=poly)
    out.span_logits[:, :, 0].sum().backward()  # ORGANIC channel only

    # General classifier ORGANIC row receives NO gradient (channel detached).
    cls_grad = net.classifier.fc2.weight.grad
    assert cls_grad is not None
    assert float(cls_grad[0].abs().sum()) == 0.0
    # The adapter IS trained: zero-init output, but fc2's ORGANIC row gets a
    # gradient. (fc1's gradient is zero at init because fc2.weight=0 blocks the
    # path; fc1 wakes up after the first fc2 update — standard zero-init residual.)
    assert net.polyabs_head is not None
    ad_grad = net.polyabs_head.fc2.weight.grad
    assert ad_grad is not None
    assert float(ad_grad[0].abs().sum()) > 0.0


def test_polyabs_general_rows_keep_classifier_gradient():
    """Non-polyabs rows: residual is zeroed (row mask) and ORGANIC is NOT
    detached, so the general classifier keeps its ORGANIC gradient."""
    cfg = ModelConfig(use_polyabs_head=True, **_TINY)
    net = ChemMindNet(cfg)
    net.zero_grad(set_to_none=True)
    buckets, byte_ids, seq_len = _inputs()
    poly = torch.zeros(2, dtype=torch.bool)  # no row routed through adapter
    out = net(buckets, byte_ids, seq_len, None, polyabs_mask=poly)
    out.span_logits[:, :, 0].sum().backward()

    cls_grad = net.classifier.fc2.weight.grad
    assert cls_grad is not None
    assert float(cls_grad[0].abs().sum()) > 0.0
    # No polyabs row => forward skips the adapter entirely => no gradient.
    assert net.polyabs_head is not None
    ad_grad = net.polyabs_head.fc2.weight.grad
    assert ad_grad is None or float(ad_grad.abs().sum()) == 0.0


# --------------------------------------------------------------------------
# 3. V3.4.0 backward compat: strict state_dict load
# --------------------------------------------------------------------------
def test_v340_checkpoint_strict_loads_without_adapter():
    """A pre-V3.5 config (use_polyabs_head default False) has no adapter params,
    so existing V3.4.0 state dicts strict-load unchanged."""
    cfg = ModelConfig(**_TINY)  # use_polyabs_head defaults False
    assert ChemMindNet(cfg).polyabs_head is None
    sd = ChemMindNet(cfg).state_dict()
    assert not any(k.startswith("polyabs_head") for k in sd)
    fresh = ChemMindNet(cfg)
    fresh.load_state_dict(sd, strict=True)  # must not raise


def test_adapter_model_carries_and_reloads_its_keys():
    cfg = ModelConfig(use_polyabs_head=True, **_TINY)
    net = ChemMindNet(cfg)
    sd = net.state_dict()
    assert any(k.startswith("polyabs_head") for k in sd)
    fresh = ChemMindNet(cfg)
    fresh.load_state_dict(sd, strict=True)  # adapter model round-trips


def test_v340_state_dict_cannot_strict_load_into_adapter_model():
    """Documented boundary: a V3.4.0 checkpoint lacks adapter keys, so strict
    load into an adapter model raises (use --use-polyabs-head only when you will
    train the adapter, or load with use_polyabs_head=False)."""
    cfg_v340 = ModelConfig(**_TINY)
    sd_v340 = ChemMindNet(cfg_v340).state_dict()
    cfg_v35 = ModelConfig(use_polyabs_head=True, **_TINY)
    with pytest.raises(RuntimeError):
        ChemMindNet(cfg_v35).load_state_dict(sd_v340, strict=True)


# --------------------------------------------------------------------------
# 4a. collate: polyabs_mask routing + mentionness exclusion
# --------------------------------------------------------------------------
def test_collate_polyabs_mask_and_mention_exclusion(row_factory):
    dataset_ids = {"polydb-organic": 0, "biomaterials": 1}
    row_poly = row_factory(
        ["glycerol", "crosslinks", "the", "network"],
        spans=[(0, 1, ["ORGANIC"])], dataset="polydb-organic",
    )
    row_gen = row_factory(
        ["the", "polymer", "matrix", "cures"],
        spans=[(1, 2, ["ORGANIC"])], dataset="biomaterials",
    )
    batch = collate_fn([row_poly, row_gen], 8, 16, dataset_ids, 8)

    # Adapter routing: polydb-organic row is polyabs, biomaterials is not.
    assert batch["polyabs_mask"].tolist() == [True, False]
    # Mentionness exclusion: the polydb-organic row is fully out of the BCE.
    assert not bool(batch["mention_mask"][0].any())
    # The general row keeps mention supervision on its tokens.
    assert int(batch["mention_mask"][1].sum()) > 0


def test_collate_polyabs_mask_covers_polymerabstracts(row_factory):
    """polymerabstracts is also adapter-routed (POLYABS_DATASETS)."""
    dataset_ids = {"polymerabstracts": 0, "bc5cdr": 1}
    rows = [
        row_factory(["a", "b"], spans=[(0, 1, ["ORGANIC"])], dataset="polymerabstracts"),
        row_factory(["c", "d"], spans=[(0, 1, ["CHEM_OR_MAT"])], dataset="bc5cdr"),
    ]
    batch = collate_fn(rows, 8, 16, dataset_ids, 8)
    assert batch["polyabs_mask"].tolist() == [True, False]
    # polymerabstracts is NOT mention-excluded (only polydb-organic is).
    assert bool(batch["mention_mask"][0].any())


# --------------------------------------------------------------------------
# 4b. polydb ingestion: MinHash dedup + organic classification
# --------------------------------------------------------------------------
def test_minhash_dedup_drops_control_duplicates():
    from chemmind.ingestion.polydb import minhash_dedup

    control = ["A novel polymer matrix was synthesized with a glycerol crosslinker."]
    docs = [
        {"text": "A novel polymer matrix was synthesized with a glycerol crosslinker."},
        {"text": "Zebra q9 xor protobuf titanium alloy annealed under vacuum conditions."},
        {"text": "A novel polymer matrix was synthesized with a glycerol crosslinker."},
    ]
    kept, discarded = minhash_dedup(docs, control, threshold=0.7)
    assert discarded == 2  # docs 0 and 2 are verbatim control duplicates
    assert len(kept) == 1
    assert kept[0]["text"].startswith("Zebra")


def test_minhash_dedup_no_control_keeps_all():
    from chemmind.ingestion.polydb import minhash_dedup

    docs = [{"text": "anything"}, {"text": "else"}]
    kept, discarded = minhash_dedup(docs, [], threshold=0.7)
    assert discarded == 0 and len(kept) == 2


def test_organic_name_classification():
    from chemmind.ingestion.polydb import _name_is_organic

    assert _name_is_organic("glycerol")
    assert not _name_is_organic("lithium chloride")


def test_organic_smiles_classification():
    from chemmind.ingestion.polydb import _is_organic_smiles

    assert _is_organic_smiles("CCO")            # ethanol: C-C + C-H
    assert _is_organic_smiles("NC(=O)C=C")      # acrylamide
    assert not _is_organic_smiles("O")          # water: no carbon
    assert not _is_organic_smiles("O=C=O")      # CO2: carbon but only C=O bonds