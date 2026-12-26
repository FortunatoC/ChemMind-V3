"""V3.6 — golden-200 prediction path (``scripts/predict_golden200.py``).

Covers the three guarantees the Pareto golden-200 protocol relies on:

* **routing** — general vs polyabs via ``rec["dataset"] in POLYABS_DATASETS``;
* **token-index alignment** — predicted ``start``/``end`` are valid indices into
  the golden record's ``tokens`` (ChemMind ``tokenize`` reproduces them 1:1);
* **JSONL output schema** — ``{"id", "predictions": [{"start","end","label"}]}``.

CPU-only with a tiny model; no real weights or golden file required.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from chemmind.config import ModelConfig
from chemmind.model.network import ChemMindNet
from chemmind.taxonomy import CLASS_TO_INDEX, POLYABS_DATASETS
from chemmind.text import normalize_unicode, tokenize

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def pg():
    """Import ``scripts/predict_golden200.py`` (a script, not a package) by path."""
    path = REPO / "scripts" / "predict_golden200.py"
    spec = importlib.util.spec_from_file_location("predict_golden200", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tau(value: float = 0.5) -> np.ndarray:
    return np.full(len(CLASS_TO_INDEX), value, dtype=np.float32)


def _tiny_cfg(**overrides) -> ModelConfig:
    base = dict(num_buckets=2000, d_w=32, d_c=24, d_h=64, len_emb_dim=8, l_max=8)
    base.update(overrides)
    return ModelConfig(**base)


def _assert_aligned(preds: list[dict], n_tokens: int) -> None:
    assert preds == sorted(preds, key=lambda p: (p["start"], p["end"], p["label"]))
    for p in preds:
        assert set(p) == {"start", "end", "label"}
        assert isinstance(p["start"], int) and isinstance(p["end"], int)
        assert 0 <= p["start"] < p["end"] <= n_tokens
        assert p["label"] in CLASS_TO_INDEX


# --- routing ---------------------------------------------------------------

@pytest.mark.parametrize("dataset,expected", [
    ("polymerabstracts", True),
    ("polydb-organic", True),
    ("bc5cdr", False),
    ("biomaterials", False),
    ("chemu", False),
    ("nlm-chem", False),
    ("golden", False),
])
def test_routing_is_polyabs(dataset, expected):
    # mirrors main(): is_polyabs = rec.get("dataset") in POLYABS_DATASETS
    rec = {"dataset": dataset}
    assert (rec.get("dataset") in POLYABS_DATASETS) is expected


def test_polyabs_datasets_membership():
    assert set(POLYABS_DATASETS) == {"polymerabstracts", "polydb-organic"}


# --- _predict_record: schema + token-index alignment -----------------------

def test_predict_record_schema_and_token_alignment(pg):
    cfg = _tiny_cfg()
    torch.manual_seed(0)
    model = ChemMindNet(cfg)
    text = "Aspirin and metformin lower blood glucose."
    # golden records carry the pre-tokenized `tokens`; ChemMind tokenize reproduces it
    golden_tokens = [t.text for t in tokenize(normalize_unicode(text))]
    rec = {"id": "g1", "dataset": "bc5cdr", "text": text, "tokens": golden_tokens}
    # low tau so the random tiny model still emits spans (non-vacuous alignment check)
    preds = pg._predict_record(rec, model, cfg, "cpu", 1.0, _tau(0.01), polyabs=False)
    assert isinstance(preds, list)
    _assert_aligned(preds, len(golden_tokens))


def test_predict_record_polyabs_adapter_path(pg):
    cfg = _tiny_cfg(use_polyabs_head=True)
    torch.manual_seed(0)
    model = ChemMindNet(cfg)
    assert model.polyabs_head is not None
    rec = {"id": "g2", "dataset": "polymerabstracts",
           "text": "Poly(ethylene glycol) dissolves in water."}
    # polyabs=True + adapter present -> routed through the residual head
    preds = pg._predict_record(rec, model, cfg, "cpu", 1.0, _tau(0.01), polyabs=True)
    assert isinstance(preds, list)
    _assert_aligned(preds, len(tokenize(normalize_unicode(rec["text"]))))
    # a polyabs dataset on a model WITHOUT an adapter must not crash (general path)
    gen_cfg = _tiny_cfg()
    torch.manual_seed(0)
    gen = ChemMindNet(gen_cfg)
    preds2 = pg._predict_record(rec, gen, gen_cfg, "cpu", 1.0, _tau(0.01), polyabs=True)
    assert isinstance(preds2, list)
    _assert_aligned(preds2, len(tokenize(normalize_unicode(rec["text"]))))


def test_predict_record_empty_text(pg):
    cfg = _tiny_cfg()
    torch.manual_seed(0)
    model = ChemMindNet(cfg)
    assert pg._predict_record({"id": "x", "text": ""}, model, cfg, "cpu", 1.0,
                              _tau(), polyabs=False) == []


# --- main() end-to-end JSONL schema ----------------------------------------

def test_golden200_main_jsonl_schema(pg, tmp_path):
    cfg = _tiny_cfg(use_polyabs_head=True)
    torch.manual_seed(0)
    model = ChemMindNet(cfg)
    model_path = tmp_path / "model.pt"
    torch.save({"model": model.state_dict(),
                "config": {"model": cfg.to_dict()}}, model_path)
    calib_path = tmp_path / "calib.json"
    calib_path.write_text(json.dumps({
        "temperature": 1.0,
        "thresholds": {c: 0.01 for c in CLASS_TO_INDEX},
    }), encoding="utf-8")

    golden = [
        {"id": "g1", "dataset": "bc5cdr", "text": "Aspirin lowers pain."},
        {"id": "g2", "dataset": "polymerabstracts", "text": "Polymer chains grow."},
        {"id": "g3", "dataset": "biomaterials", "text": "Collagen scaffolds mineralise."},
    ]
    golden_path = tmp_path / "golden.jsonl"
    golden_path.write_text("\n".join(json.dumps(g) for g in golden), encoding="utf-8")
    out_path = tmp_path / "preds.jsonl"

    rc = pg.main(["--model", str(model_path), "--calib", str(calib_path),
                  "--golden", str(golden_path), "--out", str(out_path),
                  "--device", "cpu"])
    assert rc == 0
    lines = [json.loads(line) for line in
             out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == len(golden)
    assert [line["id"] for line in lines] == [g["id"] for g in golden]
    for line, g in zip(lines, golden):
        assert set(line) == {"id", "predictions"}
        _assert_aligned(line["predictions"], len(tokenize(normalize_unicode(g["text"]))))