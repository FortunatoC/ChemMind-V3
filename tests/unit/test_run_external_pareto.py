"""Unit tests: ``scripts/run_external_pareto.py`` multi-backend runner.

Everything here runs against a mock backend or pure helpers — zero network, zero
model loading. Covers the self-contained prompt, the response parser/label
mapping, the eval-ready JSONL writer, the prompt exporter, and the character →
token span mapping used by the hf-ner backend.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import run_external_pareto as rep  # noqa: E402

pytestmark = pytest.mark.unit


class MockBackend:
    """Returns canned spans + fixed usage; stands in for any real backend."""

    name = "mock"

    def __init__(self, spans_by_id):
        self.spans_by_id = spans_by_id

    def predict(self, record):
        spans = self.spans_by_id.get(record["id"], [])
        return spans, {"latency_ms": 12.5, "input_tokens": 100,
                       "output_tokens": 20, "reasoning_tokens": 5}


def _golden(tmp_path, records):
    path = tmp_path / "golden.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                     encoding="utf-8")
    return path


def test_build_prompt_is_self_contained_no_chemmind_context():
    rec = {"id": "x", "text": "Aspirin is safe.", "tokens": ["Aspirin", "is", "safe."]}
    prompt = rep.build_prompt(rec)
    # carries the sentence + numbered tokens
    assert "Aspirin is safe." in prompt
    assert "[0] Aspirin" in prompt
    assert "[2] safe." in prompt
    # no ChemMind / split / metric leakage (clean for a context-free subagent)
    low = prompt.lower()
    for banned in ("chemmind", "original5", "biomaterials", "holdout", "span f1", "taxonomy"):
        assert banned not in low


def test_parse_llm_response_maps_labels_and_is_robust():
    txt = ('[{"start": 0, "end": 1, "type": "chemical"}, '
           '{"start": 2, "end": 3, "type": "polymer"}]')
    assert rep.parse_llm_response(txt) == [
        {"start": 0, "end": 1, "label": "CHEM_OR_MAT"},
        {"start": 2, "end": 3, "label": "POLYMER"},
    ]
    # prose + code fence wrapped around the array
    txt2 = 'Sure! ```json\n[{"start": 0, "end": 1, "type": "material"}]\n``` ok.'
    assert rep.parse_llm_response(txt2) == [{"start": 0, "end": 1, "label": "CHEM_OR_MAT"}]
    assert rep.parse_llm_response("no entities here") == []
    assert rep.parse_llm_response("[{broken") == []


def test_map_label_defaults_to_chem_or_mat():
    assert rep._map_label("Chemical") == "CHEM_OR_MAT"
    assert rep._map_label("  Polymer ") == "POLYMER"
    assert rep._map_label("organic") == "ORGANIC"
    assert rep._map_label("inorganic") == "INORGANIC"
    assert rep._map_label("unknown-thing") == "CHEM_OR_MAT"


def test_char_span_to_token_span():
    rec = {"text": "Aspirin is safe.", "tokens": ["Aspirin", "is", "safe."]}
    assert rep._golden_token_char_offsets(rec) == [(0, 7), (8, 10), (11, 16)]
    assert rep._char_span_to_token_span(rec, 0, 7) == (0, 1)      # "Aspirin"
    assert rep._char_span_to_token_span(rec, 0, 9) == (0, 2)      # "Aspirin is"
    assert rep._char_span_to_token_span(rec, 100, 105) is None    # no overlap


def test_run_golden_mock_backend_writes_eval_ready_jsonl(tmp_path):
    golden = _golden(tmp_path, [
        {"id": "g1", "dataset": "bc5cdr", "text": "Aspirin is safe.",
         "tokens": ["Aspirin", "is", "safe."], "gold_spans": []},
        {"id": "g2", "dataset": "bc5cdr", "text": "No entities.",
         "tokens": ["No", "entities."], "gold_spans": []},
    ])
    records = rep.load_golden(golden)
    backend = MockBackend({"g1": [{"start": 0, "end": 1, "label": "CHEM_OR_MAT"}]})
    out = tmp_path / "preds.jsonl"
    summary = rep.run_golden(records, backend, out)

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["id"] == "g1"
    assert rows[0]["predictions"] == [{"start": 0, "end": 1, "label": "CHEM_OR_MAT"}]
    # per-sentence usage recorded (eval ignores these extra keys)
    assert rows[0]["latency_ms"] == 12.5
    assert rows[0]["input_tokens"] == 100
    assert rows[0]["output_tokens"] == 20
    assert rows[0]["reasoning_tokens"] == 5
    assert rows[1]["predictions"] == []
    # summary aggregates
    assert summary["n_examples"] == 2
    assert summary["total_input_tokens"] == 200
    assert summary["mean_latency_ms"] == 12.5


def test_export_prompts_writes_clean_prompts(tmp_path):
    golden = _golden(tmp_path, [
        {"id": "g1", "text": "Aspirin is safe.", "tokens": ["Aspirin", "is", "safe."],
         "gold_spans": []},
    ])
    records = rep.load_golden(golden)
    out = tmp_path / "prompts.jsonl"
    rep.export_prompts(records, out)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["id"] == "g1"
    assert "Aspirin" in rows[0]["prompt"]


def test_main_export_prompt_mode_makes_no_backend_call(tmp_path):
    golden = _golden(tmp_path, [
        {"id": "g1", "text": "Aspirin is safe.", "tokens": ["Aspirin", "is", "safe."],
         "gold_spans": []},
    ])
    out = tmp_path / "prompts.jsonl"
    rc = rep.main([
        "--golden", str(golden), "--backend", "openai-compat", "--model", "m",
        "--export-prompt", str(out),
    ])
    assert rc == 0
    assert out.exists()