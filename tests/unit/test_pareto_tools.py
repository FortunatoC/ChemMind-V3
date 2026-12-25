"""Unit tests: Pareto benchmark helpers + external prediction evaluator.

Exercises the pure helper logic of ``scripts/bench_pareto.py`` (ignored-span
extraction, P/R/F1 assembly) and the end-to-end metric path of
``scripts/eval_external_preds.py`` on a tiny golden sample, without loading any
model or the full ``s11`` snapshot.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import bench_pareto  # noqa: E402
import eval_external_preds  # noqa: E402

pytestmark = pytest.mark.unit


def test_org_ignored_spans_extracts_withheld_organic():
    """Only spans whose ``span_ignored`` contains ORGANIC are returned (token
    spans, end-exclusive), driving the polymerabstracts lenient metric."""
    row = {
        "span_starts": [0, 2, 5],
        "span_ends": [1, 3, 6],
        "span_ignored": [["ORGANIC"], [], ["ORGANIC", "POLYMER"]],
    }
    assert bench_pareto._org_ignored_spans(row) == {(0, 1), (5, 6)}


def test_org_ignored_spans_handles_missing_ignored():
    """A row without ``span_ignored`` yields nothing (no KeyError)."""
    assert bench_pareto._org_ignored_spans({"span_starts": [0], "span_ends": [1]}) == set()


def test_prf1_assembles_precision_recall_f1():
    d = bench_pareto._prf1({"tp": 3, "fp": 1, "fn": 2})
    assert d["precision"] == pytest.approx(0.75)
    assert d["recall"] == pytest.approx(0.6)
    assert d["f1"] == pytest.approx(2 * 0.75 * 0.6 / (0.75 + 0.6))
    assert (d["tp"], d["fp"], d["fn"]) == (3, 1, 2)


def test_eval_external_preds_perfect_chem_or_mat(tmp_path):
    """A perfect prediction on a CHEM_OR_MAT-only dataset scores F1=1.0 on that
    class and passes the declared efficiency/cost params through."""
    golden = tmp_path / "golden.jsonl"
    golden.write_text(json.dumps(
        {"id": "g1", "dataset": "bc5cdr", "tokens": ["aspirin", "is", "safe"],
         "gold_spans": [{"start": 0, "end": 1, "labels": ["CHEM_OR_MAT"],
                         "surface": "aspirin", "ignored": []}]}), encoding="utf-8")
    preds = tmp_path / "preds.jsonl"
    preds.write_text(json.dumps(
        {"id": "g1", "predictions": [{"start": 0, "end": 1, "label": "CHEM_OR_MAT"}]}),
        encoding="utf-8")
    out = tmp_path / "out.json"

    rc = eval_external_preds.main([
        "--golden", str(golden), "--preds", str(preds), "--name", "test-model",
        "--latency-ms", "5", "--params-m", "110", "--out", str(out),
    ])
    assert rc == 0

    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["name"] == "test-model"
    assert result["n_examples"] == 1
    assert result["quality"]["overall"]["per_class"]["CHEM_OR_MAT"]["f1"] == pytest.approx(1.0)
    # class-agnostic span F1 is also reported (perfect boundary match -> 1.0).
    assert result["quality"]["overall"]["class_agnostic"]["f1"] == pytest.approx(1.0)
    # golden sample has no biomaterials -> original5 aggregate == overall.
    assert result["quality"]["original5"]["macro_f1"] == pytest.approx(
        result["quality"]["overall"]["macro_f1"])
    assert result["declared"]["latency_ms"] == 5
    assert result["declared"]["params_m"] == 110


def test_eval_external_preds_class_agnostic_ignores_label(tmp_path):
    """A wrong-label prediction still scores class-agnostic F1=1.0 (the boundary
    is right) while the gold class's per-class F1 stays 0 — the fair metric for
    zero-shot LLMs whose label vocabulary differs from ChemMind's."""
    golden = tmp_path / "golden.jsonl"
    golden.write_text(json.dumps(
        {"id": "g1", "dataset": "bc5cdr", "tokens": ["aspirin", "is", "safe"],
         "gold_spans": [{"start": 0, "end": 1, "labels": ["CHEM_OR_MAT"],
                         "surface": "aspirin", "ignored": []}]}), encoding="utf-8")
    preds = tmp_path / "preds.jsonl"
    preds.write_text(json.dumps(
        {"id": "g1", "predictions": [{"start": 0, "end": 1, "label": "ORGANIC"}]}),
        encoding="utf-8")
    out = tmp_path / "out.json"

    rc = eval_external_preds.main([
        "--golden", str(golden), "--preds", str(preds), "--name", "mismatch",
        "--out", str(out),
    ])
    assert rc == 0

    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["quality"]["overall"]["per_class"]["CHEM_OR_MAT"]["f1"] == pytest.approx(0.0)
    assert result["quality"]["overall"]["class_agnostic"]["f1"] == pytest.approx(1.0)