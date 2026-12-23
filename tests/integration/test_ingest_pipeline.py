"""Integration: ingestion pipeline over committed fixtures (checkpoints, resume,
composite merge, stopword drop, conflicts, snapshot naming)."""

import json
from pathlib import Path

import pytest

from chemmind.config import PipelineConfig
from chemmind.ingestion import (
    SourceSpec,
    dataset_complete,
    ingest,
    load_examples,
    snapshot_name,
)

pytestmark = pytest.mark.integration

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def _ingest_brat(tmp_path, chunk_size=2):
    out = tmp_path / "snap"
    report = ingest(
        [SourceSpec("bratfix", "brat", path=str(FIX / "brat"))],
        out,
        PipelineConfig(chunk_size=chunk_size),
        n_proc=1,
    )
    return out, report


def test_ingest_brat_fixture_spans_and_merges(tmp_path):
    out, report = _ingest_brat(tmp_path)
    assert report.n_examples == 3
    rows = {r["id"]: r for r in load_examples(out)}

    s0 = rows["bratfix:sample:0:0"]
    spans0 = {(s, e): tuple(lbls)
              for s, e, lbls in zip(s0["span_starts"], s0["span_ends"], s0["span_labels"])}
    assert spans0[(0, 1)] == ("INORGANIC",)   # TiO2
    assert spans0[(5, 6)] == ("INORGANIC",)   # Fe3O4

    # composite: polystyrene annotated POLYMER + CHEM_OR_MAT -> one multi-label span
    s1 = rows["bratfix:sample:1:0"]
    comp = [lbls for s, e, lbls in zip(s1["span_starts"], s1["span_ends"],
                                       s1["span_labels"]) if (s, e) == (2, 3)]
    assert len(comp) == 1
    assert set(comp[0]) == {"POLYMER", "CHEM_OR_MAT"}

    # solvent stopword (Ethanol, ORGANIC) dropped at ingestion
    s2 = rows["bratfix:sample:2:0"]
    assert s2["span_starts"] == []
    assert report.stats.get("dropped_stopwords") == 1

    # conflicts.json records the multi-class surface
    conflicts = json.loads((out / "conflicts.json").read_text())
    assert any(c["surface"] == "polystyrene" for c in conflicts)


def test_ingest_writes_chunk_and_dataset_checkpoints(tmp_path):
    out, report = _ingest_brat(tmp_path, chunk_size=2)
    ds_dir = out / "bratfix"
    assert (ds_dir / "_dataset.done").exists()
    chunks = sorted(ds_dir.glob("chunk_*.parquet"))
    dones = sorted(ds_dir.glob("chunk_*.done"))
    assert len(chunks) == 2  # 3 rows / chunk_size 2
    assert len(dones) == len(chunks)
    assert not list(ds_dir.glob("*.tmp*"))


def test_ingest_resume_skips_completed_dataset(tmp_path):
    out = tmp_path / "snap"
    src = [SourceSpec("bratfix", "brat", path=str(FIX / "brat"))]
    ingest(src, out, PipelineConfig(), n_proc=1)
    report2 = ingest(src, out, PipelineConfig(), n_proc=1)
    assert report2.n_examples == 0  # skipped, nothing rewritten
    assert dataset_complete(out, "bratfix")


def test_snapshot_name_stable_and_input_sensitive():
    cfg = PipelineConfig()
    src = [SourceSpec("bratfix", "brat", path="/x")]
    n1 = snapshot_name(cfg, src, {})
    assert n1.startswith("s1_")
    assert snapshot_name(PipelineConfig(), src, {}) == n1
    other = [SourceSpec("other", "brat", path="/y")]
    assert snapshot_name(cfg, other, {}) != n1


def test_all_formats_ingest(tmp_path):
    sources = [
        SourceSpec("biocfix", "bioc", path=str(FIX / "bioc" / "sample.bioc")),
        SourceSpec("conllfix", "conll", path=str(FIX / "conll" / "sample.conll")),
        SourceSpec("matfix", "matscholar_json", path=str(FIX / "matscholar" / "sample.json")),
    ]
    out = tmp_path / "snap"
    report = ingest(sources, out, PipelineConfig(chunk_size=100), n_proc=1)
    assert report.n_examples >= 3
    rows = load_examples(out)
    assert {r["dataset"] for r in rows} == {"biocfix", "conllfix", "matfix"}

    bioc_spans = [lbl for r in rows if r["dataset"] == "biocfix"
                  for lbl in r["span_labels"]]
    assert ["INORGANIC"] in bioc_spans  # TiO2
    conll_spans = [lbl for r in rows if r["dataset"] == "conllfix"
                   for lbl in r["span_labels"]]
    assert conll_spans.count(["INORGANIC"]) == 2  # TiO2 + Fe3O4
    mat_spans = [lbl for r in rows if r["dataset"] == "matfix"
                 for lbl in r["span_labels"]]
    assert ["POLYMER"] in mat_spans  # Polystyrene