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


def test_nlm_chem_ingest_maps_chemical_to_chem_or_mat(tmp_path):
    # Regression guard for the s12 NLM-Chem path: _map_annotations normalizes
    # raw labels with .strip().upper(), so the label_map key must be UPPERCASE
    # ("CHEMICAL"). A mixed-case key drops every span as unmapped -> the
    # snapshot would carry text with zero supervision (the first s12 bug).
    out = tmp_path / "s12nlm"
    report = ingest(
        [SourceSpec("nlm-chem", "bioc", path=str(FIX / "bioc" / "nlmchem_sample.bioc"))],
        out,
        PipelineConfig(),
        label_maps={"nlm-chem": {"CHEMICAL": ("CHEM_OR_MAT",)}},
        n_proc=1,
    )
    rows = load_examples(out / "nlm-chem")
    assert rows, "no rows ingested"
    chem_spans = [c for r in rows for sl in r["span_labels"] for c in sl if c == "CHEM_OR_MAT"]
    assert len(chem_spans) >= 2  # Aspirin + ibuprofen mapped to CHEM_OR_MAT
    assert report.stats.get("dropped_unmapped", 0) == 0
    assert all(tuple(r["dataset_mask"]) == (0, 0, 0, 1) for r in rows)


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
    assert n1.startswith("s12_")
    assert snapshot_name(PipelineConfig(), src, {}) == n1
    other = [SourceSpec("other", "brat", path="/y")]
    assert snapshot_name(cfg, other, {}) != n1


def test_all_formats_ingest(tmp_path):
    sources = [
        SourceSpec("biocfix", "bioc", path=str(FIX / "bioc" / "sample.bioc")),
        SourceSpec("conllfix", "conll", path=str(FIX / "conll" / "sample.conll")),
        SourceSpec("matfix", "matscholar_json", path=str(FIX / "matscholar" / "sample.json")),
        SourceSpec("jsonlfix", "jsonl_ner", path=str(FIX / "jsonl_ner" / "sample.jsonl")),
    ]
    out = tmp_path / "snap"
    report = ingest(sources, out, PipelineConfig(chunk_size=100), n_proc=1)
    assert report.n_examples >= 4
    rows = load_examples(out)
    assert {r["dataset"] for r in rows} == {"biocfix", "conllfix", "matfix", "jsonlfix"}

    bioc_spans = [lbl for r in rows if r["dataset"] == "biocfix"
                  for lbl in r["span_labels"]]
    assert ["INORGANIC"] in bioc_spans  # TiO2
    conll_spans = [lbl for r in rows if r["dataset"] == "conllfix"
                   for lbl in r["span_labels"]]
    assert conll_spans.count(["INORGANIC"]) == 2  # TiO2 + Fe3O4
    mat_spans = [lbl for r in rows if r["dataset"] == "matfix"
                 for lbl in r["span_labels"]]
    assert ["POLYMER"] in mat_spans  # Polystyrene
    jsonl_spans = [lbl for r in rows if r["dataset"] == "jsonlfix"
                   for lbl in r["span_labels"]]
    assert ["POLYMER"] in jsonl_spans and ["ORGANIC"] in jsonl_spans


def test_hf_source_uses_spec_dataset_name_for_tier(tmp_path, monkeypatch):
    """download_hf_docs must tag docs with the spec dataset name, so tier
    weights and the output dir key on 'bc5cdr', not the HF repo id."""
    from chemmind.ingestion import pipeline as pl

    def fake_download(repo_id, **kwargs):
        assert kwargs.get("dataset") == "bc5cdr"
        return [
            pl.RawDoc(
                text="TiO2 is an inorganic material.",
                dataset=kwargs.get("dataset") or repo_id,  # mirrors real behavior
                doc_id="0",
                annotations=[pl.RawAnnotation(0, 3, ("INORGANIC",))],
            )
        ]

    monkeypatch.setattr(pl, "download_hf_docs", fake_download)
    out = tmp_path / "snap"
    report = pl.ingest(
        [pl.SourceSpec("bc5cdr", "hf", hf_repo="bigbio/bc5cdr")],
        out,
        PipelineConfig(),
        n_proc=1,
    )
    assert report.n_docs_kept == 1
    assert dataset_complete(out, "bc5cdr")
    rows = load_examples(out)
    assert rows and {r["dataset"] for r in rows} == {"bc5cdr"}
    assert all(r["tier_weight"] == 0.4 for r in rows)  # bc5cdr tier weight 0.4 (V3.1)


def test_hard_negative_and_dataset_mask_columns(tmp_path):
    """RAW= (empty class list) keeps the span as an explicit hard negative."""
    d = tmp_path / "brat"
    d.mkdir()
    (d / "sample.txt").write_text("Aspirin treats headache.", encoding="utf-8")
    (d / "sample.ann").write_text(
        "T1\tCHEMICAL 0 7\tAspirin\nT2\tDISEASE 15 23\theadache\n", encoding="utf-8"
    )
    out = tmp_path / "snap"
    report = ingest(
        [SourceSpec("negfix", "brat", path=str(d))],
        out,
        PipelineConfig(),
        label_maps={"negfix": {"CHEMICAL": (), "DISEASE": ()}},
        n_proc=1,
    )
    rows = load_examples(out)
    assert len(rows) == 1
    # both annotations kept as explicit hard negatives (empty label lists)
    assert rows[0]["span_labels"] == [[], []]
    assert report.stats.get("hard_negative_spans") == 2
    assert rows[0]["dataset_mask"] == [1, 1, 1, 1]  # unknown dataset -> default
    assert rows[0]["split"] in ("train", "val", "test")
    # NEG-only surfaces never enter conflicts.json
    conflicts = json.loads((out / "conflicts.json").read_text())
    assert conflicts == []


def test_split_and_dataset_mask_columns(tmp_path):
    out, report = _ingest_brat(tmp_path)
    rows = load_examples(out)
    assert all(r["split"] in ("train", "val", "test") for r in rows)
    # single-doc fixture -> all rows share the document-level split
    assert len({r["split"] for r in rows}) == 1
    assert all(r["dataset_mask"] == [1, 1, 1, 1] for r in rows)  # unknown dataset
    meta = json.loads((out / "snapshot_meta.json").read_text())
    assert meta["schema"] == 12
    assert "val_fraction" in meta["pipe_cfg"]


def test_conflict_detail_shape(tmp_path):
    out, report = _ingest_brat(tmp_path)
    conflicts = json.loads((out / "conflicts.json").read_text())
    poly = next(c for c in conflicts if c["surface"] == "polystyrene")
    assert poly["classes"] == ["CHEM_OR_MAT", "POLYMER"]
    targets = {(t["dataset"], t["raw"], t["class"]) for t in poly["targets"]}
    assert ("bratfix", "POLYMER", "POLYMER") in targets
    assert ("bratfix", "CHEM_OR_MAT", "CHEM_OR_MAT") in targets