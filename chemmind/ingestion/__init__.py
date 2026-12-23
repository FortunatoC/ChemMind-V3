"""Ingestion: format adapters, MinHash dedup, checkpointed pipeline."""

from chemmind.ingestion.adapters import (
    ADAPTERS,
    RawAnnotation,
    RawDoc,
    get_adapter,
    parse_brat_dir,
    parse_bioc_file,
    parse_conll_file,
    parse_matscholar_json,
    parse_parquet_rows,
    parse_source,
)
from chemmind.ingestion.dedup import dedup_docs, exact_hash, minhash_signatures
from chemmind.ingestion.pipeline import (
    EXAMPLE_SCHEMA,
    IngestReport,
    SourceSpec,
    aggregate_conflicts,
    dataset_complete,
    default_label_map,
    download_hf_docs,
    ingest,
    load_examples,
    snapshot_name,
)

__all__ = [
    "ADAPTERS",
    "EXAMPLE_SCHEMA",
    "IngestReport",
    "RawAnnotation",
    "RawDoc",
    "SourceSpec",
    "aggregate_conflicts",
    "dataset_complete",
    "default_label_map",
    "dedup_docs",
    "download_hf_docs",
    "exact_hash",
    "get_adapter",
    "ingest",
    "load_examples",
    "minhash_signatures",
    "parse_brat_dir",
    "parse_bioc_file",
    "parse_conll_file",
    "parse_matscholar_json",
    "parse_parquet_rows",
    "parse_source",
    "snapshot_name",
]