"""``chemmind-ingest`` — parse sources, dedup, checkpoint processed parquet."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from chemmind.cli.common import bootstrap, parse_label_maps, parse_source_spec
from chemmind.config import PipelineConfig
from chemmind.ingestion.pipeline import ingest, snapshot_name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chemmind-ingest",
        description="Ingest annotated sources into a checkpointed parquet snapshot.",
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        metavar="DATASET:FMT:PATH",
        help="repeatable; FMT in {brat,bioc,conll,matscholar_json,jsonl_ner,parquet}; "
        "or DATASET:hf:REPO_ID for Hugging Face downloads; or "
        "biomaterials:biomaterials:REPO_ID for the token-direct biomaterials "
        "adapter (V3.2; needs --release-dir for the V3.1.0 protection pass)",
    )
    parser.add_argument("--out", type=Path, default=None,
                        help="output snapshot dir (default: data/processed/s<schema>_<date>_<hash>)")
    parser.add_argument("--n-proc", type=int, default=None,
                        help="CPU processes for parsing/processing (default min(8, cpu//2))")
    parser.add_argument("--t-max", type=int, default=256)
    parser.add_argument("--max-bytes", type=int, default=24)
    parser.add_argument("--dedup-threshold", type=float, default=0.8)
    parser.add_argument("--num-hashes", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--label-map", action="append", default=None,
                        metavar="DATASET:RAW=CLASS1,CLASS2;RAW2=CLASS3",
                        help="repeatable; 'RAW=' (empty class list) marks the raw "
                        "label as an explicit hard negative (span kept, zero targets); "
                        "unlisted raw labels are dropped")
    parser.add_argument("--max-docs", type=int, default=None,
                        help="cap docs per HF source (smoke runs)")
    parser.add_argument("--release-dir", type=Path,
                        default=Path("artifacts/releases"),
                        help="released package root for the biomaterials V3.1.0 "
                        "false-negative protection pass (<dir>/current/model.pt)")
    parser.add_argument("--control-sentences", type=Path,
                        default=Path("data/control_sentences.jsonl"),
                        help="qualitative-test sentences excluded from the "
                        "biomaterials selection (near-duplicate guard)")
    args = parser.parse_args(argv)

    bootstrap()
    pipe_cfg = PipelineConfig(
        t_max=args.t_max,
        max_bytes=args.max_bytes,
        dedup_threshold=args.dedup_threshold,
        num_hashes=args.num_hashes,
        chunk_size=args.chunk_size,
    )
    sources = [parse_source_spec(s) for s in args.source]
    label_maps = parse_label_maps(args.label_map)
    out = args.out
    if out is None:
        out = Path("data/processed") / snapshot_name(pipe_cfg, sources, label_maps)

    report = ingest(
        sources,
        out,
        pipe_cfg,
        label_maps=label_maps,
        n_proc=args.n_proc,
        max_docs_per_source=args.max_docs,
        release_dir=args.release_dir,
        control_path=args.control_sentences,
    )
    print(json.dumps({
        "snapshot_dir": report.snapshot_dir,
        "n_docs_in": report.n_docs_in,
        "n_docs_kept": report.n_docs_kept,
        "n_examples": report.n_examples,
        "n_conflicts": len(report.conflicts),
        "conflicts_top": report.conflicts[:5],
        "stats": report.stats,
        "weak_bridge": report.weak_bridge,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())