"""Ingestion pipeline (spec §1 phase 0, §3 step 1).

Flow: adapters (ProcessPoolExecutor) -> tier-ordered dedup (MinHash) ->
sentence splitting + chemical tokenisation + feature precompute
(``datasets.map(..., num_proc=N)``) -> chunked ``.parquet`` + ``.done``
checkpoints -> cross-dataset conflict report.

Checkpoint contract: ``<out>/<dataset>/chunk_XXX.parquet`` + ``.done`` per
chunk, ``_dataset.done`` once the dataset is complete; a completed dataset is
skipped on resume.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa

from chemmind.checkpoint import atomic_write_json
from chemmind.config import PipelineConfig
from chemmind.ingestion.adapters import RawAnnotation, RawDoc, parse_source
from chemmind.ingestion.dedup import dedup_docs
from chemmind.ingestion.weak_bridge import apply_weak_bridge, count_span_classes
from chemmind.taxonomy import CLASSES, dataset_mask, tier_weight
from chemmind.text import (
    is_solvent_stopword,
    normalize_unicode,
    split_sentences,
    token_features,
    tokenize,
)

# Processed-snapshot schema generation. s12: V3.4 — adds the NLM-Chem drug /
# chemical NER corpus (CC0; "Chemical" -> CHEM_OR_MAT under dataset_mask
# (0,0,0,1); weak-bridge deliberately NOT enabled, its inorganic-keyword rule
# misfires on this vocabulary) on top of s11. original5 + biomaterials are
# carried verbatim from s11, so their val/test labels stay byte-identical.
# (s11 was the V3.3.1 biomaterials dictionary expansion.) The schema rides
# inside the snapshot_name digest payload, so bumping it also invalidates
# cached snapshot names; resume-safety compares it across snapshots
# (cli/common.py).
SNAPSHOT_SCHEMA = 12

EXAMPLE_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("dataset", pa.string()),
        ("text", pa.string()),
        ("char_offset", pa.int64()),
        ("tokens", pa.list_(pa.string())),
        ("token_starts", pa.list_(pa.int64())),
        ("token_ends", pa.list_(pa.int64())),
        ("buckets", pa.list_(pa.list_(pa.int32()))),
        ("byte_ids", pa.list_(pa.list_(pa.int16()))),
        ("span_starts", pa.list_(pa.int32())),
        ("span_ends", pa.list_(pa.int32())),
        ("span_labels", pa.list_(pa.list_(pa.string()))),
        ("span_ignored", pa.list_(pa.list_(pa.string()))),
        ("span_surfaces", pa.list_(pa.string())),
        ("tier_weight", pa.float64()),
        ("split", pa.string()),
        ("dataset_mask", pa.list_(pa.int8())),
    ]
)


@dataclass(slots=True)
class SourceSpec:
    dataset: str
    fmt: str  # key of ingestion.adapters.ADAPTERS
    path: str | None = None  # local dir/file for the adapter
    hf_repo: str | None = None  # HF repo id (network; needs HF_TOKEN)


@dataclass(slots=True)
class IngestReport:
    snapshot_dir: str
    n_docs_in: int
    n_docs_kept: int
    n_examples: int
    conflicts: list[dict]
    stats: dict[str, int] = field(default_factory=dict)
    weak_bridge: dict = field(default_factory=dict)  # promotion stats + before/after counts


def default_label_map() -> dict[str, tuple[str, ...]]:
    """Identity map over the target classes; extend per dataset via CLI."""
    return {cls: (cls,) for cls in CLASSES}


# Built-in raw-label maps for sources whose raw labels are not target classes.
# An empty class tuple ("NEG") is an explicit hard negative. sofc-exp material
# roles are emitted as CHEM_OR_MAT by the adapter; device/value roles and event
# triggers are emitted as NEG.
BUILTIN_LABEL_MAPS: dict[str, dict[str, tuple[str, ...]]] = {
    "sofc-exp": {"CHEM_OR_MAT": ("CHEM_OR_MAT",), "NEG": ()},
}


def snapshot_name(pipe_cfg: PipelineConfig, sources: Sequence[SourceSpec],
                  label_maps: dict[str, dict[str, tuple[str, ...]]]) -> str:
    """``s<SCHEMA>_<YYYY.MM.DD>_<short_hash>`` (spec convention). The hash covers
    pipeline config, label maps and source specs: any change invalidates cache."""
    import datetime

    payload = json.dumps(
        {
            "schema": SNAPSHOT_SCHEMA,
            "pipe_cfg": pipe_cfg.to_dict(),
            "sources": [
                {"dataset": s.dataset, "fmt": s.fmt, "path": s.path, "hf_repo": s.hf_repo}
                for s in sources
            ],
            "label_maps": {k: {rk: list(rv) for rk, rv in v.items()} for k, v in label_maps.items()},
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:6]
    day = datetime.date.today().strftime("%Y.%m.%d")
    return f"s{SNAPSHOT_SCHEMA}_{day}_{digest}"


def _doc_split(dataset: str, text: str, pipe_cfg: PipelineConfig) -> str:
    """Deterministic document-level train/val/test split.

    SHA-256 of the normalized (unicode-folded, lowercased) document text maps
    to a [0, 10000) bucket; the validation quota -> "val", then the test quota
    -> "test", else "train". Whole documents (all their sentences) share the
    split, so no document leaks across splits. The held-out "test" split is
    never trained on or calibrated against (final Quality Gate / report only).
    """
    key = dataset.strip().lower()
    val_frac = pipe_cfg.val_fraction_overrides.get(key, pipe_cfg.val_fraction)
    test_frac = pipe_cfg.test_fraction_overrides.get(key, pipe_cfg.test_fraction)
    if val_frac <= 0.0 and test_frac <= 0.0:
        return "train"
    norm = normalize_unicode(text).lower()
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10_000
    val_cut = round(val_frac * 10_000)
    test_cut = val_cut + round(test_frac * 10_000)
    if bucket < val_cut:
        return "val"
    if bucket < test_cut:
        return "test"
    return "train"


def _map_annotations(
    text: str,
    annotations: Sequence[Sequence],
    label_map: dict[str, tuple[str, ...]],
    sent_offset: int,
    sent_len: int,
    stats: dict[str, int],
    dataset: str,
) -> tuple[list[tuple[int, int, tuple[str, ...], tuple[str, ...]]], list[dict]]:
    """Char-anchored annotations -> (sentence-local char spans with classes and
    per-span ignored classes, conflict records). Spans are clipped to the
    sentence window.

    A raw label present in ``label_map`` with an empty class tuple is an
    explicit hard negative: the span is kept with zero target classes.
    Raw labels absent from the map are dropped (``dropped_unmapped``).
    A raw label ``MONOMER`` (polymerabstracts) marks an organic molecule
    annotated as CHEM_OR_MAT; supervising ORGANIC=0 on it is a contradictory
    negative gradient, so ``ORGANIC`` is added to the span's ignored classes.
    Conflict records carry dataset + raw label + target class (or ``NEG``).
    """
    out: list[tuple[int, int, tuple[str, ...], tuple[str, ...]]] = []
    conflicts: list[dict] = []
    for ann in annotations:
        cs, ce = int(ann["start"]), int(ann["end"])
        raw_labels = ann.get("labels") or ()
        # Clip to the sentence window.
        cs = max(cs, sent_offset)
        ce = min(ce, sent_offset + sent_len)
        if ce <= cs:
            continue
        explicit: list[tuple[str, tuple[str, ...]]] = []
        for lbl in raw_labels:
            key = str(lbl).strip().upper()
            if key in label_map:
                explicit.append((key, label_map[key]))
        if not explicit:
            stats["dropped_unmapped"] = stats.get("dropped_unmapped", 0) + 1
            continue
        local_surface = text[cs - sent_offset : ce - sent_offset].strip()
        if is_solvent_stopword(local_surface):
            stats["dropped_stopwords"] = stats.get("dropped_stopwords", 0) + 1
            continue
        mapped: set[str] = set()
        ignored: set[str] = set()
        for raw, classes in explicit:
            mapped.update(classes)
            if raw == "MONOMER":
                ignored.add("ORGANIC")
            for cls in sorted(classes):
                conflicts.append(
                    {"surface": local_surface, "class": cls, "dataset": dataset, "raw": raw}
                )
            if not classes:
                conflicts.append(
                    {"surface": local_surface, "class": "NEG", "dataset": dataset, "raw": raw}
                )
        ignored -= mapped  # a positively-supervised class is never ignored
        out.append((
            cs - sent_offset,
            ce - sent_offset,
            tuple(sorted(mapped)),
            tuple(sorted(ignored)),
        ))
    return out, conflicts


def _char_span_to_token_span(
    tokens: Sequence, cs: int, ce: int
) -> tuple[int, int] | None:
    """First/last token indices overlapping char range [cs, ce); None if none."""
    first = last = -1
    for i, tok in enumerate(tokens):
        if tok.end > cs:
            first = i
            break
    if first < 0:
        return None
    for i in range(first, len(tokens)):
        if tokens[i].start < ce:
            last = i
        else:
            break
    return first, last + 1


def _token_text_offsets(tokens: Sequence) -> tuple[list[int], list[int]]:
    """Char offsets of each token within the stored ``text`` field
    (``" ".join(t.text for t in tokens)``).

    Replaces the previous ``t.start - sent.char_offset``, which double-subtracted
    the sentence offset (``t.start`` is already sentence-local because
    ``tokenize`` runs on ``sent.text``) and produced negative ``token_starts``
    (e.g. 4238/4890 polymerabstracts rows). Offsets into the stored normalized
    text are always >= 0 and consistent with ``text``. Training/metrics are
    unaffected (they use token indices, buckets and byte_ids); only surface
    reconstruction from the stored text relies on these fields.
    """
    starts: list[int] = []
    ends: list[int] = []
    pos = 0
    for t in tokens:
        starts.append(pos)
        pos += len(t.text)
        ends.append(pos)
        pos += 1  # single-space separator in the stored join
    return starts, ends


def _process_doc(
    job: dict,
    label_map: dict[str, tuple[str, ...]],
    pipe_cfg: PipelineConfig,
) -> dict:
    """Top-level (picklable) worker: one doc -> example rows + conflicts + stats."""
    stats: dict[str, int] = defaultdict(int)
    text = job["text"]
    annotations = job.get("annotations", [])
    dataset = job["dataset"]
    doc_id = job.get("doc_id", "")
    split = _doc_split(dataset, text, pipe_cfg)
    dmask = list(dataset_mask(dataset))

    rows: list[dict] = []
    conflicts: list[dict] = []
    sentences = split_sentences(text)
    for sent_i, sent in enumerate(sentences):
        sent_tokens = tokenize(sent.text)
        if not sent_tokens:
            continue
        spans, sent_conflicts = _map_annotations(
            sent.text, annotations, label_map, sent.char_offset, len(sent.text), stats, dataset
        )
        conflicts.extend(sent_conflicts)
        # char span -> token span, then merge labels + ignored of identical spans.
        merged: dict[tuple[int, int], set[str]] = defaultdict(set)
        merged_ignore: dict[tuple[int, int], set[str]] = defaultdict(set)
        merged_surface: dict[tuple[int, int], str] = {}
        for cs, ce, classes, ignored in spans:
            tspan = _char_span_to_token_span(sent_tokens, cs, ce)
            if tspan is None:
                stats["dropped_no_tokens"] += 1
                continue
            merged[tspan].update(classes)
            merged_ignore[tspan].update(ignored)
            if tspan not in merged_surface:
                ts0, te0 = tspan
                # token offsets are sentence-local: index sent.text directly.
                s_start = sent_tokens[ts0].start
                s_end = sent_tokens[te0 - 1].end
                merged_surface[tspan] = sent.text[s_start:s_end]
        n_tokens = len(sent_tokens)
        chunks: list[tuple[int, int]] = []
        if n_tokens <= pipe_cfg.t_max:
            chunks.append((0, n_tokens))
        else:
            for i0 in range(0, n_tokens, pipe_cfg.t_max):
                chunks.append((i0, min(i0 + pipe_cfg.t_max, n_tokens)))
        for chunk_i, (i0, i1) in enumerate(chunks):
            chunk_tokens = sent_tokens[i0:i1]
            span_starts: list[int] = []
            span_ends: list[int] = []
            span_labels: list[list[str]] = []
            span_ignored: list[list[str]] = []
            span_surfaces: list[str] = []
            for (ts, te), classes in sorted(merged.items()):
                lts, lte = ts - i0, te - i0  # clip to chunk
                lts = max(lts, 0)
                lte = min(lte, i1 - i0)
                if lte <= lts:
                    stats["dropped_clip_empty"] += 1
                    continue
                span_starts.append(lts)
                span_ends.append(lte)
                span_labels.append(list(classes))
                span_ignored.append(sorted(merged_ignore[(ts, te)]))
                span_surfaces.append(merged_surface.get((ts, te), ""))
                if not classes:
                    stats["hard_negative_spans"] += 1
            buckets, byte_ids = token_features(
                chunk_tokens,
                num_buckets=100_000,
                max_bytes=pipe_cfg.max_bytes,
                min_subword=pipe_cfg.min_subword,
                max_subword=pipe_cfg.max_subword,
            )
            token_starts, token_ends = _token_text_offsets(chunk_tokens)
            rows.append(
                {
                    "id": f"{dataset}:{doc_id}:{sent_i}:{chunk_i}",
                    "dataset": dataset,
                    "text": " ".join(t.text for t in chunk_tokens),
                    "char_offset": chunk_tokens[0].start + sent.char_offset,
                    "tokens": [t.text for t in chunk_tokens],
                    "token_starts": token_starts,
                    "token_ends": token_ends,
                    "buckets": buckets,
                    "byte_ids": byte_ids,
                    "span_starts": span_starts,
                    "span_ends": span_ends,
                    "span_labels": span_labels,
                    "span_ignored": span_ignored,
                    "span_surfaces": span_surfaces,
                    "tier_weight": tier_weight(dataset),
                    "split": split,
                    "dataset_mask": dmask,
                }
            )
    return {"examples": rows, "conflicts": conflicts, "stats": dict(stats)}


def _write_chunk(rows: list[dict], chunk_path: Path) -> None:
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    batch = pa.RecordBatch.from_pylist(rows, schema=EXAMPLE_SCHEMA)
    table = pa.Table.from_batches([batch], schema=EXAMPLE_SCHEMA)
    import pyarrow.parquet as pq

    tmp = chunk_path.with_name(chunk_path.name + f".tmp{os.getpid()}")
    pq.write_table(table, tmp)
    os.replace(tmp, chunk_path)


def _write_dataset_chunks(
    rows: list[dict], dataset: str, dataset_dir: Path, chunk_size: int
) -> int:
    """Chunked .parquet + .done checkpoints; returns number of rows written."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    done_marker = dataset_dir / "_dataset.done"
    if done_marker.exists():
        return -1  # skipped: dataset already complete
    # Clear stale partial state from an interrupted run (deterministic rewrite).
    for stale in list(dataset_dir.glob("chunk_*.parquet")) + list(dataset_dir.glob("chunk_*.done")):
        stale.unlink()
    n_written = 0
    chunk_i = 0
    for i in range(0, len(rows), chunk_size):
        chunk = rows[i : i + chunk_size]
        chunk_path = dataset_dir / f"chunk_{chunk_i:03d}.parquet"
        _write_chunk(chunk, chunk_path)
        atomic_write_json({"chunk": chunk_i, "rows": len(chunk)},
                          dataset_dir / f"chunk_{chunk_i:03d}.done")
        n_written += len(chunk)
        chunk_i += 1
    atomic_write_json({"dataset": dataset, "rows": n_written, "chunks": chunk_i}, done_marker)
    return n_written


def dataset_complete(out_dir: Path, dataset: str) -> bool:
    return (out_dir / dataset / "_dataset.done").exists()


def _filter_sofc_rows(rows: list[dict]) -> list[dict]:
    """sofc-exp is ~97% empty on train (rows with no positive span). Keep every
    positive row plus a deterministic 1:1 sample of negative rows per split so
    hard negatives do not drown the supervision. Val/test are cleaned identically.
    """
    by_split: dict[str, list[dict]] = {}
    for r in rows:
        by_split.setdefault(r.get("split", "train"), []).append(r)
    out: list[dict] = []
    for split in sorted(by_split):
        srows = by_split[split]
        pos = [r for r in srows if any(r["span_labels"])]
        neg = sorted((r for r in srows if not any(r["span_labels"])), key=lambda r: r["id"])
        out.extend(pos)
        out.extend(neg[: len(pos)])
    return out


def ingest(
    sources: Sequence[SourceSpec],
    out_dir: str | Path,
    pipe_cfg: PipelineConfig | None = None,
    label_maps: dict[str, dict[str, tuple[str, ...]]] | None = None,
    n_proc: int | None = None,
    max_docs_per_source: int | None = None,
    release_dir: str | Path | None = None,
    control_path: str | Path | None = None,
) -> IngestReport:
    """Full ingestion: parse -> tier-ordered dedup -> process -> chunk checkpoints.

    Local sources are parsed in a ProcessPoolExecutor; processing uses
    ``datasets.map(..., num_proc=N)``. Completed datasets are skipped on resume.
    ``fmt="biomaterials"`` sources bypass the RawDoc/dedup path entirely: the
    token-direct adapter (``ingestion.biomaterials``) does its own dictionary
    selection, 70/15/15 hash split and V3.1.0 false-negative protection pass
    (``release_dir`` -> ``<release_dir>/current/model.pt``, required for those
    sources; ``control_path`` -> qualitative-test sentences to exclude).
    """
    import datasets as hf_datasets

    pipe_cfg = pipe_cfg or PipelineConfig()
    label_maps = label_maps or {}
    if n_proc is None:
        n_proc = max(1, min(8, (os.cpu_count() or 2) // 2))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Parse raw sources (CPU multiprocessing for local adapters).
    # fmt="biomaterials" sources are handled by their own adapter below.
    bio_sources = [s for s in sources if s.fmt == "biomaterials"]
    other_sources = [s for s in sources if s.fmt != "biomaterials"]
    all_docs: list[RawDoc] = []
    local_sources = [s for s in other_sources if s.path]
    if local_sources:
        if n_proc > 1 and len(local_sources) > 1:
            with ProcessPoolExecutor(max_workers=min(n_proc, len(local_sources))) as ex:
                futures = {
                    ex.submit(parse_source, s.fmt, s.path, s.dataset): s for s in local_sources
                }
                for fut in as_completed(futures):
                    all_docs.extend(fut.result())
        else:
            for s in local_sources:
                all_docs.extend(parse_source(s.fmt, s.path, s.dataset))
    for s in other_sources:
        if s.hf_repo:
            # dataset=s.dataset: tier weights and the per-dataset output dir key
            # on the spec name (e.g. "bc5cdr"), not the HF repo id.
            all_docs.extend(
                download_hf_docs(s.hf_repo, max_docs=max_docs_per_source, dataset=s.dataset)
            )

    n_docs_in = len(all_docs)

    # 2. Tier-ordered dedup: the kept copy is the highest-tier occurrence.
    all_docs.sort(key=lambda d: (-tier_weight(d.dataset), d.dataset, d.doc_id))
    kept = dedup_docs(all_docs, pipe_cfg.dedup_threshold, pipe_cfg.num_hashes)

    # 3. Process per dataset (datasets.map, num_proc) + chunk checkpoints.
    per_dataset: dict[str, list[RawDoc]] = defaultdict(list)
    for doc in kept:
        per_dataset[doc.dataset].append(doc)

    total_stats: dict[str, int] = defaultdict(int)
    all_conflicts: list[dict] = []
    wb_audit: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )
    n_examples = 0
    for dataset in sorted(per_dataset):
        dataset_dir = out_dir / dataset
        if dataset_complete(dataset_dir.parent, dataset):
            continue  # resume: dataset already checkpointed
        docs = per_dataset[dataset]
        # Annotations as dicts: pyarrow infers list<struct<start,end,labels>>;
        # heterogeneous tuples would fail inference ("cannot mix list and non-list").
        jobs = [
            {
                "text": normalize_unicode(doc.text),
                "dataset": dataset,
                "doc_id": doc.doc_id,
                "annotations": [
                    {"start": a.start, "end": a.end, "labels": list(a.labels)}
                    for a in doc.annotations
                ],
            }
            for doc in docs
        ]
        ds = hf_datasets.Dataset.from_list(jobs)
        label_map = (
            label_maps.get(dataset)
            or BUILTIN_LABEL_MAPS.get(dataset)
            or default_label_map()
        )
        worker = functools.partial(_process_doc, label_map=label_map, pipe_cfg=pipe_cfg)
        processed = ds.map(
            worker,
            num_proc=n_proc if n_proc > 1 else None,
            desc=f"process {dataset}",
        )
        rows: list[dict] = []
        for item in processed:
            rows.extend(item["examples"])
            all_conflicts.extend(item["conflicts"])
            for k, v in item["stats"].items():
                total_stats[k] += v
        if dataset == "sofc-exp":
            rows = _filter_sofc_rows(rows)
        # Weak-Bridge Promoter: lift gold CHEM_OR_MAT spans to ORGANIC/INORGANIC
        # on TRAIN rows of weak-bridge datasets only (val/test stay human-only).
        before_counts = count_span_classes(rows)
        rows, wb_stats = apply_weak_bridge(rows)
        after_counts = count_span_classes(rows)
        for split, cls_counts in before_counts.items():
            for cls, n in cls_counts.items():
                wb_audit[split][cls][0] += n
        for split, cls_counts in after_counts.items():
            for cls, n in cls_counts.items():
                wb_audit[split][cls][1] += n
        for k, v in wb_stats.items():
            total_stats[k] += v
        n_written = _write_dataset_chunks(rows, dataset, dataset_dir, pipe_cfg.chunk_size)
        if n_written >= 0:
            n_examples += n_written

    # 3b. Biomaterials: token-direct adapter (own selection + V3.1.0
    # protection pass; no RawDoc/dedup path, no weak-bridge).
    for s in bio_sources:
        dataset = s.dataset
        dataset_dir = out_dir / dataset
        if dataset_complete(out_dir, dataset):
            continue  # resume: dataset already checkpointed
        if release_dir is None:
            raise ValueError(
                f"source {dataset!r} (fmt=biomaterials) requires release_dir: the "
                "V3.1.0 false-negative protection pass needs the release model"
            )
        from chemmind.ingestion.biomaterials import (
            build_biomaterials_rows,
            load_control_texts,
            load_hf_texts,
            make_release_predictor,
        )

        repo = s.hf_repo or s.path
        texts = load_hf_texts(repo, max_rows=max_docs_per_source)
        predict = make_release_predictor(release_dir)
        control_texts = load_control_texts(control_path) if control_path else []
        bio_stats: dict[str, int] = {}
        rows = build_biomaterials_rows(
            texts,
            predict,
            pipe_cfg=pipe_cfg,
            control_texts=control_texts,
            stats_out=bio_stats,
        )
        n_written = _write_dataset_chunks(rows, dataset, dataset_dir, pipe_cfg.chunk_size)
        if n_written >= 0:
            n_examples += n_written
            total_stats.update({f"bio_{k}": v for k, v in bio_stats.items()})

    # 4. Conflict report + snapshot metadata.
    conflicts = aggregate_conflicts(all_conflicts, pipe_cfg.top_conflicts)
    atomic_write_json(conflicts, out_dir / "conflicts.json")
    atomic_write_json(
        {
            "schema": SNAPSHOT_SCHEMA,
            "pipe_cfg": pipe_cfg.to_dict(),
            "n_docs_in": n_docs_in,
            "n_docs_kept": len(kept),
            "n_examples": n_examples,
            "n_conflicts": len(conflicts),
            "weak_bridge_counts": {s: dict(cc) for s, cc in wb_audit.items()},
        },
        out_dir / "snapshot_meta.json",
    )
    return IngestReport(
        snapshot_dir=str(out_dir),
        n_docs_in=n_docs_in,
        n_docs_kept=len(kept),
        n_examples=n_examples,
        conflicts=conflicts,
        stats=dict(total_stats),
        weak_bridge={
            "counts": {s: dict(cc) for s, cc in wb_audit.items()},
            "promotions": {k: v for k, v in total_stats.items() if k.startswith("wb_")},
        },
    )


def load_examples(snapshot_dir: str | Path) -> list[dict]:
    """All processed example rows from a snapshot directory (sorted, deterministic)."""
    import pyarrow.parquet as pq

    snapshot_dir = Path(snapshot_dir)
    rows: list[dict] = []
    for parquet in sorted(snapshot_dir.rglob("chunk_*.parquet")):
        rows.extend(pq.read_table(parquet).to_pylist())
    return rows


def aggregate_conflicts(conflict_records: Sequence[dict], top_n: int) -> list[dict]:
    """Top-N surface forms annotated with >1 target across the corpus.

    Targets are class names plus the pseudo-class ``NEG`` (explicit hard
    negatives), so a surface that is a chemical in one dataset and a hard
    negative in another is reported. Entries carry per-annotation ``targets``
    detail (dataset + raw label + target class).
    """
    by_surface: dict[str, dict] = defaultdict(
        lambda: {"classes": set(), "n": 0, "targets": []}
    )
    for rec in conflict_records:
        entry = by_surface[rec["surface"]]
        entry["classes"].add(rec["class"])
        entry["n"] += 1
        entry["targets"].append(
            {"dataset": rec.get("dataset", "?"), "raw": rec.get("raw", "?"), "class": rec["class"]}
        )
    multi = [
        {
            "surface": s,
            "classes": sorted(e["classes"]),
            "n_annotations": e["n"],
            "targets": e["targets"],
        }
        for s, e in by_surface.items()
        if len(e["classes"]) > 1
    ]
    multi.sort(key=lambda r: (-len(r["classes"]), -r["n_annotations"], r["surface"]))
    return multi[:top_n]


def _sofc_annotations(out: dict) -> list[tuple[int, int, tuple[str, ...]]]:
    """sofc-exp event-extraction rows -> annotations.

    MATERIAL roles (``*material``, ``fuel used``) -> ``CHEM_OR_MAT``; DEVICE and
    VALUE roles + event triggers (the experiment verb) -> ``NEG`` (explicit hard
    negative). Offsets are char-anchored into the row ``input`` text.
    """
    anns: list[tuple[int, int, tuple[str, ...]]] = []
    for ev_list in (out.get("events") or {}).values():
        for ev in ev_list:
            trig = ev.get("trigger") or {}
            ts, te = trig.get("start"), trig.get("end")
            if ts is not None and te is not None and te > ts:
                anns.append((int(ts), int(te), ("NEG",)))
            for arg in ev.get("arguments") or []:
                role = str(arg.get("role", "")).strip().lower()
                s, e = arg.get("start"), arg.get("end")
                if s is None or e is None or e <= s:
                    continue
                if role.endswith("material") or role == "fuel used":
                    anns.append((int(s), int(e), ("CHEM_OR_MAT",)))
                else:
                    anns.append((int(s), int(e), ("NEG",)))
    return anns


def download_hf_docs(
    repo_id: str,
    split: str = "train",
    text_col: str = "text",
    max_docs: int | None = None,
    dataset: str | None = None,
) -> list[RawDoc]:
    """HF datasets download (network; ``HF_TOKEN`` must be in the environment).

    Handles the common entity shapes: ``entities`` as dict-of-lists or list of
    dicts with ``start``/``end``/``label`` (or ``type``). ``dataset`` names the
    tier bucket/output dir (defaults to ``repo_id``).
    """
    from datasets import load_dataset  # lazy: import requires HF_TOKEN injected

    ds = load_dataset(repo_id, split=split)
    docs: list[RawDoc] = []
    for i, row in enumerate(ds):
        if max_docs is not None and i >= max_docs:
            break
        out = row.get("output")
        if isinstance(out, dict) and isinstance(out.get("events"), dict):
            # sofc-exp event-extraction schema (open-mixb/sofc-exp): material
            # roles -> CHEM_OR_MAT; device/value roles + triggers -> NEG.
            text = row.get("input") or row.get(text_col) or ""
            annotations = _sofc_annotations(out)
        else:
            text = row.get(text_col) or ""
            annotations = []
            ents = row.get("entities")
            if isinstance(ents, dict):
                starts = ents.get("start", [])
                ends = ents.get("end", [])
                labels = ents.get("label", ents.get("type", []))
                if isinstance(labels, str):
                    labels = [labels] * len(starts)
                for s, e, lbl in zip(starts, ends, labels):
                    if e > s:
                        annotations.append((int(s), int(e), (str(lbl),)))
            elif isinstance(ents, list):
                for ent in ents:
                    s, e = ent.get("start"), ent.get("end")
                    lbl = ent.get("label") or ent.get("type") or ""
                    if s is not None and e is not None and e > s:
                        annotations.append((int(s), int(e), (str(lbl),)))
        docs.append(
            RawDoc(
                text=text,
                dataset=dataset or repo_id,
                doc_id=str(i),
                annotations=[RawAnnotation(s, e, lbls) for (s, e, lbls) in annotations],
            )
        )
    return docs