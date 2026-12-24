"""Source-format adapters (ADR-1): raw sources -> :class:`RawDoc`.

Formats are forced by each dataset's license/distribution (BRAT for ChEMU,
BioC/PubTator for BC5CDR, CoNLL-BIO for Matscholar, words+ner JSONL for
PolymerAbstracts). Parsers are plain functions in a registry; labels stay RAW
here and are mapped to the taxonomy by the pipeline.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RawAnnotation:
    start: int  # char offset, inclusive
    end: int  # char offset, exclusive
    labels: tuple[str, ...]  # raw source labels (possibly multi-label)


@dataclass(slots=True)
class RawDoc:
    text: str
    dataset: str
    annotations: list[RawAnnotation] = field(default_factory=list)
    doc_id: str = ""


def parse_brat_dir(directory: str | Path) -> list[RawDoc]:
    """BRAT: ``<stem>.txt`` + ``<stem>.ann`` (``T1\\tType start end\\tSurface``)."""
    directory = Path(directory)
    docs: list[RawDoc] = []
    for txt in sorted(directory.glob("*.txt")):
        ann = txt.with_suffix(".ann")
        if not ann.exists():
            continue
        text = txt.read_text(encoding="utf-8")
        annotations: list[RawAnnotation] = []
        for line in ann.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            # BRAT .ann: "T1\tType Start End\tSurface" — label and offsets share
            # the second tab-separated field, space-separated.
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            fields = parts[1].split()
            if len(fields) < 3:
                continue
            label = fields[0]
            offset_fields = fields[1:]
            if ".." in offset_fields[0]:
                s, e = offset_fields[0].split("..", 1)
            elif len(offset_fields) >= 2:
                s, e = offset_fields[0], offset_fields[1]
            else:
                continue
            try:
                start, end = int(s), int(e)
            except ValueError:
                continue
            annotations.append(RawAnnotation(start, end, tuple(label.split("/"))))
        docs.append(RawDoc(text=text, dataset=directory.name, annotations=annotations,
                           doc_id=txt.stem))
    return docs


def _anchor_surface(
    text: str, surface: str, expected_start: int, window: int = 32
) -> tuple[int, int] | None:
    """Locate ``surface`` in ``text`` as close as possible to ``expected_start``.

    The BC5CDR/PubTator BioC annotation carries the annotated mention as its own
    ``<text>`` child — ground truth even when ``<location>`` drifts: some passages
    store document-relative offsets whose ``<passage><offset>`` is off by a few
    characters, and some ``length`` attributes under-count multi-word mentions.
    Returns passage-local ``(start, end)`` sized by the surface, or ``None`` when
    the surface is not found within ``window`` of the expectation — callers drop
    such spans rather than emit one matching no annotated text.
    """
    n = len(surface)
    if n == 0:
        return None
    if expected_start >= 0 and text.startswith(surface, expected_start):
        return (expected_start, expected_start + n)
    lo = max(0, expected_start - window)
    hi = min(len(text), expected_start + window + n)
    best: int | None = None
    idx = text.find(surface, lo, hi)
    while idx != -1:
        if best is None or abs(idx - expected_start) < abs(best - expected_start):
            best = idx
        idx = text.find(surface, idx + 1, hi)
    if best is None:
        return None
    return (best, best + n)


def parse_bioc_file(path: str | Path) -> list[RawDoc]:
    """BioC XML passages with text + offset annotations.

    Supports BioC 3.0 (``<text><plain>``; ``<annotation type=...>`` with
    ``<offset>``/``<len>`` or two ``<offset>``s) and the PubTator-derived
    BC5CDR flavour (direct ``<text>`` node, ``<infon key="type">`` labels,
    ``<location offset='s' length='n'/>``).

    Offset handling: BC5CDR ``<location offset>`` values are DOCUMENT-relative,
    so each is shifted by the passage's ``<offset>`` (its start in the document)
    to become passage-local — without this, every abstract annotation lands
    ``len(title)`` characters late and gold spans fall on English words instead
    of the chemicals. Spans are then anchored to the annotation's ``<text>``
    surface (:func:`_anchor_surface`); spans whose surface cannot be located are
    dropped, so every emitted span matches its annotated mention exactly.
    """
    path = Path(path)
    tree = ET.parse(path)
    root = tree.getroot()
    docs: list[RawDoc] = []
    for passage in root.iter("passage"):
        text_node = passage.find("text")
        if text_node is None:
            continue
        plains = list(text_node.iter("plain"))
        text = "".join((p.text or "") for p in plains) if plains else (text_node.text or "")
        off_node = passage.find("offset")
        passage_offset = 0
        if off_node is not None and off_node.text and off_node.text.strip().isdigit():
            passage_offset = int(off_node.text.strip())
        annotations: list[RawAnnotation] = []
        # <annotations> is a sibling of <text> inside <passage>: iterate the
        # whole passage subtree.
        for ann in passage.iter("annotation"):
            label = ann.get("type", "")
            if not label:
                for infon in ann.iter("infon"):
                    if infon.get("key") == "type":
                        label = (infon.text or "").strip()
                        break
            start: int | None = None
            end: int | None = None
            offsets = [int(o.text) for o in ann.iter("offset") if o.text and o.text.isdigit()]
            length_nodes = [int(o.text) for o in ann.iter("len") if o.text and o.text.isdigit()]
            if len(offsets) >= 2:
                start, end = offsets[0], offsets[1]
            elif offsets and length_nodes:
                start, end = offsets[0], offsets[0] + length_nodes[0]
            if start is None:
                for loc in ann.iter("location"):
                    off, ln = loc.get("offset"), loc.get("length")
                    if off is not None and ln is not None and off.isdigit() and ln.isdigit():
                        start, end = int(off), int(off) + int(ln)
                        break
            if start is None or end is None:
                continue
            start -= passage_offset  # document-relative -> passage-local
            end -= passage_offset
            surf_node = ann.find("text")
            surface = (surf_node.text or "") if surf_node is not None else ""
            if surface:
                anchored = _anchor_surface(text, surface, start)
                if anchored is None:
                    continue  # surface not found near expectation: drop the span
                start, end = anchored
            if end <= start:
                continue
            annotations.append(RawAnnotation(start, end, (label,)))
        docs.append(RawDoc(text=text, dataset=path.stem, annotations=annotations, doc_id=f"{path.stem}:{len(docs)}"))
    return docs


def parse_conll_file(path: str | Path) -> list[RawDoc]:
    """CoNLL-2003 style: token per line, BIO tag in the last column, blank lines
    delimit documents. Char offsets are reconstructed with single-space joins."""
    path = Path(path)
    docs: list[RawDoc] = []
    current_tokens: list[str] = []
    current_tags: list[str] = []

    def flush() -> None:
        if not current_tokens:
            return
        text = " ".join(current_tokens)
        offsets: list[tuple[int, int]] = []
        pos = 0
        for tok in current_tokens:
            start = text.index(tok, pos)
            offsets.append((start, start + len(tok)))
            pos = start + len(tok)
        annotations: list[RawAnnotation] = []
        run_start: int | None = None
        run_labels: list[str] = []
        for i, tag in enumerate(current_tags):
            core = tag.split("-")[-1] if "-" in tag else tag
            if core.upper() == "O":
                if run_start is not None:
                    annotations.append(RawAnnotation(offsets[run_start][0],
                                                     offsets[i - 1][1], tuple(run_labels)))
                    run_start = None
                    run_labels = []
                continue
            if run_start is None:
                run_start = i
                run_labels = []
            if core not in run_labels:
                run_labels.append(core)
        if run_start is not None:
            annotations.append(RawAnnotation(offsets[run_start][0],
                                             offsets[len(current_tags) - 1][1],
                                             tuple(run_labels)))
        docs.append(RawDoc(text=text, dataset=path.stem, annotations=annotations,
                           doc_id=f"{path.stem}:{len(docs)}"))
        current_tokens.clear()
        current_tags.clear()

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            flush()
            continue
        cols = line.split()
        if len(cols) < 2:
            continue
        current_tokens.append(cols[0])
        current_tags.append(cols[-1])
    flush()
    return docs


def parse_matscholar_json(path: str | Path) -> list[RawDoc]:
    """Matscholar-style JSON: ``{"docs": [{"text": ..., "entities": [...]}]}``
    or a top-level list. Entities carry ``start``/``end``/``type`` (or ``label``)."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        items = payload.get("docs") or payload.get("data") or []
    else:
        items = payload
    docs: list[RawDoc] = []
    for i, item in enumerate(items):
        text = item.get("text", "")
        annotations: list[RawAnnotation] = []
        for ent in item.get("entities", item.get("annotations", [])):
            start = ent.get("start")
            end = ent.get("end")
            label = ent.get("type") or ent.get("label") or ""
            if start is None or end is None or end <= start:
                continue
            annotations.append(RawAnnotation(int(start), int(end), (str(label),)))
        docs.append(RawDoc(text=text, dataset=path.stem, annotations=annotations,
                           doc_id=f"{path.stem}:{i}"))
    return docs


def parse_jsonl_ner(path: str | Path) -> list[RawDoc]:
    """JSONL with ``words`` + ``ner`` per line (PolymerAbstracts, Shetty 2023).

    Tags are bare type names or BIO; consecutive tokens sharing the same core
    label form one span. One line = one document.
    """
    path = Path(path)
    docs: list[RawDoc] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        words = obj.get("words") or []
        tags = obj.get("ner") or []
        if not words:
            continue
        text = " ".join(words)
        offsets: list[tuple[int, int]] = []
        pos = 0
        for w in words:
            start = text.index(w, pos)
            offsets.append((start, start + len(w)))
            pos = start + len(w)
        annotations: list[RawAnnotation] = []
        cur_label: str | None = None
        cur_start = cur_end = -1
        for j, tag in enumerate(tags[: len(words)]):
            core = tag.split("-")[-1] if "-" in tag else tag
            if not core or core.upper() == "O":
                if cur_label is not None:
                    annotations.append(
                        RawAnnotation(offsets[cur_start][0], offsets[cur_end][1], (cur_label,))
                    )
                    cur_label = None
                continue
            if cur_label != core:
                if cur_label is not None:
                    annotations.append(
                        RawAnnotation(offsets[cur_start][0], offsets[cur_end][1], (cur_label,))
                    )
                cur_label, cur_start, cur_end = core, j, j
            else:
                cur_end = j
        if cur_label is not None:
            annotations.append(
                RawAnnotation(offsets[cur_start][0], offsets[cur_end][1], (cur_label,))
            )
        docs.append(RawDoc(text=text, dataset=path.stem, annotations=annotations,
                           doc_id=f"{path.stem}:{i}"))
    return docs


def parse_parquet_rows(path: str | Path) -> list[RawDoc]:
    """Re-ingest processed Parquet (columns: ``text``, ``span_starts``,
    ``span_ends``, ``span_labels``). Idempotent re-entry point."""
    import pyarrow.parquet as pq

    path = Path(path)
    table = pq.read_table(path)
    docs: list[RawDoc] = []
    for row in table.to_pylist():
        annotations = [
            RawAnnotation(int(s), int(e), tuple(lbls))
            for s, e, lbls in zip(
                row.get("span_char_starts", []) or [],
                row.get("span_char_ends", []) or [],
                row.get("span_labels", []) or [],
            )
            if int(e) > int(s)
        ]
        docs.append(RawDoc(text=row["text"], dataset=path.stem, annotations=annotations,
                           doc_id=str(row.get("id", len(docs)))))
    return docs


AdapterFn = Callable[[str | Path], list[RawDoc]]

ADAPTERS: dict[str, AdapterFn] = {
    "brat": parse_brat_dir,
    "bioc": parse_bioc_file,
    "conll": parse_conll_file,
    "matscholar_json": parse_matscholar_json,
    "jsonl_ner": parse_jsonl_ner,
    "parquet": parse_parquet_rows,
}


def get_adapter(fmt: str) -> AdapterFn:
    try:
        return ADAPTERS[fmt]
    except KeyError:
        raise ValueError(
            f"unknown ingestion format {fmt!r}; available: {sorted(ADAPTERS)}"
        ) from None


def parse_source(fmt: str, source: str | Path, dataset: str) -> list[RawDoc]:
    """Registry dispatch used by the ingestion process pool."""
    docs = get_adapter(fmt)(source)
    for doc in docs:
        doc.dataset = dataset
    return docs