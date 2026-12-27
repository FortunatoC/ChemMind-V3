"""V3.8 — build the unlabeled SSL pre-training corpus with leak-free dedup.

The V3.7 SSL run pre-trained on the 37.9k ``train`` rows of the s14 snapshot
only. V3.8 expands the unlabeled pool ~4x with domain-adjacent text, under a
ZERO-leakage rule: nothing that overlaps the held-out evaluation surfaces may
enter the corpus.

Sources (unlabeled text only — NO gold spans are read or stored):
  1. ``s14-train``: every ``train`` row of the snapshot (all datasets; this
     includes the nlm-chem and sofc-exp train sentences that carry no
     supervised NER signal but are ideal SSL text).
  2. ``bio-materials-60K``: ``lamm-mit/bio-materials-text-60K`` (HF cache),
     sentences with T <= 256 tokens; longer rows are sentence-split and only
     the clean pieces are kept.
  3. ``polydb-train``: raw ``train`` document bodies of
     ``Ayodele01/PolyDB-SFT-Open`` (sentence-split, T <= 256). Train-only
     source; the supervised polydb-organic rows are mined from the same docs,
     so the dedup below re-checks them against every held-out surface.
  4. ``sofc-raw``: raw ``train`` ``input`` documents of ``open-mixb/sofc-exp``
     (sentence-split, T <= 256). (Raw ``bigbio/nlmchem`` is unreachable
     offline; the snapshot's nlm-chem train rows already cover that corpus.)

Purity rule (exact match + MinHash near-dup):
  A candidate is dropped when its exact normalized hash hits the exclusion set
  (ALL s14 ``val``+``test`` rows, ``pareto_golden_200.jsonl``,
  ``control_sentences.jsonl``), or when its MinHash signature (128 hashes,
  token 3-shingles — the repo's deterministic xxh64 family in
  ``chemmind.ingestion.dedup``) reaches estimated Jaccard >= 0.7 against any
  exclusion doc. Near-dup blocking uses deterministic banding (32 bands x 4
  rows = 128 hashes): a true J >= 0.7 pair shares a band with prob
  1 - (1 - 0.7^4)^32 ~ 99.98%, and every band hit is then verified with the
  MinHash-estimated Jaccard, so the threshold is applied on the estimate
  (conservative: pairs a bit below 0.7 can also be dropped, never the
  reverse). The same candidate texts are never de-duplicated against each
  other (only against the exclusion set) — intra-corpus duplicates are
  harmless for masked-LM-style SSL.

Source budget (V3.8 target ~150-180k sentences): two sources over-yield once
sentence-split, so the builder caps them by seeded sampling BEFORE dedup
(``--cap SOURCE=N``; ``--cap none`` disables; deterministic via ``--seed``):
  - bio-materials-60K: rows are long (median ~300 tokens) -> ~630k fragments;
    capped at 86k so ~80k survive dedup (the 80-100k target for this source).
  - polydb-train: the 1081 raw docs are huge DB records -> ~165 fragments
    each (~178k total); capped at 50k so the whole corpus lands ~150-180k.

Output: ``--out`` parquet ``{id, source, text, tokens}`` + a JSON report
sidecar (``<stem>_report.json``) with per-source collected/kept/exact/near
counts. Pre-training reads it via ``scripts/pretrain_ssl.py --corpus``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from chemmind.ingestion.dedup import estimated_jaccard, exact_hash, minhash_signatures
from chemmind.ingestion.pipeline import load_examples
from chemmind.ingestion.polydb import load_polydb_docs
from chemmind.text import normalize_unicode, split_sentences, tokenize

MAX_TOKENS = 256
NUM_HASHES = 128
DEDUP_THRESHOLD = 0.7
BANDS = 32  # 32 bands x 4 rows = 128 hashes (see module docstring)
ROWS_PER_BAND = NUM_HASHES // BANDS
_CHUNK = 8192  # candidates per minhash_signatures batch


def _pieces(text: str) -> list[tuple[str, list[str]]]:
    """Normalized text -> clean (text, token-strings) pieces with T <= MAX_TOKENS.

    Whole text when it already fits; otherwise sentence-split and keep only
    the pieces that fit. Short/degenerate pieces (T == 0) are dropped.
    """
    norm = normalize_unicode(text)
    toks = tokenize(norm)
    if 0 < len(toks) <= MAX_TOKENS:
        return [(norm, [t.text for t in toks])]
    out: list[tuple[str, list[str]]] = []
    for sent in split_sentences(norm):
        st = tokenize(sent.text)
        if 0 < len(st) <= MAX_TOKENS:
            out.append((sent.text, [t.text for t in st]))
    return out


def collect_snapshot_train(snapshot_dir: str | Path) -> list[tuple[str, str, list[str]]]:
    """Source 1: snapshot ``train`` rows (already normalized + tokenized)."""
    rows = load_examples(Path(snapshot_dir))
    out: list[tuple[str, str, list[str]]] = []
    for r in rows:
        if r.get("split") != "train":
            continue
        toks = list(r.get("tokens") or [])
        if 0 < len(toks) <= MAX_TOKENS:
            out.append(("s14-train", r["text"], toks))
    return out


def collect_bio_materials() -> list[tuple[str, str, list[str]]]:
    """Source 2: lamm-mit/bio-materials-text-60K (HF datasets cache)."""
    from datasets import load_dataset

    ds = load_dataset("lamm-mit/bio-materials-text-60K")
    out: list[tuple[str, str, list[str]]] = []
    for row in ds["train"]:
        for text, toks in _pieces(str(row.get("text", ""))):
            out.append(("bio-materials-60K", text, toks))
    return out


def collect_polydb() -> list[tuple[str, str, list[str]]]:
    """Source 3: PolyDB-SFT-Open train document bodies (sentence-split)."""
    docs = load_polydb_docs()
    out: list[tuple[str, str, list[str]]] = []
    for doc in docs:
        for text, toks in _pieces(str(doc.get("text", ""))):
            out.append(("polydb-train", text, toks))
    return out


def collect_sofc_raw() -> list[tuple[str, str, list[str]]]:
    """Source 4: open-mixb/sofc-exp train ``input`` documents (sentence-split)."""
    from datasets import load_dataset

    ds = load_dataset("open-mixb/sofc-exp")
    out: list[tuple[str, str, list[str]]] = []
    for row in ds["train"]:
        for text, toks in _pieces(str(row.get("input", ""))):
            out.append(("sofc-raw", text, toks))
    return out


def collect_exclusion(
    snapshot_dir: str | Path, golden: str | Path, control: str | Path
) -> list[str]:
    """Held-out surfaces: s14 val+test rows + golden-200 + control sentences.

    Exact-deduplicated among themselves (the same held-out text listed twice
    would only waste signature slots).
    """
    texts: list[str] = []
    rows = load_examples(Path(snapshot_dir))
    texts.extend(r["text"] for r in rows if r.get("split") in ("val", "test"))
    for p in (Path(golden), Path(control)):
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                texts.append(json.loads(line)["text"])
    seen: set[str] = set()
    out: list[str] = []
    for t in texts:
        h = exact_hash(t)
        if h not in seen:
            seen.add(h)
            out.append(t)
    return out


def apply_caps(
    candidates: list[tuple[str, str, list[str]]],
    caps: dict[str, int],
    seed: int,
):
    """Seeded per-source sentence cap (deterministic; applied BEFORE dedup).

    ``caps`` maps source -> max sentences; sources without a cap pass through
    untouched. Returns ``(capped_candidates, cap_stats)`` where
    ``cap_stats[source] = {"from": n_raw, "to": n_kept}`` for capped sources
    only (empty dict when no cap bound anything).
    """
    if not caps:
        return candidates, {}
    by_source: dict[str, list] = {}
    order: list[str] = []
    for c in candidates:
        src = c[0]
        if src not in by_source:
            order.append(src)
            by_source[src] = []
        by_source[src].append(c)
    rng = random.Random(seed)
    out: list[tuple[str, str, list[str]]] = []
    cap_stats: dict[str, dict] = {}
    for src in order:
        rows = by_source[src]
        n_raw = len(rows)
        cap = caps.get(src)
        if cap is not None and n_raw > cap:
            keep = sorted(rng.sample(range(n_raw), cap))
            rows = [rows[i] for i in keep]
            cap_stats[src] = {"from": n_raw, "to": cap}
        out.extend(rows)
    return out, cap_stats


def dedup_against(candidates: list[tuple[str, str, list[str]]],
    exclusion_texts: list[str],
    num_hashes: int = NUM_HASHES,
    threshold: float = DEDUP_THRESHOLD,
) -> tuple[list[tuple[str, str, list[str]]], dict[str, dict[str, int]]]:
    """Filter candidates against the exclusion set; return (kept, per-source stats).

    Candidate tuple: ``(source, text, tokens)``. Stats keys per source:
    ``collected`` / ``kept`` / ``excluded_exact`` / ``excluded_near``.
    """
    stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"collected": 0, "kept": 0, "excluded_exact": 0, "excluded_near": 0}
    )
    if not candidates:
        return [], dict(stats)
    excl_hashes = {exact_hash(t) for t in exclusion_texts}
    excl_sigs = (
        minhash_signatures(exclusion_texts, num_hashes) if exclusion_texts
        else None
    )
    rpb = num_hashes // BANDS
    index: dict[tuple[int, tuple], list[int]] = defaultdict(list)
    if excl_sigs is not None:
        for i in range(len(exclusion_texts)):
            sig = excl_sigs[i]
            for b in range(BANDS):
                index[(b, tuple(sig[b * rpb : (b + 1) * rpb].tolist()))].append(i)

    kept: list[tuple[str, str, list[str]]] = []
    for start in range(0, len(candidates), _CHUNK):
        batch = candidates[start : start + _CHUNK]
        sigs = minhash_signatures([c[1] for c in batch], num_hashes)
        for (source, text, tokens), sig in zip(batch, sigs):
            stats[source]["collected"] += 1
            if exact_hash(text) in excl_hashes:
                stats[source]["excluded_exact"] += 1
                continue
            near = False
            if excl_sigs is not None:
                seen_idx: set[int] = set()
                for b in range(BANDS):
                    key = (b, tuple(sig[b * rpb : (b + 1) * rpb].tolist()))
                    for i in index.get(key, ()):
                        if i in seen_idx:
                            continue
                        seen_idx.add(i)
                        if estimated_jaccard(sig, excl_sigs[i]) >= threshold:
                            near = True
                            break
                    if near:
                        break
            if near:
                stats[source]["excluded_near"] += 1
            else:
                kept.append((source, text, tokens))
                stats[source]["kept"] += 1
    return kept, dict(stats)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True, help="processed snapshot dir (s14)")
    ap.add_argument("--golden", default="data/benchmarks/pareto_golden_200.jsonl")
    ap.add_argument("--control", default="data/control_sentences.jsonl")
    ap.add_argument("--out", required=True, type=Path,
                    help="corpus parquet (e.g. data/processed/ssl_v38_corpus.parquet)")
    ap.add_argument("--report", type=Path, default=None,
                    help="JSON report (default: <out stem>_report.json)")
    ap.add_argument("--skip-external", action="store_true",
                    help="only the snapshot train source (smoke runs)")
    ap.add_argument("--cap", action="append", default=None, metavar="SOURCE=N",
                    help="cap a source's sentence count, e.g. "
                         "bio-materials-60K=86000 (seeded sample, applied "
                         "before dedup). Default: bio-materials-60K=86000, "
                         "polydb-train=50000 (V3.8 ~150-180k target). "
                         "'--cap none' disables all caps.")
    ap.add_argument("--seed", type=int, default=42,
                    help="sampling seed for --cap (deterministic)")
    args = ap.parse_args(argv)

    exclusion = collect_exclusion(args.snapshot, args.golden, args.control)
    print(f"exclusion set: {len(exclusion)} held-out docs "
          f"(s14 val+test + golden + control)")

    candidates = collect_snapshot_train(args.snapshot)
    if not args.skip_external:
        candidates += collect_bio_materials()
        candidates += collect_polydb()
        candidates += collect_sofc_raw()
    print(f"candidates collected: {len(candidates)}")

    # V3.8 source budget (see docstring): keeps the corpus in ~150-180k.
    caps = {"bio-materials-60K": 86_000, "polydb-train": 50_000}
    if args.cap:
        caps = {}
        for part in args.cap:
            if part.strip().lower() == "none":
                continue
            name, _, n = part.partition("=")
            caps[name.strip()] = int(n)
    candidates, cap_stats = apply_caps(candidates, caps, args.seed)
    if cap_stats:
        print(f"caps applied: {json.dumps(cap_stats)} "
              f"-> {len(candidates)} candidates after caps")

    kept, stats = dedup_against(candidates, exclusion)
    print(f"kept after dedup: {len(kept)}")

    import pandas as pd

    df = pd.DataFrame(
        {
            "id": [f"ssl:{i}" for i in range(len(kept))],
            "source": [k[0] for k in kept],
            "text": [k[1] for k in kept],
            "tokens": [k[2] for k in kept],
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    report = {
        "exclusion_docs": len(exclusion),
        "caps": cap_stats,
        "total_collected": sum(s["collected"] for s in stats.values()),
        "total_kept": len(kept),
        "per_source": stats,
        "params": {
            "num_hashes": NUM_HASHES,
            "bands": BANDS,
            "rows_per_band": ROWS_PER_BAND,
            "threshold": DEDUP_THRESHOLD,
            "max_tokens": MAX_TOKENS,
        },
    }
    report_path = args.report or args.out.with_name(args.out.stem + "_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"corpus -> {args.out} ({len(kept)} rows); report -> {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())