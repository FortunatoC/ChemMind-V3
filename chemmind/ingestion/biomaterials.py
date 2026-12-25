"""Token-direct biomaterials adapter (V3.2 / schema s9).

Source: ``lamm-mit/bio-materials-text-60K`` (HF Parquet, ~61.7k paragraphs,
train split only). Unlike the generic RawDoc path, this adapter TOKENISES the
selected sentences FIRST and matches the curated dictionary on the token
stream, so every span carries exact token indices by construction (zero
char-offset risk).

Selection (deterministic, source order):
- sentence from ``split_sentences(normalize_unicode(doc))`` with
  ``1 <= T <= pipe_cfg.t_max`` tokens;
- at least one curated-dictionary term matched on tokens (single-word,
  multi-word, hyphen-joined — the tokenizer splits ``PLA-PEG`` into
  ``["PLA-", "PEG"]`` — or single-token composites such as
  ``collagen-hydroxyapatite`` whose hyphen components are all terms);
- exact-duplicate sentences dropped (first occurrence wins);
- sentences near-duplicate of ``data/control_sentences.jsonl`` excluded
  (normalised equality or token-set Jaccard >= 0.8) so the qualitative-test
  surfaces never leak into training;
- capped at ``max_sentences`` (default 2000).

``per_term_budget`` (s9) switches to BALANCED per-term sampling: every
eligible sentence is pooled under each dictionary term it contains
(composites count toward all component terms), then up to
``per_term_budget`` sentences are taken per term — term-major, source order
within a term — under the same global ``max_sentences`` cap. This guarantees
rare terms (curcumin, ti-6al-4v, genipin, ...) real coverage instead of
letting common terms saturate the source-order budget (the s8 failure mode:
2 curcumin / 4 ti-6al-4v / 2 magnetite / 2 doxorubicin gold spans in train).

Per-term supervision (dataset_mask (1,1,1,1); per-span labels/ignored decide
the direction):
- biopolymer  -> labels {CHEM_OR_MAT, POLYMER}; INORGANIC=0 explicit negative;
  ORGANIC IGNORED — the weak-bridge curates collagen/gelatin/chitosan/cellulose
  as ORGANIC on other datasets, so teaching ORGANIC=0 here would contradict it;
- bioceramic  -> labels {CHEM_OR_MAT, INORGANIC}; ORGANIC=0/POLYMER=0 negatives;
- bioactive   -> labels {CHEM_OR_MAT, ORGANIC}; INORGANIC=0/POLYMER=0 negatives;
- hyphen composite (e.g. ``collagen-hydroxyapatite``) -> coherent multi-label
  union (POLYMER=1, INORGANIC=1, CHEM_OR_MAT=1), ORGANIC ignored as above.

False-negative protection: the V3.1.0 release (``artifacts/releases/current``)
runs over every selected sentence; each predicted span scoring >= 0.45 whose
surface is NOT a dictionary term and NOT a stopword/hard-negative is emitted as
an explicit empty-label span with ALL four classes in ``span_ignored`` ->
``collate_fn`` zeroes its gradient, so the dictionary never teaches the model
that other real compounds are negatives.

Split: deterministic SHA-256 document-style hash split via the pipeline's
``_doc_split`` with the ``biomaterials`` 0.15/0.15 overrides -> 70/15/15.
Tier weight 0.5 (taxonomy.SOURCE_TIER_WEIGHTS).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from chemmind.config import PipelineConfig
from chemmind.ingestion.pipeline import _char_span_to_token_span, _doc_split, _token_text_offsets
from chemmind.ingestion.weak_bridge import _QUANTITY_UNITS
from chemmind.taxonomy import dataset_mask, tier_weight
from chemmind.text import (
    is_solvent_stopword,
    normalize_unicode,
    split_sentences,
    token_features,
    tokenize,
)

BIOMATERIALS_DATASET = "biomaterials"
HF_REPO = "lamm-mit/bio-materials-text-60K"
MAX_SENTENCES = 2000
PROTECTION_SCORE = 0.45
CONTROL_JACCARD = 0.8
ALL_CLASSES: tuple[str, ...] = ("ORGANIC", "INORGANIC", "POLYMER", "CHEM_OR_MAT")

# term -> (positive labels, ignored labels). Keys are lowercase.
_POLYMER = (("CHEM_OR_MAT", "POLYMER"), ("ORGANIC",))
_CERAMIC = (("CHEM_OR_MAT", "INORGANIC"), ())
_BIOACTIVE = (("CHEM_OR_MAT", "ORGANIC"), ())

# Keys are LOWERCASE: matching runs on lowercased token surfaces.
BIOMATERIALS_TERMS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # --- biopolymers / polymers ---
    "collagen": _POLYMER,
    "gelatin": _POLYMER,
    "alginate": _POLYMER,
    "sodium alginate": _POLYMER,
    "chitosan": _POLYMER,
    "hyaluronic acid": _POLYMER,
    "hyaluronan": _POLYMER,
    "silk fibroin": _POLYMER,
    "cellulose": _POLYMER,
    "nanocellulose": _POLYMER,
    "pectin": _POLYMER,
    "agarose": _POLYMER,
    "dextran": _POLYMER,
    "chondroitin sulfate": _POLYMER,
    "plga": _POLYMER,
    "pcl": _POLYMER,
    "polycaprolactone": _POLYMER,
    "pla": _POLYMER,
    "peg": _POLYMER,
    "pegda": _POLYMER,
    "pla-peg": _POLYMER,
    "pva": _POLYMER,
    "pmma": _POLYMER,
    "pdms": _POLYMER,
    "polydopamine": _POLYMER,
    # s11: polymer full forms + abbreviations that were protection-only in s9
    # (lost when the s10 protection predictor changed to V3.2.0); now clean
    # positives. _POLYMER => {CHEM_OR_MAT, POLYMER} positive, ORGANIC ignored,
    # INORGANIC explicit 0.
    "pda": _POLYMER,
    "polyvinyl alcohol": _POLYMER,
    "polylactic acid": _POLYMER,
    "poly(ethylene glycol)": _POLYMER,
    # "poly(ethylene glycol)" tokenizes to poly / ( / ethylene / glycol / ) and
    # the matcher cannot rebuild the parenthesised surface; the un-parenthesised
    # form is the matchable variant used for supervision.
    "polyethylene glycol": _POLYMER,
    # --- bioceramics / inorganic nanoparticles / alloys ---
    "hydroxyapatite": _CERAMIC,
    "calcium phosphate": _CERAMIC,
    "tricalcium phosphate": _CERAMIC,
    "bioglass": _CERAMIC,
    "tio2": _CERAMIC,
    "fe3o4": _CERAMIC,
    "magnetite": _CERAMIC,
    "zno": _CERAMIC,
    "sio2": _CERAMIC,
    "graphene oxide": _CERAMIC,
    "ti-6al-4v": _CERAMIC,
    "niti": _CERAMIC,
    "nitinol": _CERAMIC,
    "zirconia": _CERAMIC,
    "alumina": _CERAMIC,
    # s11: nanocarbons / nanotubes (were protection-only in s9). _CERAMIC =>
    # {CHEM_OR_MAT, INORGANIC} positive, ORGANIC/POLYMER explicit 0. NOTE "go"
    # is the graphene-oxide abbreviation; matching lowercases, so a standalone
    # lowercase "go" verb also matches (rare in this scientific corpus).
    "go": _CERAMIC,
    "mwcnts": _CERAMIC,
    "mwcnt": _CERAMIC,
    "swcnts": _CERAMIC,
    "swcnt": _CERAMIC,
    "carbon nanotubes": _CERAMIC,
    # --- organic bioactives / crosslinkers ---
    "curcumin": _BIOACTIVE,
    "genipin": _BIOACTIVE,
    "glutaraldehyde": _BIOACTIVE,
    "dopamine": _BIOACTIVE,
    "doxorubicin": _BIOACTIVE,
    "ibuprofen": _BIOACTIVE,
    "dexamethasone": _BIOACTIVE,
    "resveratrol": _BIOACTIVE,
    "tannic acid": _BIOACTIVE,
    "quercetin": _BIOACTIVE,
    # s11: doxorubicin abbreviation + standard biomedical organics/crosslinkers
    # for honest ORGANIC supervision (per_term_budget-balanced). None of these
    # appear in the polymerabstracts TEST set (rosin / PFSA deliberately NOT
    # added) so the original5 comparison stays scientifically honest.
    # _BIOACTIVE => {CHEM_OR_MAT, ORGANIC} positive, INORGANIC/POLYMER 0.
    "dox": _BIOACTIVE,
    "paclitaxel": _BIOACTIVE,
    "metformin": _BIOACTIVE,
    "aspirin": _BIOACTIVE,
    "lidocaine": _BIOACTIVE,
    "ciprofloxacin": _BIOACTIVE,
    "amoxicillin": _BIOACTIVE,
    "citric acid": _BIOACTIVE,
    "lactic acid": _BIOACTIVE,
    "glycolic acid": _BIOACTIVE,
    "edc": _BIOACTIVE,
    "nhs": _BIOACTIVE,
    "riboflavin": _BIOACTIVE,
    "beta-carotene": _BIOACTIVE,
    "cholic acid": _BIOACTIVE,
    "sorbitol": _BIOACTIVE,
    "mannitol": _BIOACTIVE,
}


def _is_composite(surface: str) -> bool:
    """True when a hyphenated surface is not itself a term but every
    hyphen-separated component is (e.g. ``collagen-hydroxyapatite``)."""
    parts = surface.split("-")
    return len(parts) >= 2 and all(p in BIOMATERIALS_TERMS for p in parts)


def _span_classes(surface: str) -> tuple[set[str], set[str]]:
    """(positive labels, ignored labels) for a matched surface: the term's own
    classes, or the coherent union of its hyphen components for composites."""
    entry = BIOMATERIALS_TERMS.get(surface)
    if entry is None:
        labels: set[str] = set()
        ignored: set[str] = set()
        for part in surface.split("-"):
            part_labels, part_ignored = BIOMATERIALS_TERMS[part]
            labels |= set(part_labels)
            ignored |= set(part_ignored)
        return labels, ignored
    return set(entry[0]), set(entry[1])


def _match_terms(tokens: Sequence) -> list[tuple[int, int, str]]:
    """Deterministic dictionary matches on the token stream.

    Returns non-overlapping ``(start, end, surface)`` triples, longest match
    first per start position. Matching modes per start token:
    (a) the bare token (trailing "-" stripped — the tokenizer splits
    ``PLA-PEG`` into ``["PLA-", "PEG"]``);
    (b) space-joined multi-word terms (2..4 tokens);
    (c) hyphen-joined multi-token surfaces (2..6 tokens, ``--`` collapsed):
    ``Ti-`` + ``6`` + ``Al-`` + ``4`` + ``V`` -> ``ti-6al-4v``;
    (d) composite surfaces (see :func:`_is_composite`);
    (e) term-prefix single tokens: a hyphenated token whose head is a
    dictionary term supervises the head (``Curcumin-loaded`` -> ``curcumin``;
    the s8 control sentence "Curcumin-loaded ..." matched nothing).
    """
    lower = [t.text.lower() for t in tokens]
    n = len(lower)
    matches: list[tuple[int, int, str]] = []
    for i in range(n):
        best_end = -1
        best_surf = ""
        bare = lower[i].strip("-")
        if bare and (bare in BIOMATERIALS_TERMS or _is_composite(bare)):
            best_end, best_surf = i + 1, bare
        elif bare and "-" in bare:
            head = bare.split("-", 1)[0]
            if head in BIOMATERIALS_TERMS:
                best_end, best_surf = i + 1, head
        for k in (2, 3, 4):
            if i + k <= n:
                surf = " ".join(lower[i : i + k])
                if surf in BIOMATERIALS_TERMS and k > best_end - i:
                    best_end, best_surf = i + k, surf
        for k in range(2, 7):
            if i + k <= n:
                surf = "".join(lower[i : i + k]).replace("--", "-").strip("-")
                if (
                    (surf in BIOMATERIALS_TERMS or _is_composite(surf))
                    and k > best_end - i
                ):
                    best_end, best_surf = i + k, surf
        if best_end > i:
            matches.append((i, best_end, best_surf))
    # Greedy non-overlap: start ascending, longest first per start.
    accepted: list[tuple[int, int, str]] = []
    covered_until = -1
    for start, end, surf in sorted(matches, key=lambda m: (m[0], -(m[1] - m[0]))):
        if start >= covered_until:
            accepted.append((start, end, surf))
            covered_until = end
    return accepted


def _norm_surface(surface: str) -> str:
    return " ".join(surface.split()).strip().lower()


def _token_set(text: str) -> set[str]:
    return {t.text.lower() for t in tokenize(text)}


def _near_control(text: str, controls: Sequence[tuple[str, set[str]]]) -> bool:
    """True when ``text`` equals or is a near-duplicate (token-set Jaccard >=
    CONTROL_JACCARD) of a control sentence."""
    norm = _norm_surface(text)
    tokens = _token_set(text)
    for ctrl_norm, ctrl_tokens in controls:
        if norm == ctrl_norm:
            return True
        union = tokens | ctrl_tokens
        if union and len(tokens & ctrl_tokens) / len(union) >= CONTROL_JACCARD:
            return True
    return False


def load_control_texts(path: str | Path) -> list[str]:
    """Read ``data/control_sentences.jsonl`` (``{"text": ...}`` per line)."""
    out: list[str] = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        import json

        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            payload = line
        text = payload["text"] if isinstance(payload, dict) else str(payload)
        if text.strip():
            out.append(text)
    return out


def load_hf_texts(repo_id: str = HF_REPO, max_rows: int | None = None) -> list[str]:
    """Download the HF corpus (train split) and return the raw paragraph texts.

    Needs ``HF_TOKEN`` in the environment (``uv run --env-file .env``)."""
    from datasets import load_dataset

    ds = load_dataset(repo_id, split="train")
    if max_rows is not None:
        ds = ds.select(range(min(max_rows, ds.num_rows)))
    return [str(row["text"]) for row in ds]


def make_release_predictor(releases_root: str | Path, device: str = "cpu"):
    """Build a span predictor from a released package (``<root>/current``).

    Runs on CPU by default: the protection pass must not contend with GPU
    training. Returns ``predict(text) -> [{"start", "end", "surface", "label",
    "score"}, ...]`` with character offsets into ``text``.
    """
    import numpy as np

    from chemmind.checkpoint import read_json
    from chemmind.cli.predict import load_model_and_config, predict_text
    from chemmind.taxonomy import CLASS_TO_INDEX

    root = Path(releases_root) / "current"
    model_path = root / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"no release model at {model_path}; the biomaterials false-negative "
            "protection pass needs artifacts/releases/current/model.pt"
        )
    # load_model_and_config returns (model, state_dict); the ModelConfig rides
    # on model.config (same pattern as chemmind-cli predict).
    model, state = load_model_and_config(model_path)
    model_cfg = model.config
    model.load_state_dict(state)
    temperature = 1.0
    tau = np.full(len(CLASS_TO_INDEX), 0.5, dtype=np.float32)
    calib_path = root / "calib.json"
    if calib_path.exists():
        calib = read_json(calib_path)
        temperature = calib.get("temperature", 1.0)  # scalar or per-class list
        for cls, value in calib.get("thresholds", {}).items():
            if cls in CLASS_TO_INDEX:
                tau[CLASS_TO_INDEX[cls]] = float(value)
    model.to(device)
    model.eval()

    def predict(text: str) -> list[dict]:
        return predict_text(text, model, model_cfg, device, temperature, tau,
                            "threshold", 0.0)

    return predict


def _build_row(
    tokens, matches, sent_text, char_offset, doc_id, sent_i,
    predict_fn, pipe_cfg, dataset, dmask, weight, stats,
):
    """Assemble one token-direct example row from pre-matched tokens:
    dictionary spans + V3.1.0 protection spans + subword features."""
    span_starts: list[int] = []
    span_ends: list[int] = []
    span_labels: list[list[str]] = []
    span_ignored: list[list[str]] = []
    span_surfaces: list[str] = []
    for ts, te, surf in matches:
        labels, ignored = _span_classes(surf)
        span_starts.append(ts)
        span_ends.append(te)
        span_labels.append(sorted(labels))
        span_ignored.append(sorted(ignored))
        span_surfaces.append(sent_text[tokens[ts].start : tokens[te - 1].end])

    # V3.3 / s10 (sub-span fix): for a multi-token dictionary match (e.g.
    # "sodium alginate"), a contained L=1 token that is ITSELF a dictionary
    # term (e.g. "alginate") would otherwise be a non-gold candidate span and
    # receive NEGATIVE gradient for the parent's positive classes
    # (POLYMER=0 / CHEM_OR_MAT=0) — contradicting the standalone "alginate"
    # positives (the s9 model learned "alginate alone is not an entity"). Emit
    # it as an explicit hard-negative span carrying the parent's POSITIVE
    # labels in span_ignored -> collate zeroes those classes' gradient.
    # ORGANIC/INORGANIC negatives stay (a polymer is neither); the parent's
    # ignored set is not propagated (the user asked for POLYMER/CHEM_OR_MAT).
    # Single-token matches are skipped (te - ts == 1).
    sub_seen: set[tuple[int, int]] = set()
    for ts, te, surf in matches:
        if te - ts <= 1:
            continue
        parent_labels, _ = _span_classes(surf)
        for i in range(ts, te):
            bare = tokens[i].text.lower().strip("-")
            if bare not in BIOMATERIALS_TERMS or (i, i + 1) in sub_seen:
                continue
            sub_seen.add((i, i + 1))
            span_starts.append(i)
            span_ends.append(i + 1)
            span_labels.append([])  # hard negative ...
            span_ignored.append(sorted(parent_labels))  # ... parent positives ignored
            span_surfaces.append(sent_text[tokens[i].start : tokens[i].end])

    # --- V3.1.0 false-negative protection ---
    dict_surfaces = {_norm_surface(s) for s in span_surfaces}
    protected: dict[tuple[int, int], str] = {}
    for ent in predict_fn(sent_text):
        if float(ent.get("score", 0.0)) < PROTECTION_SCORE:
            continue
        surface = str(ent.get("surface", ""))
        norm_surf = _norm_surface(surface)
        if not norm_surf or norm_surf in dict_surfaces:
            continue  # already supervised as a dictionary positive
        if norm_surf in BIOMATERIALS_TERMS or _is_composite(norm_surf):
            continue  # dictionary term missed by the matcher above
        if is_solvent_stopword(surface) or norm_surf in _QUANTITY_UNITS:
            continue  # stopword / hard negative: default 0-targets stay
        tspan = _char_span_to_token_span(tokens, int(ent["start"]), int(ent["end"]))
        if tspan is None:
            continue
        protected.setdefault(tspan, surface)
    for (ts, te), surface in sorted(protected.items()):
        span_starts.append(ts)
        span_ends.append(te)
        span_labels.append([])  # explicit hard negative ...
        span_ignored.append(sorted(ALL_CLASSES))  # ... with zero gradient
        span_surfaces.append(surface)
        stats["protected_spans"] += 1

    order = sorted(range(len(span_starts)), key=lambda j: (span_starts[j], span_ends[j]))
    buckets, byte_ids = token_features(
        tokens,
        num_buckets=100_000,
        max_bytes=pipe_cfg.max_bytes,
        min_subword=pipe_cfg.min_subword,
        max_subword=pipe_cfg.max_subword,
    )
    token_starts, token_ends = _token_text_offsets(tokens)
    return {
        "id": f"{dataset}:{doc_id}:{sent_i}:0",
        "dataset": dataset,
        "text": " ".join(t.text for t in tokens),
        "char_offset": char_offset,
        "tokens": [t.text for t in tokens],
        "token_starts": token_starts,
        "token_ends": token_ends,
        "buckets": buckets,
        "byte_ids": byte_ids,
        "span_starts": [span_starts[j] for j in order],
        "span_ends": [span_ends[j] for j in order],
        "span_labels": [span_labels[j] for j in order],
        "span_ignored": [span_ignored[j] for j in order],
        "span_surfaces": [span_surfaces[j] for j in order],
        "tier_weight": weight,
        "split": _doc_split(dataset, sent_text, pipe_cfg),
        "dataset_mask": dmask,
    }


def build_biomaterials_rows(
    texts: Sequence[str],
    predict_fn: Callable[[str], list[dict]] | None,
    pipe_cfg: PipelineConfig | None = None,
    control_texts: Sequence[str] = (),
    max_sentences: int = MAX_SENTENCES,
    per_term_budget: int | None = None,
    stats_out: dict | None = None,
) -> list[dict]:
    """Select dictionary-bearing sentences and build token-direct example rows.

    ``predict_fn`` (the V3.1.0 release predictor) is REQUIRED: its >= 0.45
    non-dictionary predictions become all-class-ignored spans (false-negative
    protection). Raises ``ValueError`` when it is None. Selection funnel
    counters go to ``stats_out`` when given.

    ``per_term_budget=None`` (legacy): source-order first-come selection under
    ``max_sentences``. ``per_term_budget=N`` (s9): balanced per-term sampling —
    candidates pool per dictionary term, up to N sentences per term are taken
    (term-major, source order within a term) under the same global cap; a
    sentence is selected at most once. Balanced mode additionally records
    ``per_term_pool`` / ``per_term_selected`` in ``stats_out``.
    """
    if predict_fn is None:
        raise ValueError(
            "biomaterials rows require the V3.1.0 release predictor "
            "(false-negative protection pass); got None"
        )
    pipe_cfg = pipe_cfg or PipelineConfig()
    controls = [(_norm_surface(c), _token_set(c)) for c in control_texts]
    dataset = BIOMATERIALS_DATASET
    dmask = list(dataset_mask(dataset))
    weight = tier_weight(dataset)

    stats: dict = {
        "sentences_seen": 0,
        "selected": 0,
        "dup_dropped": 0,
        "control_dropped": 0,
        "no_term_dropped": 0,
        "too_long_dropped": 0,
        "protected_spans": 0,
    }
    seen_norms: set[str] = set()

    def _screen(raw_text: str):
        """Eligible sentences of one document: (sent_i, sent, tokens)."""
        doc_text = normalize_unicode(raw_text)
        for sent_i, sent in enumerate(split_sentences(doc_text)):
            tokens = tokenize(sent.text)
            if not tokens:
                continue
            stats["sentences_seen"] += 1
            if len(tokens) > pipe_cfg.t_max:
                stats["too_long_dropped"] += 1
                continue
            yield sent_i, sent, tokens

    rows: list[dict] = []
    if per_term_budget is None:
        # Legacy: source-order first-come under the global cap.
        for doc_id, raw_text in enumerate(texts):
            if len(rows) >= max_sentences:
                break
            for sent_i, sent, tokens in _screen(raw_text):
                if len(rows) >= max_sentences:
                    break
                norm = _norm_surface(sent.text)
                if norm in seen_norms:
                    stats["dup_dropped"] += 1
                    continue
                if _near_control(sent.text, controls):
                    stats["control_dropped"] += 1
                    continue
                matches = _match_terms(tokens)
                if not matches:
                    stats["no_term_dropped"] += 1
                    continue
                seen_norms.add(norm)
                rows.append(_build_row(
                    tokens, matches, sent.text, sent.char_offset + tokens[0].start,
                    doc_id, sent_i, predict_fn, pipe_cfg, dataset, dmask, weight,
                    stats,
                ))
                stats["selected"] += 1
    else:
        # Balanced per-term sampling: pool every eligible sentence under each
        # dictionary term it contains (composites toward all components), then
        # take up to ``per_term_budget`` sentences per term under the global cap.
        candidates: list[dict] = []
        pools: dict[str, list[int]] = defaultdict(list)
        for doc_id, raw_text in enumerate(texts):
            for sent_i, sent, tokens in _screen(raw_text):
                norm = _norm_surface(sent.text)
                if norm in seen_norms:
                    stats["dup_dropped"] += 1
                    continue
                if _near_control(sent.text, controls):
                    stats["control_dropped"] += 1
                    continue
                matches = _match_terms(tokens)
                if not matches:
                    stats["no_term_dropped"] += 1
                    continue
                seen_norms.add(norm)
                term_keys: set[str] = set()
                for _ts, _te, surf in matches:
                    if surf in BIOMATERIALS_TERMS:
                        term_keys.add(surf)
                    else:  # composite: counts toward every component term
                        for part in surf.split("-"):
                            if part in BIOMATERIALS_TERMS:
                                term_keys.add(part)
                ci = len(candidates)
                candidates.append(
                    {
                        "doc_id": doc_id,
                        "sent_i": sent_i,
                        "text": sent.text,
                        "char_offset": sent.char_offset + tokens[0].start,
                        "term_keys": term_keys,
                    }
                )
                for tk in term_keys:
                    pools[tk].append(ci)
        stats["per_term_pool"] = {tk: len(ix) for tk, ix in sorted(pools.items())}

        selected: list[int] = []
        chosen: set[int] = set()
        # s11b: rarest-pool-first (ORGANIC/bioactive priority; term name breaks
        # pool-size ties deterministically) — rare terms, above all the ORGANIC
        # bioactives, are sampled before common terms saturate the budget.
        for term in sorted(
            pools,
            key=lambda t: (
                len(pools[t]),
                0 if "ORGANIC" in BIOMATERIALS_TERMS[t][0] else 1,
                t,
            ),
        ):
            if len(selected) >= max_sentences:
                break
            taken = 0
            for ci in pools.get(term, ()):
                if len(selected) >= max_sentences or taken >= per_term_budget:
                    break
                if ci in chosen:
                    continue
                chosen.add(ci)
                selected.append(ci)
                taken += 1
        per_term_selected: dict[str, int] = defaultdict(int)
        for ci in selected:
            for tk in candidates[ci]["term_keys"]:
                per_term_selected[tk] += 1
        stats["per_term_selected"] = dict(sorted(per_term_selected.items()))

        for ci in selected:
            cand = candidates[ci]
            tokens = tokenize(cand["text"])
            rows.append(_build_row(
                tokens, _match_terms(tokens), cand["text"], cand["char_offset"],
                cand["doc_id"], cand["sent_i"], predict_fn, pipe_cfg, dataset,
                dmask, weight, stats,
            ))
            stats["selected"] += 1

    if stats_out is not None:
        stats_out.update(stats)
    return rows