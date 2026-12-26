"""polydb-organic — silver ORGANIC supervision mined from PolyDB-SFT-Open (V3.5).

Source: ``Ayodele01/PolyDB-SFT-Open`` (CC-BY-4.0), **train split only** (1081
docs). Zero test leakage by construction: no polymerabstracts ``test`` surface
ever reaches a rule, dictionary or mining decision; the organic dictionary below
is general polymer-chemistry knowledge, not dataset surfaces.

Pipeline
--------
1. **Dedup** — MinHash (128 hashes, token 3-shingles) of every PolyDB doc
   against the polymerabstracts ``val``+``test`` docs reconstructed from the s12
   snapshot; docs with estimated Jaccard >= :data:`DEDUP_THRESHOLD` are dropped
   (counted + reported). This guards against PolyDB papers whose text overlaps
   the polymerabstracts holdout.
2. **Mine** — per ``polymer_systems[].components[]``: roles in
   :data:`EXCLUDE_ROLES` (monomer / repeat_unit / comonomer — backbone units;
   polymerabstracts maps MONOMER -> ORGANIC-ignored, so mining them as positive
   ORGANIC would contradict that policy) are skipped. The remaining components
   are ORGANIC iff they carry a SMILES that RDKit classifies as organic **or**
   their normalised name hits :data:`GENERAL_ORGANIC_DICTIONARY` (common organic
   additives / crosslinkers / plasticizers / initiators / coupling agents /
   organic acids / ionic liquids). Inorganics (LiCl, ZnO, TiO2, ...) fail the
   SMILES carbon check and are absent from the organic dictionary, so they are
   never mined.
3. **Rows** — token-direct (the ``biomaterials._build_row`` shape) per sentence:
   mined organic component surfaces -> ``ORGANIC`` positive spans; the
   non-organic component surfaces (matrix / monomer / filler / inorganic) that
   occur in the same sentence -> explicit empty-label spans with
   ``span_ignored=["ORGANIC"]`` so they receive **zero** ORGANIC gradient (they
   must not teach "matrix/monomer is not ORGANIC", which would suppress the
   polymer-adjacent ORGANIC entities polymerabstracts scores). ``dataset_mask``
   is ``(1,0,0,0)``, ``tier_weight`` 0.4, ``split="train"`` (pure silver
   augmentation; val/test stay honest). Mentionness-BCE exclusion for these
   rows is applied in ``collate_fn`` via ``MENTION_EXCLUDED_DATASETS``.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from chemmind.config import PipelineConfig
from chemmind.ingestion.dedup import estimated_jaccard, minhash_signatures
from chemmind.ingestion.pipeline import _token_text_offsets
from chemmind.taxonomy import dataset_mask, tier_weight
from chemmind.text import normalize_unicode, split_sentences, token_features, tokenize

try:  # silence rdkit SMILES parse-error noise on stderr (stub availability varies)
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")  # type: ignore[attr-defined]
except Exception:  # pragma: no cover - rdkit is a build dep, always present
    pass

POLYDB_REPO = "Ayodele01/PolyDB-SFT-Open"
POLYDB_DATASET = "polydb-organic"
DEDUP_THRESHOLD = 0.7
NUM_HASHES = 128

# Backbone / monomer units: never mined as positive ORGANIC (see module docstring).
EXCLUDE_ROLES = frozenset({"monomer", "repeat_unit", "comonomer"})

# ---------------------------------------------------------------------------
# General organic dictionary (normalised: lowercase, non-alnum -> space).
# General polymer-chemistry knowledge — NOT derived from any dataset surface.
# Polymers/oligomers (PEG, PVP, PVA, chitosan, ...) are deliberately EXCLUDED:
# they belong to POLYMER, not ORGANIC.
# ---------------------------------------------------------------------------
_GENERAL_ORGANIC_RAW: tuple[str, ...] = (
    # plasticizers / humectants / polar co-solvents
    "glycerol", "glycerin", "sorbitol", "xylitol", "erythritol", "mannitol",
    "triethyl citrate", "tributyl citrate", "acetyl tributyl citrate", "atbc",
    "triacetin", "glycerol triacetate", "dioctyl phthalate", "diisononyl phthalate",
    "dibutyl phthalate", "diethyl phthalate", "dimethyl phthalate",
    "benzyl butyl phthalate", "propylene glycol", "triethylene glycol",
    "diethyl sebacate", "diisobutyl phthalate", "epoxidized soybean oil",
    "cardanol", "triethyl phosphate", "triphenyl phosphate", "resorcinol",
    "hexamethylenetetramine", "hexamine", "hmta", "urea", "thiourea",
    # crosslinkers / chain extenders
    "divinylbenzene", "dvb", "methylene bisacrylamide", "methylenebisacrylamide",
    "mbaa", "ethylene glycol dimethacrylate", "egdma",
    "trimethylolpropane trimethacrylate", "tmptma", "pentaerythritol triacrylate",
    "1 6 hexanediol diacrylate", "hdoma", "polyethylene glycol diacrylate",
    "pegda", "glutaraldehyde", "genipin", "hexamethylene diisocyanate", "hdi",
    "toluene diisocyanate", "tdi", "methylene diphenyl diisocyanate", "mdi",
    "trimethylolpropane", "pentaerythritol", "epichlorohydrin",
    "glycidyl methacrylate", "allyl methacrylate", "trimethylolpropane triacrylate",
    # organic peroxide / azo / photoinitiators (persulfates are inorganic: excluded)
    "azobisisobutyronitrile", "aibn", "benzoyl peroxide", "bpo",
    "lauroyl peroxide", "tert butyl perbenzoate", "methyl ethyl ketone peroxide",
    "2 2 dimethoxy 2 phenylacetophenone", "dmpa",
    "1 hydroxycyclohexyl phenyl ketone", "irgacure 184", "irgacure 2959",
    "irgacure 819", "irgacure 651", "irgacure itox", "irgacure oxi",
    "diphenyl 2 4 6 trimethylbenzoyl phosphine oxide", "lucirin tpo", "tpo",
    "ethyl 2 4 6 trimethylbenzoyl phenyl phosphinate", "darocur", "luminit",
    # silane / titanate / zirconate coupling agents + grafting anhydrides
    "tetraethyl orthosilicate", "teos", "3 glycidoxypropyltrimethoxysilane",
    "glymo", "3 aminopropyltrimethoxysilane", "aptes", "vinyltrimethoxysilane",
    "3 methacryloxypropyltrimethoxysilane", "kh 550", "kh 560", "kh 570",
    "3 isocyanatopropyltrimethoxysilane", "a 174", "maleic anhydride",
    "itaconic anhydride", "maleimide", "n methylol melamine",
    # organic acids / sulfonic acids
    "citric acid", "lactic acid", "acetic acid", "formic acid", "succinic acid",
    "maleic acid", "fumaric acid", "adipic acid", "sebacic acid", "stearic acid",
    "oleic acid", "lauric acid", "palmitic acid", "myristic acid", "benzoic acid",
    "salicylic acid", "cinnamic acid", "dodecylbenzenesulfonic acid",
    "perfluorosulfonic acid", "trifluoroacetic acid", "methacrylic acid",
    "acrylic acid", "itaconic acid", "gluconic acid", "ascorbic acid",
    "tartaric acid", "oxalic acid", "malic acid", "sulfosuccinic acid",
    "2 acrylamido 2 methylpropanesulfonic acid", "phytic acid", "phytic acid",
    # ionic liquids / IL precursors / deep eutectic components
    "1 butyl 3 methylimidazolium", "bmim", "1 ethyl 3 methylimidazolium", "emim",
    "1 hexyl 3 methylimidazolium", "hmim", "1 octyl 3 methylimidazolium",
    "1 vinyl 3 methylimidazolium", "1 allyl 3 methylimidazolium",
    "dimethylimidazolium", "imidazolium", "pyridinium", "choline chloride",
    "choline", "tetrabutylphosphonium", "betaine", "urea choline chloride",
    # antioxidants / UV stabilizers
    "butylated hydroxytoluene", "bht", "butylated hydroxyanisole", "bha",
    "tert butylhydroquinone", "tbhq", "irganox 1010", "irganox 1076",
    "irganox 1520", "irganox 245", "irgafix", "tinuvin 326", "tinuvin 327",
    "tinuvin 329", "tinuvin 234", "tinuvin 123", "uv 326", "uv 531",
    # flame retardants (organic / P-based) + flame-retardant synergists
    "9 10 dihydro 9 oxy 10 phosphaphenanthrene 10 oxide", "dopo",
    "resorcinol bis diphenyl phosphate", "melamine cyanurate",
    "aluminum phosphinate", "aluminum diethylphosphinate", "phosphorus",
    # bioactive / misc organic additives
    "curcumin", "riboflavin", "quercetin", "resveratrol", "catechin",
    "gallic acid", "tannic acid", "lignin", "lignosulfonate", "rosin",
    "gum rosin", "terpene", "limonene", "pinene", "furfural", "5 hmf",
    "levulinic acid", "succinic anhydride", "phthalic anhydride",
    "trimellitic anhydride", "pyromellitic dianhydride", "odpa", "6fda",
    "4 4 oxydianiline", "oda", "ethylene diamine", "hexamethylenediamine",
    "1 6 hexamethylene diisocyanate", "isophorone diisocyanate", "ipdi",
    "trimethylolpropane trimellitate", "acetyl triethyl citrate", "atec",
)


def _normalize_name(name: str) -> str:
    """lowercase, non-alphanumeric -> single space, collapse, strip."""
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z]+", " ", name.lower())).strip()


def _build_dict_index() -> tuple[frozenset[str], tuple[re.Pattern, ...]]:
    terms = {_normalize_name(t) for t in _GENERAL_ORGANIC_RAW}
    terms.discard("")
    exact = frozenset(terms)
    patterns = tuple(
        re.compile(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])")
        for t in sorted(terms, key=len, reverse=True)
    )
    return exact, patterns


_DICT_EXACT, _DICT_PATTERNS = _build_dict_index()
_NAME_CACHE: dict[str, bool] = {}


def _name_is_organic(name: str) -> bool:
    """True iff a component name hits the general organic dictionary.

    Exact normalised match, else a whole-token phrase containment (catches
    ``citric acid monohydrate`` via ``citric acid``). Cached per normalised name.
    """
    n = _normalize_name(name)
    if not n:
        return False
    hit = _NAME_CACHE.get(n)
    if hit is None:
        hit = n in _DICT_EXACT or any(p.search(n) for p in _DICT_PATTERNS)
        _NAME_CACHE[n] = hit
    return hit


def _is_organic_smiles(smiles: str) -> bool:
    """RDKit organic check: >=1 carbon AND >=1 C-C or C-H bond.

    Excludes the inorganic carbon species the spec names (CO2 / carbonates /
    cyanides / elemental C / CO: their carbon has only heteroatom neighbours)
    plus metal-free oxides/halides (no carbon at all). Unparseable -> False.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    carbons = [a for a in mol.GetAtoms() if a.GetSymbol() == "C"]
    if not carbons:
        return False
    for c in carbons:
        for nb in c.GetNeighbors():
            if nb.GetSymbol() in ("C", "H"):
                return True
    return False


# ---------------------------------------------------------------------------
# PolyDB loading + component mining
# ---------------------------------------------------------------------------
def _assistant_payload(row: dict) -> dict | None:
    for m in row.get("messages", []):
        if m.get("role") == "assistant":
            try:
                return json.loads(m["content"])
            except (json.JSONDecodeError, TypeError):
                return None
    return None


def _user_text(row: dict) -> str:
    for m in row.get("messages", []):
        if m.get("role") == "user":
            return str(m.get("content", ""))
    return ""


_DOC_RE = re.compile(r"--- BEGIN DOCUMENT ---\s*(.*?)\s*--- END DOCUMENT ---", re.S)


def _document_body(user_text: str) -> str:
    m = _DOC_RE.search(user_text)
    return m.group(1) if m else user_text


def load_polydb_docs(repo: str = POLYDB_REPO, filename: str = "train.parquet") -> list[dict]:
    """Download + parse PolyDB train split into ``{doc_id, text, components}``.

    ``components`` is a list of ``(name, is_organic)`` for every component whose
    role is not in :data:`EXCLUDE_ROLES`; ``is_organic`` follows the SMILES /
    dictionary rule above. Documents that are not polymer-relevant or that carry
    no parseable payload are skipped.
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, filename, repo_type="dataset")
    df = pd.read_parquet(path)
    docs: list[dict] = []
    for _, row in df.iterrows():
        row = row.to_dict()
        payload = _assistant_payload(row)
        if not isinstance(payload, dict) or not payload.get("is_polymer_relevant"):
            continue
        body = _document_body(_user_text(row))
        if not body.strip():
            continue
        components: list[tuple[str, bool]] = []
        for system in payload.get("polymer_systems") or []:
            if not isinstance(system, dict):
                continue
            for comp in system.get("components") or []:
                if not isinstance(comp, dict):
                    continue
                role = str(comp.get("role", "")).strip().lower()
                if role in EXCLUDE_ROLES:
                    continue
                name = str(comp.get("name", "")).strip()
                if not name:
                    continue
                smiles = comp.get("smiles")
                smiles_str = str(smiles) if smiles else None
                if smiles_str:
                    organic = _is_organic_smiles(smiles_str)
                else:
                    organic = _name_is_organic(name)
                # keep ALL non-excluded-role components (organic flag decides
                # positive vs zero-gradient-ignored); role/smiles feed the report.
                components.append({
                    "name": name,
                    "role": role,
                    "smiles": smiles_str,
                    "organic": organic,
                })
        docs.append({
            "doc_id": str(row.get("doc_id", f"polydb:{len(docs)}")),
            "text": body,
            "components": components,
        })
    return docs


# ---------------------------------------------------------------------------
# MinHash dedup against polymerabstracts val+test
# ---------------------------------------------------------------------------
def reconstruct_polyabs_control_docs(s12_dir: str | Path) -> list[str]:
    """Reconstruct polymerabstracts val+test document texts from the s12 snapshot.

    Rows are sentence-level; documents are reassembled by grouping on the DOC
    field of ``id`` (``polymerabstracts:<split>:<doc>:<sent>:<span>``) and joining
    each document's distinct sentences in sentence order.
    """
    from chemmind.ingestion.pipeline import load_examples

    rows = load_examples(Path(s12_dir) / "polymerabstracts")
    by_doc: dict[str, dict[int, str]] = defaultdict(dict)
    for r in rows:
        if r.get("split") not in ("val", "test"):
            continue
        parts = r["id"].split(":")
        if len(parts) < 4:
            continue
        doc, sent = parts[2], parts[3]
        try:
            sent_i = int(sent)
        except ValueError:
            continue
        by_doc[doc][sent_i] = r["text"]
    docs = [" ".join(sents[i] for i in sorted(sents)) for sents in by_doc.values()]
    return [d for d in docs if d.strip()]


def minhash_dedup(docs: list[dict], control_texts: Sequence[str],
                  threshold: float = DEDUP_THRESHOLD) -> tuple[list[dict], int]:
    """Drop PolyDB docs whose MinHash Jaccard vs any control doc >= ``threshold``.

    Returns ``(kept_docs, n_discarded)``. Deterministic: signatures come from
    :func:`chemmind.ingestion.dedup.minhash_signatures` (fixed shingling +
    coefficients), so the discard set never drifts between runs.
    """
    if not control_texts:
        return docs, 0
    control_sigs = minhash_signatures(list(control_texts), num_hashes=NUM_HASHES)
    doc_sigs = minhash_signatures([d["text"] for d in docs], num_hashes=NUM_HASHES)
    kept: list[dict] = []
    discarded = 0
    for i, doc in enumerate(docs):
        near = False
        for j in range(len(control_texts)):
            if estimated_jaccard(doc_sigs[i], control_sigs[j]) >= threshold:
                near = True
                break
        if near:
            discarded += 1
        else:
            kept.append(doc)
    return kept, discarded


# ---------------------------------------------------------------------------
# Sentence-level span matching + row building
# ---------------------------------------------------------------------------
def _match_component_spans(tokens: Sequence, comp_index: dict[str, bool],
                           comp_index_nospace: dict[str, bool]) -> list[tuple[int, int, str, bool]]:
    """Greedily match component names (organic flag) onto the token stream.

    Two normalisations are tried per k-token window so both space-joined and
    fused surfaces match (``divinylbenzene`` vs ``divinyl benzene``). Longest
    match per start wins; matches are non-overlapping.
    """
    lower = [t.text.lower() for t in tokens]
    n = len(lower)
    matches: list[tuple[int, int, str, bool]] = []
    for i in range(n):
        best: tuple[int, bool] | None = None  # (end, organic)
        for k in range(1, 7):
            if i + k > n:
                break
            window = lower[i : i + k]
            joined = " ".join(window)
            collapsed = re.sub(r"\s+", " ", joined).strip()
            nospace = collapsed.replace(" ", "")
            organic: bool | None = None
            if collapsed in comp_index:
                organic = comp_index[collapsed]
            elif nospace in comp_index_nospace:
                organic = comp_index_nospace[nospace]
            if organic is not None and (best is None or k > best[0] - i):
                best = (i + k, organic)
        if best is not None:
            matches.append((i, best[0], " ".join(lower[i : best[0]]), best[1]))
    accepted: list[tuple[int, int, str, bool]] = []
    covered_until = -1
    for start, end, surf, organic in sorted(matches, key=lambda m: (m[0], -(m[1] - m[0]))):
        if start >= covered_until:
            accepted.append((start, end, surf, organic))
            covered_until = end
    return accepted


def _build_polydb_row(tokens: Sequence, matches: list[tuple[int, int, str, bool]],
                      sent_text: str, char_offset: int, doc_id: str, sent_i: int,
                      pipe_cfg: PipelineConfig) -> dict:
    """Token-direct row: ORGANIC positives + zero-gradient non-organic components."""
    span_starts: list[int] = []
    span_ends: list[int] = []
    span_labels: list[list[str]] = []
    span_ignored: list[list[str]] = []
    span_surfaces: list[str] = []
    for ts, te, _surf, organic in matches:
        span_starts.append(ts)
        span_ends.append(te)
        if organic:
            span_labels.append(["ORGANIC"])
            span_ignored.append([])
        else:
            # non-organic component: explicit hard negative with ORGANIC ignored
            # -> zero ORGANIC gradient (must not teach "matrix/monomer != ORGANIC").
            span_labels.append([])
            span_ignored.append(["ORGANIC"])
        span_surfaces.append(sent_text[tokens[ts].start : tokens[te - 1].end])
    order = sorted(range(len(span_starts)), key=lambda j: (span_starts[j], span_ends[j]))
    buckets, byte_ids = token_features(
        tokens,
        num_buckets=100_000,
        max_bytes=pipe_cfg.max_bytes,
        min_subword=pipe_cfg.min_subword,
        max_subword=pipe_cfg.max_subword,
    )
    token_starts, token_ends = _token_text_offsets(tokens)
    safe_doc = doc_id.replace(":", "_")
    return {
        "id": f"{POLYDB_DATASET}:{safe_doc}:{sent_i}:0",
        "dataset": POLYDB_DATASET,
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
        "tier_weight": tier_weight(POLYDB_DATASET),
        "split": "train",
        "dataset_mask": list(dataset_mask(POLYDB_DATASET)),
    }


def build_polydb_organic_rows(
    docs: Sequence[dict],
    pipe_cfg: PipelineConfig | None = None,
    max_sentences: int | None = None,
    stats_out: dict | None = None,
) -> list[dict]:
    """Build polydb-organic rows from mined docs (ORGANIC positives only).

    A sentence yields a row iff it contains >=1 mined ORGANIC component. Rows
    are sentence-level, split ``train``, ORGANIC-only supervision.
    """
    pipe_cfg = pipe_cfg or PipelineConfig()
    stats: dict = {
        "docs_in": len(docs),
        "rows": 0,
        "organic_spans": 0,
        "ignored_spans": 0,
        "too_long_dropped": 0,
        "no_organic_dropped": 0,
    }
    rows: list[dict] = []
    for doc in docs:
        if max_sentences is not None and len(rows) >= max_sentences:
            break
        # component index for this doc (collapsed + space-removed normalisations)
        comp_index: dict[str, bool] = {}
        comp_index_nospace: dict[str, bool] = {}
        for comp in doc["components"]:
            collapsed = _normalize_name(comp["name"])
            organic = comp["organic"]
            if not collapsed:
                continue
            # prefer the organic flag if a surface collides across components
            comp_index.setdefault(collapsed, organic)
            comp_index_nospace.setdefault(collapsed.replace(" ", ""), organic)
        if not comp_index:
            continue
        doc_text = normalize_unicode(doc["text"])
        for sent_i, sent in enumerate(split_sentences(doc_text)):
            if max_sentences is not None and len(rows) >= max_sentences:
                break
            tokens = tokenize(sent.text)
            if not tokens or len(tokens) > pipe_cfg.t_max:
                if tokens:
                    stats["too_long_dropped"] += 1
                continue
            matches = _match_component_spans(tokens, comp_index, comp_index_nospace)
            organic_matches = [m for m in matches if m[3]]
            if not organic_matches:
                stats["no_organic_dropped"] += 1
                continue
            row = _build_polydb_row(
                tokens, matches, sent.text, sent.char_offset + tokens[0].start,
                doc["doc_id"], sent_i, pipe_cfg,
            )
            rows.append(row)
            stats["rows"] += 1
            stats["organic_spans"] += sum(1 for m in matches if m[3])
            stats["ignored_spans"] += sum(1 for m in matches if not m[3])
    if stats_out is not None:
        stats_out.update(stats)
    return rows


def collect_organic_examples(docs: Sequence[dict],
                             pipe_cfg: PipelineConfig | None = None,
                             n: int = 10) -> list[dict]:
    """Sample up to ``n`` mined-ORGANIC examples for the verification report.

    Each example: ``{surface, role, smiles, sentence}`` — the component surface,
    its PolyDB role, its SMILES (or None), and a sentence where it actually
    matches. Deterministic: source doc order, first matching sentence per
    component. Used ONLY for human verification of the mining rules.
    """
    pipe_cfg = pipe_cfg or PipelineConfig()
    examples: list[dict] = []
    for doc in docs:
        if len(examples) >= n:
            break
        organic_comps = [c for c in doc["components"] if c["organic"]]
        if not organic_comps:
            continue
        comp_index: dict[str, bool] = {}
        comp_index_ns: dict[str, bool] = {}
        for c in organic_comps:
            col = _normalize_name(c["name"])
            if col:
                comp_index.setdefault(col, True)
                comp_index_ns.setdefault(col.replace(" ", ""), True)
        doc_text = normalize_unicode(doc["text"])
        for sent in split_sentences(doc_text):
            if len(examples) >= n:
                break
            tokens = tokenize(sent.text)
            if not tokens or len(tokens) > pipe_cfg.t_max:
                continue
            matches = _match_component_spans(tokens, comp_index, comp_index_ns)
            organic_matches = [m for m in matches if m[3]]
            if not organic_matches:
                continue
            surf_norm = _normalize_name(organic_matches[0][2])
            comp = next(
                (c for c in organic_comps if _normalize_name(c["name"]) == surf_norm),
                organic_comps[0],
            )
            examples.append({
                "surface": comp["name"],
                "role": comp["role"],
                "smiles": comp["smiles"],
                "sentence": sent.text.strip()[:220],
            })
    return examples[:n]