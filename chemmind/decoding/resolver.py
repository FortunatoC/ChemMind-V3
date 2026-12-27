"""Phase 6 — Span Resolver (spec §1).

Logits are moved to CPU float32 (``.float().cpu()``) and decoded deterministically
with Numba ``@njit(nogil=True, parallel=True, cache=True)`` + ``prange`` over the
batch (Strada A, ADR-2):

- **threshold** mode: multi-label. Per class, candidates with
  ``sigmoid(logit / T_c) >= tau_c`` are ordered by (score desc, start asc, length
  asc) and greedily accepted against that class's OWN token-occupancy array
  ``occ[c]``: overlaps are resolved WITHIN a class, but spans of different
  classes may co-occur on the same tokens (classes are not mutually exclusive --
  a composite can be ORGANIC + INORGANIC, and POLYMER/ORGANIC must not block
  CHEM_OR_MAT spans).
- **disjoint** mode: linear DP ``O(L_max * T)`` per class.

Tie-breaks are strict-float comparisons in fixed iteration order: skip beats span
on an exact DP tie; shorter span beats longer; earlier start beats later. A
pure-numpy reference implementation (:func:`dp_disjoint_reference`) exists as the
test oracle for the Numba kernels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from chemmind.taxonomy import CLASSES


@dataclass(frozen=True, slots=True, order=True)
class Entity:
    start: int  # token index, inclusive
    end: int  # token index, exclusive
    label: str
    score: float


def logits_to_probs(logits, temperature) -> np.ndarray:
    """torch (B,K,C) logits -> float32 (B,K,C) probabilities on CPU.

    ``temperature`` is a scalar float or a per-class (C,) array (also accepts a
    list); a (C,) array divides each class channel by its own temperature.
    """
    import torch

    arr = logits.detach().float().cpu().numpy()
    t = np.asarray(temperature, dtype=np.float32)
    if t.ndim == 0:  # scalar
        if t != np.float32(1.0):
            arr = arr / t
    else:  # per-class (C,): broadcast over the class dim
        arr = arr / t
    # Stable sigmoid: float32 np.exp overflows past |x|~88.7, so clip in
    # float64 before exp; cast the result back to float32 (B,K,C) probs.
    clipped = np.clip(arr.astype(np.float64, copy=False), -88.0, 88.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def prune_spans_by_mention(
    span_mask: np.ndarray,
    mention_probs: np.ndarray,
    l_max: int,
    epsilon: float,
) -> np.ndarray:
    """Drop candidate spans whose mean token mentionness < epsilon (spec phase 3).

    span_mask: (B, K) bool; mention_probs: (B, T) float; K = T * l_max.
    """
    b, k = span_mask.shape
    t = mention_probs.shape[1]
    # +l_max slack: invalid (t, L) combos index up to t+l_max-1; their mean is
    # irrelevant because the final AND with span_mask drops them.
    cs = np.zeros((b, t + l_max + 1), dtype=np.float64)
    np.cumsum(mention_probs.astype(np.float64), axis=1, out=cs[:, 1 : t + 1])
    starts = np.arange(t).reshape(1, t, 1)
    lengths = np.arange(1, l_max + 1).reshape(1, 1, l_max)
    span_mean = (cs[:, starts + lengths] - cs[:, starts]) / lengths  # (B, T, L)
    keep = span_mean >= epsilon
    return span_mask & keep.reshape(b, k)


@njit(nogil=True, parallel=True, cache=True)
def _dp_disjoint_kernel(probs, valid, seq_len, t_max, l_max, num_classes):
    """Linear DP over positions per (batch, class). probs: (B,K,C) f32,
    valid: (B,K) bool, seq_len: (B,) int64. Returns packed entity arrays."""
    b_count = probs.shape[0]
    out_start = np.zeros((b_count, num_classes, t_max), dtype=np.int32)
    out_end = np.zeros((b_count, num_classes, t_max), dtype=np.int32)
    out_score = np.zeros((b_count, num_classes, t_max), dtype=np.float32)
    out_count = np.zeros((b_count, num_classes), dtype=np.int32)

    for b in prange(b_count):
        n = seq_len[b]
        for c in range(num_classes):
            dp = np.zeros(n + 1, dtype=np.float64)
            choice = np.full(n + 1, -1, dtype=np.int32)
            for t in range(1, n + 1):
                best = dp[t - 1]  # skip wins exact ties (iteration order)
                best_l = -1
                for l in range(1, l_max + 1):
                    start = t - l
                    if start < 0:
                        break
                    idx = start * l_max + (l - 1)
                    if not valid[b, idx]:
                        continue
                    cand = dp[start] + float(probs[b, idx, c])
                    if cand > best:
                        best = cand
                        best_l = l
                dp[t] = best
                choice[t] = best_l
            cnt = 0
            t = n
            while t > 0:
                l = choice[t]
                if l < 0:
                    t -= 1
                else:
                    start = t - l
                    out_start[b, c, cnt] = start
                    out_end[b, c, cnt] = t
                    out_score[b, c, cnt] = probs[b, start * l_max + (l - 1), c]
                    cnt += 1
                    t = start
            out_count[b, c] = cnt
    return out_start, out_end, out_score, out_count


@njit(nogil=True, parallel=True, cache=True)
def _threshold_kernel(probs, cand_idx, cand_count, seq_len, t_max, l_max, num_classes):
    """Greedy per-class occupancy resolution over pre-sorted candidates
    (deterministic ordering is built on the numpy side with np.lexsort). Each
    class resolves overlaps against its own ``occ[c]`` array, so spans of
    different classes may overlap (multi-label)."""
    b_count = probs.shape[0]
    out_start = np.zeros((b_count, num_classes, t_max), dtype=np.int32)
    out_end = np.zeros((b_count, num_classes, t_max), dtype=np.int32)
    out_score = np.zeros((b_count, num_classes, t_max), dtype=np.float32)
    out_count = np.zeros((b_count, num_classes), dtype=np.int32)

    for b in prange(b_count):
        n = seq_len[b]
        # Per-class occupancy: occ[c] blocks only class-c spans, never another
        # class's. Within a class the greedy (score desc) pass still drops
        # overlapping lower-score candidates.
        occ = np.zeros((num_classes, n), dtype=np.bool_)
        for c in range(num_classes):
            cnt = 0
            for i in range(cand_count[b, c]):
                idx = cand_idx[b, c, i]
                start = idx // l_max
                end = start + (idx % l_max) + 1
                if end > n:
                    continue
                overlap = False
                for p in range(start, end):
                    if occ[c, p]:
                        overlap = True
                        break
                if overlap:
                    continue
                for p in range(start, end):
                    occ[c, p] = True
                out_start[b, c, cnt] = start
                out_end[b, c, cnt] = end
                out_score[b, c, cnt] = probs[b, idx, c]
                cnt += 1
            out_count[b, c] = cnt
    return out_start, out_end, out_score, out_count


def _pack(out_start, out_end, out_score, out_count) -> list[list[Entity]]:
    b_count = out_count.shape[0]
    num_classes = out_count.shape[1]
    result: list[list[Entity]] = []
    for b in range(b_count):
        entities: list[Entity] = []
        for c in range(num_classes):
            label = CLASSES[c]
            for i in range(out_count[b, c]):
                entities.append(
                    Entity(
                        start=int(out_start[b, c, i]),
                        end=int(out_end[b, c, i]),
                        label=label,
                        score=float(out_score[b, c, i]),
                    )
                )
        entities.sort(key=lambda e: (e.start, e.end, e.label))
        result.append(entities)
    return result


def decode_threshold(
    probs: np.ndarray,
    span_mask: np.ndarray,
    seq_len: np.ndarray,
    l_max: int,
    thresholds: np.ndarray,
) -> list[list[Entity]]:
    """probs: (B,K,C) f32; span_mask: (B,K) bool; seq_len: (B,) int;
    thresholds: (C,) f32 per-class tau_c."""
    probs = np.ascontiguousarray(probs, dtype=np.float32)
    span_mask = np.ascontiguousarray(span_mask, dtype=np.bool_)
    seq_len = np.ascontiguousarray(seq_len, dtype=np.int64)
    thresholds = np.ascontiguousarray(thresholds, dtype=np.float32)
    b_count, k, num_classes = probs.shape
    t_max = k // l_max

    starts = (np.arange(k) // l_max).astype(np.int64)
    lengths = (np.arange(k) % l_max + 1).astype(np.int64)
    cand_idx = np.zeros((b_count, num_classes, k), dtype=np.int32)
    cand_count = np.zeros((b_count, num_classes), dtype=np.int64)
    for b in range(b_count):
        for c in range(num_classes):
            sel = span_mask[b] & (probs[b, :, c] >= thresholds[c])
            idx = np.flatnonzero(sel)
            if idx.size == 0:
                continue
            # Deterministic order: score desc, then start asc, then length asc.
            order = np.lexsort((lengths[idx], starts[idx], -probs[b, idx, c]))
            cand_idx[b, c, : idx.size] = idx[order].astype(np.int32)
            cand_count[b, c] = idx.size

    out = _threshold_kernel(probs, cand_idx, cand_count, seq_len, t_max, l_max, num_classes)
    return _pack(*out)


def decode_disjoint(
    probs: np.ndarray,
    span_mask: np.ndarray,
    seq_len: np.ndarray,
    l_max: int,
) -> list[list[Entity]]:
    """Linear DP O(L_max * T) per class; spans disjoint within each class."""
    probs = np.ascontiguousarray(probs, dtype=np.float32)
    span_mask = np.ascontiguousarray(span_mask, dtype=np.bool_)
    seq_len = np.ascontiguousarray(seq_len, dtype=np.int64)
    b_count, k, num_classes = probs.shape
    t_max = k // l_max
    out = _dp_disjoint_kernel(probs, span_mask, seq_len, t_max, l_max, num_classes)
    return _pack(*out)


def dp_disjoint_reference(
    probs: np.ndarray,
    span_mask: np.ndarray,
    seq_len: np.ndarray,
    l_max: int,
) -> list[list[Entity]]:
    """Pure-numpy/Python reference with identical tie-break rules (test oracle)."""
    b_count, k, num_classes = probs.shape
    result: list[list[Entity]] = []
    for b in range(b_count):
        n = int(seq_len[b])
        per_seq: list[Entity] = []
        for c in range(num_classes):
            dp = [0.0] * (n + 1)
            choice = [-1] * (n + 1)
            for t in range(1, n + 1):
                best = dp[t - 1]
                best_l = -1
                for l in range(1, l_max + 1):
                    start = t - l
                    if start < 0:
                        break
                    idx = start * l_max + (l - 1)
                    if not span_mask[b, idx]:
                        continue
                    cand = dp[start] + float(probs[b, idx, c])
                    if cand > best:
                        best = cand
                        best_l = l
                dp[t] = best
                choice[t] = best_l
            t = n
            while t > 0:
                l = choice[t]
                if l < 0:
                    t -= 1
                else:
                    start = t - l
                    per_seq.append(
                        Entity(start, t, CLASSES[c], float(probs[b, start * l_max + (l - 1), c]))
                    )
                    t = start
        per_seq.sort(key=lambda e: (e.start, e.end, e.label))
        result.append(per_seq)
    return result


def decode(
    probs: np.ndarray,
    span_mask: np.ndarray,
    seq_len: np.ndarray,
    l_max: int,
    mode: str = "threshold",
    thresholds: np.ndarray | None = None,
) -> list[list[Entity]]:
    """Dispatch on decode mode (spec: tau_c multi-label OR disjoint DP)."""
    if mode == "threshold":
        if thresholds is None:
            raise ValueError("threshold mode requires per-class thresholds")
        return decode_threshold(probs, span_mask, seq_len, l_max, thresholds)
    if mode == "disjoint":
        return decode_disjoint(probs, span_mask, seq_len, l_max)
    raise ValueError(f"unknown decode mode: {mode!r}")


def merge_adjacent_entities(entities: list[Entity]) -> list[Entity]:
    """Opt-in V3.6 post-decode reassembly of contiguous same-label fragments.

    Extreme IUPAC macrocycles (gold ``L > L_max``) cannot be predicted as one
    span, but the decoder frequently emits them as several *contiguous*
    same-label fragments (a 53-token chemu name arrives as ~12-token chunks at
    ``L_max=12``). This reassembles each run of entities that share a label and
    are contiguous in the token sequence (``prev.end == next.start``) into a
    single entity spanning the run; the merged score is the run maximum
    (deterministic, adds no new information). Gapped or different-label runs are
    left untouched, and multi-label overlaps (ORGANIC + CHEM_OR_MAT on the same
    tokens) are preserved because only identical labels merge.

    NOT applied inside :func:`decode` -- callers opt in explicitly, e.g.::

        entities = merge_adjacent_entities(decode(...)[b])
    """
    if len(entities) <= 1:
        return list(entities)
    ordered = sorted(entities, key=lambda e: (e.start, e.end, e.label))
    merged: list[Entity] = []
    for e in ordered:
        if merged:
            last = merged[-1]
            if last.label == e.label and last.end == e.start:
                merged[-1] = Entity(
                    last.start, e.end, last.label, max(last.score, e.score)
                )
                continue
        merged.append(e)
    return merged


# --- V3.7: IUPAC-aware post-decode merge (opt-in; base tokenization untouched) --

# Connector characters allowed inside a merge gap: brackets, hyphens (ASCII +
# unicode variants), commas, apostrophes and digits. Letters NEVER qualify, so
# English conjunctions ("and", "or", "in", "with", "of") and the "/" separator
# of distinct materials ("PCL/gelatin") always reject the merge.
_IUPAC_GAP_CHARS = frozenset("()[]-–—,'") | frozenset("0123456789")
# Uppercase stereo descriptors. They may appear inside connector gaps ("(R)-",
# "(2S,3S)-") or stand ALONE (the gap must then be exactly one of them); the
# "at least one connector char" rule in _iupac_gap_mergeable keeps multi-letter
# words ("or", "on", "so", "no") from ever qualifying.
_IUPAC_STEREO_CHARS = frozenset("RSEZNO")


def _iupac_gap_mergeable(gap: str) -> bool:
    """True when ``gap`` (the raw TEXT between two entities) is pure chemical
    connector.

    Rules, in order:

    1. A whitespace-adjacent bracket or comma in the RAW gap rejects the merge
       (" (", "( ", ", ", " ,"). Those separate a name from a parenthetical
       abbreviation ("... diacrylate (PEGDA)") or list distinct materials
       ("strontium hexaferrite, Fe12O19Sr") — distinct gold spans. IUPAC-
       internal connectors are tight ("poly(lactic", "2,6(", "co-glycolic").
       Hyphens/digits/quotes/apostrophes MAY keep surrounding whitespace
       (" - " locant separators inside IUPAC names still merge).
    2. A whitespace-ONLY gap does NOT merge: "zinc oxide" / "curcumin alginate"
       are distinct gold spans, so space-separated fragments stay separate.
    3. After stripping, every character must be a chemical connector
       (:data:`_IUPAC_GAP_CHARS`: brackets/hyphens/commas/apostrophes/digits)
       or a stereo-descriptor character (:data:`_IUPAC_STEREO_CHARS`), AND the
       gap must contain at least one connector character. So lone stereo
       characters (R/S/E/Z/N/O) qualify, but multi-letter words never do:
       "or"/"on" are stereo letters with no connector, "and"/"in"/"with"
       contain non-connector letters.
    """
    stripped = gap.strip()
    if not stripped:
        return False
    for i, ch in enumerate(gap):
        if ch in "()[],":
            if (i > 0 and gap[i - 1].isspace()) or (
                    i + 1 < len(gap) and gap[i + 1].isspace()):
                return False
    if not all(ch in _IUPAC_GAP_CHARS or ch in _IUPAC_STEREO_CHARS
               for ch in stripped):
        return False
    if any(ch in _IUPAC_GAP_CHARS for ch in stripped):
        return True
    return len(stripped) == 1  # lone stereo descriptor


def _iupac_labels_compatible(a: str, b: str) -> str | None:
    """Merged label for two adjacent entities, or ``None`` when incompatible.

    Identical labels merge into themselves; a CHEM_OR_MAT fragment may merge
    with any chemical class (the merged label becomes CHEM_OR_MAT). Two
    DIFFERENT concrete classes (ORGANIC + INORGANIC) do NOT merge: composite
    names are annotated per-component in gold, fusing them would destroy both
    gold spans.
    """
    if a == b:
        return a
    if a == "CHEM_OR_MAT" or b == "CHEM_OR_MAT":
        return "CHEM_OR_MAT"
    return None


def merge_iupac_entities(
    entities: list[Entity],
    char_spans: list[tuple[int, int]],
    text: str,
    *,
    max_gap_chars: int = 8,
) -> list[Entity]:
    """Opt-in V3.7 post-decode reassembly of IUPAC-name fragments.

    Long IUPAC names (gold ``L > L_max``) arrive as several fragments when the
    decoder splits them at bracket/hyphen/comma boundaries (``poly`` +
    ``(lactic-co-glycolic acid)``). Two consecutive entities are merged only
    when ALL hold:

    - they do not overlap in tokens (``prev.end <= next.start``);
    - the TEXT between them (``text[prev_char_end : next_char_start]``) is
      pure chemical connector — see :func:`_iupac_gap_mergeable`;
    - the raw gap is at most ``max_gap_chars`` characters;
    - labels are compatible (:func:`_iupac_labels_compatible`).

    NEVER merges across English words ("Doxorubicin and cisplatin", "extract
    of cinchona") or across "/" between distinct materials ("PCL/gelatin"):
    those gaps contain letters or "/" and reject. Whitespace-only gaps do not
    merge. Whitespace-adjacent brackets/commas (" (", ", ") do NOT merge:
    those separate a name from a parenthetical abbreviation
    (``... diacrylate (PEGDA)``) or list distinct materials (``X, Y``); tight
    IUPAC connectors (``poly(lactic``, ``2,6(``, `` - ``) still merge.

    Base tokenization is NOT touched: this is a post-decode, opt-in reassembly.
    Callers pass the char span of each entity, e.g.
    ``(token_starts[e.start], token_ends[e.end - 1])``. The merged entity
    spans both fragments with the maximum score; output is sorted by
    (start, end, label) and re-running on the output merges nothing further.
    NOT applied inside :func:`decode`::

        entities = merge_iupac_entities(decode(...)[b], char_spans, text)
    """
    if len(entities) <= 1:
        return sorted(entities, key=lambda e: (e.start, e.end, e.label))
    ordered = sorted(
        zip(entities, char_spans),
        key=lambda pair: (pair[0].start, pair[0].end, pair[0].label),
    )
    merged: list[tuple[Entity, tuple[int, int]]] = []
    for ent, cspan in ordered:
        if merged:
            prev, pcspan = merged[-1]
            label = (
                _iupac_labels_compatible(prev.label, ent.label)
                if prev.end <= ent.start and pcspan[1] <= cspan[0]
                else None
            )
            gap = text[pcspan[1] : cspan[0]] if pcspan[1] <= cspan[0] else ""
            if (
                label is not None
                and len(gap) <= max_gap_chars
                and _iupac_gap_mergeable(gap)
            ):
                merged[-1] = (
                    Entity(prev.start, ent.end, label, max(prev.score, ent.score)),
                    (pcspan[0], cspan[1]),
                )
                continue
        merged.append((ent, cspan))
    return [ent for ent, _ in merged]