#!/usr/bin/env python3
"""ChemMind V3.8.0 — standalone, torch-free chemical NER inference.

A self-contained reproduction of the ChemMind V3.8.0 pipeline that runs from
raw text with only four runtime dependencies — ``numpy``, ``xxhash``,
``onnxruntime``, ``huggingface_hub`` — plus the standard library. No PyTorch,
no ``chemmind`` package, no Numba: the whole chain

    normalize_unicode -> tokenize -> subword xxhash -> byte features
    -> ONNX forward (model.onnx) -> per-class temperature sigmoid
    -> greedy threshold decode -> solvent-stopword filter

is re-implemented here, so a downloaded ``model.onnx`` works out-of-the-box.

The implementation is bit-parity with the reference release: it is verified
against ``chemmind.export.parity`` on the control-6 sentences and the Pareto
golden-200 (general/polyabs routing), producing identical entities and labels.

Library usage::

    from inference import ChemMindV3

    model = ChemMindV3.from_hf("FortunatoC/ChemMind-V3")  # or ChemMindV3("/bundle/dir")
    model.predict("Porous collagen-hydroxyapatite scaffolds loaded with TiO2 ... in PBS.")
    # -> [{"start": .., "end": .., "label": "CHEM_OR_MAT",
    #      "surface": "..", "score": ..}, ...]   (token indices, end-exclusive)

CLI usage::

    python inference.py "Porous collagen-hydroxyapatite composite scaffolds ..."
    python inference.py --model-dir /path/to/bundle --schema polyabs "..."
    echo "..." | python inference.py --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple, cast

import numpy as np
import onnxruntime as ort
import xxhash

# --------------------------------------------------------------------------- #
# Taxonomy — fixed by the model architecture; order == output channel order.
# --------------------------------------------------------------------------- #
CLASSES: tuple[str, ...] = ("ORGANIC", "INORGANIC", "POLYMER", "CHEM_OR_MAT")
CLASS_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}

# --------------------------------------------------------------------------- #
# Phase 0 — Unicode normalisation: subscript/superscript digits + charge signs
# mapped to ASCII. Never lowercases. (Codepoints identical to
# chemmind.text.normalize; written as escapes to stay unambiguous.)
# --------------------------------------------------------------------------- #
_SUBSCRIPT_DIGITS = str.maketrans(
    "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089", "0123456789"
)
_SUPERSCRIPT_DIGITS = str.maketrans(
    "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079", "0123456789"
)
_SIGNS = str.maketrans({"\u207a": "+", "\u207b": "-", "\u2212": "-"})


def normalize_unicode(text: str) -> str:
    """Map Unicode subscript/superscript digits and charge signs to ASCII."""
    return (
        text.translate(_SUBSCRIPT_DIGITS)
        .translate(_SUPERSCRIPT_DIGITS)
        .translate(_SIGNS)
    )


# --------------------------------------------------------------------------- #
# Phase 0 — chemical-aware tokenizer (verbatim from chemmind.text.tokenize).
# Formulas (TiO2, (NH4)2SO4, SO4^2-, Ca2+) are single tokens; the (?![a-z])
# lookahead stops a formula prefix from matching inside a capitalised word.
# --------------------------------------------------------------------------- #
_SYMBOL = r"[A-Z][a-z]?"
_ATOM = _SYMBOL + r"\d*"
_SEQUENCE = _ATOM + rf"(?:{_ATOM})*"
_GROUP = rf"\({_SEQUENCE}\)\d*"
_FORMULA_CORE = rf"(?:{_GROUP})?{_SEQUENCE}"
_FORMULA = rf"{_FORMULA_CORE}(?:\^?\d{{0,2}}[+-])?"
_WORD = r"[A-Za-z]+(?:['\-][A-Za-z]+)*"
_NUMBER = r"\d+(?:[.,]\d+)?"
_OTHER = r"[^\s]"

_TOKEN_RE = re.compile(
    rf"(?P<formula>{_FORMULA})(?![a-z])"
    rf"|(?P<word>{_WORD})"
    rf"|(?P<number>{_NUMBER})"
    rf"|(?P<other>{_OTHER})"
)


class Token(NamedTuple):
    text: str
    start: int  # absolute char offset, inclusive
    end: int    # absolute char offset, exclusive


def tokenize(text: str) -> list[Token]:
    """Tokenise ``text`` into non-overlapping tokens with absolute offsets."""
    return [Token(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


# --------------------------------------------------------------------------- #
# Phase 1 — deterministic subword hashing (xxh64, stable across platforms)
# + per-token UTF-8 byte features. Bucket 0 and byte id 0 are padding.
# --------------------------------------------------------------------------- #
def subwords(token: str, min_len: int = 3, max_len: int = 6) -> list[str]:
    """Char n-grams of length min_len..max_len; short tokens contribute themselves."""
    if len(token) < min_len:
        return [token]
    out: list[str] = []
    for n in range(min_len, max_len + 1):
        if n > len(token):
            break
        for i in range(len(token) - n + 1):
            out.append(token[i : i + n])
    return out


def hash_subword(sw: str, num_buckets: int = 100_000) -> int:
    """Deterministic bucket in 1..num_buckets-1 (0 reserved for padding)."""
    digest = xxhash.xxh64(sw.encode("utf-8")).intdigest()
    return int(digest % (num_buckets - 1)) + 1


def token_buckets(token: str, num_buckets: int = 100_000,
                  min_len: int = 3, max_len: int = 6) -> list[int]:
    return [hash_subword(sw, num_buckets) for sw in subwords(token, min_len, max_len)]


def token_to_byte_ids(token: str, max_bytes: int = 24) -> list[int]:
    """UTF-8 bytes of ``token`` truncated to ``max_bytes``, shifted to 1..256."""
    raw = token.encode("utf-8")[:max_bytes]
    return [b + 1 for b in raw]


def token_features(tokens: list[Token], num_buckets: int, max_bytes: int,
                   min_subword: int = 3, max_subword: int = 6):
    """(buckets, byte_ids) per token; buckets 1..num_buckets-1, byte ids 1..256."""
    buckets = [token_buckets(t.text, num_buckets, min_subword, max_subword) for t in tokens]
    byte_ids = [token_to_byte_ids(t.text, max_bytes) for t in tokens]
    return buckets, byte_ids


# --------------------------------------------------------------------------- #
# Decoding — stable per-class temperature sigmoid + greedy threshold resolver.
# --------------------------------------------------------------------------- #
def probs_from_np(logits: np.ndarray, temperature) -> np.ndarray:
    """numpy mirror of chemmind.decoding.logits_to_probs.

    float32 divide by per-class temperature, float64 clip at +-88, float32
    sigmoid — identical stable math to the reference.
    """
    arr = np.asarray(logits, dtype=np.float32)
    t = np.asarray(temperature, dtype=np.float32)
    if t.ndim == 0:  # scalar
        if t != np.float32(1.0):
            arr = arr / t
    else:  # per-class (C,) broadcast over the class dim
        arr = arr / t
    clipped = np.clip(arr.astype(np.float64, copy=False), -88.0, 88.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def decode_threshold(probs: np.ndarray, span_mask: np.ndarray,
                     seq_len: np.ndarray, l_max: int,
                     thresholds: np.ndarray) -> list[list[tuple[int, int, str, float]]]:
    """Greedy per-class occupancy resolution — pure-numpy mirror of the Numba
    ``_threshold_kernel``. Multi-label: each class resolves overlaps against its
    OWN occupancy array, so different classes may co-occur on the same tokens.

    Span geometry ``idx = start * l_max + (length - 1)``; candidate order is
    score desc, start asc, length asc (``np.lexsort``); ties resolve in that
    fixed iteration order exactly like the reference kernel.
    """
    probs = np.ascontiguousarray(probs, dtype=np.float32)
    span_mask = np.ascontiguousarray(span_mask, dtype=np.bool_)
    seq_len = np.ascontiguousarray(seq_len, dtype=np.int64)
    thresholds = np.ascontiguousarray(thresholds, dtype=np.float32)
    b_count, k, num_classes = probs.shape
    starts_all = (np.arange(k) // l_max).astype(np.int64)
    lengths_all = (np.arange(k) % l_max + 1).astype(np.int64)
    result: list[list[tuple[int, int, str, float]]] = []
    for b in range(b_count):
        n = int(seq_len[b])
        entities: list[tuple[int, int, str, float]] = []
        for c in range(num_classes):
            sel = span_mask[b] & (probs[b, :, c] >= thresholds[c])
            idx = np.flatnonzero(sel)
            if idx.size == 0:
                continue
            order = np.lexsort((lengths_all[idx], starts_all[idx], -probs[b, idx, c]))
            occ = np.zeros(n, dtype=np.bool_)
            for ii in idx[order]:
                ii = int(ii)
                start = ii // l_max
                end = start + (ii % l_max) + 1
                if end > n:
                    continue
                if occ[start:end].any():
                    continue
                occ[start:end] = True
                entities.append((start, end, CLASSES[c], float(probs[b, ii, c])))
        entities.sort(key=lambda e: (e[0], e[1], e[2]))
        result.append(entities)
    return result


def _load_stoplist(path: Path) -> frozenset[str]:
    return frozenset(
        line.strip() for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def is_solvent_stopword(surface: str, stoplist: frozenset[str]) -> bool:
    """True if the span surface is a solvent/buffer to filter post-decode.

    Case-insensitive for normal words and multi-word buffer phrases; the bare
    acronym ``PBS`` is matched CASE-SENSITIVELY (exact uppercase only) so that
    ``PbS`` (lead sulfide, an inorganic material) is preserved.
    """
    s = surface.strip()
    low = s.lower()
    if low not in stoplist:
        return False
    if low == "pbs" and s != "PBS":
        return False
    return True


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
class ChemMindV3:
    """ChemMind V3.8.0 chemical NER over a downloaded ``model.onnx`` bundle.

    Parameters
    ----------
    model_dir:
        Directory holding ``model.onnx``, ``config.json``, ``calib.json`` and
        ``stoplist.txt`` (the Hugging Face bundle layout).
    providers:
        onnxruntime execution providers; defaults to ``["CPUExecutionProvider"]``.
        Pass ``["CUDAExecutionProvider", "CPUExecutionProvider"]`` to opt into GPU.
    """

    def __init__(self, model_dir, providers=None):
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        arch = cfg["architecture"]
        self.l_max = int(arch["l_max"])
        self.num_buckets = int(arch["num_buckets"])
        self.max_bytes = int(arch["max_bytes"])

        calib = json.loads((model_dir / "calib.json").read_text(encoding="utf-8"))
        self.temperature = calib.get("temperature", 1.0)
        self.tau = self._build_tau(calib.get("thresholds", {}))
        self.tau_polyabs = self._build_tau(calib.get("thresholds_polyabs", {}))

        self.stoplist = _load_stoplist(model_dir / "stoplist.txt")

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(
            str(model_dir / "model.onnx"), opts,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )

    @staticmethod
    def _build_tau(thresholds: dict) -> np.ndarray:
        tau = np.full(len(CLASSES), 0.5, dtype=np.float32)
        for cls, value in thresholds.items():
            if cls in CLASS_TO_INDEX:
                tau[CLASS_TO_INDEX[cls]] = float(value)
        return tau

    @classmethod
    def from_hf(cls, repo_id: str = "FortunatoC/ChemMind-V3", *,
                revision: str | None = None, cache_dir=None,
                providers=None, **kwargs) -> "ChemMindV3":
        """Download the ONNX bundle from the Hugging Face Hub and load it.

        Fetches only ``model.onnx``, ``config.json``, ``calib.json`` and
        ``stoplist.txt`` — the 66 MB ``model.safetensors`` master is skipped.
        """
        from huggingface_hub import snapshot_download

        local = snapshot_download(
            repo_id, revision=revision, cache_dir=cache_dir,
            allow_patterns=["model.onnx", "config.json", "calib.json", "stoplist.txt"],
        )
        return cls(local, providers=providers, **kwargs)

    def predict(self, text: str, schema: str = "general") -> list[dict]:
        """Extract chemical entities from raw ``text``.

        ``schema``: ``"general"`` (shared SpanClassifier over all 4 classes) or
        ``"polyabs"`` (PolyabsAdapter residual head + ``thresholds_polyabs``;
        use for polymer-abstracts-style text).

        Returns ``{"start", "end", "label", "surface", "score"}`` dicts sorted by
        ``(start, end, label)``; ``start``/``end`` are TOKEN indices (end
        exclusive) into ``tokenize(normalize_unicode(text))``.
        """
        if schema not in ("general", "polyabs"):
            raise ValueError(f"schema must be 'general' or 'polyabs', got {schema!r}")
        polyabs = schema == "polyabs"

        norm = normalize_unicode(text)
        tokens = tokenize(norm)
        if not tokens:
            return []

        buckets, byte_ids = token_features(tokens, self.num_buckets, self.max_bytes)
        t = len(tokens)
        s_max = max((len(bk) for bk in buckets), default=1)
        buckets_arr = np.zeros((1, t, s_max), dtype=np.int64)
        byte_ids_arr = np.zeros((1, t, self.max_bytes), dtype=np.int64)
        seq_len = np.array([t], dtype=np.int64)
        for j, bk in enumerate(buckets):
            buckets_arr[0, j, : len(bk)] = bk
        for j, bb in enumerate(byte_ids):
            byte_ids_arr[0, j, : len(bb)] = bb

        polyabs_mask = np.ones(1, dtype=bool) if polyabs else np.zeros(1, dtype=bool)
        span_logits, span_mask, _mention = self.sess.run(None, {
            "buckets": buckets_arr,
            "byte_ids": byte_ids_arr,
            "seq_len": seq_len,
            "polyabs_mask": polyabs_mask,
        })
        # onnxruntime's stubs type run() outputs as a loose union (ndarray |
        # SparseTensor | list | dict); at runtime they are dense ndarrays
        # (span_logits float32, span_mask bool). Narrow for the type checker.
        span_logits = cast(np.ndarray, span_logits)
        span_mask = cast(np.ndarray, span_mask)

        probs = probs_from_np(span_logits, self.temperature)
        tau = self.tau_polyabs if polyabs else self.tau
        entities = decode_threshold(probs, span_mask, seq_len, self.l_max, tau)[0]

        token_starts = [tok.start for tok in tokens]
        token_ends = [tok.end for tok in tokens]
        n = t
        preds: list[dict] = []
        for start, end, label, score in entities:
            if end > n:  # out-of-range guard (fragment spans beyond the sequence)
                continue
            surface = norm[token_starts[start] : token_ends[end - 1]]
            if is_solvent_stopword(surface, self.stoplist):
                continue
            preds.append({"start": start, "end": end, "label": label,
                          "surface": surface, "score": score})
        preds.sort(key=lambda p: (p["start"], p["end"], p["label"]))
        return preds


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="inference.py",
        description="ChemMind V3.8.0 torch-free chemical NER (ONNX, CPU by default).",
    )
    parser.add_argument("text", nargs="*",
                        help="raw text to annotate (reads stdin if omitted)")
    parser.add_argument("--model-dir", default=None,
                        help="local bundle dir (default: download from HF)")
    parser.add_argument("--repo", default="FortunatoC/ChemMind-V3",
                        help="Hugging Face repo id (default: %(default)s)")
    parser.add_argument("--schema", default="general", choices=["general", "polyabs"],
                        help="decoding schema (default: %(default)s)")
    parser.add_argument("--gpu", action="store_true",
                        help="opt into CUDAExecutionProvider (if available)")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)

    text = " ".join(args.text) if args.text else sys.stdin.read()
    if not text.strip():
        parser.error("no input text (pass it as an argument or via stdin)")

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.gpu else None
    if args.model_dir:
        model = ChemMindV3(args.model_dir, providers=providers)
    else:
        model = ChemMindV3.from_hf(args.repo, providers=providers)

    preds = model.predict(text, schema=args.schema)
    if args.json:
        print(json.dumps(preds, ensure_ascii=False, indent=2))
    else:
        word = "entity" if len(preds) == 1 else "entities"
        print(f"{len(preds)} {word} (schema={args.schema}):")
        for p in preds:
            print(f"  [{p['start']}:{p['end']}] {p['label']:<12} "
                  f"\"{p['surface']}\"  (score={p['score']:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())