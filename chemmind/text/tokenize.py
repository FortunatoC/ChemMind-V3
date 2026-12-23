"""Chemical-aware tokenizer (spec §1 phase 0).

- NO lowercasing.
- Chemical formulas (``TiO2``, ``Fe3O4``, ``(NH4)2SO4``, ``SO4^2-``, ``Ca2+``)
  tokenize as single tokens. The ``(?![a-z])`` lookahead prevents matching a
  formula prefix inside a capitalised word ("Ti" in "Titanium").
- Every token carries absolute char offsets so annotation spans map exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Solvent stoplist (spec: "stoplist solventi"). Matched case-insensitively on the
# surface form; spans whose surface is entirely a stopword are dropped at ingestion
# and filtered at prediction. The model text itself is never lowercased.
SOLVENT_STOPWORDS: frozenset[str] = frozenset(
    {
        "water",
        "h2o",
        "ethanol",
        "etoh",
        "methanol",
        "meoh",
        "isopropanol",
        "ipa",
        "chloroform",
        "acetone",
        "dmso",
        "thf",
        "dmf",
        "nmp",
        "nmt",
        "acetonitrile",
        "hexane",
        "heptane",
        "octane",
        "pentane",
        "cyclohexane",
        "toluene",
        "xylene",
        "dioxane",
        "diethylether",
        # Biological buffers (V3.1): PBS escaped as POLYMER (0.582) in the V3.0.0
        # qualitative test. Filtered as isolated buffer spans (whole-surface match),
        # never as part of a longer polymer name. The bare acronym is matched
        # CASE-SENSITIVELY in is_solvent_stopword: "PbS" (lead sulfide) lowercases
        # to "pbs" but is a real inorganic material that must not be filtered.
        "pbs",
        "phosphate buffered saline",
        "phosphate-buffered-saline",
    }
)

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


@dataclass(frozen=True)
class Token:
    text: str
    start: int  # absolute char offset, inclusive
    end: int  # exclusive


def tokenize(text: str) -> list[Token]:
    """Tokenise ``text`` into non-overlapping tokens with absolute offsets."""
    return [Token(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def is_solvent_stopword(surface: str) -> bool:
    """True if the span surface is a solvent/buffer filtered from supervision.

    Case-insensitive for normal words and the unambiguous multi-word buffer
    phrases. The bare acronym ``PBS`` is the exception: matched case-sensitively
    (exact uppercase ``PBS`` only) because ``PbS`` (lead sulfide, an inorganic
    material) lowercases to the same string.
    """
    s = surface.strip()
    low = s.lower()
    if low not in SOLVENT_STOPWORDS:
        return False
    if low == "pbs" and s != "PBS":
        return False  # PbS / pbs / Pbs -> not the uppercase buffer acronym
    return True