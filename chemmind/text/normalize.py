"""Unicode normalisation and sentence splitting.

Rules (spec §1 phase 0): normalise Unicode sub/superscript digits (``₂`` -> ``2``),
NO lowercasing, sentence splitting with a token cap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SUPERSCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
# Charge signs: superscript plus/minus and the Unicode minus sign.
_SIGNS = str.maketrans({"⁺": "+", "⁻": "-", "−": "-"})

# Sentence boundary: terminator + whitespace + start of a new sentence, or newline.
# Limitation (documented): abbreviations like "e.g." split; acceptable for NER spans.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+(?=[A-Z0-9(\[])|\n+")


def normalize_unicode(text: str) -> str:
    """Map Unicode subscript/superscript digits and charge signs to ASCII.
    Never lowercases."""
    return (
        text.translate(_SUBSCRIPT_DIGITS)
        .translate(_SUPERSCRIPT_DIGITS)
        .translate(_SIGNS)
    )


@dataclass(frozen=True)
class Sentence:
    text: str
    char_offset: int  # absolute offset of ``text`` in the source document


def split_sentences(text: str) -> list[Sentence]:
    """Split into (sentence, absolute char offset). Empty/whitespace-only skipped."""
    out: list[Sentence] = []
    pos = 0
    for match in _SENTENCE_BREAK.finditer(text):
        piece = text[pos : match.start()]
        if piece.strip():
            out.append(Sentence(text=piece, char_offset=pos))
        pos = match.end()
    tail = text[pos:]
    if tail.strip():
        out.append(Sentence(text=tail, char_offset=pos))
    return out