"""Language-aware Unicode text normalisation for English, Hindi, and Tamil."""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str, language: str) -> str:
    """Normalize text consistently across references and ASR predictions.

    Rules:
    - Apply Unicode NFC normalization so composed/decomposed Indic characters match.
    - Replace Unicode punctuation (category 'P*', e.g., '.', ',', '?', '।') with spaces.
    - Preserve letters ('L*'), combining marks/matras ('M*'), and digits ('N*').
    - Lowercase English ('en_us') text.
    - Collapse repeated whitespace and strip leading/trailing spaces.
    """
    if not text:
        return ""

    nfc = unicodedata.normalize("NFC", text)
    if language == "en_us":
        nfc = nfc.lower()

    cleaned_chars: list[str] = []
    for ch in nfc:
        cat = unicodedata.category(ch)
        if cat[0] in {"L", "M", "N"}:
            cleaned_chars.append(ch)
        elif ch.isspace() or cat[0] == "P":
            cleaned_chars.append(" ")
        # Other control/symbol characters are dropped without gluing adjacent words

    return _WHITESPACE_RE.sub(" ", "".join(cleaned_chars)).strip()
