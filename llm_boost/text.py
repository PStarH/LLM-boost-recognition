"""Deterministic text cleanup and chunking.

This module has no third-party dependencies and is the tested core of the
project. Optional LLM correction is injected as a callable so the rest of the
pipeline never depends on a model server.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Callable
from typing import Final

logger = logging.getLogger(__name__)

Corrector = Callable[[str], str]

_MIN_LLM_OUTPUT_RATIO: Final = 0.5
_MIN_LENGTH_FOR_RATIO_CHECK: Final = 40

_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u2007": " ",
        "\u202f": " ",
        "\u00ad": "",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\ufeff": "",
    }
)

_OCR_WORD_FIXES: Final = {
    "0f": "of",
    "0n": "on",
    "1n": "in",
    "adn": "and",
    "tbe": "the",
    "tbat": "that",
    "teh": "the",
    "thc": "the",
    "witb": "with",
    "wben": "when",
}

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK_RE = re.compile(r"(?<=[A-Za-z])-[ \t]*\n[ \t]*(?=[a-z])")
_INLINE_SPACE_RE = re.compile(r"[ \t\f\v]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,.;:!?%])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[{])[ \t]+")
_SPACE_BEFORE_CLOSE_RE = re.compile(r"[ \t]+([)\]}])")
_EXTRA_BLANK_LINES_RE = re.compile(r"\n{3,}")
_OCR_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(word) for word in _OCR_WORD_FIXES) + r")\b",
    re.IGNORECASE,
)


def _match_case(source: str, replacement: str) -> str:
    if source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def normalize_text(text: str) -> str:
    """Normalize OCR/ASR output without changing paragraph structure.

    Unicode is NFKC-normalized, typographic punctuation is mapped to ASCII,
    control characters are removed, line-broken hyphenation is joined, and
    whitespace is collapsed. Paragraph breaks are preserved.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_TRANSLATION)
    text = _CONTROL_RE.sub("", text)
    text = _HYPHEN_BREAK_RE.sub("", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _INLINE_SPACE_RE.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN_RE.sub(r"\1", text)
    text = _SPACE_BEFORE_CLOSE_RE.sub(r"\1", text)
    text = _EXTRA_BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def apply_common_fixes(text: str) -> str:
    """Correct a small allowlist of frequent whole-word OCR misreads."""

    def replace(match: re.Match[str]) -> str:
        source = match.group(0)
        return _match_case(source, _OCR_WORD_FIXES[source.lower()])

    return _OCR_WORD_RE.sub(replace, text)


def correct_text(text: str, corrector: Corrector | None = None) -> str:
    """Run deterministic cleanup, then an optional corrector with a fallback.

    A corrector that raises, returns a non-string, returns empty output, or
    returns a suspiciously short result is ignored. The deterministic result
    is always a valid return value.
    """
    cleaned = apply_common_fixes(normalize_text(text))
    if corrector is None or not cleaned:
        return cleaned

    try:
        candidate = corrector(cleaned)
    except Exception as exc:
        logger.warning(
            "Text corrector failed (%s); using deterministic cleanup",
            type(exc).__name__,
        )
        return cleaned

    if not isinstance(candidate, str):
        logger.warning(
            "Text corrector returned %s; using deterministic cleanup",
            type(candidate).__name__,
        )
        return cleaned

    candidate = normalize_text(candidate)
    if not candidate:
        logger.warning(
            "Text corrector returned empty output; using deterministic cleanup"
        )
        return cleaned

    if (
        len(cleaned) >= _MIN_LENGTH_FOR_RATIO_CHECK
        and len(candidate) < len(cleaned) * _MIN_LLM_OUTPUT_RATIO
    ):
        logger.warning(
            "Text corrector output was too short; using deterministic cleanup"
        )
        return cleaned

    return candidate


def _split_long_words(words: list[str], max_chars: int) -> list[str]:
    split: list[str] = []
    for word in words:
        while len(word) > max_chars:
            split.append(word[:max_chars])
            word = word[max_chars:]
        split.append(word)
    return split


def chunk_text(text: str, max_chars: int = 1200, overlap_chars: int = 150) -> list[str]:
    """Split text into word-aligned chunks of at most ``max_chars`` characters.

    ``overlap_chars`` carries trailing words from one chunk into the next so
    that a sentence cut at a boundary is still readable. Overlap is bounded by
    the available words in the previous chunk and never prevents progress.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be >= 0 and < max_chars")

    normalized = normalize_text(text)
    if not normalized:
        return []

    words = _split_long_words(normalized.split(), max_chars)
    chunks: list[str] = []
    start = 0

    while start < len(words):
        end = start
        length = 0
        while end < len(words):
            addition = len(words[end]) + (1 if end > start else 0)
            if end > start and length + addition > max_chars:
                break
            length += addition
            end += 1

        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break

        new_start = end
        overlap_length = 0
        while new_start > start:
            word = words[new_start - 1]
            addition = len(word) + (1 if overlap_length else 0)
            if overlap_length + addition > overlap_chars:
                break
            overlap_length += addition
            new_start -= 1

        start = new_start if new_start < end else end

    return chunks
