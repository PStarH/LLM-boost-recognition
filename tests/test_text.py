from __future__ import annotations

import logging
from itertools import pairwise

import pytest

from llm_boost.text import (
    apply_common_fixes,
    chunk_text,
    correct_text,
    normalize_text,
)


def test_normalize_maps_typographic_punctuation_and_ligatures() -> None:
    raw = "\u201cDon\u2019t\u201d \u2014 wait\u2026 \ufb01le\u00a0here"
    assert normalize_text(raw) == '"Don\'t" - wait... file here'


def test_normalize_joins_line_broken_hyphenation() -> None:
    assert normalize_text("exam-\nple") == "example"
    assert normalize_text("a care-\n  fully wrapped") == "a carefully wrapped"


def test_normalize_preserves_paragraphs_and_collapses_whitespace() -> None:
    raw = "  First   line  \r\n\r\n\r\nSecond\tline\x00  "
    assert normalize_text(raw) == "First line\n\nSecond line"


def test_normalize_fixes_spacing_around_punctuation() -> None:
    assert normalize_text("Wait , what ?  ( yes )") == "Wait, what? (yes)"


def test_normalize_is_idempotent() -> None:
    raw = "  Tbe \u201cquick\u201d  brown\u2014fox  "
    once = normalize_text(raw)
    assert normalize_text(once) == once


def test_normalize_rejects_non_strings() -> None:
    with pytest.raises(TypeError):
        normalize_text(None)  # type: ignore[arg-type]


def test_common_fixes_preserve_case_and_boundaries() -> None:
    assert apply_common_fixes("Tbe 0f tbe adn TEH") == "The of the and THE"
    assert apply_common_fixes("tbear 0fx thc.") == "tbear 0fx the."


def test_correct_text_applies_deterministic_cleanup() -> None:
    assert correct_text("  Tbe  quick\tbrown fox . ") == "The quick brown fox."


def test_correct_text_uses_optional_corrector() -> None:
    assert (
        correct_text("colour", lambda text: text.replace("colour", "color")) == "color"
    )


def test_correct_text_falls_back_when_corrector_raises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(_: str) -> str:
        raise RuntimeError("server unavailable")

    with caplog.at_level(logging.WARNING):
        result = correct_text("Tbe cat sat.", broken)

    assert result == "The cat sat."
    assert "RuntimeError" in caplog.text
    assert "server unavailable" not in caplog.text


def test_correct_text_falls_back_on_empty_or_non_string_output() -> None:
    assert correct_text("Tbe cat.", lambda _: "") == "The cat."
    assert correct_text("Tbe cat.", lambda _: "   ") == "The cat."
    assert correct_text("Tbe cat.", lambda _: 123) == "The cat."  # type: ignore[arg-type,return-value]


def test_correct_text_rejects_suspiciously_short_output() -> None:
    original = "word " * 20
    assert correct_text(original, lambda _: "short") == normalize_text(original)


def test_chunk_empty_text_returns_no_chunks() -> None:
    assert chunk_text("") == []
    assert chunk_text(" \n\t ") == []


def test_chunk_respects_max_size_and_covers_text() -> None:
    text = " ".join(f"word{index}" for index in range(100))
    chunks = chunk_text(text, max_chars=60, overlap_chars=10)

    assert chunks
    assert all(len(chunk) <= 60 for chunk in chunks)
    assert chunks[0].startswith("word0")
    assert "word99" in chunks[-1]


def test_chunk_overlaps_adjacent_chunks() -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta"
    chunks = chunk_text(text, max_chars=20, overlap_chars=8)

    assert len(chunks) > 1
    for previous, current in pairwise(chunks):
        assert set(previous.split()) & set(current.split())


def test_chunk_hard_splits_a_single_long_token() -> None:
    chunks = chunk_text("x" * 100, max_chars=20, overlap_chars=5)
    assert all(len(chunk) <= 20 for chunk in chunks)
    assert "".join(chunks) == "x" * 100


def test_chunk_is_deterministic() -> None:
    text = "One sentence. Two sentence. Three sentence. Four sentence."
    assert chunk_text(text, max_chars=25, overlap_chars=5) == chunk_text(
        text, max_chars=25, overlap_chars=5
    )


@pytest.mark.parametrize(
    ("max_chars", "overlap_chars"),
    [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)],
)
def test_chunk_rejects_invalid_arguments(max_chars: int, overlap_chars: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("some text", max_chars=max_chars, overlap_chars=overlap_chars)
