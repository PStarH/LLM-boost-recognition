"""Small, testable OCR and speech cleanup pipeline."""

from __future__ import annotations

from .text import chunk_text, correct_text, normalize_text

__version__ = "2.0.0"
__all__ = ["__version__", "chunk_text", "correct_text", "normalize_text"]
