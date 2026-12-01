from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from llm_boost.ocr import (
    OcrUnavailable,
    _require_tesseract,
    ocr_image,
    render_sample_image,
    save_sample_image,
    tesseract_available,
)
from llm_boost.text import correct_text


def test_render_sample_image_creates_a_readable_png(tmp_path: Path) -> None:
    image = render_sample_image()
    assert image.mode == "RGB"
    assert image.width == 1200
    assert image.height > 200

    path = save_sample_image(tmp_path / "nested" / "sample.png")
    assert path.is_file()
    assert path.stat().st_size > 1000
    with Image.open(path) as saved:
        assert saved.format == "PNG"
        assert saved.size == image.size


def test_render_sample_image_supports_custom_text() -> None:
    image = render_sample_image("Hello world")
    assert image.width == 1200
    assert image.height >= 2 * 64


def test_ocr_reports_missing_tesseract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("llm_boost.ocr._tesseract_executable", lambda: None)
    with pytest.raises(OcrUnavailable, match="Tesseract is not installed"):
        ocr_image(Image.new("RGB", (100, 50), "white"))


def test_ocr_accepts_multiple_language_codes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("llm_boost.ocr._tesseract_executable", lambda: "tesseract")
    monkeypatch.setattr(
        "llm_boost.ocr._available_languages",
        lambda _: frozenset({"eng", "deu"}),
    )

    assert _require_tesseract("eng+deu") == "tesseract"


def test_ocr_reports_each_missing_language_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("llm_boost.ocr._tesseract_executable", lambda: "tesseract")
    monkeypatch.setattr(
        "llm_boost.ocr._available_languages",
        lambda _: frozenset({"eng", "deu"}),
    )

    with pytest.raises(OcrUnavailable, match="'fra'"):
        _require_tesseract("eng+fra")


@pytest.mark.skipif(not tesseract_available(), reason="Tesseract is not installed")
def test_ocr_sample_image_end_to_end() -> None:
    try:
        raw = ocr_image(render_sample_image())
    except OcrUnavailable as exc:
        pytest.skip(f"Tesseract language pack unavailable: {exc}")

    cleaned = correct_text(raw)
    assert "quick brown fox" in cleaned.lower()
    assert "OCR" in cleaned
