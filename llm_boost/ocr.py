"""Tesseract-backed OCR plus a generated sample image.

Image OCR calls the Tesseract command-line binary directly, so the Python core
does not need pytesseract or any heavy OCR package. PDF conversion is optional
and requires the ``ocr`` extra plus Poppler.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DEFAULT_LANGUAGE = "eng"
DEFAULT_SAMPLE_TEXT = (
    "The quick brown fox jumps over the lazy dog.\n"
    "OCR turns pictures of text into editable text.\n"
    "Generated with Pillow - no PDF required."
)

_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

_INSTALL_HINT = (
    "Install Tesseract and make sure it is on PATH: "
    "macOS 'brew install tesseract', "
    "Debian/Ubuntu 'sudo apt-get install tesseract-ocr', "
    "Windows https://github.com/tesseract-ocr/tesseract"
)


class OcrError(RuntimeError):
    """Base class for OCR failures."""


class OcrUnavailable(OcrError):
    """Tesseract or a required language pack is not installed."""


class OcrFailed(OcrError):
    """Tesseract ran but could not process the input."""


def _tesseract_executable() -> str | None:
    return shutil.which(os.environ.get("TESSERACT_CMD", "tesseract"))


def tesseract_available() -> bool:
    return _tesseract_executable() is not None


@lru_cache(maxsize=8)
def _available_languages(executable: str) -> frozenset[str]:
    try:
        result = subprocess.run(
            [executable, "--list-langs"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return frozenset()

    languages = set()
    for line in result.stdout.splitlines():
        line = line.strip()
        if line and not line.lower().startswith("list of available languages"):
            languages.add(line)
    return frozenset(languages)


def available_languages() -> frozenset[str]:
    executable = _tesseract_executable()
    if not executable:
        return frozenset()
    return _available_languages(executable)


def _require_tesseract(language: str) -> str:
    executable = _tesseract_executable()
    if not executable:
        raise OcrUnavailable(f"Tesseract is not installed. {_INSTALL_HINT}")

    languages = _available_languages(executable)
    requested = [code.strip() for code in language.split("+") if code.strip()]
    missing = [code for code in requested if code not in languages]
    if languages and missing:
        available = ", ".join(sorted(languages))
        missing_text = ", ".join(f"'{code}'" for code in missing)
        raise OcrUnavailable(
            f"Tesseract language pack(s) {missing_text} not installed "
            f"(available: {available}). Install the missing packs, for example "
            f"'brew install tesseract-lang' or "
            f"'sudo apt-get install tesseract-ocr-deu'."
        )
    return executable


def ocr_image(
    image: Image.Image,
    language: str = DEFAULT_LANGUAGE,
    psm: int = 6,
    timeout: int = 120,
) -> str:
    """Extract text from a PIL image with the Tesseract CLI."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")
    if not 0 <= psm <= 13:
        raise ValueError("psm must be between 0 and 13")

    executable = _require_tesseract(language)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")

    try:
        result = subprocess.run(
            [
                executable,
                "stdin",
                "stdout",
                "-l",
                language,
                "--psm",
                str(psm),
            ],
            input=buffer.getvalue(),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise OcrFailed(f"Tesseract timed out after {timeout} seconds.") from exc
    except OSError as exc:
        raise OcrFailed(f"Could not run Tesseract: {exc}") from exc

    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise OcrFailed(f"Tesseract failed (exit {result.returncode}): {detail[:500]}")

    return result.stdout.decode("utf-8", "replace").strip()


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if not os.path.exists(path):
            continue
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    lines: list[str] = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            lines.append("")
            continue
        current = ""
        for word in raw_line.split():
            candidate = f"{current} {word}".strip()
            if not current or draw.textlength(candidate, font=font) <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
    return lines


def render_sample_image(
    text: str | None = None,
    width: int = 1200,
    font_size: int = 44,
    margin: int = 64,
    line_gap: int = 18,
) -> Image.Image:
    """Render a clean, high-contrast sample image with Pillow."""
    if width < 2 * margin + 100:
        raise ValueError("width is too small for the requested margin")

    content = DEFAULT_SAMPLE_TEXT if text is None else text
    font = _load_font(font_size)
    probe = Image.new("RGB", (width, 10), "white")
    probe_draw = ImageDraw.Draw(probe)
    lines = _wrap_text(probe_draw, content, font, width - 2 * margin)

    ascent, descent = font.getmetrics()
    line_height = ascent + descent
    height = (
        2 * margin
        + max(1, len(lines)) * line_height
        + max(0, len(lines) - 1) * line_gap
    )

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    y = margin
    for line in lines:
        if line:
            draw.text((margin, y), line, font=font, fill=(20, 20, 20))
        y += line_height + line_gap

    return image


def save_sample_image(path: str | Path, text: str | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    render_sample_image(text).save(target)
    return target


def ocr_pdf(
    path: str | Path,
    language: str = DEFAULT_LANGUAGE,
    psm: int = 6,
    dpi: int = 200,
    max_pages: int = 0,
) -> str:
    """OCR a PDF by rasterizing pages with the optional pdf2image extra."""
    try:
        from pdf2image import convert_from_path
    except ImportError as exc:
        raise OcrUnavailable(
            'PDF input requires the optional OCR extra: pip install -e ".[ocr]" '
            "(or pip install -r requirements-ocr.txt). Poppler is also required."
        ) from exc

    try:
        pages = convert_from_path(str(path), dpi=dpi)
    except Exception as exc:
        raise OcrFailed(
            f"Could not convert PDF '{path}' to images ({type(exc).__name__}). "
            "Install Poppler and try again."
        ) from exc

    if max_pages > 0:
        pages = pages[:max_pages]

    try:
        texts = [ocr_image(page, language=language, psm=psm) for page in pages]
    finally:
        for page in pages:
            page.close()

    return "\n\n".join(text for text in texts if text).strip()
