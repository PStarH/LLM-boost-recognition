"""Command-line interface for OCR, speech, and the self-contained demo."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from . import __version__
from .llm import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    LLMUnavailable,
    ensure_ollama_model,
    make_ollama_corrector,
)
from .ocr import (
    DEFAULT_LANGUAGE,
    DEFAULT_SAMPLE_TEXT,
    OcrError,
    ocr_image,
    ocr_pdf,
    save_sample_image,
    tesseract_available,
)
from .text import Corrector, correct_text
from .voice import (
    VoiceUnavailable,
    faster_whisper_available,
    transcribe_audio,
)


def _psm(value: str) -> int:
    try:
        psm = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("psm must be an integer") from exc
    if not 0 <= psm <= 13:
        raise argparse.ArgumentTypeError("psm must be between 0 and 13")
    return psm


def _add_llm_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Correct the result with a local Ollama model (requires the llm extra)",
    )
    parser.add_argument(
        "--llm-model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name"
    )
    parser.add_argument("--llm-url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-boost",
        description=(
            "OCR and speech cleanup with a deterministic core and optional backends."
        ),
        epilog="Shorthand: 'llm-boost --demo' is equivalent to 'llm-boost demo'.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable info logging"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser(
        "demo",
        help="generate a sample image, OCR it when possible, and print cleaned text",
    )
    demo.add_argument(
        "--out-dir", type=Path, help="directory for sample.png (default: temporary)"
    )
    demo.add_argument(
        "--language", default=DEFAULT_LANGUAGE, help="Tesseract language (default: eng)"
    )
    _add_llm_options(demo)
    demo.set_defaults(handler=_cmd_demo)

    ocr = subparsers.add_parser(
        "ocr", help="OCR an image or PDF and print cleaned text"
    )
    ocr.add_argument("input", type=Path, help="image or PDF file")
    ocr.add_argument(
        "--language", default=DEFAULT_LANGUAGE, help="Tesseract language (default: eng)"
    )
    ocr.add_argument(
        "--psm", type=_psm, default=6, help="Tesseract page segmentation mode (0-13)"
    )
    _add_llm_options(ocr)
    ocr.set_defaults(handler=_cmd_ocr)

    voice = subparsers.add_parser(
        "voice", help="transcribe audio with optional faster-whisper"
    )
    voice.add_argument("audio", type=Path, help="audio file")
    voice.add_argument(
        "--model", default="base", help="Whisper model size (default: base)"
    )
    voice.add_argument("--language", help="ISO language code; auto-detect when omitted")
    voice.add_argument(
        "--device", default="auto", help="auto, cpu, or cuda (default: auto)"
    )
    _add_llm_options(voice)
    voice.set_defaults(handler=_cmd_voice)

    return parser


def _make_corrector(args: argparse.Namespace) -> Corrector | None:
    if not args.llm:
        return None
    try:
        ensure_ollama_model(args.llm_model, args.llm_url)
        return make_ollama_corrector(args.llm_model, args.llm_url)
    except LLMUnavailable as exc:
        print(f"warning: {exc}", file=sys.stderr)
        print("warning: continuing with deterministic cleanup only", file=sys.stderr)
        return None


def _cmd_demo(args: argparse.Namespace) -> int:
    out_dir = args.out_dir or Path(tempfile.mkdtemp(prefix="llm-boost-demo-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = save_sample_image(out_dir / "sample.png")
    print(f"Sample image: {image_path}")

    raw_text = DEFAULT_SAMPLE_TEXT
    used_ocr = False
    if not tesseract_available():
        print(
            "Tesseract is not installed; skipping OCR. "
            "Install it and rerun the demo to test the OCR path.",
            file=sys.stderr,
        )
    else:
        try:
            with Image.open(image_path) as image:
                raw_text = ocr_image(image, language=args.language)
            used_ocr = True
        except (OcrError, UnidentifiedImageError) as exc:
            print(f"OCR failed: {exc}", file=sys.stderr)
            print("Falling back to the built-in sample text.", file=sys.stderr)

    print("\n--- raw text ---")
    print(raw_text.strip() or "(empty)")

    cleaned = correct_text(raw_text, _make_corrector(args))
    print("\n--- cleaned text ---")
    print(cleaned or "(empty)")
    if not used_ocr:
        print(
            "\n(OCR was not run; the cleaned text above comes from "
            "the built-in sample.)"
        )

    return 0


def _cmd_ocr(args: argparse.Namespace) -> int:
    path = args.input
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix.lower() == ".pdf":
        raw_text = ocr_pdf(path, language=args.language, psm=args.psm)
    else:
        try:
            with Image.open(path) as image:
                raw_text = ocr_image(image, language=args.language, psm=args.psm)
        except (UnidentifiedImageError, OSError) as exc:
            raise OcrError(f"Unsupported or unreadable image file: {path}") from exc

    cleaned = correct_text(raw_text, _make_corrector(args))
    print(cleaned or "(no text recognized)")
    return 0


def _cmd_voice(args: argparse.Namespace) -> int:
    if faster_whisper_available():
        print(
            f"Transcribing with faster-whisper model '{args.model}' "
            "(the first run downloads the model)...",
            file=sys.stderr,
        )

    transcript = transcribe_audio(
        args.audio,
        model_size=args.model,
        language=args.language,
        device=args.device,
    )
    print("\n--- transcript ---")
    print(transcript or "(no speech detected)")

    cleaned = correct_text(transcript, _make_corrector(args))
    print("\n--- cleaned transcript ---")
    print(cleaned or "(no speech detected)")
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["--demo"]:
        arguments = ["demo", *arguments[1:]]

    parser = _build_parser()
    args = parser.parse_args(arguments)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    try:
        return args.handler(args)
    except (OcrError, VoiceUnavailable, LLMUnavailable, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
