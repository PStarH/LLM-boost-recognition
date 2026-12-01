"""Optional speech-to-text through faster-whisper.

Importing this module is cheap and safe. The heavy dependency and model are
loaded only when transcription is requested.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

_ASR_INSTALL_HINT = (
    "Voice transcription requires the optional ASR extras: "
    'pip install -e ".[asr]" (or pip install -r requirements-asr.txt).'
)


class VoiceUnavailable(RuntimeError):
    """The ASR extra, model, or audio decoder is not available."""


def faster_whisper_available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def _load_whisper_model(
    model_size: str,
    device: str,
    compute_type: str,
):
    if not faster_whisper_available():
        raise VoiceUnavailable(_ASR_INSTALL_HINT)

    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        raise VoiceUnavailable(
            f"faster-whisper could not be imported ({type(exc).__name__}). "
            f"{_ASR_INSTALL_HINT}"
        ) from exc

    try:
        return WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as exc:
        raise VoiceUnavailable(
            f"Could not load the Whisper model '{model_size}' "
            f"({type(exc).__name__}: {str(exc)[:200]}). "
            "The first run downloads the model; check network access and use a "
            "valid size such as tiny, base, small, medium, or large-v3."
        ) from exc


def transcribe_audio(
    audio_path: str | Path,
    model_size: str = "base",
    language: str | None = None,
    device: str = "auto",
    compute_type: str = "default",
) -> str:
    """Return the transcript for an audio file, or raise VoiceUnavailable."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if not model_size.strip():
        raise ValueError("model_size must not be empty")

    model = _load_whisper_model(model_size, device, compute_type)

    try:
        segments, _ = model.transcribe(str(path), language=language, vad_filter=True)
        transcript = " ".join(
            segment.text.strip() for segment in segments if segment.text.strip()
        )
    except Exception as exc:
        ffmpeg_hint = (
            ""
            if shutil.which("ffmpeg")
            else " ffmpeg was not found on PATH; install it for formats other than WAV."
        )
        raise VoiceUnavailable(
            f"Could not transcribe '{path}' ({type(exc).__name__}: {str(exc)[:200]})."
            f"{ffmpeg_hint}"
        ) from exc

    return transcript.strip()
