from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from llm_boost.llm import LLMUnavailable, list_ollama_models
from llm_boost.voice import (
    VoiceUnavailable,
    faster_whisper_available,
    transcribe_audio,
)


def test_voice_missing_audio_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Audio file not found"):
        transcribe_audio(tmp_path / "missing.wav")


@pytest.mark.skipif(faster_whisper_available(), reason="faster-whisper is installed")
def test_voice_extra_missing_has_actionable_error(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF")

    with pytest.raises(VoiceUnavailable, match=r"\[asr\]"):
        transcribe_audio(audio)


@pytest.mark.skipif(
    importlib.util.find_spec("httpx") is not None, reason="httpx is installed"
)
def test_llm_extra_missing_has_actionable_error() -> None:
    with pytest.raises(LLMUnavailable, match=r"\[llm\]"):
        list_ollama_models()
