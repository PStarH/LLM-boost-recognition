"""Optional Ollama-backed correction.

The HTTP client is imported lazily so the core install has no LLM dependency.
Failures are raised as LLMUnavailable and the caller falls back to deterministic
cleanup.
"""

from __future__ import annotations

from collections.abc import Callable

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"


class LLMUnavailable(RuntimeError):
    """The optional HTTP client, server, or requested model is unavailable."""


def _httpx():
    try:
        import httpx
    except ImportError as exc:
        raise LLMUnavailable(
            'LLM correction requires the optional LLM extra: pip install -e ".[llm]" '
            "(or pip install -r requirements-llm.txt)."
        ) from exc
    return httpx


def list_ollama_models(
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = 5.0,
) -> list[str]:
    """Return installed Ollama model names, raising LLMUnavailable on failure."""
    httpx = _httpx()
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(url)
            response.raise_for_status()
            payload = response.json()
    except Exception as exc:
        raise LLMUnavailable(
            f"Ollama is not reachable at {base_url} ({type(exc).__name__}). "
            "Start it with 'ollama serve' and pull a model."
        ) from exc

    if not isinstance(payload, dict):
        raise LLMUnavailable("Ollama returned an unexpected response.")

    models = payload.get("models", [])
    if not isinstance(models, list):
        return []
    return [
        model["name"]
        for model in models
        if isinstance(model, dict) and isinstance(model.get("name"), str)
    ]


def ensure_ollama_model(
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> None:
    models = list_ollama_models(base_url)
    requested = model.split(":")[0]
    if not any(name == model or name.split(":")[0] == requested for name in models):
        available = ", ".join(sorted(models)) or "none"
        raise LLMUnavailable(
            f"Ollama model '{model}' is not installed (available: {available}). "
            f"Run 'ollama pull {model}'."
        )


def make_ollama_corrector(
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = 120.0,
) -> Callable[[str], str]:
    """Build a corrector callable that asks Ollama to post-process text."""
    httpx = _httpx()
    url = f"{base_url.rstrip('/')}/api/generate"

    def correct(text: str) -> str:
        prompt = (
            "You are an OCR post-processor. Correct spacing, line breaks, and obvious "
            "recognition errors. Preserve the original language, meaning, and "
            "formatting. Return only the corrected text, with no commentary.\n\n"
            f"Text:\n{text}"
        )
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0},
        }
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
        except Exception as exc:
            raise LLMUnavailable(
                f"Ollama request failed ({type(exc).__name__})."
            ) from exc

        if not isinstance(data, dict):
            raise LLMUnavailable("Ollama returned an unexpected response.")
        output = data.get("response")
        if not isinstance(output, str) or not output.strip():
            raise LLMUnavailable("Ollama returned an empty response.")
        return output.strip()

    return correct
