"""Unified LLM text generation client supporting Gemini API and local Ollama."""
import re
import httpx
from google import genai
from google.genai import types

from .config import Settings
from .retry import call_with_retry

SUGGESTED_MODEL_RE = re.compile(r"use\s+models/([a-z0-9._-]+)", re.IGNORECASE)


def generate_text(
    settings: Settings,
    prompt: str,
    system_instruction: str = "",
    max_output_tokens: int = 1600,
    temperature: float = 0.2,
    client: genai.Client | None = None,
) -> tuple[str, str]:
    """Generate a response using the configured LLM provider. Returns (text, model_label)."""
    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError(
                "Gemini API key is missing. Add it in Settings or switch provider to Ollama."
            )
        gclient = client or genai.Client(api_key=settings.gemini_api_key)
        active_model = settings.gemini_model

        def call_model(model_name: str) -> str:
            res = gclient.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction or None,
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                ),
            )
            return res.text or ""

        try:
            text = call_with_retry(
                lambda: call_model(active_model),
                settings.max_attempts,
                settings.retry_base_delay,
            )
        except Exception as exc:
            # If a saved/legacy Gemini model is retired (404), auto-retry with the API-suggested model
            match = SUGGESTED_MODEL_RE.search(str(exc))
            fallback_model = match.group(1) if match else (
                "gemini-3.8-flash" if active_model == "gemini-2.5-flash" else None
            )
            if not fallback_model or fallback_model == active_model:
                raise
            active_model = fallback_model
            text = call_with_retry(
                lambda: call_model(active_model),
                settings.max_attempts,
                settings.retry_base_delay,
            )

        return text.strip(), f"gemini:{active_model}"

    # Ollama local generation via /api/chat
    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    def ollama_op():
        with httpx.Client(timeout=120.0) as hclient:
            resp = hclient.post(
                f"{settings.ollama_base_url}/api/chat",
                json={
                    "model": settings.ollama_model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_output_tokens,
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "")

    text = call_with_retry(ollama_op, settings.max_attempts, settings.retry_base_delay)
    return text.strip(), f"ollama:{settings.ollama_model}"


def check_ollama_status(base_url: str) -> dict:
    """Check whether local Ollama is reachable and list installed models."""
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{base_url.rstrip('/')}/api/tags")
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
            return {"reachable": True, "models": models}
    except Exception as exc:
        return {"reachable": False, "models": [], "error": str(exc)}
