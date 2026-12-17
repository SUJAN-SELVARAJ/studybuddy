"""Embedding providers: Gemini API, local Ollama, and deterministic offline hash-ngram fallback."""
import hashlib
import math
import re
import httpx
from google import genai
from google.genai import types

from .config import Settings
from .retry import call_with_retry

BATCH_SIZE = 50
DEFAULT_DIMENSIONS = 768
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _local_hash_embedding(text: str, dim: int = DEFAULT_DIMENSIONS) -> list[float]:
    """Deterministic local n-gram feature hashing embedding for offline/no-model fallback."""
    vec = [0.0] * dim
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec

    features = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i + 1]}")
    for tok in tokens:
        if len(tok) >= 4:
            for j in range(len(tok) - 2):
                features.append(tok[j : j + 3])

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _ollama_embed(base_url: str, model: str, texts: list[str]) -> list[list[float]]:
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(
            f"{base_url}/api/embed",
            json={"model": model, "input": texts},
        )
        if resp.status_code == 404:
            # Older Ollama versions expose /api/embeddings for one text at a time
            vectors: list[list[float]] = []
            for item in texts:
                r = client.post(
                    f"{base_url}/api/embeddings",
                    json={"model": model, "prompt": item},
                )
                r.raise_for_status()
                vectors.append(r.json()["embedding"])
            return vectors
        resp.raise_for_status()
        data = resp.json()
        return data["embeddings"]


def embed_documents(
    settings: Settings,
    texts: list[str],
    client: genai.Client | None = None,
) -> tuple[list[list[float]], str]:
    """Embed document chunks using configured provider, returning (vectors, backend_name)."""
    if not texts:
        return [], "none"

    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("Gemini API key is missing. Add it in Settings or switch to Ollama.")
        gclient = client or genai.Client(api_key=settings.gemini_api_key)
        vectors: list[list[float]] = []
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]

            def op(batch=batch):
                res = gclient.models.embed_content(
                    model=settings.gemini_embedding_model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=DEFAULT_DIMENSIONS,
                    ),
                )
                return [e.values for e in res.embeddings]

            vectors.extend(call_with_retry(op, settings.max_attempts, settings.retry_base_delay))
        return vectors, f"gemini:{settings.gemini_embedding_model}"

    # Ollama mode with graceful fallback to local feature hashing if embedding model isn't pulled
    try:
        vectors = call_with_retry(
            lambda: _ollama_embed(settings.ollama_base_url, settings.ollama_embedding_model, texts),
            max_attempts=2,
            base_delay=1.0,
        )
        return vectors, f"ollama:{settings.ollama_embedding_model}"
    except Exception:
        vectors = [_local_hash_embedding(t, DEFAULT_DIMENSIONS) for t in texts]
        return vectors, "local-hash-768"


def embed_query(
    settings: Settings,
    text: str,
    target_backend: str | None = None,
    target_dim: int = DEFAULT_DIMENSIONS,
    client: genai.Client | None = None,
) -> tuple[list[float], str]:
    """Embed a user query matching the indexed backend when possible."""
    if target_backend == "local-hash-768":
        return _local_hash_embedding(text, target_dim), "local-hash-768"

    use_gemini = (
        target_backend.startswith("gemini:")
        if target_backend
        else settings.llm_provider == "gemini"
    )
    if use_gemini:
        if not settings.gemini_api_key:
            raise ValueError("Gemini API key is missing. Add it in Settings or switch to Ollama.")
        gclient = client or genai.Client(api_key=settings.gemini_api_key)
        model = (
            target_backend.split(":", 1)[1]
            if target_backend and ":" in target_backend
            else settings.gemini_embedding_model
        )

        def op():
            res = gclient.models.embed_content(
                model=model,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=target_dim,
                ),
            )
            return res.embeddings[0].values

        return call_with_retry(op, settings.max_attempts, settings.retry_base_delay), f"gemini:{model}"

    model = (
        target_backend.split(":", 1)[1]
        if target_backend and target_backend.startswith("ollama:")
        else settings.ollama_embedding_model
    )
    try:
        vecs = call_with_retry(
            lambda: _ollama_embed(settings.ollama_base_url, model, [text]),
            max_attempts=2,
            base_delay=1.0,
        )
        return vecs[0], f"ollama:{model}"
    except Exception:
        return _local_hash_embedding(text, target_dim), "local-hash-768"
