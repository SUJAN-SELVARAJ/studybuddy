import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    gemini_api_key: str
    gemini_model: str
    gemini_embedding_model: str
    ollama_base_url: str
    ollama_model: str
    ollama_embedding_model: str
    top_k: int
    candidate_k: int
    chunk_size: int
    chunk_overlap: int
    rrf_k: int
    dense_weight: float
    bm25_weight: float
    reranker_mode: str
    min_rerank_score: float
    max_attempts: int
    retry_base_delay: float
    upload_dir: Path
    chroma_dir: Path
    db_path: Path


def get_settings(overrides: dict | None = None) -> Settings:
    """Load settings from environment variables with optional runtime UI overrides."""
    ov = overrides or {}

    def _str(key: str, env_name: str, default: str) -> str:
        val = ov.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
        return os.getenv(env_name, default).strip()

    def _int(key: str, env_name: str, default: int) -> int:
        val = ov.get(key)
        if val is not None and str(val).strip() != "":
            return int(val)
        return int(os.getenv(env_name, str(default)))

    def _float(key: str, env_name: str, default: float) -> float:
        val = ov.get(key)
        if val is not None and str(val).strip() != "":
            return float(val)
        return float(os.getenv(env_name, str(default)))

    provider = _str("llm_provider", "LLM_PROVIDER", "ollama").lower()
    if provider not in {"gemini", "ollama"}:
        provider = "ollama"

    gemini_key = _str("gemini_api_key", "GEMINI_API_KEY", "")
    if gemini_key == "YOUR_GEMINI_API_KEY":
        gemini_key = ""

    return Settings(
        llm_provider=provider,
        gemini_api_key=gemini_key,
        gemini_model=_str("gemini_model", "GEMINI_MODEL", "gemini-3.8-flash"),
        gemini_embedding_model=_str(
            "gemini_embedding_model",
            "GEMINI_EMBEDDING_MODEL",
            os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
        ),
        ollama_base_url=_str("ollama_base_url", "OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        ollama_model=_str("ollama_model", "OLLAMA_MODEL", "llama3.2"),
        ollama_embedding_model=_str("ollama_embedding_model", "OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        top_k=_int("top_k", "TOP_K", 5),
        candidate_k=_int("candidate_k", "CANDIDATE_K", 15),
        chunk_size=_int("chunk_size", "CHUNK_SIZE", 1200),
        chunk_overlap=_int("chunk_overlap", "CHUNK_OVERLAP", 200),
        rrf_k=_int("rrf_k", "RRF_K", 60),
        dense_weight=_float("dense_weight", "DENSE_WEIGHT", 1.0),
        bm25_weight=_float("bm25_weight", "BM25_WEIGHT", 1.0),
        reranker_mode=_str("reranker_mode", "RERANKER_MODE", "auto").lower(),
        min_rerank_score=_float("min_rerank_score", "MIN_RERANK_SCORE", 0.15),
        max_attempts=_int("max_attempts", "MAX_ATTEMPTS", 3),
        retry_base_delay=_float("retry_base_delay", "RETRY_BASE_DELAY", 2.0),
        upload_dir=DATA_DIR / "uploads",
        chroma_dir=DATA_DIR / "chroma",
        db_path=DATA_DIR / "studybuddy.db",
    )
