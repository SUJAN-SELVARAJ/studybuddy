"""Hybrid Search combining Dense Vector Retrieval (ChromaDB) and Sparse Lexical Search (BM25) via RRF."""
from google import genai

from . import db, store
from .bm25 import BM25Index
from .config import Settings
from .embeddings import embed_query


def _dense_search_across_backends(
    settings: Settings,
    query: str,
    subject: str | None,
    candidate_k: int,
    client: genai.Client | None = None,
) -> tuple[list[dict], list[str]]:
    """Query ChromaDB safely across whatever embedding backend/dim the matching docs used."""
    docs = db.list_documents(settings.db_path, subject)
    if not docs:
        return [], []

    # Group distinct (embedding_backend, embedding_dim) combinations used by indexed docs
    groups: list[tuple[str | None, int]] = []
    seen_groups: set[tuple[str | None, int]] = set()
    for d in docs:
        backend = d.get("embedding_backend") or None
        dim = int(d.get("embedding_dim") or 768)
        key = (backend, dim)
        if key not in seen_groups:
            seen_groups.add(key)
            groups.append(key)

    merged_by_id: dict[str, dict] = {}
    used_backends: list[str] = []

    for backend, dim in groups:
        qvec, actual_backend = embed_query(
            settings, query, target_backend=backend, target_dim=dim, client=client
        )
        if actual_backend not in used_backends:
            used_backends.append(actual_backend)
        hits = store.search(settings.chroma_dir, qvec, subject, candidate_k)
        for h in hits:
            cid = h["chunk_id"]
            if cid not in merged_by_id or h["score"] > merged_by_id[cid]["score"]:
                merged_by_id[cid] = h

    dense_hits = sorted(merged_by_id.values(), key=lambda x: x["score"], reverse=True)[:candidate_k]
    for rank, hit in enumerate(dense_hits, start=1):
        hit["dense_rank"] = rank
    return dense_hits, used_backends


def fuse_rrf(
    dense_hits: list[dict],
    bm25_hits: list[dict],
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[dict]:
    """Combine dense and sparse rankings using Weighted Reciprocal Rank Fusion (RRF)."""
    candidates: dict[str, dict] = {}

    def _ensure(hit: dict) -> dict:
        cid = hit["chunk_id"]
        if cid not in candidates:
            candidates[cid] = {
                "chunk_id": cid,
                "doc_id": hit.get("doc_id"),
                "subject": hit.get("subject", ""),
                "filename": hit["filename"],
                "page": hit["page"],
                "part": hit.get("part", 0),
                "text": hit["text"],
                "dense_score": 0.0,
                "dense_rank": None,
                "bm25_score": 0.0,
                "bm25_norm": 0.0,
                "bm25_rank": None,
                "matched_terms": [],
                "rrf_score": 0.0,
                "rrf_norm": 0.0,
                "rrf_rank": 0,
                "retrieval_sources": [],
            }
        return candidates[cid]

    for hit in dense_hits:
        entry = _ensure(hit)
        rank = int(hit["dense_rank"])
        entry["dense_score"] = round(float(hit["score"]), 4)
        entry["dense_rank"] = rank
        entry["rrf_score"] += dense_weight * (1.0 / (rrf_k + rank))
        if "dense" not in entry["retrieval_sources"]:
            entry["retrieval_sources"].append("dense")

    for hit in bm25_hits:
        entry = _ensure(hit)
        rank = int(hit["bm25_rank"])
        entry["bm25_score"] = round(float(hit["bm25_score"]), 4)
        entry["bm25_norm"] = round(float(hit.get("bm25_norm", 0.0)), 4)
        entry["bm25_rank"] = rank
        entry["matched_terms"] = list(hit.get("matched_terms", []))
        entry["rrf_score"] += bm25_weight * (1.0 / (rrf_k + rank))
        if "bm25" not in entry["retrieval_sources"]:
            entry["retrieval_sources"].append("bm25")

    max_theoretical = (dense_weight + bm25_weight) / (rrf_k + 1)
    fused = list(candidates.values())
    fused.sort(
        key=lambda x: (x["rrf_score"], x["dense_score"], x["bm25_norm"]),
        reverse=True,
    )

    for rank, item in enumerate(fused, start=1):
        item["rrf_score"] = round(item["rrf_score"], 6)
        item["rrf_norm"] = round(
            min(1.0, item["rrf_score"] / max_theoretical) if max_theoretical > 0 else 0.0, 4
        )
        item["rrf_rank"] = rank

    return fused


def hybrid_search(
    settings: Settings,
    query: str,
    subject: str | None = None,
    client: genai.Client | None = None,
) -> dict:
    """Execute Dense + BM25 retrieval and combine them with RRF."""
    candidate_k = max(settings.candidate_k, settings.top_k)

    dense_hits, embedding_backends = _dense_search_across_backends(
        settings, query, subject, candidate_k, client=client
    )

    chunks = db.list_chunks(settings.db_path, subject)
    bm25_hits = BM25Index(chunks).search(query, top_k=candidate_k) if chunks else []

    fused = fuse_rrf(
        dense_hits=dense_hits,
        bm25_hits=bm25_hits,
        rrf_k=settings.rrf_k,
        dense_weight=settings.dense_weight,
        bm25_weight=settings.bm25_weight,
    )

    return {
        "candidates": fused[:candidate_k],
        "stats": {
            "dense_count": len(dense_hits),
            "bm25_count": len(bm25_hits),
            "fused_count": len(fused),
            "embedding_backends": embedding_backends,
            "rrf_k": settings.rrf_k,
            "dense_weight": settings.dense_weight,
            "bm25_weight": settings.bm25_weight,
        },
    }
