"""Offline tests for BM25, RRF Hybrid Search, Reranking, Multi-Question Decomposition, and RAG."""
from app import db, store
from app.bm25 import BM25Index
from app.config import Settings
from app.embeddings import _local_hash_embedding
from app.hybrid_search import fuse_rrf
from app.query_decomposer import decompose_questions
from app.rag import answer_questions
from app.reranker import rerank_candidates


def _test_settings(tmp_path) -> Settings:
    return Settings(
        llm_provider="ollama",
        gemini_api_key="",
        gemini_model="gemini-2.5-flash",
        gemini_embedding_model="gemini-embedding-001",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="llama3.2",
        ollama_embedding_model="nomic-embed-text",
        top_k=3,
        candidate_k=10,
        chunk_size=1200,
        chunk_overlap=200,
        rrf_k=60,
        dense_weight=1.0,
        bm25_weight=1.0,
        reranker_mode="feature",
        min_rerank_score=0.05,
        max_attempts=1,
        retry_base_delay=0.0,
        upload_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        db_path=tmp_path / "studybuddy.db",
    )


def test_bm25_ranks_exact_keyword_match_first():
    chunks = [
        {"chunk_id": "c1", "doc_id": 1, "subject": "DB", "filename": "db.pdf", "page": 1, "part": 0,
         "text": "Database indexing speeds up read queries using disk pages."},
        {"chunk_id": "c2", "doc_id": 1, "subject": "DB", "filename": "db.pdf", "page": 2, "part": 0,
         "text": "BCNF stands for Boyce-Codd Normal Form and removes transitive dependencies."},
    ]
    hits = BM25Index(chunks).search("What is BCNF?", top_k=5)
    assert hits[0]["chunk_id"] == "c2"
    assert "bcnf" in hits[0]["matched_terms"]


def test_rrf_boosts_chunks_found_by_both_dense_and_bm25():
    dense = [
        {"chunk_id": "c1", "filename": "a.pdf", "page": 1, "text": "alpha", "score": 0.90, "dense_rank": 1},
        {"chunk_id": "c2", "filename": "a.pdf", "page": 2, "text": "beta", "score": 0.85, "dense_rank": 2},
    ]
    bm25 = [
        {"chunk_id": "c2", "filename": "a.pdf", "page": 2, "text": "beta", "bm25_score": 4.2, "bm25_norm": 1.0, "bm25_rank": 1, "matched_terms": ["beta"]},
        {"chunk_id": "c3", "filename": "a.pdf", "page": 3, "text": "gamma", "bm25_score": 2.0, "bm25_norm": 0.47, "bm25_rank": 2, "matched_terms": ["gamma"]},
    ]
    fused = fuse_rrf(dense, bm25, rrf_k=60)
    assert fused[0]["chunk_id"] == "c2"
    assert fused[0]["retrieval_sources"] == ["dense", "bm25"]


def test_reranker_scores_and_deduplicates(tmp_path):
    settings = _test_settings(tmp_path)
    candidates = [
        {"chunk_id": "c1", "filename": "os.pdf", "page": 1, "text": "Deadlock occurs when processes wait forever for resources.",
         "dense_score": 0.7, "bm25_norm": 0.8, "bm25_score": 3.5, "rrf_norm": 0.8, "rrf_score": 0.03, "retrieval_sources": ["dense", "bm25"]},
        {"chunk_id": "c1_dup", "filename": "os.pdf", "page": 1, "text": "Deadlock occurs when processes wait forever for resources.",
         "dense_score": 0.69, "bm25_norm": 0.79, "bm25_score": 3.4, "rrf_norm": 0.78, "rrf_score": 0.029, "retrieval_sources": ["dense", "bm25"]},
        {"chunk_id": "c2", "filename": "os.pdf", "page": 5, "text": "Round robin scheduling assigns a fixed time quantum.",
         "dense_score": 0.3, "bm25_norm": 0.0, "bm25_score": 0.0, "rrf_norm": 0.2, "rrf_score": 0.01, "retrieval_sources": ["dense"]},
    ]
    ranked, engine = rerank_candidates(settings, "What is deadlock?", candidates, top_k=3)
    assert engine == "hybrid-cross-feature"
    assert ranked[0]["chunk_id"] == "c1"
    assert all(r["chunk_id"] != "c1_dup" for r in ranked)


def test_multi_question_decomposer():
    numbered = "1. What is a stack?\n2. What is a queue?\n3. Compare stack vs queue."
    assert decompose_questions(numbered) == [
        "What is a stack?",
        "What is a queue?",
        "Compare stack vs queue.",
    ]

    inline = "What is paging? How does virtual memory work? Explain thrashing."
    assert decompose_questions(inline) == [
        "What is paging?",
        "How does virtual memory work?",
        "Explain thrashing.",
    ]


def test_answer_questions_runs_independent_retrieval_per_question(tmp_path, monkeypatch):
    settings = _test_settings(tmp_path)
    chunks = [
        {"page": 1, "part": 0, "text": "Stacks follow LIFO (Last In First Out) order with push and pop."},
        {"page": 2, "part": 0, "text": "Queues follow FIFO (First In First Out) order with enqueue and dequeue."},
    ]
    doc_id = db.add_document(
        settings.db_path, "DS", "ds.md", pages=2, chunks=2,
        file_type=".md", embedding_backend="local-hash-768", embedding_dim=768,
    )
    db.add_chunks(settings.db_path, doc_id, "DS", "ds.md", chunks)
    vectors = [_local_hash_embedding(c["text"]) for c in chunks]
    store.add_chunks(settings.chroma_dir, doc_id, "DS", "ds.md", chunks, vectors)

    monkeypatch.setattr(
        "app.rag.generate_text",
        lambda settings, prompt, **kwargs: (f"Grounded answer for: {prompt.splitlines()[-1]}", "mock-llm"),
    )

    res = answer_questions(
        settings,
        raw_input="1. Explain LIFO in stacks?\n2. Explain FIFO in queues?",
        subject="DS",
    )
    assert len(res["sub_questions"]) == 2
    assert len(res["results"]) == 2
    assert res["results"][0]["sources"][0]["page"] == 1
    assert res["results"][1]["sources"][0]["page"] == 2
    assert "Q1." in res["answer"] and "Q2." in res["answer"]
