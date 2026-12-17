"""Grounded RAG pipeline with Hybrid Search, 2nd-Stage Reranking, and Multi-Question Support."""
from google import genai

from .config import Settings
from .hybrid_search import hybrid_search
from .llm import generate_text
from .query_decomposer import smart_decompose_questions
from .reranker import rerank_candidates

SYSTEM_INSTRUCTION = """You are StudyBuddy, an academic tutor that answers questions strictly from a student's uploaded notes.
Rules:
1. Answer ONLY from the supplied note excerpts. Do NOT use outside knowledge to fill gaps.
2. If the excerpts do not contain enough information, say: "I couldn't find enough information in your notes for this question."
3. Explain clearly and concisely, as a helpful tutor would.
4. Cite sources inline as [filename, p. X] for every important point."""


def build_context(hits: list[dict]) -> str:
    return "\n\n".join(
        f"SOURCE {h.get('final_rank', idx)} [{h['filename']}, p. {h['page']}] "
        f"(rerank={h.get('rerank_score', h.get('score', 0))}):\n{h['text']}"
        for idx, h in enumerate(hits, start=1)
    )


def _format_history(history: list[dict] | None) -> str:
    if not history:
        return ""
    recent = history[-6:]
    lines = []
    for msg in recent:
        role = "Student" if msg.get("role") == "user" else "StudyBuddy"
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content[:500]}")
    return "\n".join(lines)


def _serialize_source(hit: dict) -> dict:
    text = hit.get("text", "")
    return {
        "chunk_id": hit.get("chunk_id", ""),
        "filename": hit["filename"],
        "page": hit["page"],
        "subject": hit.get("subject", ""),
        "score": hit.get("rerank_score", hit.get("score", 0.0)),
        "final_rank": hit.get("final_rank"),
        "rerank_score": hit.get("rerank_score", 0.0),
        "rrf_score": hit.get("rrf_score", 0.0),
        "rrf_norm": hit.get("rrf_norm", 0.0),
        "rrf_rank": hit.get("rrf_rank"),
        "dense_score": hit.get("dense_score", 0.0),
        "dense_rank": hit.get("dense_rank"),
        "bm25_score": hit.get("bm25_score", 0.0),
        "bm25_norm": hit.get("bm25_norm", 0.0),
        "bm25_rank": hit.get("bm25_rank"),
        "matched_terms": hit.get("matched_terms", []),
        "retrieval_sources": hit.get("retrieval_sources", []),
        "excerpt": text[:280] + ("..." if len(text) > 280 else ""),
    }


def retrieve_ranked(
    settings: Settings,
    question: str,
    subject: str | None = None,
    client: genai.Client | None = None,
) -> dict:
    """Run Stage 1 (Dense + BM25), Stage 2 (RRF Fusion), and Stage 3 (Reranking)."""
    hybrid = hybrid_search(settings, question, subject=subject, client=client)
    hits, reranker_used = rerank_candidates(
        settings, question, hybrid["candidates"], top_k=settings.top_k, client=client
    )
    return {
        "hits": hits,
        "candidates": hybrid["candidates"],
        "stats": hybrid["stats"],
        "reranker": reranker_used,
    }


def answer_single_question(
    settings: Settings,
    question: str,
    subject: str | None = None,
    history: list[dict] | None = None,
    client: genai.Client | None = None,
) -> dict:
    """Retrieve ranked evidence and generate a grounded answer for one sub-question."""
    retrieval = retrieve_ranked(settings, question, subject=subject, client=client)
    hits = retrieval["hits"]

    if not hits:
        return {
            "question": question,
            "answer": "I couldn't find that in your notes. Upload notes for this subject or try another question.",
            "sources": [],
            "stats": retrieval["stats"],
            "reranker": retrieval["reranker"],
            "model_used": "none",
        }

    history_block = _format_history(history)
    history_section = f"RECENT CONVERSATION:\n{history_block}\n\n" if history_block else ""
    prompt = f"{history_section}NOTE EXCERPTS:\n{build_context(hits)}\n\nQUESTION:\n{question}"

    answer, model_used = generate_text(
        settings,
        prompt=prompt,
        system_instruction=SYSTEM_INSTRUCTION,
        max_output_tokens=1400,
        temperature=0.2,
        client=client,
    )
    if not answer:
        answer = "The model did not return an answer."

    return {
        "question": question,
        "answer": answer,
        "sources": [_serialize_source(h) for h in hits],
        "stats": retrieval["stats"],
        "reranker": retrieval["reranker"],
        "model_used": model_used,
    }


def answer_questions(
    settings: Settings,
    raw_input: str | None = None,
    questions: list[str] | None = None,
    subject: str | None = None,
    history: list[dict] | None = None,
    smart_split: bool = False,
    client: genai.Client | None = None,
) -> dict:
    """Answer one or multiple questions independently, returning per-question answers and ranking details."""
    if questions:
        sub_questions = [q.strip() for q in questions if q and q.strip()][:8]
    else:
        sub_questions = smart_decompose_questions(
            settings, raw_input or "", use_llm=smart_split, max_questions=8, client=client
        )

    if not sub_questions:
        raise ValueError("At least one question is required.")

    results: list[dict] = []
    for q in sub_questions:
        res = answer_single_question(
            settings, q, subject=subject, history=history, client=client
        )
        results.append(res)

    if len(results) == 1:
        combined_answer = results[0]["answer"]
    else:
        combined_answer = "\n\n".join(
            f"### Q{idx}. {item['question']}\n{item['answer']}"
            for idx, item in enumerate(results, start=1)
        )

    # Merged source list for quick overview while keeping per-question breakdown in `results`
    merged_sources: list[dict] = []
    seen_ids: set[str] = set()
    for item in results:
        for src in item["sources"]:
            cid = src["chunk_id"] or f"{src['filename']}:{src['page']}"
            if cid not in seen_ids:
                seen_ids.add(cid)
                merged_sources.append(src)

    model_used = next((r["model_used"] for r in results if r["model_used"] != "none"), "none")
    reranker_used = next((r["reranker"] for r in results if r["reranker"] != "none"), "none")

    return {
        "answer": combined_answer,
        "sub_questions": sub_questions,
        "results": results,
        "sources": merged_sources,
        "model_used": model_used,
        "reranker": reranker_used,
    }
