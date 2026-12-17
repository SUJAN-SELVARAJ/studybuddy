"""StudyBuddy Modes: Grounded Quiz Generator, Flashcards Generator, and Topic Summary."""
import json
import re
from google import genai

from . import db
from .config import Settings
from .llm import generate_text
from .rag import build_context, retrieve_ranked


def _select_study_chunks(
    settings: Settings,
    subject: str | None = None,
    topic: str | None = None,
    max_chunks: int = 8,
    client: genai.Client | None = None,
) -> tuple[list[dict], str]:
    """Select topic-ranked chunks via Hybrid+Rerank if topic is given, else evenly sample stored chunks."""
    if topic and topic.strip():
        retrieval = retrieve_ranked(settings, topic.strip(), subject=subject, client=client)
        if retrieval["hits"]:
            return retrieval["hits"], retrieval["reranker"]

    chunks = db.list_chunks(settings.db_path, subject)
    if not chunks:
        return [], "none"

    if len(chunks) <= max_chunks:
        sampled = chunks
    else:
        step = len(chunks) / max_chunks
        sampled = [chunks[int(i * step)] for i in range(max_chunks)]

    formatted = [
        {
            "chunk_id": c["chunk_id"],
            "filename": c["filename"],
            "page": c["page"],
            "subject": c["subject"],
            "text": c["text"],
            "rerank_score": 1.0,
            "final_rank": idx,
        }
        for idx, c in enumerate(sampled, start=1)
    ]
    return formatted, "note-sampling"


def _extract_json_array(raw: str) -> list:
    cleaned = re.sub(r"```(?:json)?", "", raw or "").replace("```", "").strip()
    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if not match:
        raise ValueError("Model output did not contain a JSON array.")
    data = json.loads(match.group(0))
    if not isinstance(data, list):
        raise ValueError("Expected a JSON list.")
    return data


def generate_quiz(
    settings: Settings,
    subject: str | None = None,
    topic: str | None = None,
    num_questions: int = 5,
    client: genai.Client | None = None,
) -> dict:
    chunks, selection_mode = _select_study_chunks(
        settings, subject=subject, topic=topic, max_chunks=8, client=client
    )
    if not chunks:
        raise ValueError("No notes found for the selected subject. Upload notes first.")

    count = max(1, min(10, int(num_questions)))
    prompt = (
        f"Create {count} multiple-choice study questions strictly from the NOTE EXCERPTS below.\n"
        "Return ONLY a valid JSON array where each element has:\n"
        '- "question": string\n'
        '- "options": array of 4 concise strings\n'
        '- "answer_index": integer (0 to 3)\n'
        '- "explanation": 1-2 sentence explanation grounded in the notes\n'
        '- "source": citation string like "[filename, p. X]"\n\n'
        f"NOTE EXCERPTS:\n{build_context(chunks)}"
    )

    raw, model_used = generate_text(
        settings,
        prompt=prompt,
        system_instruction="You create accurate, strictly grounded study quizzes. Output valid JSON only.",
        max_output_tokens=2200,
        temperature=0.2,
        client=client,
    )
    items = _extract_json_array(raw)
    questions = []
    for item in items[:count]:
        opts = item.get("options") or []
        if not isinstance(opts, list) or len(opts) < 2:
            continue
        idx = int(item.get("answer_index", 0))
        if idx < 0 or idx >= len(opts):
            idx = 0
        questions.append(
            {
                "question": str(item.get("question", "")).strip(),
                "options": [str(o) for o in opts[:4]],
                "answer_index": idx,
                "explanation": str(item.get("explanation", "")).strip(),
                "source": str(item.get("source", "")).strip(),
            }
        )

    return {
        "questions": questions,
        "model_used": model_used,
        "selection_mode": selection_mode,
        "sources": [{"filename": c["filename"], "page": c["page"]} for c in chunks],
    }


def generate_flashcards(
    settings: Settings,
    subject: str | None = None,
    topic: str | None = None,
    num_cards: int = 6,
    client: genai.Client | None = None,
) -> dict:
    chunks, selection_mode = _select_study_chunks(
        settings, subject=subject, topic=topic, max_chunks=8, client=client
    )
    if not chunks:
        raise ValueError("No notes found for the selected subject. Upload notes first.")

    count = max(1, min(12, int(num_cards)))
    prompt = (
        f"Create {count} concise study flashcards strictly from the NOTE EXCERPTS below.\n"
        "Return ONLY a valid JSON array where each element has:\n"
        '- "front": term, concept, or question\n'
        '- "back": clear, accurate definition/answer from the notes\n'
        '- "source": citation string like "[filename, p. X]"\n\n'
        f"NOTE EXCERPTS:\n{build_context(chunks)}"
    )

    raw, model_used = generate_text(
        settings,
        prompt=prompt,
        system_instruction="You create strictly grounded study flashcards. Output valid JSON only.",
        max_output_tokens=2000,
        temperature=0.2,
        client=client,
    )
    items = _extract_json_array(raw)
    cards = [
        {
            "front": str(item.get("front", "")).strip(),
            "back": str(item.get("back", "")).strip(),
            "source": str(item.get("source", "")).strip(),
        }
        for item in items[:count]
        if item.get("front") and item.get("back")
    ]
    return {
        "cards": cards,
        "model_used": model_used,
        "selection_mode": selection_mode,
        "sources": [{"filename": c["filename"], "page": c["page"]} for c in chunks],
    }


def generate_summary(
    settings: Settings,
    subject: str | None = None,
    topic: str | None = None,
    client: genai.Client | None = None,
) -> dict:
    chunks, selection_mode = _select_study_chunks(
        settings, subject=subject, topic=topic, max_chunks=8, client=client
    )
    if not chunks:
        raise ValueError("No notes found for the selected subject. Upload notes first.")

    focus_line = f"Focus specifically on: {topic}\n\n" if topic and topic.strip() else ""
    prompt = (
        f"{focus_line}Create a structured study summary strictly from the NOTE EXCERPTS below.\n"
        "Include:\n"
        "1. Core Overview (2-3 sentences)\n"
        "2. Key Concepts & Definitions (bullet points)\n"
        "3. Exam / Interview Takeaways\n"
        "Cite sources inline as [filename, p. X].\n\n"
        f"NOTE EXCERPTS:\n{build_context(chunks)}"
    )
    summary, model_used = generate_text(
        settings,
        prompt=prompt,
        system_instruction="Summarize strictly from the provided note excerpts with [filename, p. X] citations.",
        max_output_tokens=1600,
        temperature=0.2,
        client=client,
    )
    return {
        "summary": summary,
        "model_used": model_used,
        "selection_mode": selection_mode,
        "sources": [{"filename": c["filename"], "page": c["page"]} for c in chunks],
    }
