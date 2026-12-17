"""FastAPI application for StudyBuddy with Hybrid Search, Reranking, Multi-Question Q&A, and Study Modes."""
import shutil
import uuid
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db, store
from .chunker import chunk_pages
from .config import BASE_DIR, Settings, get_settings
from .document_extractor import SUPPORTED_EXTENSIONS, extract_pages
from .embeddings import embed_documents
from .llm import check_ollama_status
from .rag import _serialize_source, answer_questions, retrieve_ranked
from .reranker import is_cross_encoder_available
from .study_modes import generate_flashcards, generate_quiz, generate_summary

STATIC_DIR = BASE_DIR / "static"
app = FastAPI(title="StudyBuddy — Hybrid Search & Ranked RAG")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _active_settings() -> Settings:
    base = get_settings()
    saved = db.load_saved_settings(base.db_path)
    if saved.get("gemini_model") == "gemini-2.5-flash":
        saved["gemini_model"] = "gemini-3.8-flash"
        db.save_settings(base.db_path, {"gemini_model": "gemini-3.8-flash"})
    return get_settings(saved)


class ChatRequest(BaseModel):
    question: str | None = None
    questions: list[str] | None = None
    subject: str | None = None
    history: list[dict] | None = None
    smart_split: bool = False


class SearchRequest(BaseModel):
    query: str
    subject: str | None = None


class StudyRequest(BaseModel):
    subject: str | None = None
    topic: str | None = None
    count: int = Field(default=5, ge=1, le=12)


class SettingsUpdateRequest(BaseModel):
    llm_provider: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str | None = None
    gemini_embedding_model: str | None = None
    ollama_base_url: str | None = None
    ollama_model: str | None = None
    ollama_embedding_model: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    candidate_k: int | None = Field(default=None, ge=3, le=50)
    rrf_k: int | None = Field(default=None, ge=1, le=200)
    dense_weight: float | None = Field(default=None, ge=0.0, le=5.0)
    bm25_weight: float | None = Field(default=None, ge=0.0, le=5.0)
    reranker_mode: str | None = None
    min_rerank_score: float | None = Field(default=None, ge=0.0, le=1.0)


def _public_settings(settings: Settings) -> dict:
    return {
        "llm_provider": settings.llm_provider,
        "has_gemini_api_key": bool(settings.gemini_api_key),
        "gemini_model": settings.gemini_model,
        "gemini_embedding_model": settings.gemini_embedding_model,
        "ollama_base_url": settings.ollama_base_url,
        "ollama_model": settings.ollama_model,
        "ollama_embedding_model": settings.ollama_embedding_model,
        "top_k": settings.top_k,
        "candidate_k": settings.candidate_k,
        "rrf_k": settings.rrf_k,
        "dense_weight": settings.dense_weight,
        "bm25_weight": settings.bm25_weight,
        "reranker_mode": settings.reranker_mode,
        "min_rerank_score": settings.min_rerank_score,
        "cross_encoder_available": is_cross_encoder_available(),
    }


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    settings = _active_settings()
    docs = db.list_documents(settings.db_path)
    chunks = db.list_chunks(settings.db_path)
    return {
        "status": "ok",
        "documents": len(docs),
        "chunks": len(chunks),
        "provider": settings.llm_provider,
        "model": settings.gemini_model if settings.llm_provider == "gemini" else settings.ollama_model,
        "ollama": check_ollama_status(settings.ollama_base_url),
        "cross_encoder_available": is_cross_encoder_available(),
    }


@app.get("/api/settings")
def get_ui_settings():
    settings = _active_settings()
    data = _public_settings(settings)
    data["ollama"] = check_ollama_status(settings.ollama_base_url)
    return data


@app.post("/api/settings")
def update_ui_settings(payload: SettingsUpdateRequest):
    base = get_settings()
    updates = {}
    for key, val in payload.model_dump(exclude_none=True).items():
        if key == "gemini_api_key" and str(val).strip() == "":
            continue
        updates[key] = val
    if updates:
        db.save_settings(base.db_path, updates)
    settings = _active_settings()
    data = _public_settings(settings)
    data["ollama"] = check_ollama_status(settings.ollama_base_url)
    return data


def _ingest_single_file(settings: Settings, upload_file: UploadFile, subject: str) -> dict:
    original_name = Path(upload_file.filename or "notes.txt").name
    ext = Path(original_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported file '{original_name}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex[:8]}_{original_name}"
    dest = settings.upload_dir / unique_name
    with dest.open("wb") as out:
        shutil.copyfileobj(upload_file.file, out)

    try:
        pages = extract_pages(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, f"Could not read '{original_name}': {exc}") from exc

    if not pages:
        dest.unlink(missing_ok=True)
        raise HTTPException(
            422,
            f"No readable text found in '{original_name}'. Scanned image PDFs need OCR.",
        )

    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    try:
        vectors, backend = embed_documents(settings, [c["text"] for c in chunks])
    except ValueError as err:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, str(err)) from err
    except Exception as err:
        dest.unlink(missing_ok=True)
        raise HTTPException(503, f"Embedding failed: {err}") from err

    dim = len(vectors[0]) if vectors else 768
    doc_id = db.add_document(
        settings.db_path,
        subject=subject,
        filename=original_name,
        pages=len(pages),
        chunks=len(chunks),
        file_type=ext,
        stored_path=str(dest),
        embedding_backend=backend,
        embedding_dim=dim,
    )
    db.add_chunks(settings.db_path, doc_id, subject, original_name, chunks)
    store.add_chunks(settings.chroma_dir, doc_id, subject, original_name, chunks, vectors)

    return {
        "id": doc_id,
        "subject": subject,
        "filename": original_name,
        "file_type": ext,
        "pages": len(pages),
        "chunks": len(chunks),
        "embedding_backend": backend,
    }


@app.post("/api/upload")
def upload(
    subject: str = Form(...),
    file: UploadFile | None = File(default=None),
    files: list[UploadFile] | None = File(default=None),
):
    clean_subject = subject.strip()
    if not clean_subject:
        raise HTTPException(400, "Subject name is required.")

    batch: list[UploadFile] = []
    if files:
        batch.extend(f for f in files if hasattr(f, "filename"))
    if file is not None and hasattr(file, "filename"):
        batch.append(file)
    if not batch:
        raise HTTPException(400, "Please attach at least one document.")

    settings = _active_settings()
    uploaded = [_ingest_single_file(settings, f, clean_subject) for f in batch]
    if len(uploaded) == 1:
        return {**uploaded[0], "uploaded": uploaded}
    return {"uploaded": uploaded, "count": len(uploaded)}


@app.post("/api/reindex")
def reindex_all():
    """Re-embed all existing chunks with the currently configured embedding provider."""
    settings = _active_settings()
    docs = db.list_documents(settings.db_path)
    if not docs:
        return {"reindexed_documents": 0, "reindexed_chunks": 0}

    total_chunks = 0
    for doc in docs:
        doc_chunks = [
            c for c in db.list_chunks(settings.db_path, doc["subject"]) if c["doc_id"] == doc["id"]
        ]
        if not doc_chunks:
            continue
        vectors, backend = embed_documents(settings, [c["text"] for c in doc_chunks])
        dim = len(vectors[0]) if vectors else 768
        store.delete_document(settings.chroma_dir, doc["id"], dim=doc.get("embedding_dim"))
        store.add_chunks(
            settings.chroma_dir,
            doc["id"],
            doc["subject"],
            doc["filename"],
            [{"page": c["page"], "part": c["part"], "text": c["text"]} for c in doc_chunks],
            vectors,
        )
        db.update_document_embedding_meta(settings.db_path, doc["id"], backend, dim)
        total_chunks += len(doc_chunks)

    return {"reindexed_documents": len(docs), "reindexed_chunks": total_chunks}


@app.get("/api/documents")
def documents(subject: str | None = None):
    return db.list_documents(_active_settings().db_path, subject)


@app.get("/api/subjects")
def subjects():
    docs = db.list_documents(_active_settings().db_path)
    return sorted({d["subject"] for d in docs})


@app.delete("/api/documents/{doc_id}")
def remove_document(doc_id: int):
    settings = _active_settings()
    doc = db.get_document(settings.db_path, doc_id)
    if not doc:
        raise HTTPException(404, "Document not found.")
    store.delete_document(settings.chroma_dir, doc_id)
    stored_path = doc.get("stored_path")
    if stored_path:
        Path(stored_path).unlink(missing_ok=True)
    db.delete_document(settings.db_path, doc_id)
    return {"deleted": doc_id}


@app.post("/api/search")
def search_only(request: SearchRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(400, "Search query cannot be empty.")
    settings = _active_settings()
    retrieval = retrieve_ranked(settings, query, subject=request.subject)
    return {
        "query": query,
        "hits": [_serialize_source(h) for h in retrieval["hits"]],
        "candidates": [_serialize_source(c) for c in retrieval["candidates"]],
        "stats": retrieval["stats"],
        "reranker": retrieval["reranker"],
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    question = (request.question or "").strip()
    questions = [q.strip() for q in (request.questions or []) if q and q.strip()]
    if not question and not questions:
        raise HTTPException(400, "Enter at least one question.")

    settings = _active_settings()
    try:
        return answer_questions(
            settings,
            raw_input=question,
            questions=questions or None,
            subject=request.subject or None,
            history=request.history,
            smart_split=request.smart_split,
        )
    except ValueError as err:
        raise HTTPException(400, str(err)) from err
    except Exception as err:
        raise HTTPException(
            503,
            f"Generation failed ({settings.llm_provider}): {err}",
        ) from err


@app.post("/api/study/quiz")
def study_quiz(request: StudyRequest):
    settings = _active_settings()
    try:
        return generate_quiz(
            settings, subject=request.subject or None, topic=request.topic, num_questions=request.count
        )
    except ValueError as err:
        raise HTTPException(400, str(err)) from err
    except Exception as err:
        raise HTTPException(503, f"Quiz generation failed: {err}") from err


@app.post("/api/study/flashcards")
def study_flashcards(request: StudyRequest):
    settings = _active_settings()
    try:
        return generate_flashcards(
            settings, subject=request.subject or None, topic=request.topic, num_cards=request.count
        )
    except ValueError as err:
        raise HTTPException(400, str(err)) from err
    except Exception as err:
        raise HTTPException(503, f"Flashcard generation failed: {err}") from err


@app.post("/api/study/summary")
def study_summary(request: StudyRequest):
    settings = _active_settings()
    try:
        return generate_summary(settings, subject=request.subject or None, topic=request.topic)
    except ValueError as err:
        raise HTTPException(400, str(err)) from err
    except Exception as err:
        raise HTTPException(503, f"Summary generation failed: {err}") from err
