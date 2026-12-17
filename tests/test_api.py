"""End-to-end FastAPI route & StudyMode integration tests (runs offline without sockets)."""
import io
from starlette.datastructures import UploadFile

from app import config, main


def test_end_to_end_upload_search_multiq_study_and_delete(tmp_path, monkeypatch):
    def fake_get_settings(overrides=None):
        ov = dict(overrides or {})
        return config.Settings(
            llm_provider=str(ov.get("llm_provider", "ollama")),
            gemini_api_key=str(ov.get("gemini_api_key", "")),
            gemini_model="gemini-2.5-flash",
            gemini_embedding_model="gemini-embedding-001",
            ollama_base_url="http://127.0.0.1:11434",
            ollama_model="llama3.2",
            ollama_embedding_model="nomic-embed-text",
            top_k=int(ov.get("top_k", 4)),
            candidate_k=int(ov.get("candidate_k", 10)),
            chunk_size=600,
            chunk_overlap=100,
            rrf_k=int(ov.get("rrf_k", 60)),
            dense_weight=float(ov.get("dense_weight", 1.0)),
            bm25_weight=float(ov.get("bm25_weight", 1.0)),
            reranker_mode=str(ov.get("reranker_mode", "feature")),
            min_rerank_score=float(ov.get("min_rerank_score", 0.05)),
            max_attempts=1,
            retry_base_delay=0.0,
            upload_dir=tmp_path / "uploads",
            chroma_dir=tmp_path / "chroma",
            db_path=tmp_path / "studybuddy.db",
        )

    monkeypatch.setattr(main, "get_settings", fake_get_settings)
    monkeypatch.setattr(
        main,
        "check_ollama_status",
        lambda *args, **kwargs: {"reachable": False, "models": []},
    )
    monkeypatch.setattr(
        "app.embeddings._ollama_embed",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(
        "app.rag.generate_text",
        lambda settings, prompt, **kwargs: (
            f"Mocked grounded answer -> {prompt.splitlines()[-1]}",
            "mock-ollama",
        ),
    )
    monkeypatch.setattr(
        "app.study_modes.generate_text",
        lambda settings, prompt, **kwargs: (
            '[{"question":"What does ACID stand for?","options":["A","B","C","D"],"answer_index":0,"explanation":"From acid.txt","source":"[acid.txt, p. 1]"}]'
            if "multiple-choice" in prompt
            else '[{"front":"3NF","back":"Removes transitive dependency","source":"[normalization.md, p. 1]"}]'
            if "flashcards" in prompt
            else "Summary [acid.txt, p. 1]",
            "mock-ollama",
        ),
    )

    # 1. Health & UI Settings
    assert main.home().path.name == "index.html"
    health = main.health()
    assert health["status"] == "ok"
    updated = main.update_ui_settings(main.SettingsUpdateRequest(top_k=3, bm25_weight=1.5))
    assert updated["top_k"] == 3

    # 2. Multi-file upload (.md + .txt)
    f1 = UploadFile(filename="normalization.md", file=io.BytesIO(b"# Normalization\n3NF removes transitive dependency."))
    f2 = UploadFile(filename="acid.txt", file=io.BytesIO(b"ACID stands for Atomicity, Consistency, Isolation, Durability."))
    up_res = main.upload(subject="DBMS", files=[f1, f2])
    assert up_res["count"] == 2

    # 3. Hybrid Search Lab
    search_res = main.search_only(main.SearchRequest(query="ACID Atomicity", subject="DBMS"))
    assert search_res["hits"][0]["filename"] == "acid.txt"
    assert search_res["hits"][0]["bm25_score"] > 0

    # 4. Multi-question Chat
    chat_res = main.chat(
        main.ChatRequest(
            question="1. What does 3NF remove?\n2. What does ACID stand for?",
            subject="DBMS",
        )
    )
    assert len(chat_res["sub_questions"]) == 2
    assert len(chat_res["results"]) == 2
    assert chat_res["results"][0]["sources"][0]["filename"] == "normalization.md"
    assert chat_res["results"][1]["sources"][0]["filename"] == "acid.txt"

    # 5. Study Modes (Quiz, Flashcards, Summary)
    quiz = main.study_quiz(main.StudyRequest(subject="DBMS", count=1))
    assert len(quiz["questions"]) == 1
    cards = main.study_flashcards(main.StudyRequest(subject="DBMS", count=1))
    assert cards["cards"][0]["front"] == "3NF"
    summary = main.study_summary(main.StudyRequest(subject="DBMS"))
    assert "Summary" in summary["summary"]

    # 6. Delete documents
    docs = main.documents()
    assert len(docs) == 2
    for d in docs:
        assert main.remove_document(d["id"])["deleted"] == d["id"]
    assert main.documents() == []
