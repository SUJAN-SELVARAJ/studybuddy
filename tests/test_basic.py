"""Offline core tests: no API key or running Ollama needed."""
import random
from app.chunker import chunk_pages
from app import db, store
from app.document_extractor import extract_pages
from app.retry import call_with_retry, is_retryable


def fake_vec(seed, dim=8):
    r = random.Random(seed)
    return [r.random() for _ in range(dim)]


def test_chunker_keeps_page_and_overlaps():
    chunks = chunk_pages([(3, "a" * 250)], size=100, overlap=20)
    assert all(c["page"] == 3 for c in chunks)
    assert len(chunks) == 3
    assert chunks[0]["text"][-20:] == chunks[1]["text"][:20]


def test_multiformat_text_and_markdown_extraction(tmp_path):
    md_file = tmp_path / "notes.md"
    md_file.write_text("# Trees\n\nA B-Tree is self-balancing.\n\n" + ("word " * 120) + "\n# Graphs\n\nBFS uses a queue.", encoding="utf-8")
    pages = extract_pages(md_file)
    assert len(pages) >= 2
    assert "B-Tree" in pages[0][1]
    assert any("BFS" in text for _, text in pages)

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Stacks follow LIFO order.", encoding="utf-8")
    txt_pages = extract_pages(txt_file)
    assert txt_pages == [(1, "Stacks follow LIFO order.")]


def test_store_filters_by_subject_and_deletes(tmp_path):
    chunks = [{"page": 1, "part": 0, "text": "stacks"}, {"page": 2, "part": 0, "text": "queues"}]
    store.add_chunks(tmp_path, 1, "DS", "ds.pdf", chunks[:1], [fake_vec(1)])
    store.add_chunks(tmp_path, 2, "OS", "os.pdf", chunks[1:], [fake_vec(2)])
    hits = store.search(tmp_path, fake_vec(1), "DS", top_k=5)
    assert [h["filename"] for h in hits] == ["ds.pdf"]
    store.delete_document(tmp_path, 1)
    assert store.search(tmp_path, fake_vec(1), "DS", top_k=5) == []


def test_db_roundtrip_and_settings(tmp_path):
    path = tmp_path / "t.db"
    doc_id = db.add_document(path, "DS", "ds.pdf", 10, 40, file_type=".pdf", embedding_backend="local-hash-768")
    db.add_chunks(path, doc_id, "DS", "ds.pdf", [{"page": 1, "part": 0, "text": "AVL tree rotation"}])
    assert db.get_document(path, doc_id)["subject"] == "DS"
    assert len(db.list_chunks(path, "DS")) == 1

    db.save_settings(path, {"llm_provider": "ollama", "top_k": 4})
    assert db.load_saved_settings(path)["top_k"] == 4

    db.delete_document(path, doc_id)
    assert db.list_documents(path) == []
    assert db.list_chunks(path) == []


def test_retry_recovers_from_503():
    calls = {"n": 0}

    class Boom(Exception):
        code = 503

    def op():
        calls["n"] += 1
        if calls["n"] < 3:
            raise Boom("unavailable")
        return "ok"

    assert call_with_retry(op, max_attempts=3, base_delay=0) == "ok"
    assert not is_retryable(ValueError("bad input"))
