"""SQLite persistence for documents, chunks (for BM25 + inspection), and runtime UI settings."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def connect(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL DEFAULT '.pdf',
                stored_path TEXT NOT NULL DEFAULT '',
                pages INTEGER NOT NULL,
                chunks INTEGER NOT NULL,
                embedding_backend TEXT NOT NULL DEFAULT '',
                embedding_dim INTEGER NOT NULL DEFAULT 768,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id INTEGER NOT NULL,
                subject TEXT NOT NULL,
                filename TEXT NOT NULL,
                page INTEGER NOT NULL,
                part INTEGER NOT NULL,
                text TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )"""
        )
        # Migrate legacy databases missing newer columns
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        migrations = {
            "file_type": "ALTER TABLE documents ADD COLUMN file_type TEXT NOT NULL DEFAULT '.pdf'",
            "stored_path": "ALTER TABLE documents ADD COLUMN stored_path TEXT NOT NULL DEFAULT ''",
            "embedding_backend": "ALTER TABLE documents ADD COLUMN embedding_backend TEXT NOT NULL DEFAULT ''",
            "embedding_dim": "ALTER TABLE documents ADD COLUMN embedding_dim INTEGER NOT NULL DEFAULT 768",
        }
        for col, ddl in migrations.items():
            if col not in existing_cols:
                conn.execute(ddl)

        yield conn
        conn.commit()
    finally:
        conn.close()


def add_document(
    db_path: Path,
    subject: str,
    filename: str,
    pages: int,
    chunks: int,
    file_type: str = ".pdf",
    stored_path: str = "",
    embedding_backend: str = "",
    embedding_dim: int = 768,
) -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO documents
               (subject, filename, file_type, stored_path, pages, chunks, embedding_backend, embedding_dim)
               VALUES (?,?,?,?,?,?,?,?)""",
            (subject, filename, file_type, stored_path, pages, chunks, embedding_backend, embedding_dim),
        )
        return cur.lastrowid


def add_chunks(
    db_path: Path,
    doc_id: int,
    subject: str,
    filename: str,
    chunks: list[dict],
) -> None:
    rows = [
        (f"d{doc_id}-p{c['page']}-c{c['part']}", doc_id, subject, filename, c["page"], c["part"], c["text"])
        for c in chunks
    ]
    with connect(db_path) as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO chunks
               (chunk_id, doc_id, subject, filename, page, part, text)
               VALUES (?,?,?,?,?,?,?)""",
            rows,
        )


def list_chunks(db_path: Path, subject: str | None = None) -> list[dict]:
    with connect(db_path) as conn:
        if subject:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE subject=? ORDER BY doc_id, page, part", (subject,)
            )
        else:
            rows = conn.execute("SELECT * FROM chunks ORDER BY doc_id, page, part")
        return [dict(r) for r in rows]


def list_documents(db_path: Path, subject: str | None = None) -> list[dict]:
    with connect(db_path) as conn:
        if subject:
            rows = conn.execute(
                "SELECT * FROM documents WHERE subject=? ORDER BY id DESC", (subject,)
            )
        else:
            rows = conn.execute("SELECT * FROM documents ORDER BY id DESC")
        return [dict(r) for r in rows]


def get_document(db_path: Path, doc_id: int) -> dict | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        return dict(row) if row else None


def update_document_embedding_meta(
    db_path: Path, doc_id: int, embedding_backend: str, embedding_dim: int
) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE documents SET embedding_backend=?, embedding_dim=? WHERE id=?",
            (embedding_backend, embedding_dim, doc_id),
        )


def delete_document(db_path: Path, doc_id: int) -> None:
    with connect(db_path) as conn:
        conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))


def load_saved_settings(db_path: Path) -> dict:
    with connect(db_path) as conn:
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
        out: dict = {}
        for row in rows:
            try:
                out[row["key"]] = json.loads(row["value"])
            except json.JSONDecodeError:
                out[row["key"]] = row["value"]
        return out


def save_settings(db_path: Path, values: dict) -> None:
    with connect(db_path) as conn:
        for key, val in values.items():
            if val is None:
                conn.execute("DELETE FROM app_settings WHERE key=?", (key,))
            else:
                conn.execute(
                    "INSERT OR REPLACE INTO app_settings (key, value) VALUES (?,?)",
                    (key, json.dumps(val)),
                )
