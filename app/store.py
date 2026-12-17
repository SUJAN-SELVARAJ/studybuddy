"""Vector store on ChromaDB. Partitions collections safely by embedding dimension."""
import chromadb
from chromadb.config import Settings as ChromaSettings


def _collection_name(dim: int) -> str:
    return "notes" if dim == 768 else f"notes_d{dim}"


def _collection(chroma_dir, dim: int = 768):
    client = chromadb.PersistentClient(
        path=str(chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    return client.get_or_create_collection(
        _collection_name(dim), metadata={"hnsw:space": "cosine"}
    )


def add_chunks(
    chroma_dir,
    doc_id: int,
    subject: str,
    filename: str,
    chunks: list[dict],
    vectors: list[list[float]],
) -> int:
    if not chunks or not vectors:
        return 768
    dim = len(vectors[0])
    col = _collection(chroma_dir, dim)
    col.add(
        ids=[f"d{doc_id}-p{c['page']}-c{c['part']}" for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[
            {
                "doc_id": doc_id,
                "subject": subject,
                "filename": filename,
                "page": c["page"],
                "part": c["part"],
            }
            for c in chunks
        ],
    )
    return dim


def search(
    chroma_dir,
    query_vector: list[float],
    subject: str | None,
    top_k: int,
) -> list[dict]:
    dim = len(query_vector)
    col = _collection(chroma_dir, dim)
    total = col.count()
    if total == 0:
        return []
    n_results = min(top_k, total)
    res = col.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        where={"subject": subject} if subject else None,
    )
    if not res["ids"] or not res["ids"][0]:
        return []

    hits: list[dict] = []
    for rank, (cid, text, meta, dist) in enumerate(
        zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]),
        start=1,
    ):
        hits.append(
            {
                "chunk_id": cid,
                "doc_id": meta.get("doc_id"),
                "subject": meta.get("subject", ""),
                "text": text,
                "filename": meta["filename"],
                "page": meta["page"],
                "part": meta.get("part", 0),
                "score": round(max(0.0, 1.0 - dist), 4),
                "dense_rank": rank,
            }
        )
    return hits


def delete_document(chroma_dir, doc_id: int, dim: int | None = None) -> None:
    client = chromadb.PersistentClient(
        path=str(chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    if dim is not None:
        name = _collection_name(dim)
        existing = {c.name for c in client.list_collections()}
        if name in existing:
            client.get_collection(name).delete(where={"doc_id": doc_id})
        return
    for col_info in client.list_collections():
        client.get_collection(col_info.name).delete(where={"doc_id": doc_id})
