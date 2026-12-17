"""Pure-Python Okapi BM25 sparse lexical retriever over stored document chunks."""
import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was",
    "were", "will", "with", "what", "when", "where", "which", "who", "whom", "why",
    "how", "can", "could", "should", "would", "do", "does", "did", "this", "these",
    "those", "their", "there", "about", "into", "explain", "define", "tell", "me",
}


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = TOKEN_RE.findall((text or "").lower())
    if not remove_stopwords:
        return tokens
    filtered = [t for t in tokens if t not in STOPWORDS]
    return filtered if filtered else tokens


class BM25Index:
    """Okapi BM25 index over a list of chunk dicts."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.num_docs = len(chunks)
        self.doc_tokens: list[list[str]] = [tokenize(c["text"]) for c in chunks]
        self.doc_freqs: list[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens: list[int] = [len(toks) for toks in self.doc_tokens]
        self.avg_dl = (sum(self.doc_lens) / self.num_docs) if self.num_docs else 0.0

        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 15) -> list[dict]:
        if self.num_docs == 0:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        unique_q = list(dict.fromkeys(q_tokens))
        scored: list[tuple[int, float, list[str]]] = []

        for idx, counts in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            if dl == 0:
                continue
            score = 0.0
            matched: list[str] = []
            for term in unique_q:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                matched.append(term)
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((idx, score, matched))

        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:top_k]
        max_score = top[0][1] if top else 1.0

        results: list[dict] = []
        for rank, (idx, raw_score, matched) in enumerate(top, start=1):
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "subject": chunk["subject"],
                    "filename": chunk["filename"],
                    "page": chunk["page"],
                    "part": chunk["part"],
                    "text": chunk["text"],
                    "bm25_score": round(raw_score, 4),
                    "bm25_norm": round(raw_score / max_score if max_score > 0 else 0.0, 4),
                    "bm25_rank": rank,
                    "matched_terms": matched,
                }
            )
        return results
