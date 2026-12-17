"""2nd-Stage Reranking: Cross-Encoder (optional), LLM-as-Reranker, and Multi-Signal Cross-Scorer + MMR."""
import json
import math
import re
from functools import lru_cache
from google import genai

from .bm25 import tokenize
from .config import Settings
from .llm import generate_text

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _load_cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(CROSS_ENCODER_MODEL)


def is_cross_encoder_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def _feature_rerank_score(query: str, item: dict) -> float:
    """Deterministic multi-signal cross-relevance scorer combining coverage, bigram proximity, and retrieval priors."""
    q_tokens = tokenize(query)
    c_tokens = tokenize(item["text"])
    if not q_tokens or not c_tokens:
        return round(float(item.get("rrf_norm", 0.0)), 4)

    q_set = set(q_tokens)
    c_set = set(c_tokens)
    coverage = len(q_set & c_set) / len(q_set)

    # Bigram / phrase proximity bonus
    q_bigrams = {f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)}
    c_bigrams = {f"{c_tokens[i]} {c_tokens[i + 1]}" for i in range(len(c_tokens) - 1)}
    bigram_overlap = (len(q_bigrams & c_bigrams) / len(q_bigrams)) if q_bigrams else coverage

    # Exact substring phrase check for multi-word queries
    norm_q = " ".join(q_tokens)
    norm_c = " ".join(c_tokens)
    phrase_bonus = 1.0 if len(q_tokens) >= 2 and norm_q in norm_c else 0.0

    # Agreement bonus when both dense and sparse retrieval found the same chunk
    dual_bonus = 1.0 if len(item.get("retrieval_sources", [])) == 2 else 0.0

    score = (
        0.34 * float(item.get("rrf_norm", 0.0))
        + 0.20 * float(item.get("dense_score", 0.0))
        + 0.16 * float(item.get("bm25_norm", 0.0))
        + 0.16 * coverage
        + 0.08 * bigram_overlap
        + 0.03 * phrase_bonus
        + 0.03 * dual_bonus
    )
    return round(min(1.0, max(0.0, score)), 4)


def _llm_rerank_scores(
    settings: Settings,
    query: str,
    candidates: list[dict],
    client: genai.Client | None = None,
) -> list[float] | None:
    """Ask the configured LLM to score each candidate chunk from 0 to 10 for relevance."""
    snippets = "\n".join(
        f"[{idx}] ({c['filename']} p.{c['page']}): {c['text'][:420]}"
        for idx, c in enumerate(candidates)
    )
    prompt = (
        "Score how well each note excerpt directly answers the question.\n"
        "Return ONLY a JSON array of numbers from 0 to 10 (one per excerpt, in index order).\n\n"
        f"QUESTION: {query}\n\nEXCERPTS:\n{snippets}"
    )
    try:
        raw, _ = generate_text(
            settings,
            prompt=prompt,
            system_instruction="You are a strict relevance judge. Output only a JSON array of numbers.",
            max_output_tokens=250,
            temperature=0.0,
            client=client,
        )
        match = re.search(r"\[[\d\s.,]+\]", raw)
        if not match:
            return None
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, list) or len(parsed) != len(candidates):
            return None
        return [round(min(1.0, max(0.0, float(v) / 10.0)), 4) for v in parsed]
    except Exception:
        return None


def _text_jaccard(a: str, b: str) -> float:
    ta = set(tokenize(a))
    tb = set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def rerank_candidates(
    settings: Settings,
    query: str,
    candidates: list[dict],
    top_k: int | None = None,
    client: genai.Client | None = None,
) -> tuple[list[dict], str]:
    """Rerank RRF candidates, apply confidence threshold + MMR deduplication, and return (hits, engine_name)."""
    if not candidates:
        return [], "none"

    limit = top_k or settings.top_k
    mode = settings.reranker_mode
    engine_used = "hybrid-cross-feature"
    scored = [dict(c) for c in candidates]

    if mode == "cross-encoder" or (mode == "auto" and is_cross_encoder_available()):
        try:
            model = _load_cross_encoder()
            raw_scores = model.predict([(query, c["text"]) for c in scored])
            for item, raw in zip(scored, raw_scores):
                ce_prob = round(_sigmoid(float(raw)), 4)
                # Blend Cross-Encoder probability gently with RRF prior for stability
                item["rerank_score"] = round(0.85 * ce_prob + 0.15 * float(item.get("rrf_norm", 0.0)), 4)
            engine_used = f"cross-encoder:{CROSS_ENCODER_MODEL}"
        except Exception:
            for item in scored:
                item["rerank_score"] = _feature_rerank_score(query, item)
            engine_used = "hybrid-cross-feature"
    elif mode == "llm":
        llm_scores = _llm_rerank_scores(settings, query, scored, client=client)
        if llm_scores is not None:
            for item, lscore in zip(scored, llm_scores):
                item["rerank_score"] = round(0.75 * lscore + 0.25 * float(item.get("rrf_norm", 0.0)), 4)
            engine_used = f"llm-reranker:{settings.llm_provider}"
        else:
            for item in scored:
                item["rerank_score"] = _feature_rerank_score(query, item)
            engine_used = "hybrid-cross-feature"
    else:
        for item in scored:
            item["rerank_score"] = _feature_rerank_score(query, item)
        engine_used = "hybrid-cross-feature"

    scored.sort(
        key=lambda x: (x["rerank_score"], x.get("rrf_score", 0.0)),
        reverse=True,
    )

    # Filter weak matches below min_rerank_score (preserve top 1 if it has lexical/dense support)
    threshold = settings.min_rerank_score
    filtered = [c for c in scored if c["rerank_score"] >= threshold]
    if not filtered and scored and (scored[0]["bm25_score"] > 0 or scored[0]["dense_score"] >= 0.2):
        filtered = [scored[0]]

    # Light MMR-style deduplication so overlapping adjacent chunks don't dominate all slots
    selected: list[dict] = []
    for item in filtered:
        if any(_text_jaccard(item["text"], prev["text"]) > 0.78 for prev in selected):
            continue
        selected.append(item)
        if len(selected) >= limit:
            break

    # If deduplication left fewer than limit and skipped items exist, top up only if needed
    if not selected and filtered:
        selected = filtered[:limit]

    for rank, item in enumerate(selected, start=1):
        item["final_rank"] = rank
        item["score"] = item["rerank_score"]

    return selected, engine_used
