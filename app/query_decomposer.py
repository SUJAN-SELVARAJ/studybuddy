"""Multi-question decomposition so users can ask 1 or multiple questions at once."""
import json
import re
from google import genai

from .config import Settings
from .llm import generate_text

LIST_PREFIX_RE = re.compile(r"^\s*(?:\d+[.)]|[•\-*]|q\d+[:.)])\s+", re.IGNORECASE)
COMPOUND_SPLIT_RE = re.compile(
    r"\s*(?:;\s*also\s+|\.\s+also\s+|\.\s+and\s+also\s+|\?\s+and\s+|\?\s+also\s+)",
    re.IGNORECASE,
)


def decompose_questions(raw_input: str, max_questions: int = 8) -> list[str]:
    """Split a multi-question user message into clean individual sub-questions."""
    text = (raw_input or "").strip()
    if not text:
        return []

    candidates: list[str] = []

    # 1. Split by non-empty lines first (great for pasted numbered lists / exam questions)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in lines:
        cleaned = LIST_PREFIX_RE.sub("", line).strip()
        if not cleaned:
            continue

        # 2. Split multiple '?' sentences inside the same line
        if cleaned.count("?") >= 2:
            parts = [p.strip() for p in re.split(r"(?<=\?)\s+", cleaned) if p.strip()]
        else:
            parts = [cleaned]

        # 3. Split explicit compound transitions (e.g., "What is X? And what is Y?" / "Explain X. Also compare Y")
        for part in parts:
            subparts = [sp.strip() for sp in COMPOUND_SPLIT_RE.split(part) if sp.strip()]
            candidates.extend(subparts)

    # Deduplicate preserving order and filter tiny fragments
    unique: list[str] = []
    seen: set[str] = set()
    for q in candidates:
        q_clean = re.sub(r"\s+", " ", q).strip()
        if len(q_clean) < 3:
            continue
        key = q_clean.lower().rstrip("?.!")
        if key not in seen:
            seen.add(key)
            unique.append(q_clean)
        if len(unique) >= max_questions:
            break

    return unique if unique else [text]


def smart_decompose_questions(
    settings: Settings,
    raw_input: str,
    use_llm: bool = False,
    max_questions: int = 8,
    client: genai.Client | None = None,
) -> list[str]:
    """Decompose using fast deterministic rules, optionally refined by LLM for unpunctuated compound prompts."""
    heuristic = decompose_questions(raw_input, max_questions=max_questions)
    if not use_llm or len(heuristic) > 1 or len(raw_input) < 35:
        return heuristic

    # Only invoke LLM decomposition when a long single block may contain implicit sub-questions
    if not any(kw in raw_input.lower() for kw in (" and ", " also ", " vs ", " compare ", " difference ")):
        return heuristic

    prompt = (
        "Split the user message into distinct, self-contained study questions.\n"
        "If it is already one question, return a JSON array with just that one question.\n"
        "Return ONLY a JSON array of strings.\n\n"
        f"MESSAGE: {raw_input}"
    )
    try:
        raw, _ = generate_text(
            settings,
            prompt=prompt,
            system_instruction="Output only a valid JSON array of question strings.",
            max_output_tokens=300,
            temperature=0.0,
            client=client,
        )
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return heuristic
        items = json.loads(match.group(0))
        if isinstance(items, list) and all(isinstance(x, str) and x.strip() for x in items):
            return [x.strip() for x in items[:max_questions]]
    except Exception:
        pass
    return heuristic
