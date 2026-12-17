"""Boundary-aware overlapping text chunker that preserves page/section metadata."""


def _find_split_point(text: str, start: int, target_end: int) -> int:
    """Prefer splitting at sentence or word boundaries near target_end when available."""
    window_start = max(start + int((target_end - start) * 0.65), start + 1)
    window = text[window_start:target_end]

    for sep in (". ", "? ", "! ", "; ", "\n"):
        idx = window.rfind(sep)
        if idx != -1:
            return window_start + idx + len(sep)

    space_idx = window.rfind(" ")
    if space_idx != -1:
        return window_start + space_idx + 1

    return target_end


def chunk_pages(pages: list[tuple[int, str]], size: int, overlap: int) -> list[dict]:
    """Split page text into overlapping chunks. Each chunk remembers its page and part."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    if size <= 0:
        raise ValueError("size must be positive")

    chunks: list[dict] = []
    for page, text in pages:
        start, part = 0, 0
        text_len = len(text)
        while start < text_len:
            raw_end = min(start + size, text_len)
            end = raw_end if raw_end >= text_len else _find_split_point(text, start, raw_end)
            piece = text[start:end].strip()
            if piece:
                chunks.append({"page": page, "part": part, "text": piece})
                part += 1
            if end >= text_len:
                break
            next_start = max(end - overlap, start + 1)
            start = next_start
    return chunks
