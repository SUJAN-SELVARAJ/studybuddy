"""Multi-format document text extraction (.pdf, .txt, .md, .docx)."""
import re
from pathlib import Path
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".docx"}


def _clean_text(raw: str) -> str:
    return " ".join((raw or "").split())


def _split_into_sections(text: str, section_chars: int = 2400) -> list[tuple[int, str]]:
    """Split long plain-text or markdown documents into logical page-sized sections."""
    lines = text.splitlines()
    blocks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        stripped = line.strip()
        is_heading = bool(re.match(r"^#{1,6}\s+\S", stripped))
        if is_heading and current and current_len >= 400:
            blocks.append(_clean_text("\n".join(current)))
            current = [line]
            current_len = len(line)
            continue

        current.append(line)
        current_len += len(line) + 1
        if current_len >= section_chars and not stripped:
            blocks.append(_clean_text("\n".join(current)))
            current = []
            current_len = 0

    if current:
        cleaned = _clean_text("\n".join(current))
        if cleaned:
            blocks.append(cleaned)

    pages = [(idx, blk) for idx, blk in enumerate((b for b in blocks if b), start=1)]
    return pages


def extract_pdf_pages(pdf_path: str | Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)] for every PDF page with extractable text."""
    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for number, page in enumerate(reader.pages, start=1):
        text = _clean_text(page.extract_text() or "")
        if text:
            pages.append((number, text))
    return pages


def extract_text_pages(file_path: str | Path) -> list[tuple[int, str]]:
    """Extract sections from .txt or .md/.markdown files."""
    raw = Path(file_path).read_text(encoding="utf-8", errors="replace")
    return _split_into_sections(raw)


def extract_docx_pages(file_path: str | Path) -> list[tuple[int, str]]:
    """Extract paragraphs and tables from .docx files as logical sections."""
    from docx import Document

    doc = Document(str(file_path))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return _split_into_sections("\n\n".join(parts))


def extract_pages(file_path: str | Path) -> list[tuple[int, str]]:
    """Dispatch document extraction based on file extension."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf_pages(path)
    if ext in {".txt", ".md", ".markdown"}:
        return extract_text_pages(path)
    if ext == ".docx":
        return extract_docx_pages(path)
    raise ValueError(f"Unsupported file type: {ext}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
