"""Backwards-compatible alias for PDF/multi-format page extraction."""
from .document_extractor import SUPPORTED_EXTENSIONS, extract_pages, extract_pdf_pages

__all__ = ["SUPPORTED_EXTENSIONS", "extract_pages", "extract_pdf_pages"]
