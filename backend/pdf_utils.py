from __future__ import annotations

import re
from pathlib import Path
from typing import List

from pypdf import PdfReader


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Extract text from a simple PDF using pypdf.

    This is intentionally lightweight and works best for text-based PDFs,
    not scanned documents.
    """
    path = Path(pdf_path)
    reader = PdfReader(str(path))
    pages: List[str] = []

    for page in reader.pages:
        raw_text = page.extract_text() or ""
        lines = [_normalize_line(line) for line in raw_text.splitlines()]
        text = "\n".join(line for line in lines if line)
        if text.strip():
            pages.append(text.strip())

    return "\n\n".join(pages)


def infer_document_title(text: str, document_name: str) -> str:
    """Infer a readable title for a PDF.

    Preference order:
    1. First short meaningful line from the first page.
    2. Filename stem, cleaned up.
    """
    filename_title = Path(document_name).stem
    filename_title = re.sub(r"\s+", " ", filename_title).strip()

    if not text.strip():
        return filename_title or document_name

    first_page = text.split("\n\n", 1)[0]
    candidate_lines = [line.strip() for line in first_page.splitlines() if line.strip()]

    for line in candidate_lines[:6]:
        cleaned = re.sub(r"\s+", " ", line).strip()
        if 4 <= len(cleaned) <= 120:
            words = cleaned.split()
            if 1 <= len(words) <= 14:
                return cleaned

    return filename_title or document_name


def split_text_into_chunks(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Split text into overlapping word chunks.

    The function prioritizes readability over optimal token-level splitting.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap must be zero or greater")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    clean_text = re.sub(r"\s+", " ", text).strip()
    if not clean_text:
        return []

    words = clean_text.split(" ")
    if len(words) <= chunk_size:
        return [clean_text]

    chunks: List[str] = []
    start = 0
    step = chunk_size - overlap

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
        start += step

    return chunks
