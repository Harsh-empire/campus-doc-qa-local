"""PDF ingestion, text cleanup, printed page mapping, and word-boundary chunking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF


@dataclass
class Chunk:
    """A contiguous text excerpt traceable to an exact PDF page and printed page."""

    chunk_id: str
    pdf_page: int
    doc_page: str
    section_hint: str
    text: str


def file_sha256(path: Path) -> str:
    """Return SHA-256 hex digest for cache keying and integrity verification."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def clean_pdf_text(raw: str) -> str:
    """Fix line-break hyphenations and normalize noisy PDF whitespace."""
    # Remove trailing page footers like standalone "Page 21"
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned_lines: List[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            cleaned_lines.append("")
            continue
        if re.fullmatch(r"Page\s+\d+|[ivxlcdm]+", s, flags=re.IGNORECASE):
            continue
        if s in {"NIST AI 100-1", "AI RMF 1.0", "Categories", "Subcategories", "Continued on next page"}:
            continue
        cleaned_lines.append(s)

    text = "\n".join(cleaned_lines)
    # Rejoin hyphenated words split across line breaks (e.g., "envi-\nronment")
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    # Collapse single newlines inside paragraphs while preserving blank-line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def detect_doc_page_label(raw_page_text: str, pdf_page: int) -> str:
    """Extract printed page label (e.g., '21' or 'ii') if present in footer."""
    lines = [ln.strip() for ln in raw_page_text.splitlines() if ln.strip()]
    if lines:
        tail = lines[-1]
        m = re.fullmatch(r"Page\s+(\d+|[ivxlcdm]+)", tail, flags=re.IGNORECASE)
        if m:
            return m.group(1)
        if re.fullmatch(r"([ivxlcdm]{1,5})", tail, flags=re.IGNORECASE):
            return tail.lower()
    return f"PDF-{pdf_page}"


def detect_section_hint(text: str, fallback: str) -> str:
    """Identify the most prominent section/table heading within a page."""
    patterns = [
        r"(Table\s+\d+:\s+[^\n.]{5,80})",
        r"(Appendix\s+[A-D]:\s*[^\n]{3,80})",
        r"(\b(?:GOVERN|MAP|MEASURE|MANAGE)\s+\d+(?:\.\d+)?\b)",
        r"(Part\s+\d+:\s*[^\n]{3,50})",
        r"(\b\d+\.\d+(?:\.\d+)?\s+[A-Z][A-Za-z\- ]{3,45})",
        r"(Executive Summary)",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()
    return fallback


def chunk_page_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[str]:
    """Split text into overlapping chunks without cutting words mid-token."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    step = max(1, chunk_size - chunk_overlap)
    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            # Prefer snapping back to sentence/paragraph boundary, then whitespace
            boundary = max(
                text.rfind(". ", start + int(chunk_size * 0.55), end),
                text.rfind("\n\n", start + int(chunk_size * 0.45), end),
            )
            if boundary != -1:
                end = boundary + 1
            else:
                ws = text.rfind(" ", start + int(chunk_size * 0.6), end)
                if ws != -1:
                    end = ws

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= n:
            break
        next_start = max(start + 1, end - chunk_overlap)
        # Advance to next word boundary so chunks start cleanly
        if next_start > 0 and text[next_start - 1] not in " \n":
            ws_fwd = text.find(" ", next_start, min(n, next_start + 30))
            if ws_fwd != -1:
                next_start = ws_fwd + 1
        start = next_start
        if len(chunks) > 1 and start >= n - step // 6 and end == n:
            break

    return chunks


def load_and_chunk_pdf(
    pdf_path: Path | str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    max_pages: Optional[int] = None,
) -> tuple[List[Chunk], int]:
    """Load a PDF, extract per-page text, and build overlapping page-grounded chunks.

    Returns (chunks, total_pdf_pages).
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc = fitz.open(path)
    try:
        total_pages = len(doc)
        limit = min(total_pages, max_pages) if max_pages else total_pages
        chunks: List[Chunk] = []
        last_section = "Front Matter"

        for idx in range(limit):
            pdf_page = idx + 1
            raw = doc[idx].get_text("text") or ""
            doc_page = detect_doc_page_label(raw, pdf_page)
            cleaned = clean_pdf_text(raw)
            if len(cleaned) < 25:
                continue

            page_section = detect_section_hint(cleaned, last_section)
            last_section = page_section
            pieces = chunk_page_text(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for ci, piece in enumerate(pieces, start=1):
                cid = f"p{pdf_page:02d}_c{ci:02d}"
                sec = detect_section_hint(piece, page_section)
                chunks.append(
                    Chunk(
                        chunk_id=cid,
                        pdf_page=pdf_page,
                        doc_page=doc_page,
                        section_hint=sec,
                        text=piece,
                    )
                )
        return chunks, total_pages
    finally:
        doc.close()
