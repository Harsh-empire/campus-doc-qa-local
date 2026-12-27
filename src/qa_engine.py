"""End-to-end local QA pipeline connecting ingestion, retrieval, citations, and Ollama."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .ingest import Chunk, file_sha256, load_and_chunk_pdf
from .llm import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, generate_grounded_answer
from .metrics import MemorySnapshot, get_memory_snapshot
from .retriever import LocalRetriever, RetrievedChunk

ABSTENTION_PATTERNS = [
    r"not found in the provided document",
    r"not (?:explicitly )?(?:stated|mentioned|specified|included|covered|provided|contained) in the (?:provided )?(?:excerpts|document|text|context)",
    r"(?:excerpts|document|context) (?:do|does) not (?:contain|mention|state|specify|provide|include|address)",
    r"cannot (?:be )?answer(?:ed)? (?:this )?(?:from|based on) the (?:provided )?(?:excerpts|document)",
    r"no (?:information|mention|details?) (?:is )?(?:available|provided|found) in the (?:provided )?(?:excerpts|document)",
]


def is_abstention(text: str) -> bool:
    """Detect whether the model declined to answer due to missing document evidence."""
    low = (text or "").strip().lower()
    if not low:
        return True
    return any(re.search(pat, low) for pat in ABSTENTION_PATTERNS)


@dataclass
class Citation:
    rank: int
    chunk_id: str
    pdf_page: int
    doc_page: str
    section_hint: str
    score: float
    bm25_score: float
    dense_score: float
    excerpt: str


@dataclass
class QAResponse:
    question: str
    answer: str
    abstained: bool
    mode: str
    model: str
    citations: List[Citation] = field(default_factory=list)
    retrieval_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    memory: Optional[MemorySnapshot] = None


def format_context(retrieved: List[RetrievedChunk]) -> str:
    """Build clearly labeled, page-tagged context excerpts for the local LLM."""
    blocks = []
    for r in retrieved:
        c = r.chunk
        label = f"Doc p.{c.doc_page}" if not c.doc_page.startswith("PDF-") else "Front/Back"
        blocks.append(
            f"[Source {r.rank} | PDF p.{c.pdf_page} | {label} | {c.section_hint}]\n{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


class LocalQAEngine:
    """On-device Retrieval-Augmented QA engine with exact page & passage provenance."""

    def __init__(
        self,
        pdf_path: Path | str,
        model: str = DEFAULT_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        cache_dir: Optional[Path | str] = None,
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.pdf_path = Path(pdf_path)
        self.model = model
        self.ollama_url = ollama_url
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        t0 = time.perf_counter()
        self.chunks: List[Chunk]
        self.total_pages: int
        self.chunks, self.total_pages = load_and_chunk_pdf(
            self.pdf_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.ingest_ms = (time.perf_counter() - t0) * 1000.0
        doc_hash = file_sha256(self.pdf_path)[:12]
        cache_key = f"{doc_hash}_cs{chunk_size}_ov{chunk_overlap}"
        default_cache = self.pdf_path.parent.parent / "cache"
        self.retriever = LocalRetriever(
            self.chunks,
            cache_dir=Path(cache_dir) if cache_dir else default_cache,
            cache_key=cache_key,
            embed_model_name=embed_model,
        )

    def answer(
        self,
        question: str,
        mode: str = "hybrid",
        top_k: int = 4,
        temperature: float = 0.0,
        num_predict: int = 280,
    ) -> QAResponse:
        t_start = time.perf_counter()

        t_ret = time.perf_counter()
        retrieved = self.retriever.search(question, mode=mode, top_k=top_k)
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        context_block = format_context(retrieved)
        t_llm = time.perf_counter()
        llm_out = generate_grounded_answer(
            question=question,
            context_block=context_block,
            model=self.model,
            base_url=self.ollama_url,
            temperature=temperature,
            num_predict=num_predict,
        )
        llm_ms = (time.perf_counter() - t_llm) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        text = llm_out["text"]
        citations = [
            Citation(
                rank=r.rank,
                chunk_id=r.chunk.chunk_id,
                pdf_page=r.chunk.pdf_page,
                doc_page=r.chunk.doc_page,
                section_hint=r.chunk.section_hint,
                score=round(r.score, 4),
                bm25_score=round(r.bm25_score, 3),
                dense_score=round(r.dense_score, 3),
                excerpt=r.chunk.text,
            )
            for r in retrieved
        ]

        return QAResponse(
            question=question,
            answer=text,
            abstained=is_abstention(text),
            mode=mode,
            model=self.model,
            citations=citations,
            retrieval_ms=round(retrieval_ms, 1),
            llm_ms=round(llm_ms, 1),
            total_ms=round(total_ms, 1),
            prompt_tokens=int(llm_out.get("prompt_eval_count", 0)),
            completion_tokens=int(llm_out.get("eval_count", 0)),
            memory=get_memory_snapshot(),
        )
