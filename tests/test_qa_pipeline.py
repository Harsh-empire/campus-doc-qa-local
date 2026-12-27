"""Unit tests for ingestion, page citation mapping, hybrid retrieval, and abstention."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingest import Chunk, chunk_page_text, clean_pdf_text, detect_doc_page_label, load_and_chunk_pdf
from src.qa_engine import is_abstention
from src.retriever import LocalRetriever, reciprocal_rank_fusion, tokenize

PDF_PATH = ROOT / "data" / "NIST_AI_RMF_1.0.pdf"


def test_clean_pdf_text_rejoins_hyphenation():
    raw = "NIST AI 100-1\nAI RMF 1.0\nThe envi-\nronment is safe.\nPage 14"
    cleaned = clean_pdf_text(raw)
    assert "environment is safe." in cleaned
    assert "Page 14" not in cleaned
    assert "NIST AI 100-1" not in cleaned


def test_detect_doc_page_label():
    assert detect_doc_page_label("Some body\nPage 21\n", 26) == "21"
    assert detect_doc_page_label("Table\nii\n", 5) == "ii"
    assert detect_doc_page_label("Cover Title", 1) == "PDF-1"


def test_chunk_page_text_overlap_and_bounds():
    text = " ".join([f"Sentence {i} discusses trustworthy AI measurement." for i in range(60)])
    chunks = chunk_page_text(text, chunk_size=300, chunk_overlap=60)
    assert len(chunks) >= 4
    assert all(len(c) <= 320 for c in chunks)
    # Overlap preserves context across consecutive chunks
    assert any(tok in chunks[1] for tok in chunks[0].split()[-5:])


def test_tokenize_preserves_subcategory_codes():
    toks = tokenize("What does MANAGE 2.4 require for deactivation?")
    assert "manage" in toks
    assert "2.4" in toks


def test_rrf_boosts_consensus_item():
    fused = reciprocal_rank_fusion([[3, 1, 2], [2, 3, 0]], k=60)
    assert fused[3] > fused[1]
    assert fused[2] > fused[0]


def test_is_abstention():
    assert is_abstention("Not found in the provided document.") is True
    assert is_abstention("The provided excerpts do not mention the EU AI Act.") is True
    assert is_abstention("GOVERN, MAP, MEASURE, and MANAGE [PDF p.25].") is False
    assert is_abstention("") is True


def test_load_real_pdf_and_bm25_search():
    assert PDF_PATH.exists(), "NIST_AI_RMF_1.0.pdf must exist"
    chunks, pages = load_and_chunk_pdf(PDF_PATH, chunk_size=800, chunk_overlap=120)
    assert pages == 48
    assert len(chunks) >= 100
    retriever = LocalRetriever(chunks)
    hits = retriever.search("MANAGE 2.4 deactivate disengage", mode="bm25", top_k=4)
    assert len(hits) == 4
    assert any(h.chunk.pdf_page == 37 for h in hits)
