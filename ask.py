"""Simple CLI for asking grounded questions against the local PDF corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.llm import DEFAULT_MODEL, DEFAULT_OLLAMA_URL
from src.qa_engine import LocalQAEngine

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question with exact page & passage citations (100% local).")
    parser.add_argument("question", help="Question to ask about the PDF")
    parser.add_argument("--pdf", default=str(ROOT / "data" / "NIST_AI_RMF_1.0.pdf"), help="Path to PDF")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid", help="Retrieval mode")
    parser.add_argument("--top-k", type=int, default=4, help="Number of passages to retrieve")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local Ollama model (<4B params)")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Local Ollama base URL")
    args = parser.parse_args()

    engine = LocalQAEngine(pdf_path=args.pdf, model=args.model, ollama_url=args.ollama_url)
    resp = engine.answer(args.question, mode=args.mode, top_k=args.top_k)

    print("\n" + "=" * 72)
    print(f"ANSWER ({resp.mode.upper()} | {resp.model} | abstained={resp.abstained})")
    print("=" * 72)
    print(resp.answer)
    print("\nSOURCES:")
    for c in resp.citations:
        doc_tag = f"Doc p.{c.doc_page}" if not c.doc_page.startswith("PDF-") else "Front/Back"
        preview = c.excerpt[:260].replace("\n", " ") + ("..." if len(c.excerpt) > 260 else "")
        print(f"  [{c.rank}] PDF p.{c.pdf_page} ({doc_tag}) | {c.section_hint} | score={c.score}")
        print(f"      \"{preview}\"")
    mem_str = f"{resp.memory.total_rss_mb:.0f} MB RSS" if resp.memory else "n/a"
    print(
        f"\nTELEMETRY: retrieval={resp.retrieval_ms:.0f} ms | llm={resp.llm_ms:.0f} ms | "
        f"total={resp.total_ms/1000:.2f} s | ram={mem_str}"
    )


if __name__ == "__main__":
    main()
