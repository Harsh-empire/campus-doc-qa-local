"""Quick setup verifier: checks Python packages, PDF corpus, RAM, and local Ollama."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.llm import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, check_ollama_health


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify local environment for campus-doc-qa-local.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    args = parser.parse_args()

    print("=== Environment Check ===")
    print(f"Python: {sys.version.split()[0]}")
    vm = psutil.virtual_memory()
    print(f"System RAM: {vm.total / (1024**3):.1f} GB total, {vm.available / (1024**3):.1f} GB available")

    pdf_path = ROOT / "data" / "NIST_AI_RMF_1.0.pdf"
    if pdf_path.exists():
        import fitz
        doc = fitz.open(pdf_path)
        print(f"[OK] Document: {pdf_path.name} ({len(doc)} pages)")
        doc.close()
    else:
        print(f"[MISSING] Document not found at {pdf_path}. Run: python scripts/download_doc.py")

    for mod in ["fitz", "rank_bm25", "sentence_transformers", "streamlit", "psutil", "matplotlib"]:
        try:
            __import__(mod)
            print(f"[OK] Package: {mod}")
        except ImportError:
            print(f"[MISSING] Package: {mod}")

    health = check_ollama_health(args.ollama_url)
    if health["ok"]:
        print(f"[OK] Ollama reachable at {health['url']}")
        print(f"     Installed models: {health['models'] or '(none)'}")
        if any(m == args.model or m.startswith(args.model + ":") for m in health["models"]):
            print(f"[OK] Required local model ready: {args.model}")
        else:
            print(f"[MISSING] Pull local model with: ollama pull {args.model}")
    else:
        print(f"[MISSING] Ollama unreachable at {health['url']}: {health['error']}")
        print("          Start Ollama with 'ollama serve' and run 'ollama pull llama3.2:3b'")


if __name__ == "__main__":
    main()
