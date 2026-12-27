"""Download the public NIST AI RMF 1.0 PDF (48 pages) and verify page count."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import fitz

PDF_URL = "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf"
TARGET = Path(__file__).resolve().parent.parent / "data" / "NIST_AI_RMF_1.0.pdf"


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET.exists():
        print(f"Downloading {PDF_URL} -> {TARGET} ...")
        req = urllib.request.Request(PDF_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            TARGET.write_bytes(resp.read())
    else:
        print(f"Already exists: {TARGET}")

    digest = hashlib.sha256(TARGET.read_bytes()).hexdigest()
    doc = fitz.open(TARGET)
    pages = len(doc)
    doc.close()
    print(f"Verified PDF: {TARGET.name} | {pages} pages | {TARGET.stat().st_size:,} bytes | SHA256={digest[:16]}...")
    if pages < 40:
        raise SystemExit(f"ERROR: Expected >= 40 pages, got {pages}")


if __name__ == "__main__":
    main()
