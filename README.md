# campus-doc-qa-local — 100% On-Device Grounded Document QA

> **Built for Reducate.ai | Planto.ai — Data Science Intern Assignment (Assignment 1)**  
> **Author:** Harsh Kumar · B.Tech CSE (AI & ML), Presidency University, Bangalore  
> **Privacy Guarantee:** Zero cloud models, zero paid API keys, zero external inference calls. Runs offline on a standard laptop.

---

## What It Does
A local Retrieval-Augmented Generation (RAG) question-answering assistant over a **48-page public technical document** — **NIST AI 100-1: Artificial Intelligence Risk Management Framework (AI RMF 1.0)** (Jan 2023, public domain, DOI `10.6028/NIST.AI.100-1`).

- **Open-source `<4B` local model:** `llama3.2:3b` (Meta Llama 3.2 3B Instruct, **3.2B parameters**, `Q4_K_M` GGUF, ~2.0 GB) served locally via **Ollama**.
- **Exact provenance on every answer:** Displays both **PDF page number** and **printed document page**, section/table hint, retrieval scores (`BM25` + `Dense cosine` + `RRF`), and the **verbatim source passage**.
- **Strict abstention:** Explicitly instructed to reply `"Not found in the provided document."` instead of guessing when evidence is absent.
- **Pluggable PDFs:** Upload any PDF (university syllabus, policy manual, compliance SOP) directly inside the Streamlit UI.
- **Two retrieval modes for controlled ablation:** Lexical **`bm25`** (baseline) vs. **`hybrid`** (`BM25 + sentence-transformers/all-MiniLM-L6-v2` fused via Reciprocal Rank Fusion, `k=60`).

---

## Architecture

```
PDF (48 pages)
  └─ PyMuPDF (fitz) page-by-page extraction + hyphen cleanup + printed page detection
       └─ Word-boundary overlapping chunks (chunk_size=800 chars, overlap=120 chars)
            ├─ Lexical Index: BM25Okapi (dotted codes like "MANAGE 2.4" preserved)
            └─ Semantic Index: all-MiniLM-L6-v2 (384-dim, CPU, cached to cache/*.npy)
                 └─ Hybrid Fusion: Reciprocal Rank Fusion (k=60) -> top-4 passages
                      └─ Strict Grounded Prompt -> Local Ollama (llama3.2:3b, temp=0.0)
                           └─ Answer + [PDF p.X] citations + Exact Passages + RAM/Latency Telemetry
```

---

## Run Locally in Under 10 Minutes

### Prerequisites
- Python **3.10+**
- [Ollama](https://ollama.com/download) installed locally
- ~3 GB free disk space (2.0 GB for `llama3.2:3b` + ~90 MB for `all-MiniLM-L6-v2` + ~2 MB PDF)

### Step 1 — Clone & Install Dependencies (~2 min)
```bash
git clone https://github.com/Harsh-empire/campus-doc-qa-local.git
cd campus-doc-qa-local
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2 — Pull the Local `<4B` Model (~2–4 min)
```bash
ollama serve          # keep running in Terminal 1 (or use the Ollama tray app)
ollama pull llama3.2:3b
```
*(Optional: set `OLLAMA_MODELS=/path/to/models` to store weights on a secondary drive.)*

### Step 3 — Verify Setup & Run Tests (<30 sec)
```bash
python scripts/download_doc.py    # already included in data/, verifies 48 pages + SHA-256
python scripts/check_setup.py
pytest -v
```

### Step 4 — Launch the Interactive Web App
```bash
streamlit run app.py
```
Open `http://localhost:8501`. Try the 4 sample buttons (Easy, Hard Tradeoff, Hard Subcategory, Unanswerable Trap) — or upload your own PDF!

### CLI Usage (Optional)
```bash
python ask.py "Which four high-level functions make up the AI RMF Core?" --mode hybrid
python ask.py "What is the maximum penalty under the EU AI Act?" --mode hybrid
```

---

## Reproduce the 25-Question Evaluation & Single-Variable Ablation

```bash
python scripts/run_benchmark.py --modes bm25 hybrid
```
This runs all 25 original test questions (`eval/questions_25.json`: 10 Easy, 10 Hard, 5 Unanswerable) under **identical settings** (`llama3.2:3b`, `chunk_size=800`, `overlap=120`, `top_k=4`, `temperature=0.0`), changing **only** retrieval method (`bm25` → `hybrid`).

Outputs are written to `eval/`:
- `results_baseline.csv` — all 25 BM25 outputs, citations, latency, RAM, and scores
- `results_hybrid.csv` — all 25 Hybrid RRF outputs, citations, latency, RAM, and scores
- `eval_summary.json` & `eval_raw.json`

<!-- BENCHMARK_SUMMARY_START -->
### Measured Local Results — 25 Questions (`llama3.2:3b`, 48-page NIST AI RMF 1.0)

| Run (1 variable changed per step) | Manual-Audited Accuracy | Page Recall@4 | Unanswerable Abstained | Hallucinations | Avg Latency | Avg RAM (Py+Ollama RSS) | Peak GPU VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Run 0:** `BM25` + Strict prompt *(baseline)* | 17/25 (**68.0%**) | 19/20 (95.0%) | **5/5** | **0/25 (0.0%)** | **1.28 s** | **93.5 MB** | 3,213 MB |
| **Run 1:** `Hybrid RRF` + Strict prompt *(retrieval only)* | 16/25 (**64.0%**) | **20/20 (100.0%)** | **5/5** | **0/25 (0.0%)** | 1.77 s | 514.9 MB | 2,989 MB |
| **Run 2:** `Hybrid RRF` + Calibrated prompt *(prompt fix)* | **22/25 (88.0%)** | **20/20 (100.0%)** | **5/5** | 1/25 (4.0%) | 2.18 s | 366.4 MB | 2,991 MB |

> *Why Run 2 exists:* Run 1 pushed Page Recall@4 to **100%** (fixing `E05`), yet had 9 false abstentions. A chunk diagnostic showed **8/9 already contained the exact answer** — proving the bottleneck was 3.2B over-refusal from repeating the refusal sentence at the end of the user turn. Removing that duplicate cut false abstentions **9 → 1** and lifted manual-audited accuracy **64% → 88%** while keeping **5/5 unanswerable refusal**.  
> *(Note: Ollama offloaded weights onto the RTX 3050 4GB GPU VRAM; CPU-only laptops will hold ~2.4–2.8 GB in system RAM.)*  
> Automated scorer logs (prior to manual audit of `E01` dotted DOI and `H03` regex trip) are preserved transparently in `eval/eval_summary.json` and `eval/eval_calibrated.json`.
<!-- BENCHMARK_SUMMARY_END -->

---

## Repository Structure

```
campus-doc-qa-local/
├── app.py                        # Streamlit web UI (QA + Benchmark tab)
├── ask.py                        # Minimal CLI interface
├── requirements.txt
├── data/
│   └── NIST_AI_RMF_1.0.pdf       # 48-page public domain NIST AI 100-1 corpus
├── src/
│   ├── ingest.py                 # PDF extraction, hyphen cleanup, page mapping, chunking
│   ├── retriever.py              # BM25, Dense MiniLM, and Hybrid RRF (k=60)
│   ├── llm.py                    # Zero-dependency local Ollama HTTP client
│   ├── qa_engine.py              # End-to-end QA pipeline & abstention detector
│   └── metrics.py                # Python + Ollama RSS RAM & GPU VRAM telemetry
├── scripts/
│   ├── download_doc.py           # Downloads & SHA-256 verifies NIST AI RMF 1.0
│   ├── check_setup.py            # Environment & local model verifier
│   ├── run_benchmark.py          # 25Q x 2 controlled ablation runner
│   ├── build_eval_report.py      # Generates Excel/CSV/charts from real JSON outputs
│   └── build_university_sheet.py # Generates Part C university scoring deliverables
├── eval/
│   ├── questions_25.json         # 10 easy, 10 hard, 5 unanswerable verified questions
│   ├── results_baseline.csv
│   ├── results_hybrid.csv
│   ├── eval_summary.json
│   └── eval_raw.json
└── tests/
    └── test_qa_pipeline.py       # 7 unit tests (chunking, citations, RRF, abstention)
```

---

## Why This Matters for Reducate.ai & Planto.ai
- **Data privacy by construction:** Sensitive student records, faculty docs, and enterprise SOPs never leave the laptop or campus LAN.
- **Zero per-query API cost:** After a one-time 2 GB model pull, running 10,000 student queries costs ₹0 in cloud tokens.
- **Offline resilience:** Works in campus labs and Tier-2/3 regions even when internet drops.
- **Verifiable citations + refusal:** Directly addresses trust barriers faced by Vice Chancellors (**Coding Pro**) and CTOs/CIOs (**Planto OS / Vani**).

## License
MIT License — Copyright (c) 2026 Harsh Kumar.  
The included PDF (`NIST AI 100-1`) is a public-domain U.S. government publication (`https://doi.org/10.6028/NIST.AI.100-1`).
