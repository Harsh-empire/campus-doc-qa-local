"""Streamlit UI for On-Device Grounded Document QA (100% local, zero cloud APIs)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.llm import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, check_ollama_health
from src.qa_engine import LocalQAEngine

ROOT = Path(__file__).resolve().parent
DEFAULT_PDF = ROOT / "data" / "NIST_AI_RMF_1.0.pdf"
EVAL_SUMMARY = ROOT / "eval" / "eval_summary.json"

st.set_page_config(
    page_title="On-Device Campus Doc QA · Local AI",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; max-width: 1120px; }
    .privacy-pill {
        display: inline-block; padding: 0.25rem 0.7rem; border-radius: 999px;
        background: #0f2e22; color: #5eead4; border: 1px solid #14b8a6;
        font-size: 0.8rem; font-weight: 600; margin-bottom: 0.6rem;
    }
    .answer-box {
        padding: 1.1rem 1.25rem; border-radius: 10px;
        border-left: 4px solid #0ea5e9; background: rgba(14,165,233,0.07);
        margin: 0.7rem 0 1rem 0; font-size: 1.02rem; line-height: 1.55;
    }
    .abstain-box {
        padding: 1.0rem 1.25rem; border-radius: 10px;
        border-left: 4px solid #f59e0b; background: rgba(245,158,11,0.10);
        margin: 0.7rem 0 1rem 0; font-size: 1.0rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Indexing PDF locally...")
def load_engine(pdf_path_str: str, model: str, ollama_url: str, chunk_size: int, chunk_overlap: int) -> LocalQAEngine:
    return LocalQAEngine(
        pdf_path=pdf_path_str,
        model=model,
        ollama_url=ollama_url,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


st.markdown('<span class="privacy-pill">100% On-Device · Zero Cloud Calls · Zero Paid APIs</span>', unsafe_allow_html=True)
st.title("Local Grounded Document QA Assistant")
st.caption(
    "Runs an open-source <4B LLM locally via Ollama with page-exact source citations. "
    "Built for universities and enterprises that cannot send private records to third-party clouds."
)

with st.sidebar:
    st.header("Configuration")
    ollama_url = st.text_input("Local Ollama URL", value=DEFAULT_OLLAMA_URL)
    model_name = st.text_input("Local Model (<4B params)", value=DEFAULT_MODEL)
    health = check_ollama_health(ollama_url)
    if health["ok"]:
        st.success(f"Ollama online · {len(health['models'])} local model(s)")
    else:
        st.error("Ollama offline. Start with `ollama serve`.")

    mode = st.selectbox(
        "Retrieval Method",
        options=["hybrid", "bm25", "dense"],
        index=0,
        help="hybrid = BM25 + all-MiniLM-L6-v2 fused via Reciprocal Rank Fusion (k=60)",
    )
    top_k = st.slider("Passages Retrieved (top-k)", min_value=2, max_value=8, value=4)
    chunk_size = st.select_slider("Chunk Size (chars)", options=[400, 600, 800, 1000], value=800)

    st.divider()
    uploaded = st.file_uploader("Upload your own PDF (optional)", type=["pdf"])
    active_pdf_path = str(DEFAULT_PDF)
    active_label = "NIST AI RMF 1.0 (48 pages)"
    if uploaded is not None:
        tmp = Path(tempfile.gettempdir()) / f"local_qa_{uploaded.name}"
        tmp.write_bytes(uploaded.read())
        active_pdf_path = str(tmp)
        active_label = uploaded.name

    st.info(f"Active PDF: **{active_label}**")

tab_qa, tab_bench = st.tabs(["Ask Document", "Benchmark Results (Before vs After)"])

with tab_qa:
    if not Path(active_pdf_path).exists():
        st.error(f"PDF not found at `{active_pdf_path}`. Run `python scripts/download_doc.py`.")
        st.stop()

    engine = load_engine(active_pdf_path, model_name, ollama_url, chunk_size, 120)
    st.caption(f"Indexed **{engine.total_pages} pages** into **{len(engine.chunks)} overlapping chunks** in {engine.ingest_ms:.0f} ms.")

    sample_cols = st.columns(4)
    samples = [
        ("Easy: Core Functions", "Which four high-level functions make up the AI RMF Core?"),
        ("Hard: Tradeoff", "What technical tradeoff can occur when privacy-enhancing methods are applied in situations with limited or sparse data?"),
        ("Hard: Subcategory", "Which exact subcategory in the MANAGE table covers overriding, disengaging, or shutting down a deployed AI model whose behavior is inconsistent with its intended use?"),
        ("Unanswerable Test", "What is the maximum financial penalty under the EU AI Act for prohibited AI practices?"),
    ]
    for col, (btn_label, q_text) in zip(sample_cols, samples):
        if col.button(btn_label, use_container_width=True):
            st.session_state["question_input"] = q_text

    question = st.text_input(
        "Ask a question about the document",
        key="question_input",
        placeholder="e.g., What are the three major categories of AI bias identified by NIST?",
    )

    if st.button("Ask On-Device", type="primary", disabled=not question.strip()):
        with st.spinner(f"Retrieving ({mode}) and generating locally with {model_name}..."):
            try:
                resp = engine.answer(question.strip(), mode=mode, top_k=top_k)
            except Exception as exc:
                st.error(str(exc))
                st.stop()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Retrieval", f"{resp.retrieval_ms:.0f} ms")
        c2.metric("LLM Time", f"{resp.llm_ms/1000:.2f} s")
        c3.metric("Total Time", f"{resp.total_ms/1000:.2f} s")
        c4.metric("RAM (Py+Ollama)", f"{resp.memory.total_rss_mb:.0f} MB" if resp.memory else "n/a")

        if resp.abstained:
            st.markdown(
                f'<div class="abstain-box"><strong>Abstained (Insufficient Document Evidence)</strong><br>{resp.answer}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="answer-box"><strong>Answer</strong><br>{resp.answer}</div>',
                unsafe_allow_html=True,
            )

        st.subheader("Source Passages Used")
        for cite in resp.citations:
            doc_str = f"Doc p.{cite.doc_page}" if not cite.doc_page.startswith("PDF-") else "Front/Back"
            header = f"Source {cite.rank} · PDF p.{cite.pdf_page} ({doc_str}) · {cite.section_hint} · score={cite.score:.4f}"
            with st.expander(header, expanded=(cite.rank <= 2)):
                st.write(cite.excerpt)
                st.caption(
                    f"chunk_id=`{cite.chunk_id}` | BM25={cite.bm25_score:.2f} | Dense cosine={cite.dense_score:.3f}"
                )

with tab_bench:
    if EVAL_SUMMARY.exists():
        data = json.loads(EVAL_SUMMARY.read_text(encoding="utf-8"))
        st.subheader("Single-Variable Ablation: BM25 vs Hybrid (BM25 + Dense RRF)")
        meta = data["meta"]
        st.caption(
            f"Document: **{meta['document']}** ({meta['total_pages']} pages, {meta['total_chunks']} chunks) · "
            f"Model: **{meta['model']}** · chunk_size={meta['chunk_size']} · top_k={meta['top_k']} · "
            f"Controlled change: **{meta['controlled_variable']}**"
        )
        rows = list(data["summaries"].values())
        cal_path = ROOT / "eval" / "eval_calibrated.json"
        if cal_path.exists():
            cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
            rows.append(cal_data["summary"])
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.success(
            "Manual-audited accuracy across 25 questions: "
            "BM25 Strict = **68.0% (17/25)** → Hybrid Strict = **64.0% (16/25, Page Recall 100%)** → "
            "Hybrid Calibrated Prompt = **88.0% (22/25, 5/5 unanswerable refused, 1/25 conflation)**."
        )

        csv_imp = ROOT / "eval" / "results_hybrid_calibrated.csv"
        if not csv_imp.exists():
            csv_imp = ROOT / "eval" / "results_hybrid.csv"
        if csv_imp.exists():
            st.subheader(f"Detailed 25-Question Log ({csv_imp.name})")
            df = pd.read_csv(csv_imp)
            st.dataframe(
                df[["id", "category", "question", "gold_pdf_pages", "retrieved_pdf_pages", "auto_label", "total_ms", "model_answer"]],
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("Run `python scripts/run_benchmark.py` to populate benchmark results.")
