"""Run all 25 test questions through BM25 (baseline) and Hybrid RRF (improved).

Single controlled variable changed: retrieval method ('bm25' -> 'hybrid').
Everything else is held strictly constant: model, PDF, chunk_size, chunk_overlap,
top_k, prompt, temperature, and num_predict.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.llm import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, check_ollama_health
from src.qa_engine import LocalQAEngine


def score_answer(item: Dict[str, Any], answer_text: str, abstained: bool, cited_pages: List[int]) -> Dict[str, Any]:
    """Transparent automated preliminary scorer (all 50 outputs are also manually audited)."""
    low = (answer_text or "").lower()
    gold_pages = item.get("gold_pdf_pages", [])
    page_hit = bool(set(cited_pages) & set(gold_pages)) if gold_pages else None

    if not item["answerable"]:
        correct = abstained
        partial = False
        hallucinated = not abstained
        fact_recall = None
        label = "CORRECT_ABSTAIN" if abstained else "HALLUCINATED_ANSWER"
    else:
        groups = item.get("required_groups", [])
        hits = 0
        for g in groups:
            if any(term.lower() in low for term in g):
                hits += 1
        fact_recall = round(hits / len(groups), 3) if groups else 0.0
        if abstained:
            correct = False
            partial = False
            hallucinated = False
            label = "FALSE_ABSTAIN"
        elif fact_recall >= 0.65:
            correct = True
            partial = False
            hallucinated = False
            label = "CORRECT"
        elif fact_recall >= 0.30:
            correct = False
            partial = True
            hallucinated = False
            label = "PARTIAL"
        else:
            correct = False
            partial = False
            hallucinated = True
            label = "WRONG_OR_HALLUCINATED"

    return {
        "page_hit": page_hit,
        "fact_recall": fact_recall,
        "correct": correct,
        "partial": partial,
        "hallucinated": hallucinated,
        "auto_label": label,
    }


def summarize_run(mode: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    ans_rows = [r for r in rows if r["answerable"]]
    unans_rows = [r for r in rows if not r["answerable"]]
    easy_rows = [r for r in rows if r["category"] == "easy"]
    hard_rows = [r for r in rows if r["category"] == "hard"]

    correct_all = sum(1 for r in rows if r["correct"])
    partial_all = sum(1 for r in rows if r["partial"])
    halluc_all = sum(1 for r in rows if r["hallucinated"])
    unans_halluc = sum(1 for r in unans_rows if r["hallucinated"])
    false_abstain = sum(1 for r in ans_rows if r["abstained"])
    page_hits = sum(1 for r in ans_rows if r["page_hit"])

    def pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 1) if den else 0.0

    return {
        "mode": mode,
        "total_questions": total,
        "correct_count": correct_all,
        "partial_count": partial_all,
        "accuracy_strict_pct": pct(correct_all, total),
        "accuracy_with_half_partial_pct": round(100.0 * (correct_all + 0.5 * partial_all) / total, 1),
        "easy_correct": f"{sum(1 for r in easy_rows if r['correct'])}/{len(easy_rows)}",
        "hard_correct": f"{sum(1 for r in hard_rows if r['correct'])}/{len(hard_rows)}",
        "unanswerable_abstained": f"{sum(1 for r in unans_rows if r['abstained'])}/{len(unans_rows)}",
        "retrieval_page_hit_at_4_pct": pct(page_hits, len(ans_rows)),
        "false_abstention_count": false_abstain,
        "hallucination_count_total": halluc_all,
        "hallucination_rate_total_pct": pct(halluc_all, total),
        "hallucination_count_unanswerable": unans_halluc,
        "hallucination_rate_unanswerable_pct": pct(unans_halluc, len(unans_rows)),
        "avg_retrieval_ms": round(sum(r["retrieval_ms"] for r in rows) / total, 1),
        "avg_llm_ms": round(sum(r["llm_ms"] for r in rows) / total, 1),
        "avg_total_s": round(sum(r["total_ms"] for r in rows) / total / 1000.0, 2),
        "median_total_s": round(sorted(r["total_ms"] for r in rows)[total // 2] / 1000.0, 2),
        "avg_python_ram_mb": round(sum(r["python_ram_mb"] for r in rows) / total, 1),
        "avg_ollama_ram_mb": round(sum(r["ollama_ram_mb"] for r in rows) / total, 1),
        "avg_total_ram_mb": round(sum(r["total_ram_mb"] for r in rows) / total, 1),
        "peak_total_ram_mb": round(max(r["total_ram_mb"] for r in rows), 1),
        "peak_gpu_vram_mb": round(max((r["gpu_vram_used_mb"] or 0.0) for r in rows), 1),
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fields = [
        "id", "category", "answerable", "question", "gold_pdf_pages", "retrieved_pdf_pages",
        "page_hit", "abstained", "fact_recall", "correct", "partial", "hallucinated",
        "auto_label", "expected_answer", "model_answer", "retrieval_ms", "llm_ms", "total_ms",
        "prompt_tokens", "completion_tokens", "python_ram_mb", "ollama_ram_mb",
        "total_ram_mb", "gpu_vram_used_mb",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            out = {k: r.get(k) for k in fields}
            out["gold_pdf_pages"] = ",".join(str(p) for p in r.get("gold_pdf_pages", []))
            out["retrieved_pdf_pages"] = ",".join(str(p) for p in r.get("retrieved_pdf_pages", []))
            writer.writerow(out)


def run_mode(
    engine: LocalQAEngine,
    questions: List[Dict[str, Any]],
    mode: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    print(f"\n=== Running mode='{mode}' (top_k={top_k}, model={engine.model}) ===")
    if mode in {"hybrid", "dense"}:
        t0 = time.perf_counter()
        engine.retriever.warm_dense()
        print(f"Dense index ready in {time.perf_counter() - t0:.2f}s")

    # Warm-up ping on Ollama so Q01 does not skew model cold-load time
    _ = engine.answer(
        "What is the publication identifier?",
        mode=mode,
        top_k=1,
        num_predict=24,
    )
    print("Model warm-up complete.")

    rows: List[Dict[str, Any]] = []
    for i, item in enumerate(questions, start=1):
        resp = engine.answer(item["question"], mode=mode, top_k=top_k)
        cited_pages = [c.pdf_page for c in resp.citations]
        sc = score_answer(item, resp.answer, resp.abstained, cited_pages)
        row = {
            "id": item["id"],
            "category": item["category"],
            "answerable": item["answerable"],
            "question": item["question"],
            "gold_pdf_pages": item["gold_pdf_pages"],
            "retrieved_pdf_pages": cited_pages,
            "citations": [
                {
                    "rank": c.rank,
                    "chunk_id": c.chunk_id,
                    "pdf_page": c.pdf_page,
                    "doc_page": c.doc_page,
                    "score": c.score,
                    "bm25_score": c.bm25_score,
                    "dense_score": c.dense_score,
                }
                for c in resp.citations
            ],
            "abstained": resp.abstained,
            "expected_answer": item["expected_answer"],
            "model_answer": resp.answer,
            "retrieval_ms": resp.retrieval_ms,
            "llm_ms": resp.llm_ms,
            "total_ms": resp.total_ms,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "python_ram_mb": resp.memory.python_rss_mb if resp.memory else 0.0,
            "ollama_ram_mb": resp.memory.ollama_rss_mb if resp.memory else 0.0,
            "total_ram_mb": resp.memory.total_rss_mb if resp.memory else 0.0,
            "gpu_vram_used_mb": resp.memory.gpu_vram_used_mb if resp.memory else None,
            **sc,
        }
        rows.append(row)
        print(
            f"  [{i:02d}/{len(questions)}] {item['id']} ({item['category']:12s}) | "
            f"{sc['auto_label']:21s} | pHit={str(sc['page_hit']):5s} | "
            f"{resp.total_ms/1000:.2f}s | RAM={row['total_ram_mb']:.0f}MB"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", default=str(ROOT / "data" / "NIST_AI_RMF_1.0.pdf"))
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions_25.json"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--modes", nargs="+", default=["bm25", "hybrid"])
    args = parser.parse_args()

    health = check_ollama_health(args.ollama_url)
    if not health["ok"]:
        raise SystemExit(f"Ollama unreachable at {args.ollama_url}: {health['error']}")

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    engine = LocalQAEngine(
        pdf_path=args.pdf,
        model=args.model,
        ollama_url=args.ollama_url,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(f"Loaded {engine.total_pages} pages -> {len(engine.chunks)} chunks in {engine.ingest_ms:.1f}ms")

    eval_dir = ROOT / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summaries: Dict[str, Any] = {}
    raw_all: Dict[str, Any] = {}

    for mode in args.modes:
        rows = run_mode(engine, questions, mode=mode, top_k=args.top_k)
        raw_all[mode] = rows
        summaries[mode] = summarize_run(mode, rows)
        out_name = "results_baseline.csv" if mode == "bm25" else f"results_{mode}.csv"
        write_csv(eval_dir / out_name, rows)

    payload = {
        "meta": {
            "document": Path(args.pdf).name,
            "total_pages": engine.total_pages,
            "total_chunks": len(engine.chunks),
            "model": args.model,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "top_k": args.top_k,
            "embed_model": "sentence-transformers/all-MiniLM-L6-v2",
            "controlled_variable": "retrieval_method (bm25 -> hybrid BM25+Dense RRF k=60)",
            "temperature": 0.0,
        },
        "summaries": summaries,
    }
    (eval_dir / "eval_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (eval_dir / "eval_raw.json").write_text(json.dumps(raw_all, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
