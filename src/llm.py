"""Local Ollama client (zero cloud or paid APIs)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST_URL") or (
    f"http://{os.environ['OLLAMA_HOST']}"
    if os.environ.get("OLLAMA_HOST") and not os.environ["OLLAMA_HOST"].startswith("http")
    else os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
)
DEFAULT_MODEL = os.environ.get("LOCAL_LLM_MODEL", "llama3.2:3b")

# Used in Run 0 (BM25) and Run 1 (Hybrid) — preserved for reproducibility of the over-refusal finding.
STRICT_SYSTEM_PROMPT = (
    "You are a careful, strictly grounded document assistant running locally on-device. "
    "Answer the user's question using ONLY facts explicitly stated in the provided excerpts. "
    "Rules:\n"
    "1. Cite the exact page tag(s) in brackets, e.g. [PDF p.26], for every factual claim.\n"
    "2. If the excerpts do NOT contain enough information to answer the question accurately, "
    "reply EXACTLY with: \"Not found in the provided document.\" — do NOT guess, infer outside "
    "facts, or use prior knowledge.\n"
    "3. Keep answers concise, accurate, and directly phrased from the excerpts. Include exact "
    "codes, names, numbers, or lists when present in the excerpts."
)

# Winning calibrated prompt (Run 2): removes recency-biased duplicate refusal line from user turn.
SYSTEM_PROMPT = (
    "You are an accurate, evidence-grounded document assistant running locally on-device.\n"
    "Read ALL numbered excerpts carefully before deciding your answer.\n"
    "1. Answer the question directly using facts stated in the excerpts, including exact names, "
    "codes (e.g., MANAGE 2.4), numbers, definitions, acronyms, and lists.\n"
    "2. Cite the page tag(s) in brackets, e.g. [PDF p.26], next to the facts you use.\n"
    "3. Combine details across multiple excerpts when the question asks for two items.\n"
    "4. Only if NONE of the excerpts contain information to answer the question, reply: "
    "\"Not found in the provided document.\" Never invent external facts or numbers."
)


def normalize_base_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url


def check_ollama_health(base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 5.0) -> Dict[str, Any]:
    """Check whether a local Ollama server is reachable and list pulled models."""
    endpoint = f"{normalize_base_url(base_url)}/api/tags"
    req = urllib.request.Request(endpoint, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            return {"ok": True, "url": normalize_base_url(base_url), "models": models, "error": None}
    except Exception as exc:
        return {"ok": False, "url": normalize_base_url(base_url), "models": [], "error": str(exc)}


def generate_grounded_answer(
    question: str,
    context_block: str,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    system_prompt: str = SYSTEM_PROMPT,
    temperature: float = 0.0,
    num_ctx: int = 4096,
    num_predict: int = 280,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """Send a local /api/chat request to Ollama and return text plus timing metadata."""
    endpoint = f"{normalize_base_url(base_url)}/api/chat"
    user_content = (
        f"EXCERPTS:\n{context_block}\n\n"
        f"QUESTION: {question}\n\n"
        "Answer concisely using the excerpts above and cite [PDF p.X]."
    )
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach local Ollama server at {normalize_base_url(base_url)}. "
            f"Run 'ollama serve' and ensure '{model}' is pulled."
        ) from exc

    message = data.get("message", {}) or {}
    content = (message.get("content") or "").strip()
    return {
        "text": content,
        "prompt_eval_count": data.get("prompt_eval_count", 0),
        "eval_count": data.get("eval_count", 0),
        "total_duration_ms": (data.get("total_duration", 0) or 0) / 1e6,
        "load_duration_ms": (data.get("load_duration", 0) or 0) / 1e6,
        "eval_duration_ms": (data.get("eval_duration", 0) or 0) / 1e6,
    }
