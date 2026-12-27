"""Lexical (BM25), Dense (all-MiniLM-L6-v2), and Hybrid RRF retrieval."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import Chunk

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
    "for", "from", "how", "in", "into", "is", "it", "its", "of", "on", "or",
    "that", "the", "their", "there", "these", "this", "to", "was", "were",
    "what", "when", "where", "which", "who", "whom", "why", "will", "with",
}


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer preserving dotted codes like 2.4 or 1.7."""
    raw = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [tok for tok in raw if tok not in STOPWORDS and len(tok) > 1 or tok.isdigit()]


@dataclass
class RetrievedChunk:
    """A chunk paired with transparent retrieval scores."""

    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rank: int = 0


def reciprocal_rank_fusion(
    ranked_lists: List[List[int]],
    k: int = 60,
    weights: Optional[List[float]] = None,
) -> Dict[int, float]:
    """Combine multiple ranked doc-index lists with weighted Reciprocal Rank Fusion."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    fused: Dict[int, float] = {}
    for w, rlist in zip(weights, ranked_lists):
        for rank_idx, doc_idx in enumerate(rlist, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + w / (k + rank_idx)
    return fused


class LocalRetriever:
    """Supports 'bm25', 'dense', and 'hybrid' (BM25 + dense RRF) retrieval locally."""

    def __init__(
        self,
        chunks: List[Chunk],
        cache_dir: Optional[Path] = None,
        cache_key: Optional[str] = None,
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        rrf_k: int = 60,
    ) -> None:
        self.chunks = chunks
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_key = cache_key
        self.embed_model_name = embed_model_name
        self.rrf_k = rrf_k

        self._tokenized = [tokenize(f"{c.section_hint} {c.text}") for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized)

        self._embedder = None
        self._embeddings: Optional[np.ndarray] = None

    def _ensure_dense_index(self) -> None:
        if self._embeddings is not None:
            return
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import SentenceTransformer

        if self.cache_dir and self.cache_key:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            safe_model = self.embed_model_name.replace("/", "__")
            emb_path = self.cache_dir / f"emb_{self.cache_key}_{safe_model}.npy"
            if emb_path.exists():
                loaded = np.load(emb_path)
                if loaded.shape[0] == len(self.chunks):
                    self._embeddings = loaded
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embed_model_name, device="cpu")
        if self._embeddings is None:
            texts = [f"{c.section_hint}\n{c.text}" for c in self.chunks]
            emb = self._embedder.encode(
                texts,
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self._embeddings = np.asarray(emb, dtype=np.float32)
            if self.cache_dir and self.cache_key:
                safe_model = self.embed_model_name.replace("/", "__")
                np.save(self.cache_dir / f"emb_{self.cache_key}_{safe_model}.npy", self._embeddings)

    def warm_dense(self) -> None:
        """Pre-load embedding model and compute/load document vector cache."""
        self._ensure_dense_index()

    def search(self, query: str, mode: str = "hybrid", top_k: int = 4) -> List[RetrievedChunk]:
        """Return top_k ranked chunks using 'bm25', 'dense', or 'hybrid' RRF."""
        mode = mode.lower().strip()
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"Unsupported retrieval mode: {mode}. Use 'bm25', 'dense', or 'hybrid'.")

        q_tokens = tokenize(query)
        bm25_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        bm25_order = np.argsort(-bm25_scores).tolist()

        if mode == "bm25":
            results: List[RetrievedChunk] = []
            for rank_i, idx in enumerate(bm25_order[:top_k], start=1):
                results.append(
                    RetrievedChunk(
                        chunk=self.chunks[idx],
                        score=float(bm25_scores[idx]),
                        bm25_score=float(bm25_scores[idx]),
                        dense_score=0.0,
                        rank=rank_i,
                    )
                )
            return results

        self._ensure_dense_index()
        assert self._embedder is not None and self._embeddings is not None
        q_vec = self._embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
        dense_scores = (self._embeddings @ np.asarray(q_vec[0], dtype=np.float32)).astype(np.float32)
        dense_order = np.argsort(-dense_scores).tolist()

        if mode == "dense":
            results = []
            for rank_i, idx in enumerate(dense_order[:top_k], start=1):
                results.append(
                    RetrievedChunk(
                        chunk=self.chunks[idx],
                        score=float(dense_scores[idx]),
                        bm25_score=float(bm25_scores[idx]),
                        dense_score=float(dense_scores[idx]),
                        rank=rank_i,
                    )
                )
            return results

        # Hybrid RRF (BM25 + Dense Semantic)
        pool = min(len(self.chunks), max(top_k * 5, 20))
        fused = reciprocal_rank_fusion(
            [bm25_order[:pool], dense_order[:pool]],
            k=self.rrf_k,
            weights=[1.0, 1.0],
        )
        top_indices = sorted(fused.keys(), key=lambda i: (-fused[i], -dense_scores[i], -bm25_scores[i]))[:top_k]
        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                score=float(fused[idx]),
                bm25_score=float(bm25_scores[idx]),
                dense_score=float(dense_scores[idx]),
                rank=rank_i,
            )
            for rank_i, idx in enumerate(top_indices, start=1)
        ]
