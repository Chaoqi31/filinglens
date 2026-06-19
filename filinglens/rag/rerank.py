"""Cross-encoder reranking with BGE-reranker-v2-m3.

Bi-encoder retrieval (BGE-M3) ranks a financial-statement line item (the chunk holding the
exact number) below prose that merely mentions the metric. A cross-encoder re-scores each
(query, chunk) pair jointly, surfacing the numeric chunk into the top-k. We retrieve a larger
candidate pool, then rerank down to k.
"""

from __future__ import annotations

from functools import lru_cache

MODEL_NAME = "BAAI/bge-reranker-v2-m3"


@lru_cache(maxsize=1)
def get_reranker():
    # sentence-transformers CrossEncoder is more robust than FlagReranker across
    # transformers versions (FlagReranker hits a slow-tokenizer prepare_for_model bug).
    import torch
    from sentence_transformers import CrossEncoder

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return CrossEncoder(MODEL_NAME, device=device, max_length=512)


def rerank(query: str, hits: list[dict], top_k: int) -> list[dict]:
    """Re-score (query, chunk) pairs with the cross-encoder; return top_k hits."""
    if not hits:
        return hits
    rr = get_reranker()
    scores = rr.predict([[query, h["text"]] for h in hits])
    order = sorted(range(len(hits)), key=lambda i: float(scores[i]), reverse=True)
    return [hits[i] for i in order[:top_k]]
