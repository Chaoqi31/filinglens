"""RAG pipeline: embed query -> retrieve (variant) -> generate grounded answer.

`variant` selects the retrieval strategy so the ablation can compare configurations against the
exact same questions and corpus. Returns the answer plus the ranked filing accessions, which the
eval scores against XBRL gold filings.
"""

from __future__ import annotations

from filinglens.index import embed
from filinglens.index import qdrant_store as qs
from filinglens.rag import generate

RETRIEVERS = {
    "dense": qs.dense_search,     # baseline: dense vectors only
    "hybrid": qs.hybrid_search,   # dense + sparse fused with RRF
}


def run_query(question: str, *, variant: str = "hybrid", k: int = 6, think: bool = False) -> dict:
    """Retrieve top-k with the chosen variant and generate a grounded answer."""
    if variant not in RETRIEVERS:
        raise ValueError(f"unknown retrieval variant: {variant}")
    query_emb = embed.embed_query(question)
    hits = RETRIEVERS[variant](query_emb, limit=k)

    ranked: list[str] = []
    seen: set[str] = set()
    for h in hits:
        accn = h["accession"]
        if accn not in seen:
            seen.add(accn)
            ranked.append(accn)

    ans = generate.answer(question, hits, think=think)
    return {"hits": hits, "answer": ans, "ranked_accessions": ranked}
