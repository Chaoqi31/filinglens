"""HyDE (Hypothetical Document Embeddings) retrieval.

A question and its answering 10-K passage are phrased very differently (questions ask, filings
assert with numbers/boilerplate). HyDE bridges that gap: we have the LLM draft a hypothetical
filing passage that *would* answer the question, then embed THAT instead of the raw question, so
dense/sparse similarity matches the corpus's own phrasing. We keep it provider-agnostic via
filinglens.llm and embed only the hypothetical (simplest variant; raw-query merge omitted).
"""

from __future__ import annotations

from filinglens import llm
from filinglens.index import embed
from filinglens.index import qdrant_store as qs

HYDE_SYS = (
    "You are a financial analyst drafting an excerpt from a company's SEC 10-K filing. Write a "
    "short passage (2-4 sentences) that would directly answer the user's question, phrased the "
    "way a 10-K states it — concrete dollar figures, fiscal-year labels, and filing boilerplate. "
    "Invent plausible specifics; do not hedge, ask questions, or explain. Output only the passage."
)


def generate_hypothetical(question: str) -> str:
    """Draft a hypothetical 10-K passage that would answer the question (for embedding)."""
    return llm.complete(
        user=f"Question: {question}\n\nWrite the 10-K passage.",
        system=HYDE_SYS,
        max_tokens=200,
        think=False,
    )


def hyde_search(question: str, *, k: int = 6, tickers: list[str] | None = None) -> list[dict]:
    """Embed a hypothetical answer passage, then hybrid-retrieve the real top-k chunks."""
    doc = generate_hypothetical(question)
    return qs.hybrid_search(embed.embed_query(doc), limit=k, tickers=tickers)
