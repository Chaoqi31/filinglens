"""Visual retrieval lane: route table/figure questions to ColQwen page search.

Text RAG loses tabular structure — HTML-to-text flattening scrambles multi-column financial
tables, so questions that hinge on a *table* or *figure* retrieve poorly. ColQwen indexes the
rendered page image instead, preserving layout. `is_table_question` is the cheap router that
decides when the visual lane is worth using; `run_visual` performs the page retrieval. Generation
(a vision-LLM reading the retrieved page PNGs to answer) is a deliberate later addition — for now
this lane returns the retrieved page references so the ablation can score retrieval in isolation.
"""

from __future__ import annotations

from collections.abc import Callable

from filinglens.index.visual_store import Multivector, search_pages

# Cues that a question targets visual/tabular structure rather than free prose. Kept lowercase;
# matched as substrings so "segments"/"statements"/"figures" hit too.
_TABLE_CUES = (
    "table",
    "chart",
    "figure",
    "line item",
    "statement",
    "breakdown",
    "segment",
    "balance sheet",
    "income statement",
    "cash flow",
)


def is_table_question(question: str) -> bool:
    """Heuristic router: does the question hinge on a table/figure (so the visual lane runs)?"""
    q = question.lower()
    return any(cue in q for cue in _TABLE_CUES)


def run_visual(
    question: str,
    *,
    k: int = 5,
    tickers: list[str] | None = None,
    embed_query_fn: Callable[[str], Multivector],
) -> dict:
    """Embed the question with ColQwen and retrieve the top-k rendered pages.

    `embed_query_fn` returns the query's ColQwen multivector — injected by the caller because the
    embedder runs on Modal (the local process has no GPU). Returns the retrieved page payloads, a
    human-readable page-reference string as the placeholder "answer" (a vision-LLM answer step lands
    later), and the de-duplicated ranked accessions the eval scores against.
    """
    query_mv = embed_query_fn(question)
    pages = search_pages(query_mv, limit=k, tickers=tickers)

    ranked: list[str] = []
    seen: set[str] = set()
    for p in pages:
        accn = p["accession"]
        if accn not in seen:
            seen.add(accn)
            ranked.append(accn)

    refs = ", ".join(f"{p['ticker']} {p['accession']} p.{p['page']}" for p in pages)
    answer = f"Retrieved pages: {refs}" if refs else "No matching pages found."
    return {"pages": pages, "answer": answer, "ranked_accessions": ranked}
