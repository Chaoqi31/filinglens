"""RAG pipeline: embed query -> retrieve (variant) -> generate grounded answer.

`variant` selects the retrieval strategy so the ablation can compare configurations against the
exact same questions and corpus. Returns the answer plus the ranked filing accessions, which the
eval scores against XBRL gold filings.
"""

from __future__ import annotations

from functools import lru_cache

from filinglens.index import embed
from filinglens.index import qdrant_store as qs
from filinglens.rag import generate

RERANK_POOL = 80  # candidates pulled before cross-encoder reranking (cheap once company-filtered)
_SUFFIXES = (
    " incorporated", " inc.", " inc", " corporation", " corp.", " company", " co.",
    " plc", " group", " holdings", " international", " & co.", ", inc.",
)


@lru_cache(maxsize=1)
def _name_index() -> list[tuple[str, str]]:
    """(normalized company name, ticker), longest name first for greedy matching."""
    from filinglens.ingest.universe import load_resolved_universe

    out: list[tuple[str, str]] = []
    for c in load_resolved_universe():
        nm = c["name"].lower()
        for suf in _SUFFIXES:
            nm = nm.replace(suf, "")
        nm = nm.strip(" .,&")
        if nm:
            out.append((nm, c["ticker"]))
    out.sort(key=lambda x: -len(x[0]))
    return out


def extract_tickers(question: str) -> list[str]:
    """Find which universe companies a question names (entity-aware retrieval filter)."""
    q = question.lower()
    found: list[str] = []
    for nm, tk in _name_index():
        if nm in q and tk not in found:
            found.append(tk)
    return found


def _run_decompose(question: str, *, k: int = 6, tickers: list[str] | None = None) -> dict:
    """Multi-hop: decompose -> per-sub company-filtered retrieval + answer -> synthesize."""
    from filinglens.rag.decompose import decompose, synthesize

    subs = decompose(question)
    sub_qa: list[tuple[str, str]] = []
    ranked: list[str] = []
    seen: set[str] = set()
    for sq in subs:
        sq_tks = extract_tickers(sq) or tickers
        hits = qs.hybrid_search(embed.embed_query(sq), limit=k, tickers=sq_tks)
        sub_qa.append((sq, generate.answer(sq, hits, think=True)))
        for h in hits:
            if h["accession"] not in seen:
                seen.add(h["accession"])
                ranked.append(h["accession"])
    answer = sub_qa[0][1] if len(sub_qa) == 1 else synthesize(question, sub_qa)
    return {"hits": [], "answer": answer, "ranked_accessions": ranked, "sub_questions": subs}


def run_query(
    question: str,
    *,
    variant: str = "hybrid",
    k: int = 6,
    think: bool = False,
    tickers: list[str] | None = None,
    critic: bool = False,
) -> dict:
    """Retrieve top-k with the chosen variant and generate a grounded answer.

    Variants:
      dense           - dense vectors only (baseline)
      hybrid          - dense + sparse RRF
      rerank          - hybrid pool -> cross-encoder -> top-k
      filter          - hybrid, pre-filtered to the company named in the query
      filter_rerank   - company-filtered pool -> cross-encoder -> top-k
      hyde            - draft a hypothetical 10-K passage, embed it, then hybrid retrieve
      crag            - corrective RAG: grade retrieval, rewrite+retry on weak hits, else generate
    For 'filter*'/'hyde'/'crag' variants, the company is taken from `tickers` (eval) or extracted
    from text. 'decompose' handles multi-hop questions (sub-question fan-out + synthesis).
    """
    if variant == "decompose":
        return _run_decompose(question, k=k, tickers=tickers or extract_tickers(question))

    if variant == "crag":
        from filinglens.rag.crag import run_crag

        return run_crag(question, k=k, tickers=tickers or extract_tickers(question))

    if variant == "router":
        from filinglens.rag.router import run_router

        return run_router(question, k=k, tickers=tickers or extract_tickers(question))

    query_emb = embed.embed_query(question)
    use_filter = variant.startswith("filter")
    tks = (tickers or extract_tickers(question)) if use_filter else None

    if variant == "dense":
        hits = qs.dense_search(query_emb, limit=k)
    elif variant == "hybrid":
        hits = qs.hybrid_search(query_emb, limit=k)
    elif variant == "hyde":
        from filinglens.rag.hyde import hyde_search

        hits = hyde_search(question, k=k, tickers=tickers or extract_tickers(question))
    elif variant == "rerank":
        from filinglens.rag.rerank import rerank

        hits = rerank(question, qs.hybrid_search(query_emb, limit=RERANK_POOL), k)
    elif variant == "filter":
        hits = qs.hybrid_search(query_emb, limit=k, tickers=tks)
    elif variant == "filter_rerank":
        from filinglens.rag.rerank import rerank

        hits = rerank(question, qs.hybrid_search(query_emb, limit=RERANK_POOL, tickers=tks), k)
    else:
        raise ValueError(f"unknown retrieval variant: {variant}")

    ranked: list[str] = []
    seen: set[str] = set()
    for h in hits:
        accn = h["accession"]
        if accn not in seen:
            seen.add(accn)
            ranked.append(accn)

    ans = generate.answer(question, hits, think=think)
    if critic:
        from filinglens.rag.critic import apply as critic_apply

        ans = critic_apply(question, ans, hits)
    return {"hits": hits, "answer": ans, "ranked_accessions": ranked}
