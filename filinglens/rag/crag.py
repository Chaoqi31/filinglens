"""Agentic CRAG (Corrective RAG) over the filing corpus, built as a LangGraph state machine.

Plain single-pass retrieval silently answers off bad chunks. CRAG inserts an LLM grader between
retrieve and generate: if the retrieved chunks are judged CORRECT we generate; if AMBIGUOUS or
INCORRECT we rewrite the query and retrieve again (bounded by ``max_rewrites``), and only abstain
once we run out of rewrites. Provider stays DeepSeek-by-default via ``filinglens.llm``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from filinglens import llm
from filinglens.index import embed
from filinglens.index import qdrant_store as qs
from filinglens.rag import generate

GRADE_SYS = (
    "You grade whether retrieved SEC-filing excerpts let an analyst answer a question. Reply with "
    "exactly ONE word:\n"
    "- CORRECT: the excerpts clearly contain the specific fact(s) the question asks for.\n"
    "- AMBIGUOUS: related material is present but the exact value/fiscal-year/company is unclear.\n"
    "- INCORRECT: the excerpts are about a different company, metric, or period.\n"
    "Answer ONLY one of: CORRECT, AMBIGUOUS, INCORRECT."
)

REWRITE_SYS = (
    "You rewrite a financial question into a single more retrievable search query for a SEC-filing "
    "vector store. Keep the company, metric, and fiscal year explicit; prefer the exact line-item "
    "wording filings use (e.g. 'total net revenue', 'net income'). Return ONLY the rewritten query."
)

_VALID = {"CORRECT", "AMBIGUOUS", "INCORRECT"}


class CragState(TypedDict):
    question: str
    query: str
    tickers: list[str] | None
    k: int
    hits: list[dict]
    grade: str
    rewrites_left: int
    answer: str
    ranked_accessions: list[str]


def _grade(question: str, hits: list[dict]) -> str:
    """LLM-grade retrieval quality from the chunk texts; default to AMBIGUOUS on a bad reply."""
    if not hits:
        return "INCORRECT"
    ctx = generate.format_context(hits)
    out = llm.complete(
        user=f"Question: {question}\n\nRetrieved excerpts:\n{ctx}\n\nGrade:",
        system=GRADE_SYS,
        max_tokens=8,
        think=False,
    )
    label = out.strip().upper()
    for tag in _VALID:
        if tag in label:
            return tag
    return "AMBIGUOUS"


def _rank(hits: list[dict]) -> list[str]:
    """De-dup the hit accessions, preserving retrieval order (for gold-accession scoring)."""
    ranked: list[str] = []
    seen: set[str] = set()
    for h in hits:
        accn = h["accession"]
        if accn not in seen:
            seen.add(accn)
            ranked.append(accn)
    return ranked


def retrieve(state: CragState) -> dict:
    """Hybrid-retrieve top-k chunks for the (possibly rewritten) query."""
    hits = qs.hybrid_search(
        embed.embed_query(state["query"]), limit=state["k"], tickers=state["tickers"]
    )
    return {"hits": hits, "ranked_accessions": _rank(hits)}


def grade(state: CragState) -> dict:
    """Label the current retrieval CORRECT / AMBIGUOUS / INCORRECT for the original question."""
    return {"grade": _grade(state["question"], state["hits"])}


def rewrite(state: CragState) -> dict:
    """Rewrite the query for better retrieval and consume one rewrite budget."""
    new_query = llm.complete(
        user=f"Question: {state['question']}\n\nRewritten query:",
        system=REWRITE_SYS,
        max_tokens=80,
        think=False,
    ).strip()
    return {"query": new_query or state["question"], "rewrites_left": state["rewrites_left"] - 1}


def generate_node(state: CragState) -> dict:
    """Generate a grounded answer from the retrieved chunks (abstains itself if they're weak)."""
    return {"answer": generate.answer(state["question"], state["hits"])}


def _route(state: CragState) -> str:
    """CORRECT -> generate; AMBIGUOUS/INCORRECT with budget left -> rewrite; else -> generate."""
    if state["grade"] == "CORRECT" or state["rewrites_left"] <= 0:
        return "generate"
    return "rewrite"


@lru_cache(maxsize=1)
def _graph():
    """Compile the CRAG graph once (retrieve -> grade -> {rewrite -> loop | generate})."""
    g = StateGraph(CragState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite", rewrite)
    g.add_node("generate", generate_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", _route, {"rewrite": "rewrite", "generate": "generate"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", END)
    return g.compile()


def run_crag(
    question: str,
    *,
    k: int = 6,
    tickers: list[str] | None = None,
    max_rewrites: int = 1,
) -> dict:
    """Run Corrective RAG and return pipeline-shaped {hits, answer, ranked_accessions}."""
    final = _graph().invoke(
        {
            "question": question,
            "query": question,
            "tickers": tickers,
            "k": k,
            "hits": [],
            "grade": "",
            "rewrites_left": max_rewrites,
            "answer": "",
            "ranked_accessions": [],
        }
    )
    return {
        "hits": final["hits"],
        "answer": final["answer"],
        "ranked_accessions": final["ranked_accessions"],
    }
