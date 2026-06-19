"""Grounded answer generation — answer strictly from retrieved context, with citations.

Keeps generation provider-agnostic via filinglens.llm. The prompt forces the model to ground
answers in the retrieved chunks and cite the filing accession, and to abstain when the answer
isn't present (so the eval measures retrieval+grounding, not parametric recall).
"""

from __future__ import annotations

from filinglens import llm

SYSTEM = (
    "You are a financial analyst answering questions about SEC filings. Answer ONLY from the "
    "provided context.\n"
    "- Financial-statement tables often have MULTIPLE fiscal-year columns. Pick the column for "
    "the EXACT fiscal year asked (match the year in the column's period-end date) — do not "
    "read an adjacent year.\n"
    "- Tables are often labeled 'in millions' or 'in thousands'. Convert to the FULL US-dollar "
    "amount (e.g. '$2,556' under an 'in millions' header means 2,556,000,000).\n"
    "- Give the specific value, then cite the source accession in brackets, e.g. "
    "[0000320193-24-000123].\n"
    "- If the answer is not in the context, reply exactly: Not found in context."
)


def format_context(hits: list[dict]) -> str:
    return "\n\n".join(
        f"[{h['accession']} | {h['ticker']} | {h['section']}]\n{h['text']}" for h in hits
    )


def answer(question: str, hits: list[dict], *, think: bool = False, max_tokens: int = 512) -> str:
    """Generate a grounded, cited answer from retrieved chunks."""
    ctx = format_context(hits)
    user = (
        f"Context from SEC filings:\n{ctx}\n\n"
        f"Question: {question}\n"
        "Answer with the specific value/answer and cite the filing accession."
    )
    return llm.complete(user=user, system=SYSTEM, max_tokens=max_tokens, think=think)
