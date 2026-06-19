"""Query decomposition for multi-hop financial questions.

Single-pass retrieval can't answer "by what % did revenue change FY22->FY23" or "which had
higher net income, A or B" — those need 2+ values. We decompose into atomic single-fact
sub-questions, retrieve/answer each independently (company-filtered), then synthesize/compute
the final answer. Atomic questions short-circuit (no synthesis) so lookups don't regress.
"""

from __future__ import annotations

import json
import re

from filinglens import llm

DECOMP_SYS = (
    "Break a financial question into atomic single-fact sub-questions, each asking for exactly "
    "ONE value: one company, one metric, one fiscal year. Return ONLY a JSON array of strings. "
    "If the question already asks for a single value, return a one-element array with it."
)

SYNTH_SYS = (
    "You are a financial analyst. You are given a question and sub-answers (each a value pulled "
    "from SEC filings). Derive the final answer:\n"
    "- percentage-change questions: compute (new-old)/|old|*100, positive for increase.\n"
    "- comparison questions: state which company is higher.\n"
    "Give the final value/answer concisely with units and cite accessions. If a required value "
    "is missing from the sub-answers, reply exactly: Not found in context."
)


def decompose(question: str) -> list[str]:
    """Split a question into atomic single-fact sub-questions (or [question] if already atomic)."""
    out = llm.complete(
        user=f"Question: {question}\n\nReturn the JSON array.",
        system=DECOMP_SYS,
        max_tokens=400,
    )
    m = re.search(r"\[.*\]", out, re.S)
    if not m:
        return [question]
    try:
        arr = json.loads(m.group(0))
        subs = [str(x).strip() for x in arr if str(x).strip()]
        return subs or [question]
    except (json.JSONDecodeError, TypeError):
        return [question]


def synthesize(question: str, sub_qa: list[tuple[str, str]]) -> str:
    """Compute the final answer from sub-question/answer pairs."""
    body = "\n\n".join(f"Sub-question: {q}\nSub-answer: {a}" for q, a in sub_qa)
    return llm.complete(
        user=f"Question: {question}\n\n{body}\n\nFinal answer:",
        system=SYNTH_SYS,
        max_tokens=700,
        think=True,
    )
