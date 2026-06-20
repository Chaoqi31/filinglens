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
from filinglens.rag import calc

_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")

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


def _compute_growth(sub_qa: list[tuple[str, str]]) -> str | None:
    """Percentage change from parsed sub-answer values, ordered by the sub-question's fiscal year."""
    yv: list[tuple[int, float]] = []
    for sq, sa in sub_qa:
        v = calc.numeric(sa)
        yrs = _YEAR_RE.findall(sq)
        if v is not None and yrs:
            yv.append((int(yrs[-1]), v))
    if len(yv) < 2:
        return None
    yv.sort()
    old, new = yv[0][1], yv[-1][1]
    pct = calc.pct_change(old, new)
    return (
        f"From FY{yv[0][0]} to FY{yv[-1][0]} the value changed from {old:,.0f} to {new:,.0f}, "
        f"a change of {pct:.1f}%."
    )


def _compute_compare(sub_qa: list[tuple[str, str]]) -> str | None:
    """Which company's value is higher, from parsed sub-answers tagged by the named company."""
    from filinglens.rag.pipeline import extract_tickers  # local: avoids a module import cycle

    cv: list[tuple[str, float]] = []
    for sq, sa in sub_qa:
        v = calc.numeric(sa)
        tks = extract_tickers(sq)
        if v is not None and tks:
            cv.append((tks[0], v))
    if len(cv) < 2:
        return None
    winner = max(cv, key=lambda x: x[1])
    return f"{winner[0]} had the higher value at {winner[1]:,.0f}."


def _compute(question: str, sub_qa: list[tuple[str, str]]) -> str | None:
    """Deterministically answer growth/compare questions in Python (None -> fall back to the LLM)."""
    q = question.lower()
    if any(w in q for w in ("which", "higher", "lower", "greater", "larger")):
        return _compute_compare(sub_qa)
    if "%" in question or any(w in q for w in ("percent", "change", "grow", "increase", "decrease")):
        return _compute_growth(sub_qa)
    return None


def synthesize(question: str, sub_qa: list[tuple[str, str]]) -> str:
    """Compute the final answer from sub-question/answer pairs.

    Growth/comparison arithmetic is done deterministically in Python (exact, scale-aware) when the
    sub-answers parse; the LLM is the fallback for anything that doesn't.
    """
    computed = _compute(question, sub_qa)
    if computed is not None:
        return computed
    body = "\n\n".join(f"Sub-question: {q}\nSub-answer: {a}" for q, a in sub_qa)
    return llm.complete(
        user=f"Question: {question}\n\n{body}\n\nFinal answer:",
        system=SYNTH_SYS,
        max_tokens=700,
        think=True,
    )
