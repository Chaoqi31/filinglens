"""Structured query routing — answer numeric questions from XBRL facts, not vector RAG.

For an exact financial figure the right tool is the structured source, not similarity search over
prose. This variant classifies a question (lookup / growth_yoy / compare / qualitative); numeric
types are answered by looking the value up directly in the cached XBRL companyfacts — reusing the
same ``_company_annual_map`` the eval ground truth is built from — and computing growth/comparison
in Python (``calc``). Qualitative questions, or any (concept, fiscal-year) absent from the
structured cache, fall back to the ``decompose`` RAG pipeline.

EVALUATION CAVEAT: the XBRL exact-match set is *generated from these same companyfacts*, so on that
set this variant reads the answer key (acc -> ~1.0) — a structured ceiling / diagnostic, not a RAG
result. Judge it on an INDEPENDENT benchmark (FinanceBench); on the XBRL set, the meaningful number
is the fallback rate (how often the structured path missed and RAG actually produced the answer).
"""

from __future__ import annotations

import re
from functools import lru_cache

from filinglens.config import EVAL_CONCEPTS
from filinglens.rag import calc

_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")


@lru_cache(maxsize=1)
def _labels_longest_first() -> list[str]:
    """Unique EVAL_CONCEPTS labels, longest first (match 'total liabilities' before 'total ...')."""
    seen: set[str] = set()
    out: list[str] = []
    for label, _concept, _unit in EVAL_CONCEPTS:
        if label not in seen:
            seen.add(label)
            out.append(label)
    out.sort(key=len, reverse=True)
    return out


def _match_label(question: str) -> str | None:
    q = question.lower()
    for label in _labels_longest_first():
        if label in q:
            return label
    return None


def classify(question: str) -> str:
    """lookup | growth_yoy | compare | qualitative — heuristic over the XBRL question templates."""
    q = question.lower()
    if not _match_label(question):
        return "qualitative"
    if any(w in q for w in ("which", "higher", "lower", "greater", "larger")):
        return "compare"
    if "%" in question or any(w in q for w in ("percent", "change", "grow", "increase", "decrease")):
        return "growth_yoy"
    if _YEAR_RE.search(question):
        return "lookup"
    return "qualitative"


@lru_cache(maxsize=1)
def _universe_index() -> dict[str, dict]:
    from filinglens.ingest.universe import load_resolved_universe

    return {c["ticker"].upper(): c for c in load_resolved_universe()}


@lru_cache(maxsize=256)
def _annual_map_for(ticker: str) -> dict[str, dict[int, dict]]:
    """Cached label -> {fiscal_year: fact} for a ticker, from its XBRL companyfacts."""
    from filinglens.eval.questions import _company_annual_map
    from filinglens.ingest.facts import fetch_companyfacts

    c = _universe_index().get(ticker.upper())
    if not c:
        return {}
    try:
        data = fetch_companyfacts(c["cik10"])
    except Exception:  # noqa: BLE001 - structured miss -> caller falls back to RAG
        return {}
    return _company_annual_map(data.get("facts", {}).get("us-gaap", {}))


def lookup_fact(ticker: str, concept_label: str, fy: int) -> dict | None:
    """(ticker, label, fiscal year) -> {val, unit, accn, accns} from XBRL facts, or None on a miss."""
    by_year = _annual_map_for(ticker).get(concept_label)
    if not by_year or fy not in by_year:
        return None
    f = by_year[fy]
    accns = f.get("_accns") or ([f["accn"]] if f.get("accn") else [])
    return {
        "val": float(f["val"]),
        "unit": f.get("_unit", "USD"),
        "accn": accns[0] if accns else "",
        "accns": accns,
    }


def run_router(question: str, *, k: int = 6, tickers: list[str] | None = None) -> dict:
    """Route the question to the structured XBRL path, or fall back to decompose RAG.

    Returns pipeline-shaped {hits, answer, ranked_accessions} plus a ``route`` tag for diagnostics.
    """
    from filinglens.rag.pipeline import extract_tickers

    label = _match_label(question)
    kind = classify(question)
    tks = tickers or extract_tickers(question)
    years = [int(y) for y in _YEAR_RE.findall(question)]

    if kind == "lookup" and label and tks and years:
        fact = lookup_fact(tks[0], label, years[-1])
        if fact:
            ans = f"{tks[0]}'s {label} in FY{years[-1]} was ${fact['val']:,.0f} [{fact['accn']}]."
            return {"hits": [], "answer": ans, "ranked_accessions": fact["accns"],
                    "route": "structured-lookup"}

    if kind == "growth_yoy" and label and tks and len(years) >= 2:
        ya, yb = min(years), max(years)
        fa, fb = lookup_fact(tks[0], label, ya), lookup_fact(tks[0], label, yb)
        if fa and fb:
            pct = calc.pct_change(fa["val"], fb["val"])
            ans = (f"{tks[0]}'s {label} changed from ${fa['val']:,.0f} (FY{ya}) to "
                   f"${fb['val']:,.0f} (FY{yb}), a change of {pct:.1f}%.")
            return {"hits": [], "answer": ans,
                    "ranked_accessions": sorted(set(fa["accns"]) | set(fb["accns"])),
                    "route": "structured-growth"}

    if kind == "compare" and label and len(tks) >= 2 and years:
        y = years[-1]
        fa, fb = lookup_fact(tks[0], label, y), lookup_fact(tks[1], label, y)
        if fa and fb:
            winner = tks[0] if fa["val"] > fb["val"] else tks[1]
            ans = (f"{winner} had higher {label} in FY{y} "
                   f"(${max(fa['val'], fb['val']):,.0f} vs ${min(fa['val'], fb['val']):,.0f}).")
            return {"hits": [], "answer": ans,
                    "ranked_accessions": sorted(set(fa["accns"]) | set(fb["accns"])),
                    "route": "structured-compare"}

    # qualitative, or a structured miss (concept/fy/company not in cache) -> RAG fallback
    from filinglens.rag import pipeline

    out = pipeline.run_query(question, variant="decompose", k=k, tickers=tks or None)
    out["route"] = "fallback-decompose"
    return out
