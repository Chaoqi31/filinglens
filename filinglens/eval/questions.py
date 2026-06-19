"""Auto-generate the exact-match numeric evaluation set from XBRL companyfacts.

This is the project's evaluation backbone: because `companyfacts` returns structured
ground-truth values (with the reporting filing's accession), we can build QA pairs whose
answers are *checkable numbers*, not fuzzy text — and whose gold retrieval target is a
known filing. Three question types:

  - lookup     : "What was {company}'s {metric} in FY{year}?"            -> exact number
  - growth_yoy : "By what % did {company}'s {metric} change FY{y-1}->{y}?" -> percent (multi-hop)
  - compare    : "Which had higher {metric} in FY{year}, {A} or {B}?"     -> company choice

Gotchas handled: keep only annual (fp=FY) values from 10-K; dedupe per fiscal year keeping
the latest-filed value (restatements); respect the XBRL unit bucket.
"""

from __future__ import annotations

import datetime as dt
import json

from rich.console import Console

from filinglens.config import EVAL_CONCEPTS, EVAL_DATA_DIR
from filinglens.ingest.facts import fetch_companyfacts
from filinglens.ingest.universe import load_resolved_universe

console = Console()
NUMERIC_QUESTIONS_PATH = EVAL_DATA_DIR / "xbrl_numeric.jsonl"


def _is_full_year(u: dict) -> bool:
    """True for instant facts (balance-sheet, no start) or ~1-year duration facts.

    Filters out the quarterly durations and keeps annual income-statement spans.
    """
    if "start" not in u:  # instant (e.g. Assets) — fiscal year-end balance in a 10-K
        return True
    try:
        s = dt.date.fromisoformat(u["start"])
        e = dt.date.fromisoformat(u["end"])
    except (ValueError, KeyError):
        return False
    return 330 <= (e - s).days <= 400


def _annual_facts(gaap: dict, concept: str, unit: str) -> dict[int, dict]:
    """Return {fiscal_year: fact} for annual 10-K values.

    XBRL gotcha: a 10-K carries 3 years of comparatives, ALL tagged with the *filing's*
    fiscal year (`fy`). So we must group by the real period end (`end`), not `fy`. The true
    fiscal-year label for an end date = the minimum `fy` across filings reporting it (i.e. the
    year that filing was the primary period, before it became a comparative). Latest `filed`
    wins per end to respect restatements.
    """
    node = gaap.get(concept)
    if not node:
        return {}
    rows = [
        u
        for u in node.get("units", {}).get(unit, [])
        if u.get("form") == "10-K" and "end" in u and "val" in u and "fy" in u and _is_full_year(u)
    ]
    latest_by_end: dict[str, dict] = {}
    min_fy_by_end: dict[str, int] = {}
    accns_by_end: dict[str, set[str]] = {}
    for u in rows:
        e = u["end"]
        if e not in latest_by_end or u.get("filed", "") > latest_by_end[e].get("filed", ""):
            latest_by_end[e] = u
        min_fy_by_end[e] = min(min_fy_by_end.get(e, u["fy"]), u["fy"])
        accns_by_end.setdefault(e, set()).add(u["accn"])

    by_year: dict[int, dict] = {}
    for e, u in latest_by_end.items():
        # gold = every filing that reports this period (original 10-K + later comparatives),
        # since the value (and thus a correct retrieval) appears in all of them.
        fact = dict(u)
        fact["_accns"] = sorted(accns_by_end[e])
        by_year[min_fy_by_end[e]] = fact
    return by_year


def _dedupe_concepts() -> list[tuple[str, str, str]]:
    """EVAL_CONCEPTS lists fallback tags under the same label; keep order for fallback logic."""
    return EVAL_CONCEPTS


def _company_annual_map(gaap: dict) -> dict[str, dict[int, dict]]:
    """label -> {year: fact}, using the first concept tag (per label) that has data."""
    out: dict[str, dict[int, dict]] = {}
    for label, concept, unit in _dedupe_concepts():
        if label in out:  # already filled by a higher-priority tag
            continue
        facts = _annual_facts(gaap, concept, unit)
        if facts:
            for f in facts.values():
                f["_unit"] = unit
            out[label] = facts
    return out


def build_numeric_questions(
    tickers: list[str] | None = None,
    years_back: int = 4,
    include_growth: bool = True,
    include_compare: bool = True,
) -> list[dict]:
    """Build the numeric eval set. Fetches companyfacts as needed (cached)."""
    universe = load_resolved_universe()
    if tickers:
        wanted = {t.upper() for t in tickers}
        universe = [c for c in universe if c["ticker"].upper() in wanted]

    # company -> {label: {year: fact}}
    company_maps: dict[str, dict[str, dict[int, dict]]] = {}
    names: dict[str, str] = {}
    for c in universe:
        try:
            data = fetch_companyfacts(c["cik10"])
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]facts {c['ticker']}: {exc}[/red]")
            continue
        gaap = data.get("facts", {}).get("us-gaap", {})
        company_maps[c["ticker"]] = _company_annual_map(gaap)
        names[c["ticker"]] = c["name"]

    questions: list[dict] = []

    # --- lookup + growth (per company) ---
    for ticker, labels in company_maps.items():
        for label, by_year in labels.items():
            years = sorted(by_year)[-years_back:]
            unit = by_year[years[0]]["_unit"] if years else "USD"
            for y in years:
                f = by_year[y]
                questions.append(
                    {
                        "id": f"lk::{ticker}::{label.replace(' ', '_')}::{y}",
                        "type": "lookup",
                        "question": f"What was {names[ticker]}'s {label} in fiscal year {y}?",
                        "answer": {"value": float(f["val"]), "unit": unit, "kind": "number"},
                        "company": ticker,
                        "concept": label,
                        "fy": y,
                        "gold_accns": f["_accns"],
                        "source": "xbrl_companyfacts",
                    }
                )
            if include_growth:
                for a, b in zip(years, years[1:]):
                    va, vb = by_year[a]["val"], by_year[b]["val"]
                    if va == 0:
                        continue
                    pct = round((vb - va) / abs(va) * 100, 1)
                    questions.append(
                        {
                            "id": f"gr::{ticker}::{label.replace(' ', '_')}::{a}_{b}",
                            "type": "growth_yoy",
                            "question": (
                                f"By what percentage did {names[ticker]}'s {label} change "
                                f"from fiscal year {a} to fiscal year {b}? "
                                f"(positive for increase, negative for decrease)"
                            ),
                            "answer": {"value": pct, "unit": "percent", "kind": "percent"},
                            "company": ticker,
                            "concept": label,
                            "fy": [a, b],
                            "gold_accns": sorted(set(by_year[a]["_accns"]) | set(by_year[b]["_accns"])),
                            "source": "xbrl_companyfacts",
                        }
                    )

    # --- cross-company compare (same label + year) ---
    if include_compare and len(company_maps) >= 2:
        tickers_sorted = sorted(company_maps)
        for i in range(len(tickers_sorted)):
            for j in range(i + 1, len(tickers_sorted)):
                ta, tb = tickers_sorted[i], tickers_sorted[j]
                common_labels = set(company_maps[ta]) & set(company_maps[tb])
                for label in sorted(common_labels):
                    ya, yb = company_maps[ta][label], company_maps[tb][label]
                    common_years = set(ya) & set(yb)
                    if not common_years:
                        continue
                    y = max(common_years)
                    va, vb = ya[y]["val"], yb[y]["val"]
                    winner = ta if va > vb else tb
                    questions.append(
                        {
                            "id": f"cmp::{ta}_{tb}::{label.replace(' ', '_')}::{y}",
                            "type": "compare",
                            "question": (
                                f"Which company had higher {label} in fiscal year {y}: "
                                f"{names[ta]} or {names[tb]}?"
                            ),
                            "answer": {"value": winner, "unit": "ticker", "kind": "choice"},
                            "company": [ta, tb],
                            "concept": label,
                            "fy": y,
                            "gold_accns": sorted(set(ya[y]["_accns"]) | set(yb[y]["_accns"])),
                            "source": "xbrl_companyfacts",
                        }
                    )

    return questions


def write_numeric_questions(
    tickers: list[str] | None = None, years_back: int = 4, compare_cap: int = 2000
) -> int:
    """Build and persist the numeric eval set to JSONL. Returns count."""
    qs = build_numeric_questions(tickers=tickers, years_back=years_back)
    # cap compare questions (combinatorial) to keep the set balanced
    compare = [q for q in qs if q["type"] == "compare"][:compare_cap]
    other = [q for q in qs if q["type"] != "compare"]
    final = other + compare
    with NUMERIC_QUESTIONS_PATH.open("w") as fh:
        for q in final:
            fh.write(json.dumps(q) + "\n")
    by_type: dict[str, int] = {}
    for q in final:
        by_type[q["type"]] = by_type.get(q["type"], 0) + 1
    console.print(
        f"[green]Wrote {len(final)} numeric questions -> {NUMERIC_QUESTIONS_PATH}[/green]"
    )
    console.print(f"[cyan]by type: {by_type}[/cyan]")
    return len(final)
