"""Evaluation metrics: ranked-retrieval quality + numeric/choice answer scoring.

Retrieval metrics treat each query as (ranked_ids, gold_ids):
  recall@k, hit@k, MRR, nDCG@k  — the standard IR diagnostic set.

Answer scoring handles the three XBRL question kinds:
  number  -> relative-tolerance match (models round "391,035,000,000" to "$391.0B")
  percent -> absolute-or-relative tolerance match
  choice  -> ticker/company-name match
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

# --- numeric parsing ---------------------------------------------------------
_SCALE = {
    "trillion": 1e12, "tn": 1e12, "t": 1e12,
    "billion": 1e9, "bn": 1e9, "b": 1e9,
    "million": 1e6, "mm": 1e6, "m": 1e6,
    "thousand": 1e3, "k": 1e3,
}
_NUM_RE = re.compile(r"(-?)\$?\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*([a-zA-Z]+)?")


def parse_number(text: object) -> float | None:
    """Extract a numeric value from free text, honoring $, commas, and scale words.

    Prefers a figure carrying an explicit scale word (billion/B/...), else the largest
    magnitude found. Returns None if nothing parseable.
    """
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip().lower().replace("us$", "").replace("usd", "")
    best: tuple[int, float, float] | None = None
    for m in _NUM_RE.finditer(s):
        sign = -1.0 if m.group(1) == "-" else 1.0
        num = float(m.group(2).replace(",", ""))
        scale_word = (m.group(3) or "").strip(".")
        scale = _SCALE.get(scale_word, 1.0)
        val = sign * num * scale
        cand = (1 if scale != 1.0 else 0, abs(val), val)
        if best is None or cand[:2] > best[:2]:
            best = cand
    return best[2] if best else None


def score_number(pred: object, gold: float, rel_tol: float = 0.01) -> dict:
    """Score a monetary/count answer, tolerant of unit scale.

    SEC financial statements report "in thousands"/"in millions", so a model that reads the
    correct line item may answer 7,264,787 when the full-dollar gold is 7,264,787,000. We
    credit a match at any common scale (the figure is substantively correct).
    """
    pv = parse_number(pred)
    if pv is None:
        return {"correct": False, "exact": False, "parsed": None}
    denom = abs(gold) if gold != 0 else 1.0
    best = min(abs(pv * s - gold) / denom for s in (1, 1e3, 1e6, 1e-3, 1e-6))
    return {"correct": best <= rel_tol, "exact": pv == gold, "parsed": pv, "rel_err": best}


_PCT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")


def parse_percent(text: object) -> float | None:
    """Extract a percentage value. Prefer a number adjacent to '%' (the last one mentioned —
    synthesis text often cites raw values before stating the final percent)."""
    if isinstance(text, (int, float)):
        return float(text)
    matches = _PCT_RE.findall(str(text))
    if matches:
        return float(matches[-1])
    return parse_number(text)


def score_percent(pred: object, gold: float, abs_tol: float = 0.5, rel_tol: float = 0.05) -> dict:
    """Score a percentage answer. Correct within abs_tol pp OR rel_tol of gold."""
    pv = parse_percent(pred)
    if pv is None:
        return {"correct": False, "parsed": None}
    err = abs(pv - gold)
    ok = err <= abs_tol or err <= abs(gold) * rel_tol
    return {"correct": ok, "parsed": pv, "abs_err": err}


def score_choice(pred: str, gold_ticker: str, gold_name: str) -> dict:
    """Score a cross-company choice answer by ticker or company-name match."""
    p = (pred or "").lower()
    ticker_hit = re.search(rf"\b{re.escape(gold_ticker.lower())}\b", p) is not None
    # match on the distinctive first token of the company name (e.g. "apple", "microsoft")
    tokens = gold_name.lower().split()
    name_token = tokens[0].strip(".,") if tokens else ""
    name_hit = bool(name_token) and name_token in p
    return {"correct": ticker_hit or name_hit, "ticker_hit": ticker_hit, "name_hit": name_hit}


def score_answer(pred: object, answer: dict, gold_name: str = "") -> dict:
    """Dispatch scoring by the question's answer kind."""
    kind = answer.get("kind")
    if kind == "number":
        return score_number(pred, float(answer["value"]))
    if kind == "percent":
        return score_percent(pred, float(answer["value"]))
    if kind == "choice":
        return score_choice(str(pred), str(answer["value"]), gold_name)
    raise ValueError(f"unknown answer kind: {kind}")


# --- ranked retrieval metrics ------------------------------------------------
def _rels(ranked: Sequence, gold: set, k: int) -> list[int]:
    return [1 if r in gold else 0 for r in list(ranked)[:k]]


def recall_at_k(ranked: Sequence, gold: set, k: int) -> float:
    if not gold:
        return 0.0
    return sum(_rels(ranked, gold, k)) / len(gold)


def hit_at_k(ranked: Sequence, gold: set, k: int) -> float:
    return 1.0 if any(_rels(ranked, gold, k)) else 0.0


def reciprocal_rank(ranked: Sequence, gold: set) -> float:
    for i, r in enumerate(ranked, 1):
        if r in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence, gold: set, k: int) -> float:
    rels = _rels(ranked, gold, k)
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


def aggregate_retrieval(
    results: list[tuple[Sequence, set]], ks: tuple[int, ...] = (1, 5, 10)
) -> dict[str, float]:
    """Mean retrieval metrics over many queries. results = [(ranked_ids, gold_ids), ...]."""
    n = len(results) or 1
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = sum(recall_at_k(r, g, k) for r, g in results) / n
        out[f"hit@{k}"] = sum(hit_at_k(r, g, k) for r, g in results) / n
        out[f"ndcg@{k}"] = sum(ndcg_at_k(r, g, k) for r, g in results) / n
    out["mrr"] = sum(reciprocal_rank(r, g) for r, g in results) / n
    return out
