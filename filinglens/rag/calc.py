"""Deterministic arithmetic for multi-hop financial answers.

decompose's synthesis step computes percentage change and cross-company comparisons from the
sub-answers. Letting the LLM do that mental math is an avoidable failure mode (sign flips,
dropped unit scale). We parse the sub-answer numbers scale-aware (via metrics.parse_number) and
compute in Python so the arithmetic is exact; the LLM stays only as a fallback when the values
don't parse. The same primitives back the structured `router` variant.
"""

from __future__ import annotations

import re

from filinglens.eval.metrics import parse_number

# Citations like "[0000320193-23-000106]" contain digits that parse_number would otherwise read as
# a (huge) value, clobbering a small real figure (e.g. EPS). Strip them before parsing.
_CITE_RE = re.compile(r"\[[^\]]*\]")


def numeric(text: object) -> float | None:
    """Scale-aware parse of a single value from answer text ('$391.0B' -> 3.91e11); None if none."""
    if isinstance(text, str):
        text = _CITE_RE.sub(" ", text)
    return parse_number(text)


def pct_change(old: float, new: float) -> float:
    """Percentage change from old to new, positive for an increase (matches the eval convention)."""
    denom = abs(old) if old != 0 else 1.0
    return (new - old) / denom * 100.0


def compare(a: float, b: float) -> int:
    """Sign of a - b: 1 if a > b, -1 if a < b, 0 if equal."""
    return (a > b) - (a < b)
