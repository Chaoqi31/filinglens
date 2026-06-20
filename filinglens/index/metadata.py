"""Derive retrieval metadata (fiscal_year, statement_type) for indexed chunks.

These fields are added to the Qdrant payload WITHOUT re-embedding (via set_payload), so a query
can pin a fiscal year / statement type. Financial-statement chunks carry both in their id
(``{accn}::FINP::{stmt}::{fy}``); narrative chunks get the filing's fiscal year from the download
manifest's ``period_of_report`` and ``statement_type="narrative"``.
"""

from __future__ import annotations

import json

from filinglens.config import FILINGS_DIR

MANIFEST_PATH = FILINGS_DIR / "manifest.jsonl"


def load_manifest() -> dict[str, str]:
    """accession -> period_of_report (YYYY-MM-DD) from the filings manifest."""
    out: dict[str, str] = {}
    if not MANIFEST_PATH.exists():
        return out
    for line in MANIFEST_PATH.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["accession"]] = r.get("period_of_report", "")
    return out


def derive(chunk_id: str, accession: str, manifest: dict[str, str]) -> dict:
    """Return {"fiscal_year": int|None, "statement_type": str} for one chunk.

    Financial chunk id = '{accn}::FINP::{stmt}::{fy}' (exact year). Narrative chunks fall back to
    the filing's period-of-report year (approximate for off-cycle fiscal years).
    """
    parts = chunk_id.split("::")
    if len(parts) >= 4 and parts[1] == "FINP":
        try:
            fy: int | None = int(parts[3])
        except ValueError:
            fy = None
        return {"fiscal_year": fy, "statement_type": parts[2]}
    por = manifest.get(accession, "")
    fy = int(por[:4]) if por[:4].isdigit() else None
    return {"fiscal_year": fy, "statement_type": "narrative"}
