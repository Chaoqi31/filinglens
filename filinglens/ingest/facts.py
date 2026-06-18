"""Fetch XBRL companyfacts — the structured, machine-readable financial values that serve
as ground truth for the exact-match numeric eval.

companyfacts returns every us-gaap fact a company ever reported, in raw units
(e.g. Apple FY2024 revenue == 391035000000, not "391B"). We cache one JSON per company.
"""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.progress import track

from filinglens.config import FACTS_DIR, SEC_COMPANYFACTS_URL
from filinglens.ingest.sec_client import get_json
from filinglens.ingest.universe import load_resolved_universe

console = Console()


def facts_path(cik10: str) -> Path:
    return FACTS_DIR / f"CIK{cik10}.json"


def fetch_companyfacts(cik10: str, *, force: bool = False) -> dict:
    """Fetch + cache companyfacts for one company. Returns the parsed JSON."""
    path = facts_path(cik10)
    if path.exists() and not force:
        return json.loads(path.read_text())
    data = get_json(SEC_COMPANYFACTS_URL.format(cik10=cik10))
    path.write_text(json.dumps(data))
    return data


def fetch_all_facts(*, force: bool = False) -> int:
    """Fetch companyfacts for the whole resolved universe. Returns count fetched."""
    universe = load_resolved_universe()
    ok = 0
    for company in track(universe, description="Fetching XBRL companyfacts"):
        try:
            fetch_companyfacts(company["cik10"], force=force)
            ok += 1
        except Exception as exc:  # noqa: BLE001 - report and continue
            console.print(f"[red]facts failed {company['ticker']}: {exc}[/red]")
    console.print(f"[green]companyfacts cached for {ok}/{len(universe)} companies[/green]")
    return ok
