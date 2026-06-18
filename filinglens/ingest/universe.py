"""Resolve the S&P 100 ticker universe to SEC CIK numbers.

SEC's company_tickers.json is the authoritative ticker->CIK map. CIK values there have no
leading zeros; the data.sec.gov APIs require them zero-padded to 10 digits (CIK{cik10}).
"""

from __future__ import annotations

import json

from rich.console import Console

from filinglens.config import SEC_TICKERS_URL, SP100_PATH, UNIVERSE_DIR
from filinglens.ingest.sec_client import get_json

console = Console()
SP100_CIK_PATH = UNIVERSE_DIR / "sp100_cik.json"


def load_sp100() -> list[dict]:
    """Load the curated S&P 100 snapshot (committed)."""
    data = json.loads(SP100_PATH.read_text())
    return data["constituents"]


def _normalize(ticker: str) -> str:
    """SEC uses '-' for share classes (BRK-B), Wikipedia uses '.' (BRK.B)."""
    return ticker.upper().replace(".", "-")


def fetch_ticker_cik_map() -> dict[str, int]:
    """Download SEC's official ticker->CIK map."""
    raw = get_json(SEC_TICKERS_URL)
    # raw is {"0": {"cik_str": int, "ticker": str, "title": str}, ...}
    return {row["ticker"].upper(): int(row["cik_str"]) for row in raw.values()}


def resolve_universe() -> list[dict]:
    """Map each S&P 100 constituent to its CIK; write data/universe/sp100_cik.json.

    Returns the resolved records and reports any tickers that failed to map.
    """
    sp100 = load_sp100()
    cik_map = fetch_ticker_cik_map()

    resolved: list[dict] = []
    missing: list[str] = []
    for c in sp100:
        cik = cik_map.get(_normalize(c["ticker"]))
        if cik is None:
            missing.append(c["ticker"])
            continue
        resolved.append(
            {"ticker": c["ticker"], "name": c["name"], "cik": cik, "cik10": f"{cik:010d}"}
        )

    SP100_CIK_PATH.write_text(json.dumps(resolved, indent=2))
    console.print(
        f"[green]Resolved {len(resolved)}/{len(sp100)} tickers -> {SP100_CIK_PATH}[/green]"
    )
    if missing:
        console.print(f"[yellow]Unmapped tickers: {', '.join(missing)}[/yellow]")
    return resolved


def load_resolved_universe() -> list[dict]:
    """Load the resolved CIK universe, resolving first if absent."""
    if not SP100_CIK_PATH.exists():
        return resolve_universe()
    return json.loads(SP100_CIK_PATH.read_text())
