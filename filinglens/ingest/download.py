"""Download 10-K/10-Q filing text for the S&P 100 universe via edgartools.

edgartools handles SEC auth (set_identity) and document fetching. We persist plain text
per filing plus a manifest line, and skip already-downloaded filings so the job is resumable.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from edgar import Company, set_identity
from rich.console import Console

from filinglens.config import FILINGS_DIR, TARGET_FORMS, settings
from filinglens.ingest.universe import load_resolved_universe

console = Console()
MANIFEST_PATH = FILINGS_DIR / "manifest.jsonl"


def _as_date(value) -> dt.date | None:
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def _filing_path(ticker: str, accession: str) -> Path:
    safe = ticker.replace(".", "-")
    d = FILINGS_DIR / safe
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{accession}.txt"


def download_company(ticker: str, cik: int, cutoff: dt.date) -> list[dict]:
    """Download a company's 10-K/10-Q since `cutoff`. Returns manifest records."""
    company = Company(cik)  # CIK is unambiguous (handles share-class tickers)
    filings = company.get_filings(form=TARGET_FORMS)
    records: list[dict] = []
    for f in filings:
        fdate = _as_date(getattr(f, "filing_date", None))
        if fdate is None or fdate < cutoff:
            continue
        # Isolate per-filing failures (edgartools SGML/attachment errors) so one bad
        # document doesn't abort the whole company.
        try:
            accession = f.accession_no
            path = _filing_path(ticker, accession)
            if not path.exists():
                text = f.text() or ""
                if not text:
                    continue
                path.write_text(text)
            else:
                text = path.read_text()
            records.append(
                {
                    "ticker": ticker,
                    "cik": cik,
                    "accession": accession,
                    "form": f.form,
                    "filing_date": fdate.isoformat(),
                    "period_of_report": str(getattr(f, "period_of_report", "") or ""),
                    "path": str(path.relative_to(FILINGS_DIR.parent)),
                    "n_chars": len(text),
                }
            )
        except Exception as exc:  # noqa: BLE001 - skip the bad filing, keep the rest
            console.print(f"[yellow]  skip {ticker} {getattr(f, 'accession_no', '?')}: {exc}[/yellow]")
    return records


def download_universe_filings(years: int = 5, company_limit: int | None = None) -> int:
    """Download filings for the whole universe; (re)write the manifest. Returns filing count."""
    set_identity(settings.sec_user_agent)
    universe = load_resolved_universe()
    if company_limit:
        universe = universe[:company_limit]
    cutoff = dt.date.today() - dt.timedelta(days=365 * years)

    all_records: list[dict] = []
    for i, company in enumerate(universe, 1):
        ticker = company["ticker"]
        try:
            recs = download_company(ticker, company["cik"], cutoff)
            all_records.extend(recs)
            console.print(f"[green]{i}/{len(universe)} {ticker}: {len(recs)} filings[/green]")
        except Exception as exc:  # noqa: BLE001 - report and continue
            console.print(f"[red]{i}/{len(universe)} {ticker} failed: {exc}[/red]")

    with MANIFEST_PATH.open("w") as fh:
        for r in all_records:
            fh.write(json.dumps(r) + "\n")
    console.print(
        f"[bold green]Downloaded {len(all_records)} filings "
        f"from {len(universe)} companies -> {MANIFEST_PATH}[/bold green]"
    )
    return len(all_records)
