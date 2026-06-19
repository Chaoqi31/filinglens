"""Extract structured financial statements from filings as clean, retrievable chunks.

edgartools `.text()` mangles financial-statement tables, so the exact line-item numbers often
don't survive into the narrative chunks (e.g. BNY: 0/9065 chunks held its net income). Here we
pull each filing's income statement / balance sheet / cash-flow statement via edgartools' XBRL
parser and render them to clean markdown tables — the numbers are present, labeled, and
period-tagged, so numeric retrieval (company-filtered + reranked) can find them.
"""

from __future__ import annotations

import datetime as dt
import json

from edgar import Company, set_identity
from rich.console import Console
from rich.progress import track

from filinglens.config import DATA_DIR, TARGET_FORMS, settings
from filinglens.ingest.universe import load_resolved_universe

console = Console()
FIN_CHUNKS_PATH = DATA_DIR / "financial_chunks.jsonl"
_STATEMENTS = ("income_statement", "balance_sheet", "cashflow_statement")
_MAX_CHARS = 4000


def _statement_markdown(obj) -> list[tuple[str, str]]:
    """Return [(statement_name, markdown)] for whatever statements this filing exposes."""
    out: list[tuple[str, str]] = []
    fin = getattr(obj, "financials", None)
    if fin is None:
        return out
    for name in _STATEMENTS:
        meth = getattr(fin, name, None)
        if meth is None:
            continue
        try:
            stmt = meth() if callable(meth) else meth
            md = stmt.to_markdown()
            if md and md.strip():
                out.append((name, md[:_MAX_CHARS]))
        except Exception:  # noqa: BLE001 - some filings lack a given statement
            continue
    return out


def build_financial_chunks(tickers: list[str] | None = None, years: int = 5) -> int:
    """Build financial-statement chunks for the universe (or a ticker subset). Returns count."""
    set_identity(settings.sec_user_agent)
    try:  # XBRL fetch can hit SSL cert issues; use the OS trust store
        from edgar import configure_http

        configure_http(use_system_certs=True)
    except Exception:  # noqa: BLE001
        pass
    universe = load_resolved_universe()
    if tickers:
        want = {t.upper() for t in tickers}
        universe = [c for c in universe if c["ticker"].upper() in want]
    cutoff = dt.date.today() - dt.timedelta(days=365 * years)

    written = 0
    with FIN_CHUNKS_PATH.open("w") as out:
        for company in track(universe, description="Extracting financials"):
            try:
                filings = Company(company["cik"]).get_filings(form=TARGET_FORMS)
            except Exception as exc:  # noqa: BLE001
                console.print(f"[red]{company['ticker']}: {exc}[/red]")
                continue
            for f in filings:
                fdate = f.filing_date
                if isinstance(fdate, str):
                    fdate = dt.date.fromisoformat(fdate[:10])
                if fdate is None or fdate < cutoff:
                    continue
                try:
                    obj = f.obj()
                except Exception:  # noqa: BLE001
                    continue
                for name, md in _statement_markdown(obj):
                    rec = {
                        "id": f"{f.accession_no}::FIN::{name}",
                        "accession": f.accession_no,
                        "ticker": company["ticker"],
                        "form": f.form,
                        "section": f"Financial Statement: {name}",
                        "text": f"{company['name']} ({company['ticker']}) {f.form} "
                        f"period {f.period_of_report}\n\n{md}",
                    }
                    out.write(json.dumps(rec) + "\n")
                    written += 1
    console.print(f"[green]Wrote {written} financial-statement chunks -> {FIN_CHUNKS_PATH}[/green]")
    return written
