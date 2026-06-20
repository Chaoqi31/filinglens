"""Extract structured financial statements as SINGLE-PERIOD chunks.

The first attempt rendered each statement as a 3-year markdown table — but the model then read
the wrong fiscal-year column. edgartools' to_dataframe() exposes clean line-item labels and
full-dollar values per period. We emit one chunk per statement per filing for the filing's
PRIMARY (most-recent) period, labeled with its fiscal year, so the year is unambiguous and the
value needs no unit conversion. This directly targets the wrong-cell extraction bottleneck.
"""

from __future__ import annotations

import datetime as dt
import json
import re

from edgar import Company, set_identity
from rich.console import Console
from rich.progress import track

from filinglens.config import DATA_DIR, TARGET_FORMS, settings
from filinglens.ingest.universe import load_resolved_universe

console = Console()
FIN_CHUNKS_PATH = DATA_DIR / "financial_chunks.jsonl"
_STATEMENTS = (
    ("income_statement", "Income Statement"),
    ("balance_sheet", "Balance Sheet"),
    ("cashflow_statement", "Cash Flow Statement"),
)
_DATE_COL = re.compile(r"^(\d{4})-\d{2}-\d{2}")


def _fmt(v: float) -> str:
    return f"${v:,.0f}" if abs(v) >= 100 else f"{v:,.4f}"


def _statement_chunks(obj, company: dict, filing) -> list[dict]:
    """One single-period chunk per statement (the filing's primary period)."""
    import pandas as pd

    fin = getattr(obj, "financials", None)
    if fin is None:
        return []
    chunks: list[dict] = []
    for attr, nice in _STATEMENTS:
        meth = getattr(fin, attr, None)
        if meth is None:
            continue
        try:
            df = meth().to_dataframe() if callable(meth) else meth.to_dataframe()
        except Exception:  # noqa: BLE001
            continue
        date_cols = [c for c in df.columns if _DATE_COL.match(str(c))]
        if not date_cols:
            continue
        primary = date_cols[0]  # columns are newest-first; primary = this filing's period
        fy = _DATE_COL.match(str(primary)).group(1)
        # main line items only (skip segment/dimension breakdown rows)
        main = df[df["dimension"] == False] if "dimension" in df.columns else df  # noqa: E712
        lines = []
        for _, r in main.iterrows():
            val = r[primary]
            label = str(r.get("label") or "").strip()
            if label and pd.notna(val):
                lines.append(f"{label}: {_fmt(float(val))}")
        if not lines:
            continue
        chunks.append(
            {
                "id": f"{filing.accession_no}::FINP::{attr}::{fy}",
                "accession": filing.accession_no,
                "ticker": company["ticker"],
                "form": filing.form,
                "section": f"Financial Statement: {nice} (FY{fy})",
                "text": (
                    f"{company['name']} ({company['ticker']}) {filing.form} — {nice}, "
                    f"fiscal year {fy} (values in US dollars)\n" + "\n".join(lines)
                ),
            }
        )
    return chunks


def build_financial_chunks(tickers: list[str] | None = None, years: int = 5) -> int:
    """Build single-period financial-statement chunks for the universe (or a subset)."""
    set_identity(settings.sec_user_agent)
    try:
        from edgar import configure_http

        configure_http(use_system_certs=True)
    except Exception:  # noqa: BLE001
        pass
    universe = load_resolved_universe()
    if tickers:
        want = {t.upper() for t in tickers}
        universe = [c for c in universe if c["ticker"].upper() in want]
    cutoff = dt.date.today() - dt.timedelta(days=365 * years)

    # Resumable: the network-bound build gets killed on long runs; skip companies already done
    # and append, so each relaunch advances instead of restarting.
    done_tickers: set[str] = set()
    if FIN_CHUNKS_PATH.exists():
        for line in FIN_CHUNKS_PATH.read_text().splitlines():
            if line.strip():
                done_tickers.add(json.loads(line)["ticker"])
    if done_tickers:
        console.print(f"[yellow]resuming: {len(done_tickers)} companies already extracted[/yellow]")
    universe = [c for c in universe if c["ticker"] not in done_tickers]

    written = 0
    with FIN_CHUNKS_PATH.open("a" if done_tickers else "w") as out:
        for company in track(universe, description="Extracting financials"):
            try:
                filings = Company(company["cik"]).get_filings(form=TARGET_FORMS)
            except Exception as exc:  # noqa: BLE001
                console.print(f"[red]{company['ticker']}: {exc}[/red]")
                continue
            for f in filings:
                # Annual statements only — eval values are FY (10-K); 10-Q figures are quarterly.
                if f.form not in ("10-K", "10-K/A"):
                    continue
                fdate = f.filing_date
                if isinstance(fdate, str):
                    fdate = dt.date.fromisoformat(fdate[:10])
                if fdate is None or fdate < cutoff:
                    continue
                try:
                    obj = f.obj()
                except Exception:  # noqa: BLE001
                    continue
                for rec in _statement_chunks(obj, company, f):
                    out.write(json.dumps(rec) + "\n")
                    written += 1
    console.print(f"[green]Wrote {written} single-period financial chunks -> {FIN_CHUNKS_PATH}[/green]")
    return written
