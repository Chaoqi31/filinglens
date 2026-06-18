"""FilingLens command-line entrypoint.

    uv run filinglens ingest universe   # resolve S&P 100 -> CIK
    uv run filinglens ingest facts      # cache XBRL companyfacts (ground truth)
    uv run filinglens ingest filings    # download 10-K/10-Q text
"""

from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, help="FilingLens: SEC multimodal RAG.")
ingest_app = typer.Typer(no_args_is_help=True, help="Data ingestion commands.")
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation commands.")
app.add_typer(ingest_app, name="ingest")
app.add_typer(eval_app, name="eval")


@ingest_app.command("universe")
def ingest_universe() -> None:
    """Resolve the S&P 100 ticker list to SEC CIK numbers."""
    from filinglens.ingest.universe import resolve_universe

    resolve_universe()


@ingest_app.command("facts")
def ingest_facts(force: bool = typer.Option(False, help="Re-fetch even if cached.")) -> None:
    """Fetch + cache XBRL companyfacts for the whole universe (eval ground truth)."""
    from filinglens.ingest.facts import fetch_all_facts

    fetch_all_facts(force=force)


@ingest_app.command("filings")
def ingest_filings(
    years: int = typer.Option(5, help="Look back this many years."),
    limit: int = typer.Option(0, help="Limit number of companies (0 = all)."),
) -> None:
    """Download 10-K/10-Q filings for the universe."""
    from filinglens.ingest.download import download_universe_filings

    download_universe_filings(years=years, company_limit=limit or None)


@ingest_app.command("chunk")
def ingest_chunk(limit: int = typer.Option(0, help="Limit number of filings (0 = all).")) -> None:
    """Section-aware + parent-child chunk all downloaded filings."""
    from filinglens.ingest.chunk import chunk_all

    chunk_all(limit=limit or None)


@eval_app.command("questions")
def eval_questions(
    tickers: str = typer.Option("", help="Comma-separated tickers (empty = whole universe)."),
    years_back: int = typer.Option(4, help="Annual data points per metric."),
) -> None:
    """Generate the XBRL exact-match numeric eval set."""
    from filinglens.eval.questions import write_numeric_questions

    tlist = [t.strip() for t in tickers.split(",") if t.strip()] or None
    write_numeric_questions(tickers=tlist, years_back=years_back)


if __name__ == "__main__":
    app()
