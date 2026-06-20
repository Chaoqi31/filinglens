"""FilingLens command-line entrypoint.

    uv run filinglens ingest universe   # resolve S&P 100 -> CIK
    uv run filinglens ingest facts      # cache XBRL companyfacts (ground truth)
    uv run filinglens ingest filings    # download 10-K/10-Q text
"""

from __future__ import annotations

import os

import typer

app = typer.Typer(no_args_is_help=True, help="FilingLens: SEC multimodal RAG.")
ingest_app = typer.Typer(no_args_is_help=True, help="Data ingestion commands.")
index_app = typer.Typer(no_args_is_help=True, help="Embedding + Qdrant indexing.")
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation commands.")
app.add_typer(ingest_app, name="ingest")
app.add_typer(index_app, name="index")
app.add_typer(eval_app, name="eval")

# Opt-in Arize Phoenix tracing: FILINGLENS_TRACE=1 instruments every LLM call across the run.
if os.getenv("FILINGLENS_TRACE") == "1":
    from filinglens.serving.observability import setup_tracing

    setup_tracing()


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


@ingest_app.command("contextual")
def ingest_contextual(
    ticker: str = typer.Option(..., help="Single company ticker for the contextual A/B."),
) -> None:
    """Prefix one company's chunks with LLM context -> eval/contextual/{ticker}.jsonl."""
    from filinglens.ingest.contextual import build_contextual_chunks

    build_contextual_chunks(ticker)


@ingest_app.command("render-pages")
def ingest_render_pages(
    tickers: str = typer.Option("AAPL,MSFT", help="Comma-separated tickers (table-heavy 10-Ks)."),
    dpi: int = typer.Option(120, help="Render DPI for page PNGs."),
) -> None:
    """Re-fetch 10-K HTML and render pages to PNGs for the ColQwen visual lane."""
    from filinglens.ingest.render_pages import render_universe_subset

    tlist = [t.strip() for t in tickers.split(",") if t.strip()]
    render_universe_subset(tlist, dpi=dpi)


@index_app.command("build")
def index_build(
    tickers: str = typer.Option("", help="Comma-separated tickers (empty = all)."),
    limit: int = typer.Option(0, help="Max chunks (0 = all)."),
    batch_size: int = typer.Option(64, help="Embedding batch size."),
    recreate: bool = typer.Option(True, help="Drop and recreate the collection."),
    modal: bool = typer.Option(False, "--modal", help="Embed on Modal GPU instead of local MPS."),
    collection: str = typer.Option("filinglens_chunks", help="Target Qdrant collection."),
    path: str = typer.Option("", help="Source chunks jsonl (empty = default chunks.jsonl)."),
) -> None:
    """Embed chunks with BGE-M3 and upsert into Qdrant."""
    tlist = [t.strip() for t in tickers.split(",") if t.strip()] or None
    src = path or None
    if modal:
        from filinglens.index.build import build_index_modal

        build_index_modal(
            tickers=tlist, limit=limit or None, batch_size=batch_size,
            chunks_path=src, name=collection,
        )
    else:
        from filinglens.index.build import build_index

        build_index(
            tickers=tlist, limit=limit or None, batch_size=batch_size,
            recreate=recreate, name=collection, path=src,
        )


@index_app.command("build-visual")
def index_build_visual(
    tickers: str = typer.Option("AAPL,MSFT", help="Comma-separated tickers to render + embed."),
    batch_size: int = typer.Option(4, help="Pages per ColQwen batch."),
    recreate: bool = typer.Option(True, help="Drop and recreate the page collection."),
) -> None:
    """Render + ColQwen-embed 10-K pages into the visual (MAX_SIM) collection."""
    from filinglens.index.build_visual import build_visual_index

    tlist = [t.strip() for t in tickers.split(",") if t.strip()]
    build_visual_index(tlist, batch_size=batch_size, recreate=recreate)


@index_app.command("visual-demo")
def index_visual_demo(
    questions: str = typer.Option(..., help="Semicolon-separated demo questions."),
    tickers: str = typer.Option("", help="Restrict retrieval to these tickers."),
    k: int = typer.Option(5, help="Top-k pages."),
) -> None:
    """Embed demo questions with ColQwen and retrieve top pages (visual-lane smoke)."""
    from filinglens.index.build_visual import visual_demo

    qlist = [q.strip() for q in questions.split(";") if q.strip()]
    tlist = [t.strip() for t in tickers.split(",") if t.strip()] or None
    visual_demo(qlist, k=k, tickers=tlist)


@eval_app.command("run")
def eval_run(
    variant: str = typer.Option(
        "hybrid",
        help="Variant: dense|hybrid|rerank|filter|filter_rerank|hyde|crag|decompose|router.",
    ),
    n: int = typer.Option(200, help="Number of sampled questions."),
    k: int = typer.Option(6, help="Top-k retrieved chunks."),
    seed: int = typer.Option(0, help="Sampling seed."),
    think: bool = typer.Option(False, help="Enable LLM thinking (DeepSeek)."),
    critic: bool = typer.Option(False, help="Post-generation grounding check (abstain if unsupported)."),
) -> None:
    """Run one ablation variant and write its metrics."""
    from filinglens.eval.run import run_variant

    run_variant(variant=variant, n=n, k=k, seed=seed, think=think, critic=critic)


@eval_app.command("ragas")
def eval_ragas(
    variant: str = typer.Option("filter", help="Retrieval variant to evaluate."),
    n: int = typer.Option(20, help="Number of sampled questions."),
    k: int = typer.Option(6, help="Top-k retrieved chunks."),
    seed: int = typer.Option(0, help="Sampling seed."),
) -> None:
    """Compute RAGAS generation-quality metrics for a variant."""
    from filinglens.eval.ragas_eval import evaluate

    evaluate(variant=variant, n=n, k=k, seed=seed)


@eval_app.command("financebench")
def eval_financebench(
    limit: int = typer.Option(40, help="Max overlapping FinanceBench rows to score."),
    variant: str = typer.Option("filter", help="Retrieval variant for each query."),
) -> None:
    """Run the public FinanceBench benchmark on our indexed-company overlap."""
    from filinglens.eval.financebench import evaluate

    evaluate(limit=limit, variant=variant)


@eval_app.command("contextual-ab")
def eval_contextual_ab(
    tickers: str = typer.Option(..., help="Comma-separated contextualized tickers, e.g. AAPL,JPM."),
    n: int = typer.Option(0, help="Cap questions (0 = all eligible)."),
    k: int = typer.Option(6, help="Top-k retrieved chunks."),
) -> None:
    """A/B baseline vs contextual collection on the subset's questions."""
    from filinglens.eval.contextual_ab import evaluate

    tlist = [t.strip() for t in tickers.split(",") if t.strip()]
    evaluate(tickers=tlist, n=n or None, k=k)


@eval_app.command("table")
def eval_table() -> None:
    """Print the ablation table from all completed runs."""
    from filinglens.eval.run import ablation_table

    print(ablation_table())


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
