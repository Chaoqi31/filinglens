"""Anthropic Contextual Retrieval: prepend a situating blurb to every chunk before embedding.

A 1,200-char child chunk pulled mid-filing loses its anchors — which company, which fiscal
year, which statement — so the embedding drifts and retrieval mis-ranks. Anthropic's Contextual
Retrieval fixes this by prefixing each chunk with a short LLM-written context that names the
filing it sits in. We build prefixes for ONE company here (cheap A/B), reusing a per-filing
summary so the per-chunk LLM call stays tiny. Indexing is a separate GPU step.

Subset-validation workflow (one company, baseline vs contextual):
  1. uv run filinglens ingest contextual --ticker AAPL      # writes eval/contextual/AAPL.jsonl
  2. embed that file into a SEPARATE collection 'filinglens_contextual' (a build step, not here)
  3. eval AAPL's questions against 'filinglens_contextual' and compare to the baseline run.
Full-corpus contextualization is a costly separate job and is out of scope for this module.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from rich.console import Console

from filinglens import llm
from filinglens.config import EVAL_DATA_DIR
from filinglens.index.build import iter_chunks
from filinglens.ingest.universe import load_resolved_universe

console = Console()
CONTEXTUAL_COLLECTION = "filinglens_contextual"
CONTEXTUAL_DIR = EVAL_DATA_DIR / "contextual"

_SYSTEM = (
    "You situate an excerpt within its SEC filing so it can be retrieved on its own. "
    "Reply with one 50-100 token sentence naming the company, fiscal period, and the "
    "statement or section the excerpt belongs to. No preamble, no quotes."
)


def contextualize_text(chunk_text: str, doc_summary: str) -> str:
    """Return a one-sentence context prefix locating `chunk_text` inside its filing."""
    prompt = (
        f"Filing:\n{doc_summary}\n\n"
        f"Excerpt (truncated):\n{chunk_text[:800]}\n\n"
        "Write the situating context sentence."
    )
    return llm.complete(prompt, _SYSTEM, max_tokens=160, think=False).strip()


def _doc_summary(filing_chunks: list[dict], company_name: str) -> str:
    """One-line filing description + its section list, reused across the filing's chunks."""
    sample = filing_chunks[0]
    sections = sorted({c["section"] for c in filing_chunks})
    return (
        f"{company_name} ({sample['ticker']}) {sample['form']}, accession {sample['accession']}. "
        f"Sections present: {', '.join(sections)}."
    )


def build_contextual_chunks(ticker: str) -> int:
    """Prefix every chunk of one company with LLM context -> eval/contextual/{ticker}.jsonl.

    Groups chunks by filing so the doc summary (and its section list) is computed once per
    filing and reused, keeping each per-chunk LLM call small. Output rows keep the original
    chunk schema with `text` replaced by `prefix + '\\n' + original text`, so the standard
    embed/upsert path indexes them unchanged (into a separate collection).
    """
    tic = ticker.upper()
    names = {c["ticker"].upper(): c["name"] for c in load_resolved_universe()}
    company_name = names.get(tic, tic)

    by_filing: dict[str, list[dict]] = {}
    for ch in iter_chunks(tickers={tic}):
        by_filing.setdefault(ch["accession"], []).append(ch)
    if not by_filing:
        console.print(f"[yellow]No chunks found for {tic} in chunks.jsonl[/yellow]")
        return 0

    CONTEXTUAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CONTEXTUAL_DIR / f"{tic}.jsonl"
    # Resumable at filing granularity: skip filings already fully written (survives a killed run).
    done_accns: set[str] = set()
    if out_path.exists():
        done_accns = {
            json.loads(line)["accession"] for line in out_path.read_text().splitlines() if line.strip()
        }
    written = 0
    with out_path.open("a") as out:
        for accession, chunks in by_filing.items():
            if accession in done_accns:
                continue
            summary = _doc_summary(chunks, company_name)
            # Parallelize the per-chunk LLM calls within a filing (8 workers); the filing is fully
            # written before the next, so the filing-granularity resume above stays correct.
            with ThreadPoolExecutor(max_workers=8) as pool:
                prefixes = list(pool.map(lambda ch: contextualize_text(ch["text"], summary), chunks))
            for ch, prefix in zip(chunks, prefixes):
                out.write(json.dumps({**ch, "text": f"{prefix}\n{ch['text']}"}) + "\n")
                written += 1
            console.print(f"[cyan]{tic} {accession}: contextualized {len(chunks)} chunks[/cyan]")

    console.print(
        f"[green]Wrote {written} contextual chunks for {tic} -> {out_path}[/green]\n"
        f"[dim]Next: embed into '{CONTEXTUAL_COLLECTION}', then eval {tic} vs baseline.[/dim]"
    )
    return written
