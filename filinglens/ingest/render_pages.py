"""Render filing HTML to page images for the ColQwen visual-retrieval lane.

ColQwen embeds whole *pages* (late-interaction over image patches), so the text-chunk corpus is
useless to it — it needs PNGs. We re-fetch each 10-K's HTML via edgartools and rasterize it with
PyMuPDF (tables render as legible text; external chart images become "[image]" placeholders, which
is acceptable). A sidecar pages.jsonl maps every page back to its filing so the indexer/eval can
resolve a retrieved page -> (ticker, accession, form). Local + CPU-only; no GPU here.
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz  # PyMuPDF
from edgar import Company, set_identity
from rich.console import Console

from filinglens.config import PAGES_DIR, settings

console = Console()
MANIFEST_PATH = PAGES_DIR / "pages.jsonl"


def _filing_dir(ticker: str, accession: str) -> Path:
    # Mirror download.py: '.'->'-' so share-class tickers (e.g. BRK.B) stay path-safe.
    d = PAGES_DIR / ticker.replace(".", "-") / accession
    d.mkdir(parents=True, exist_ok=True)
    return d


def _existing_pages(d: Path) -> set[int]:
    # Ignore exFAT/macOS '._*' AppleDouble sidecars so resume counts only real renders.
    return {int(p.stem.split("_")[1]) for p in d.glob("page_*.png") if not p.name.startswith("._")}


def render_filing(ticker: str, accession: str | None = None, dpi: int = 120) -> list[dict]:
    """Render a company's 10-K (latest if accession is None) to page PNGs. Returns page records.

    Resumable: pages already on disk are not re-rendered (but are still emitted in the records).
    """
    set_identity(settings.sec_user_agent)
    filings = Company(ticker).get_filings(form="10-K")
    f = filings.latest() if accession is None else filings.filter(accession_number=accession)[0]
    accession = f.accession_no
    out_dir = _filing_dir(ticker, accession)
    done = _existing_pages(out_dir)

    doc = fitz.open(stream=f.html().encode("utf-8"), filetype="html")
    records: list[dict] = []
    for i in range(doc.page_count):
        path = out_dir / f"page_{i:03d}.png"
        if i not in done:
            doc[i].get_pixmap(dpi=dpi).save(path)
        records.append(
            {"ticker": ticker, "accession": accession, "form": f.form, "page": i, "path": str(path)}
        )
    doc.close()
    console.print(f"[green]{ticker} {accession}: {len(records)} pages ({len(done)} cached)[/green]")
    return records


def render_universe_subset(tickers: list[str], dpi: int = 120) -> int:
    """Render several table-heavy 10-Ks and (re)write pages.jsonl. Returns total pages rendered."""
    all_records: list[dict] = []
    for ticker in tickers:
        try:
            all_records.extend(render_filing(ticker, dpi=dpi))
        except Exception as exc:  # noqa: BLE001 - skip a bad filing, keep the rest
            console.print(f"[red]{ticker} failed: {exc}[/red]")

    with MANIFEST_PATH.open("w") as fh:
        for r in all_records:
            fh.write(json.dumps(r) + "\n")
    console.print(f"[bold green]Rendered {len(all_records)} pages -> {MANIFEST_PATH}[/bold green]")
    return len(all_records)
