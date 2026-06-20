"""Driver for the ColQwen visual lane: render pages -> embed on Modal GPU -> upsert multivectors.

Mirrors build_index_modal but for page images: it renders a few table-heavy 10-Ks locally, fans the
PNG bytes across Modal ColQwen containers via `.map()`, and upserts each page's multivector into the
MAX_SIM page collection. The local driver owns Qdrant (Modal cannot reach a localhost instance).
"""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

from filinglens.index import visual_store as vs

console = Console()


def _png_bytes(path: str) -> bytes:
    return Path(path).read_bytes()


def build_visual_index(tickers: list[str], batch_size: int = 4, recreate: bool = True) -> int:
    """Render the tickers' 10-K pages, ColQwen-embed on Modal, upsert into the page collection."""
    from filinglens.ingest.render_pages import MANIFEST_PATH, render_universe_subset
    from filinglens.serving.modal_colqwen import ColQwenEmbedder, app

    render_universe_subset(tickers)
    pages = [json.loads(line) for line in MANIFEST_PATH.read_text().splitlines() if line.strip()]
    console.print(f"[cyan]embedding {len(pages)} pages with ColQwen on Modal...[/cyan]")

    vs.ensure_pages_collection(recreate=recreate)
    vs.ensure_pages_payload_indexes()

    batches = [pages[i : i + batch_size] for i in range(0, len(pages), batch_size)]
    img_batches = [[_png_bytes(p["path"]) for p in b] for b in batches]

    total = 0
    with app.run():
        embedder = ColQwenEmbedder()
        for recs, mvs in zip(batches, embedder.embed_images.map(img_batches)):
            vs.upsert_pages(recs, mvs)
            total += len(recs)
            if total % 40 < batch_size:
                console.print(f"[cyan]embedded {total}/{len(pages)} pages...[/cyan]")

    console.print(f"[bold green]Indexed {total} pages via ColQwen -> '{vs.COLLECTION_PAGES}'[/bold green]")
    return total


def visual_demo(questions: list[str], k: int = 5, tickers: list[str] | None = None) -> list[dict]:
    """Embed demo queries on Modal once, then MAX_SIM-search the page collection for each."""
    from filinglens.serving.modal_colqwen import ColQwenEmbedder, app

    with app.run():
        qvecs = ColQwenEmbedder().embed_queries.remote(questions)

    out: list[dict] = []
    for q, qv in zip(questions, qvecs):
        pages = vs.search_pages(qv, limit=k, tickers=tickers)
        top = pages[0] if pages else None
        console.print(f"[bold]{q}[/bold]")
        for p in pages:
            console.print(f"  {p['ticker']} {p['accession']} p.{p['page']}")
        out.append({"question": q, "top": top, "pages": pages})
    return out
