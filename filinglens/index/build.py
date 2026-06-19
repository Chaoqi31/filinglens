"""Build the Qdrant index from chunks.jsonl: embed in batches, upsert.

Embedding is local (BGE-M3 on MPS/GPU) so this is $0 API cost. Supports indexing the full
corpus or a ticker/limit subset for fast iteration. Resumable in the sense that re-running
recreates the collection cleanly; for incremental adds, pass recreate=False.
"""

from __future__ import annotations

import json

from rich.console import Console

from filinglens.config import DATA_DIR
from filinglens.index import embed
from filinglens.index import qdrant_store as qs

console = Console()
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"


def iter_chunks(tickers: set[str] | None = None, limit: int | None = None):
    n = 0
    for line in CHUNKS_PATH.open():
        if not line.strip():
            continue
        ch = json.loads(line)
        if tickers and ch["ticker"] not in tickers:
            continue
        yield ch
        n += 1
        if limit and n >= limit:
            return


def build_index(
    tickers: list[str] | None = None,
    limit: int | None = None,
    batch_size: int = 64,
    recreate: bool = True,
) -> int:
    """Embed + upsert chunks into Qdrant. Returns count indexed."""
    tset = {t.upper() for t in tickers} if tickers else None
    qs.ensure_collection(recreate=recreate)

    batch: list[dict] = []
    total = 0

    def flush() -> None:
        nonlocal total
        if not batch:
            return
        embs = embed.embed_texts([c["text"] for c in batch], batch_size=batch_size)
        qs.upsert_chunks(batch, embs)
        total += len(batch)
        if total % 5000 < batch_size:
            console.print(f"[cyan]indexed {total} chunks...[/cyan]")
        batch.clear()

    for ch in iter_chunks(tickers=tset, limit=limit):
        batch.append(ch)
        if len(batch) >= batch_size:
            flush()
    flush()

    console.print(f"[bold green]Indexed {total} chunks -> Qdrant '{qs.COLLECTION}'[/bold green]")
    return total


def build_index_modal(
    tickers: list[str] | None = None, limit: int | None = None, batch_size: int = 64
) -> int:
    """Embed on Modal GPU (BGE-M3 on A100), upsert to local Qdrant. Returns count indexed."""
    from filinglens.serving.modal_embed import Embedder, app

    tset = {t.upper() for t in tickers} if tickers else None
    chunks = list(iter_chunks(tickers=tset, limit=limit))
    console.print(f"[cyan]Embedding {len(chunks)} chunks on Modal A100...[/cyan]")
    qs.ensure_collection(recreate=True)

    chunk_batches = [chunks[i : i + batch_size] for i in range(0, len(chunks), batch_size)]
    text_batches = [[c["text"] for c in b] for b in chunk_batches]

    total = 0
    with app.run():
        embedder = Embedder()
        for cb, embs in zip(chunk_batches, embedder.embed.map(text_batches)):
            qs.upsert_chunks(cb, embs)
            total += len(cb)
            if total % 10000 < batch_size:
                console.print(f"[cyan]indexed {total}/{len(chunks)} chunks...[/cyan]")

    console.print(f"[bold green]Indexed {total} chunks via Modal -> '{qs.COLLECTION}'[/bold green]")
    return total
