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


def iter_chunks(tickers: set[str] | None = None, limit: int | None = None, path=None):
    n = 0
    for line in open(path or CHUNKS_PATH):  # open() accepts str or Path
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
    name: str = qs.COLLECTION,
    path=None,
) -> int:
    """Embed + upsert chunks into Qdrant. Returns count indexed."""
    tset = {t.upper() for t in tickers} if tickers else None
    qs.ensure_collection(name, recreate=recreate)

    batch: list[dict] = []
    total = 0

    def flush() -> None:
        nonlocal total
        if not batch:
            return
        embs = embed.embed_texts([c["text"] for c in batch], batch_size=batch_size)
        qs.upsert_chunks(batch, embs, name)
        total += len(batch)
        if total % 5000 < batch_size:
            console.print(f"[cyan]indexed {total} chunks...[/cyan]")
        batch.clear()

    for ch in iter_chunks(tickers=tset, limit=limit, path=path):
        batch.append(ch)
        if len(batch) >= batch_size:
            flush()
    flush()

    console.print(f"[bold green]Indexed {total} chunks -> Qdrant '{name}'[/bold green]")
    return total


CHECKPOINT_PATH = DATA_DIR / "index_checkpoint.json"


def build_index_modal(
    tickers: list[str] | None = None,
    limit: int | None = None,
    batch_size: int = 64,
    resume: bool = False,
    chunks_path=None,
    recreate: bool = True,
    checkpoint: bool = True,
    name: str = qs.COLLECTION,
) -> int:
    """Embed on Modal GPU (BGE-M3), upsert to local Qdrant. Resumable via a checkpoint.

    The long-running local driver can be killed (machine sleep, etc.); with resume=True it
    skips chunks already processed (file order) instead of recreating + re-embedding, so each
    restart advances. `checkpoint=False` (used for the small financials file) avoids touching
    the main text-index checkpoint.
    """
    from filinglens.serving.modal_embed import Embedder, app

    tset = {t.upper() for t in tickers} if tickers else None
    chunks = list(iter_chunks(tickers=tset, limit=limit, path=chunks_path))

    if resume and checkpoint and CHECKPOINT_PATH.exists():
        done = json.loads(CHECKPOINT_PATH.read_text()).get("done", 0)
        qs.ensure_collection(name, recreate=False)
        console.print(f"[yellow]Resuming from chunk {done}/{len(chunks)}[/yellow]")
    else:
        done = 0
        qs.ensure_collection(name, recreate=recreate)

    remaining = chunks[done:]
    console.print(f"[cyan]Embedding {len(remaining)} chunks on Modal GPU...[/cyan]")
    chunk_batches = [remaining[i : i + batch_size] for i in range(0, len(remaining), batch_size)]
    text_batches = [[c["text"] for c in b] for b in chunk_batches]

    total = done
    with app.run():
        embedder = Embedder()
        for cb, embs in zip(chunk_batches, embedder.embed.map(text_batches)):
            qs.upsert_chunks(cb, embs, name)
            total += len(cb)
            if checkpoint:
                CHECKPOINT_PATH.write_text(json.dumps({"done": total}))
            if total % 10000 < batch_size:
                console.print(f"[cyan]indexed {total}/{len(chunks)} chunks...[/cyan]")

    console.print(f"[bold green]Indexed {total} chunks via Modal -> '{name}'[/bold green]")
    return total
