"""Qdrant multivector collection for ColQwen page embeddings (the visual retrieval lane).

ColQwen emits a *set* of per-patch vectors per page (ColBERT-style late interaction), not a single
dense vector — so this collection stores each page as a multivector and scores with MAX_SIM, the
late-interaction comparator. This is a separate collection from the BGE-M3 text chunks
(`filinglens_chunks`): the visual lane retrieves whole rendered pages, not text chunks, so tables
and figures that survive rendering but get mangled in HTML-to-text extraction stay queryable.
"""

from __future__ import annotations

from qdrant_client import models

from filinglens.index import qdrant_store as qs

COLLECTION_PAGES = "filinglens_pages"

# ColQwen2.5 projects each patch token to a 128-d vector; one page = many such vectors.
PAGE_DIM = 128

# A multivector = list of per-patch vectors for one page.
Multivector = list[list[float]]


def ensure_pages_collection(dim: int = PAGE_DIM, *, recreate: bool = False) -> None:
    """Create the multivector page collection (idempotent) with MAX_SIM late interaction.

    MAX_SIM is ColBERT-style scoring: for each query patch take its best-matching page patch, then
    sum — the comparator ColQwen is trained for. Reuses the shared Qdrant client/config.
    """
    c = qs.get_client()
    if recreate and c.collection_exists(COLLECTION_PAGES):
        c.delete_collection(COLLECTION_PAGES)
    if not c.collection_exists(COLLECTION_PAGES):
        c.create_collection(
            COLLECTION_PAGES,
            vectors_config=models.VectorParams(
                size=dim,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        )


def ensure_pages_payload_indexes() -> None:
    """Index ticker for filtered page retrieval (idempotent — ignores 'already exists')."""
    c = qs.get_client()
    try:
        c.create_payload_index(
            COLLECTION_PAGES, field_name="ticker", field_schema=models.PayloadSchemaType.KEYWORD
        )
    except Exception:  # noqa: BLE001 - index already present
        pass


def _ticker_filter(tickers: list[str] | None):
    """Page-level filter over ticker only (the pages collection carries no fiscal-year metadata)."""
    if not tickers:
        return None
    return models.Filter(
        must=[models.FieldCondition(key="ticker", match=models.MatchAny(any=tickers))]
    )


def upsert_pages(pages: list[dict], multivectors: list[Multivector]) -> None:
    """Upsert rendered pages with their ColQwen multivectors (aligned lists).

    Each page dict carries {ticker, accession, page, path, form}; the point id is uuid5 of
    "<accession>::page::<page>" via the shared `_point_id`, so re-embedding a filing is idempotent.
    The whole page dict is stored as the payload.
    """
    c = qs.get_client()
    points = [
        models.PointStruct(
            id=qs._point_id(f"{p['accession']}::page::{p['page']}"),
            vector=mv,
            payload=p,
        )
        for p, mv in zip(pages, multivectors)
    ]
    # wait=False to match the text lane: keeps the upsert loop in step with GPU embedding.
    c.upsert(COLLECTION_PAGES, points=points, wait=False)


def search_pages(
    query_multivector: Multivector, limit: int = 5, tickers: list[str] | None = None
) -> list[dict]:
    """Late-interaction page search: MAX_SIM over the query multivector, optional ticker pre-filter.

    Returns the stored page payloads (each {ticker, accession, page, path, form}) ranked by score.
    """
    res = qs.get_client().query_points(
        COLLECTION_PAGES,
        query=query_multivector,
        limit=limit,
        with_payload=True,
        query_filter=_ticker_filter(tickers),
    )
    return [p.payload for p in res.points]
