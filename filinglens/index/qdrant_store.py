"""Qdrant collection: named dense + sparse vectors, hybrid retrieval via RRF.

One collection holds both BGE-M3 dense vectors and BGE-M3 learned-sparse vectors under named
slots. Baseline retrieval uses dense only; the hybrid ablation fuses dense + sparse with
Reciprocal Rank Fusion through Qdrant's Query API. Point IDs are derived from chunk IDs
(uuid5) so re-indexing is idempotent.
"""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient, models

from filinglens.config import settings
from filinglens.index.embed import DENSE_DIM

DENSE = "dense"
SPARSE = "sparse"
COLLECTION = "filinglens_chunks"


def get_client() -> QdrantClient:
    # Generous timeout: bulk upserts can briefly block on disk flush under heavy ingest.
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=120)


def ensure_collection(name: str = COLLECTION, *, recreate: bool = False) -> None:
    c = get_client()
    if recreate and c.collection_exists(name):
        c.delete_collection(name)
    if not c.collection_exists(name):
        c.create_collection(
            name,
            vectors_config={DENSE: models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams()},
        )


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def upsert_chunks(chunks: list[dict], embeddings: list[dict], name: str = COLLECTION) -> None:
    """chunks: payload dicts (must include 'id'); embeddings: [{dense, sparse}] aligned."""
    c = get_client()
    points = []
    for ch, emb in zip(chunks, embeddings):
        points.append(
            models.PointStruct(
                id=_point_id(ch["id"]),
                vector={
                    DENSE: emb["dense"],
                    SPARSE: models.SparseVector(
                        indices=emb["sparse"]["indices"], values=emb["sparse"]["values"]
                    ),
                },
                payload={
                    "chunk_id": ch["id"],
                    "accession": ch["accession"],
                    "ticker": ch["ticker"],
                    "form": ch["form"],
                    "section": ch["section"],
                    "text": ch["text"],
                },
            )
        )
    # wait=False: Qdrant ingests asynchronously so the loop keeps pace with GPU embedding
    # (avoids upstream back-pressure / request timeouts during bulk load).
    c.upsert(name, points=points, wait=False)


def indexed_tickers(name: str = COLLECTION) -> set[str]:
    """Distinct ticker values currently in the collection (so eval only scores covered firms)."""
    c = get_client()
    try:
        res = c.facet(collection_name=name, key="ticker", limit=500)
        return {h.value for h in res.hits}
    except Exception:  # noqa: BLE001 - fall back to a scroll if facet is unavailable
        tickers: set[str] = set()
        offset = None
        while True:
            pts, offset = c.scroll(name, with_payload=["ticker"], limit=2000, offset=offset)
            for p in pts:
                tickers.add(p.payload["ticker"])
            if offset is None:
                break
        return tickers


def _meta_filter(
    tickers: list[str] | None = None,
    fiscal_year: int | None = None,
    statement_type: str | None = None,
):
    """Build a payload filter over ticker / fiscal_year / statement_type (None = unconstrained).

    A fiscal_year pin is applied ONLY to financial-statement chunks (whose year is exact); narrative
    chunks pass through regardless, since their period-of-report year is approximate for off-cycle
    filers — so pinning a year narrows to the right single-period statement without dropping prose.
    """
    must: list = []
    if tickers:
        must.append(models.FieldCondition(key="ticker", match=models.MatchAny(any=tickers)))
    if statement_type:
        must.append(
            models.FieldCondition(key="statement_type", match=models.MatchValue(value=statement_type))
        )
    if fiscal_year is not None:
        must.append(
            models.Filter(
                should=[
                    models.FieldCondition(key="fiscal_year", match=models.MatchValue(value=fiscal_year)),
                    models.FieldCondition(
                        key="statement_type", match=models.MatchValue(value="narrative")
                    ),
                ]
            )
        )
    return models.Filter(must=must) if must else None


def dense_search(
    query_emb: dict,
    limit: int = 20,
    name: str = COLLECTION,
    tickers: list[str] | None = None,
    fiscal_year: int | None = None,
    statement_type: str | None = None,
) -> list[dict]:
    """Baseline retrieval: dense vector only, optional ticker / fiscal-year / statement pre-filter."""
    res = get_client().query_points(
        name,
        query=query_emb["dense"],
        using=DENSE,
        limit=limit,
        with_payload=True,
        query_filter=_meta_filter(tickers, fiscal_year, statement_type),
    )
    return [p.payload for p in res.points]


def hybrid_search(
    query_emb: dict,
    limit: int = 20,
    prefetch_limit: int = 50,
    name: str = COLLECTION,
    tickers: list[str] | None = None,
    fiscal_year: int | None = None,
    statement_type: str | None = None,
) -> list[dict]:
    """Hybrid retrieval: dense + sparse prefetch fused with RRF, optional ticker/year/statement filter."""
    qfilter = _meta_filter(tickers, fiscal_year, statement_type)
    res = get_client().query_points(
        name,
        prefetch=[
            models.Prefetch(
                query=query_emb["dense"], using=DENSE, limit=prefetch_limit, filter=qfilter
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=query_emb["sparse"]["indices"], values=query_emb["sparse"]["values"]
                ),
                using=SPARSE,
                limit=prefetch_limit,
                filter=qfilter,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
        query_filter=qfilter,
    )
    return [p.payload for p in res.points]


def ensure_payload_indexes(name: str = COLLECTION) -> None:
    """Create payload indexes for filtered retrieval (idempotent — ignores 'already exists')."""
    c = get_client()
    for field, schema in (
        ("ticker", models.PayloadSchemaType.KEYWORD),
        ("statement_type", models.PayloadSchemaType.KEYWORD),
        ("fiscal_year", models.PayloadSchemaType.INTEGER),
    ):
        try:
            c.create_payload_index(name, field_name=field, field_schema=schema)
        except Exception:  # noqa: BLE001 - index already present
            pass


def backfill_metadata(name: str = COLLECTION, batch: int = 2000) -> int:
    """Add fiscal_year + statement_type to existing points via set_payload — no re-embedding.

    Groups each scroll page by (fiscal_year, statement_type) so it's a few set_payload calls per
    page, not one per point. Returns the number of points updated.
    """
    from collections import defaultdict

    from filinglens.index.metadata import derive, load_manifest

    c = get_client()
    manifest = load_manifest()
    offset = None
    total = 0
    while True:
        pts, offset = c.scroll(
            name, with_payload=["chunk_id", "accession"], limit=batch, offset=offset
        )
        groups: dict[tuple, list] = defaultdict(list)
        for p in pts:
            meta = derive(p.payload["chunk_id"], p.payload.get("accession", ""), manifest)
            groups[(meta["fiscal_year"], meta["statement_type"])].append(p.id)
            total += 1
        for (fy, stmt), ids in groups.items():
            payload: dict = {"statement_type": stmt}
            if fy is not None:
                payload["fiscal_year"] = fy
            c.set_payload(name, payload=payload, points=ids, wait=False)
        if offset is None:
            break
    ensure_payload_indexes(name)
    return total
