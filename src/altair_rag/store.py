"""Qdrant: one collection holding a dense vector, a BM25 sparse vector, and metadata payload."""
from __future__ import annotations

import warnings
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from .config import Settings
from .embeddings import SparseVec
from .models import Chunk, Hit

DENSE = "dense"
SPARSE = "bm25"


def make_client(s: Settings) -> QdrantClient:
    if s.qdrant_url:
        return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key)
    s.local_qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(s.local_qdrant_path))  # embedded; single process at a time


def recreate_collection(client: QdrantClient, name: str, dim: int) -> None:
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        # IDF modifier is required for Qdrant/bm25: Qdrant applies IDF at query time.
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for field in ("doc_type", "source"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # embedded mode ignores payload indexes
                client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
        except Exception:
            pass


def upsert(
    client: QdrantClient,
    name: str,
    chunks: Sequence[Chunk],
    dense: Sequence[Sequence[float]],
    sparse: Sequence[SparseVec],
) -> None:
    points = [
        models.PointStruct(
            id=c.id,
            vector={DENSE: list(d), SPARSE: models.SparseVector(indices=sp[0], values=sp[1])},
            payload=c.payload(),
        )
        for c, d, sp in zip(chunks, dense, sparse, strict=True)
    ]
    client.upsert(collection_name=name, points=points, wait=True)


def _filter(doc_type: str | None) -> models.Filter | None:
    if not doc_type:
        return None
    return models.Filter(must=[models.FieldCondition(key="doc_type", match=models.MatchValue(value=doc_type))])


def search(
    client: QdrantClient,
    name: str,
    dense_q: Sequence[float],
    sparse_q: SparseVec,
    *,
    mode: str = "hybrid",
    limit: int = 10,
    prefetch_k: int = 50,
    doc_type: str | None = None,
) -> list[Hit]:
    flt = _filter(doc_type)
    sparse_vec = models.SparseVector(indices=sparse_q[0], values=sparse_q[1])

    if mode == "dense":
        res = client.query_points(name, query=list(dense_q), using=DENSE, limit=limit,
                                  query_filter=flt, with_payload=True)
    elif mode == "sparse":
        res = client.query_points(name, query=sparse_vec, using=SPARSE, limit=limit,
                                  query_filter=flt, with_payload=True)
    elif mode == "hybrid":
        # Two candidate lists, merged server-side with Reciprocal Rank Fusion.
        res = client.query_points(
            name,
            prefetch=[
                models.Prefetch(query=list(dense_q), using=DENSE, limit=prefetch_k, filter=flt),
                models.Prefetch(query=sparse_vec, using=SPARSE, limit=prefetch_k, filter=flt),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return [Hit(id=str(p.id), score=float(p.score), payload=p.payload or {}) for p in res.points]


def count_by_type(client: QdrantClient, name: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in ("user_guide", "gallery", "api", "getting_started", "case_study", "about"):
        n = client.count(name, count_filter=_filter(t), exact=True).count
        if n:
            out[t] = n
    return out
