"""Hybrid retrieval: dense + BM25 -> RRF fusion -> cross-encoder rerank."""
from __future__ import annotations

from . import store
from .config import Settings, get_settings
from .embeddings import CrossEncoderReranker, Embedder
from .models import Hit


class Retriever:
    def __init__(self, settings: Settings | None = None, client=None, embedder=None, reranker=None):
        self.s = settings or get_settings()
        self.client = client or store.make_client(self.s)
        self.embedder = embedder or Embedder(self.s.dense_model, self.s.sparse_model)
        self.reranker = reranker or CrossEncoderReranker(self.s.rerank_model)

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "hybrid",       # dense | sparse | hybrid
        rerank: bool = True,
        doc_type: str | None = None,
        k: int | None = None,
    ) -> list[Hit]:
        k = k or self.s.final_k
        dense_q, sparse_q = self.embedder.embed_query(query)
        fetch = max(self.s.rerank_top_n, k) if rerank else k
        hits = store.search(
            self.client, self.s.collection, dense_q, sparse_q,
            mode=mode, limit=fetch, prefetch_k=self.s.prefetch_k, doc_type=doc_type,
        )
        if rerank and len(hits) > 1:
            scores = self.reranker.rerank(query, [h.rerank_text for h in hits])
            hits = [Hit(h.id, sc, h.payload) for h, sc in sorted(zip(hits, scores, strict=True), key=lambda t: -t[1])]
        return hits[:k]
