"""Dense + sparse (BM25) embeddings and cross-encoder reranking, all local via fastembed/ONNX.

Models are loaded lazily so commands that don't need them (e.g. `stats`) start instantly.
"""
from __future__ import annotations

from collections.abc import Sequence

SparseVec = tuple[list[int], list[float]]


class Embedder:
    def __init__(self, dense_model: str, sparse_model: str):
        self.dense_model = dense_model
        self.sparse_model = sparse_model
        self._dense = None
        self._sparse = None

    # -- lazy loaders -----------------------------------------------------
    def _get_dense(self):
        if self._dense is None:
            from fastembed import TextEmbedding
            self._dense = TextEmbedding(self.dense_model)
        return self._dense

    def _get_sparse(self):
        if self._sparse is None:
            from fastembed import SparseTextEmbedding
            self._sparse = SparseTextEmbedding(self.sparse_model)
        return self._sparse

    @property
    def dim(self) -> int:
        from fastembed import TextEmbedding
        for m in TextEmbedding.list_supported_models():
            if m["model"] == self.dense_model:
                return int(m["dim"])
        return len(next(iter(self._get_dense().embed(["probe"]))))

    # -- documents --------------------------------------------------------
    def embed_docs(self, texts: Sequence[str]) -> tuple[list[list[float]], list[SparseVec]]:
        dense = [v.tolist() for v in self._get_dense().embed(list(texts))]
        sparse = [(e.indices.tolist(), e.values.tolist()) for e in self._get_sparse().embed(list(texts))]
        return dense, sparse

    # -- queries ----------------------------------------------------------
    def embed_query(self, query: str) -> tuple[list[float], SparseVec]:
        d = next(iter(self._get_dense().query_embed(query))).tolist()
        sp = next(iter(self._get_sparse().query_embed(query)))
        return d, (sp.indices.tolist(), sp.values.tolist())


class CrossEncoderReranker:
    def __init__(self, model: str):
        self.model = model
        self._enc = None

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        if self._enc is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._enc = TextCrossEncoder(self.model)
        return [float(x) for x in self._enc.rerank(query, list(docs))]
