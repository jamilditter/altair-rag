"""Offline fakes so the whole pipeline is testable without model downloads or an API key."""
import re
import zlib

import pytest
from qdrant_client import QdrantClient

from altair_rag import store
from altair_rag.config import Settings
from altair_rag.models import Chunk


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _h(tok: str, mod: int) -> int:
    return zlib.crc32(tok.encode()) % mod


class FakeEmbedder:
    dim = 64

    def _dense(self, text):
        v = [0.0] * self.dim
        for t in _tokens(text):
            v[_h(t, self.dim)] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / n for x in v]

    def _sparse(self, text):
        counts: dict[int, float] = {}
        for t in _tokens(text):
            counts[_h(t, 100_000)] = counts.get(_h(t, 100_000), 0) + 1.0
        return list(counts), list(counts.values())

    def embed_docs(self, texts):
        return [self._dense(t) for t in texts], [self._sparse(t) for t in texts]

    def embed_query(self, q):
        return self._dense(q), self._sparse(q)


class FakeReranker:
    def rerank(self, query, docs):
        q = set(_tokens(query))
        return [float(len(q & set(_tokens(d)))) for d in docs]


class StubLLM:
    """Returns scripted replies keyed by a substring of the system prompt."""

    def __init__(self, replies: dict[str, list[str]]):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.calls: list[str] = []

    def complete(self, system, user, max_tokens=0):
        for key, queue in self.replies.items():
            if key in system:
                self.calls.append(key)
                return queue.pop(0) if len(queue) > 1 else queue[0]
        raise AssertionError(f"unexpected LLM call: {system[:60]}")


CHUNKS = [
    Chunk("doc/user_guide/interactions/parameters.rst", "user_guide", "Altair > User Guide",
          "Use selection_interval and add_params to brush a region of a scatter plot.", 0),
    Chunk("api/altair.Chart.transform_calculate", "api", "Altair > API Reference",
          "transform_calculate adds a calculated field using a Vega expression string.", 0),
    Chunk("examples/arguments_syntax/simple_bar_chart.py", "gallery", "Altair > Gallery",
          "A simple bar chart with mark_bar and encode x and y.", 0),
    Chunk("doc/user_guide/saving_charts.rst", "user_guide", "Altair > User Guide",
          "Save charts to png svg or html files with chart.save.", 0),
]


@pytest.fixture
def retriever():
    from altair_rag.retrieve import Retriever
    s = Settings(collection="t", final_k=3, rerank_top_n=4, prefetch_k=10)
    client = QdrantClient(":memory:")
    emb = FakeEmbedder()
    store.recreate_collection(client, s.collection, emb.dim)
    dense, sparse = emb.embed_docs([c.embed_text for c in CHUNKS])
    store.upsert(client, s.collection, CHUNKS, dense, sparse)
    return Retriever(s, client=client, embedder=emb, reranker=FakeReranker())
