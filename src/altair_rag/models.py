from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """One retrievable unit.

    `text` is what the LLM sees. `breadcrumb` (e.g. "User Guide > Interactions > Parameters")
    is prepended only for embedding / reranking, which gives each chunk its context
    without an LLM call.
    """

    source: str          # repo-relative path, or "api/altair.Chart.encode"
    doc_type: str        # user_guide | gallery | api | getting_started | about | case_study
    breadcrumb: str
    text: str
    index: int = 0       # position within the source, makes ids stable
    url: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.source}#{self.index}"))

    @property
    def embed_text(self) -> str:
        return f"{self.breadcrumb}\n\n{self.text}"

    def payload(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "doc_type": self.doc_type,
            "breadcrumb": self.breadcrumb,
            "text": self.text,
            "url": self.url,
            **self.meta,
        }


@dataclass
class Hit:
    id: str
    score: float
    payload: dict[str, Any]

    @property
    def source(self) -> str:
        return self.payload["source"]

    @property
    def rerank_text(self) -> str:
        return f"{self.payload['breadcrumb']}\n\n{self.payload['text']}"
