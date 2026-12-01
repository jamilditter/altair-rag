"""Central configuration. Everything is overridable via environment / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # corpus
    altair_repo_url: str = "https://github.com/vega/altair.git"
    altair_ref: str = "v6.3.0"
    include_methods_syntax: bool = False
    data_dir: Path = Path("data")

    # vector db
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    collection: str = "altair_docs"

    # models
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "claude-sonnet-5-5"

    # chunking / retrieval
    max_chunk_chars: int = 1800  # ~450 tokens; stays under bge-small's 512-token window
    prefetch_k: int = 50
    rerank_top_n: int = 30
    final_k: int = 6

    @property
    def repo_dir(self) -> Path:
        return self.data_dir / "altair-src"

    @property
    def local_qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    e = os.getenv
    return Settings(
        altair_ref=e("ALTAIR_REF", "v6.3.0"),
        include_methods_syntax=_bool("INCLUDE_METHODS_SYNTAX", False),
        data_dir=Path(e("DATA_DIR", "data")),
        qdrant_url=e("QDRANT_URL") or None,
        qdrant_api_key=e("QDRANT_API_KEY") or None,
        collection=e("QDRANT_COLLECTION", "altair_docs"),
        dense_model=e("DENSE_MODEL", "BAAI/bge-small-en-v1.5"),
        sparse_model=e("SPARSE_MODEL", "Qdrant/bm25"),
        rerank_model=e("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"),
        llm_model=e("LLM_MODEL", "claude-sonnet-5-5"),
        max_chunk_chars=int(e("MAX_CHUNK_CHARS", "1800")),
        prefetch_k=int(e("PREFETCH_K", "50")),
        rerank_top_n=int(e("RERANK_TOP_N", "30")),
        final_k=int(e("FINAL_K", "6")),
    )
