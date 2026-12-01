"""Corpus construction: repo files -> list[Chunk]."""
from __future__ import annotations

from pathlib import Path

from ..config import Settings
from ..models import Chunk
from .api_ref import iter_api_docs
from .chunking import split_text
from .gallery import parse_example
from .rst import clean_inline, rst_to_sections

SITE = "https://altair-viz.github.io"
TYPE_LABELS = {
    "user_guide": "User Guide",
    "getting_started": "Getting Started",
    "about": "About",
    "case_study": "Case Study",
    "gallery": "Gallery",
    "api": "API Reference",
}
_DOC_DIRS = {
    "user_guide": "user_guide",
    "getting_started": "getting_started",
    "about": "about",
    "case_studies": "case_study",
}


def _rst_url(rel_to_doc: Path) -> str:
    return f"{SITE}/{rel_to_doc.with_suffix('.html').as_posix()}"


def chunks_from_rst(repo: Path, s: Settings) -> list[Chunk]:
    doc_root = repo / "doc"
    out: list[Chunk] = []
    for path in sorted(doc_root.rglob("*.rst")):
        rel = path.relative_to(doc_root)
        doc_type = _DOC_DIRS.get(rel.parts[0])
        if doc_type is None:  # skips releases/, index.rst, etc.
            continue
        idx = 0
        for sec in rst_to_sections(path.read_text(encoding="utf-8")):
            if len(sec.body) < 40:
                continue
            hashes = "#" * min(sec.level, 6)
            header = f"{hashes} {sec.title}"
            crumbs = [TYPE_LABELS[doc_type], *sec.path[:-1]]
            budget = s.max_chunk_chars - len(header) - 20
            for j, piece in enumerate(split_text(sec.body, budget)):
                h = header if j == 0 else f"{header} (continued)"
                out.append(Chunk(
                    source=f"doc/{rel.as_posix()}",
                    doc_type=doc_type,
                    breadcrumb="Altair > " + " > ".join(crumbs),
                    text=f"{h}\n\n{piece}",
                    index=idx,
                    url=_rst_url(rel),
                    meta={"section": sec.title, "altair_ref": s.altair_ref},
                ))
                idx += 1
    return out


def chunks_from_gallery(repo: Path, s: Settings) -> list[Chunk]:
    dirs = ["arguments_syntax"] + (["methods_syntax"] if s.include_methods_syntax else [])
    out: list[Chunk] = []
    for d in dirs:
        for path in sorted((repo / "examples" / d).glob("*.py")):
            if path.name.startswith("_"):
                continue
            ex = parse_example(path.read_text(encoding="utf-8"))
            if ex is None:
                continue
            text = f"# {ex.title}\n\n{clean_inline(ex.description)}\n\n```python\n{ex.code}\n```".replace("\n\n\n", "\n\n")
            source = f"examples/{d}/{path.name}"
            for j, piece in enumerate(split_text(text, s.max_chunk_chars)):
                out.append(Chunk(
                    source=source,
                    doc_type="gallery",
                    breadcrumb=f"Altair > Gallery > {ex.category.replace('_', ' ').title()}",
                    text=piece if j == 0 else f"# {ex.title} (continued)\n\n{piece}",
                    index=j,
                    url=f"{SITE}/gallery/{path.stem}.html",
                    meta={"section": ex.title, "category": ex.category, "altair_ref": s.altair_ref},
                ))
    return out


def chunks_from_api(s: Settings) -> list[Chunk]:
    out: list[Chunk] = []
    for qualname, kind, text in iter_api_docs(s.altair_ref):
        for j, piece in enumerate(split_text(clean_inline(text), s.max_chunk_chars)):
            out.append(Chunk(
                source=f"api/{qualname}",
                doc_type="api",
                breadcrumb=f"Altair > API Reference > {kind}",
                text=piece if j == 0 else f"{qualname} (continued)\n\n{piece}",
                index=j,
                url=None,
                meta={"section": qualname, "kind": kind, "altair_ref": s.altair_ref},
            ))
    return out


def build_chunks(repo: Path, s: Settings, include_api: bool = True) -> list[Chunk]:
    chunks = chunks_from_rst(repo, s) + chunks_from_gallery(repo, s)
    if include_api:
        chunks += chunks_from_api(s)
    return chunks
