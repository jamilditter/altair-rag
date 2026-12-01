"""Answer generation, plus an optional corrective (self-RAG-style) loop.

Baseline:    retrieve -> generate
Corrective:  retrieve -> grade chunks -> (rewrite query + retrieve again if too few relevant)
             -> generate -> groundedness check -> (regenerate once if unsupported claims)
Every extra step is an LLM call, so the loop is opt-in (`--corrective`).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .config import Settings, get_settings
from .llm import LLM
from .models import Hit
from .retrieve import Retriever

GENERATE_SYSTEM = """You are a documentation assistant for the Altair data-visualization library (Python). \
The documentation you are given is for Altair {ref}.

Rules:
- Answer using ONLY the numbered context passages. Do not fill gaps from memory.
- Cite passages inline like [1] or [2][3] right after the claims they support.
- Prefer minimal, runnable code taken from or consistent with the passages.
- If a passage says an API is deprecated or replaced, use the replacement and briefly say so.
- If the passages do not contain the answer, say you could not find it in the docs and name what is missing."""

GRADE_SYSTEM = """You grade retrieved documentation passages for relevance to a question. \
Return ONLY JSON: {"relevant": [<numbers of passages that help answer the question>]}"""

REWRITE_SYSTEM = """Rewrite the user's question as a short keyword search query for the Altair (Python) documentation. \
Use likely API names and terms (e.g. add_params, selection_interval, mark_bar). Return ONLY the query."""

GROUNDED_SYSTEM = """You check whether an answer is fully supported by the given context passages. \
Every factual or code claim must be supported. Return ONLY JSON: \
{"grounded": true|false, "unsupported": "<short description of unsupported claims, or empty>"}"""

MIN_RELEVANT = 2


@dataclass
class Answer:
    text: str
    hits: list[Hit]
    trace: list[str] = field(default_factory=list)


def format_context(hits: list[Hit], max_chars: int | None = None) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        text = h.payload["text"]
        if max_chars:
            text = text[:max_chars]
        loc = h.payload.get("url") or h.source
        parts.append(f"[{i}] ({h.payload['breadcrumb']} | {loc})\n{text}")
    return "\n\n".join(parts)


def parse_json(raw: str, default):
    m = re.search(r"\{.*\}|\[.*\]", raw, re.S)
    if not m:
        return default
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return default


class RAGPipeline:
    def __init__(self, settings: Settings | None = None, retriever: Retriever | None = None, llm: LLM | None = None):
        self.s = settings or get_settings()
        self.retriever = retriever or Retriever(self.s)
        self.llm = llm or LLM(self.s.llm_model)

    # -- steps ------------------------------------------------------------
    def _generate(self, question: str, hits: list[Hit], extra: str = "") -> str:
        system = GENERATE_SYSTEM.format(ref=self.s.altair_ref)
        user = f"Context passages:\n\n{format_context(hits)}\n\nQuestion: {question}{extra}"
        return self.llm.complete(system, user)

    def _grade(self, question: str, hits: list[Hit]) -> list[int]:
        raw = self.llm.complete(
            GRADE_SYSTEM,
            f"Question: {question}\n\nPassages:\n\n{format_context(hits, max_chars=600)}",
            max_tokens=200,
        )
        parsed = parse_json(raw, {})
        nums = parsed.get("relevant", []) if isinstance(parsed, dict) else []
        return [n - 1 for n in nums if isinstance(n, int) and 1 <= n <= len(hits)]

    def _grounded(self, hits: list[Hit], answer: str) -> tuple[bool, str]:
        raw = self.llm.complete(
            GROUNDED_SYSTEM,
            f"Context passages:\n\n{format_context(hits)}\n\nAnswer:\n{answer}",
            max_tokens=300,
        )
        d = parse_json(raw, {})
        d = d if isinstance(d, dict) else {}
        return bool(d.get("grounded", True)), str(d.get("unsupported", ""))

    # -- public -----------------------------------------------------------
    def ask(
        self,
        question: str,
        *,
        mode: str = "hybrid",
        rerank: bool = True,
        doc_type: str | None = None,
        corrective: bool = False,
    ) -> Answer:
        kw = dict(mode=mode, rerank=rerank, doc_type=doc_type)
        trace: list[str] = []
        hits = self.retriever.retrieve(question, **kw)
        trace.append(f"retrieved {len(hits)} chunks")

        if corrective:
            relevant = self._grade(question, hits)
            trace.append(f"graded: {len(relevant)}/{len(hits)} relevant")
            if len(relevant) < MIN_RELEVANT:
                rewritten = self.llm.complete(REWRITE_SYSTEM, question, max_tokens=60).strip().strip('"')
                trace.append(f"rewrote query -> {rewritten!r}")
                seen = {h.id for h in hits}
                more = [h for h in self.retriever.retrieve(rewritten, **kw) if h.id not in seen]
                hits = (hits + more)[: self.s.final_k * 2]
                relevant = self._grade(question, hits)
                trace.append(f"re-graded: {len(relevant)}/{len(hits)} relevant")
            # If grading finds nothing, fall back to the top chunks and let the generator abstain.
            hits = [hits[i] for i in relevant] or hits[:3]

        text = self._generate(question, hits)

        if corrective:
            ok, unsupported = self._grounded(hits, text)
            trace.append(f"groundedness: {'ok' if ok else 'FAILED - ' + unsupported}")
            if not ok:
                text = self._generate(
                    question, hits,
                    extra=f"\n\nA reviewer found claims not supported by the context: {unsupported}. "
                          "Rewrite the answer using only supported claims.",
                )
                trace.append("regenerated once")
        return Answer(text=text, hits=hits, trace=trace)
