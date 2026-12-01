"""Retrieval evaluation: does the right source show up in the top-k, and how high?

Metrics (per config): hit@k (any expected source in top-k) and MRR@k.
Relevance is judged by substring match of `expected_sources` against each chunk's `source`.
Run this after every change to chunking / models / fusion so you're never tuning blind.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .retrieve import Retriever

CONFIGS: dict[str, dict] = {
    "dense": dict(mode="dense", rerank=False),
    "sparse": dict(mode="sparse", rerank=False),
    "hybrid": dict(mode="hybrid", rerank=False),
    "hybrid+rerank": dict(mode="hybrid", rerank=True),
}


def load_golden(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(json.loads(line))
    return rows


def first_hit_rank(hits, expected: list[str]) -> int | None:
    for i, h in enumerate(hits):
        if any(e in h.source for e in expected):
            return i
    return None


def evaluate(retriever: Retriever, rows: list[dict], k: int = 6, configs: dict[str, dict] | None = None) -> dict:
    configs = configs or CONFIGS
    results: dict[str, dict] = {}
    for name, kw in configs.items():
        per_q = []
        for row in rows:
            hits = retriever.retrieve(row["question"], k=k, **kw)
            rank = first_hit_rank(hits, row["expected_sources"])
            per_q.append({
                "id": row["id"], "type": row.get("type", "?"), "question": row["question"],
                "rank": rank, "top_sources": [h.source for h in hits[:3]],
            })
        results[name] = {
            "hit": sum(r["rank"] is not None for r in per_q) / len(per_q),
            "mrr": sum((1 / (r["rank"] + 1)) if r["rank"] is not None else 0 for r in per_q) / len(per_q),
            "per_question": per_q,
        }
    return results


def print_report(results: dict, k: int, show_misses_for: str | None = None) -> None:
    print(f"\nRetrieval eval (k={k})")
    print(f"{'config':<16}{'hit@k':>8}{'MRR':>8}")
    for name, r in results.items():
        print(f"{name:<16}{r['hit']:>8.2f}{r['mrr']:>8.2f}")

    types = sorted({q["type"] for q in next(iter(results.values()))["per_question"]})
    print("\nhit@k by question type")
    print(f"{'config':<16}" + "".join(f"{t:>14}" for t in types))
    for name, r in results.items():
        by = defaultdict(list)
        for q in r["per_question"]:
            by[q["type"]].append(q["rank"] is not None)
        print(f"{name:<16}" + "".join(f"{sum(by[t]) / len(by[t]):>14.2f}" for t in types))

    target = show_misses_for or list(results)[-1]
    misses = [q for q in results[target]["per_question"] if q["rank"] is None]
    if misses:
        print(f"\nMisses for '{target}' (start your failure analysis here):")
        for q in misses:
            print(f"  [{q['id']}] {q['question']}\n      got: {q['top_sources']}")
