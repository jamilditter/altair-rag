"""Guards the golden set. Schema checks always run; corpus checks run once you've run `altair-rag ingest`."""
from collections import Counter

import pytest

from altair_rag.config import get_settings
from altair_rag.evaluate import load_golden

GOLDEN = "eval/golden_set.jsonl"
TYPES = {"exact", "conceptual", "multi_hop", "version_trap"}


def test_schema():
    rows = load_golden(GOLDEN)
    assert 30 <= len(rows) <= 60
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    assert len({r["question"] for r in rows}) == len(rows), "duplicate questions"
    for r in rows:
        assert r["type"] in TYPES, r["id"]
        assert r["question"].strip() and r["expected_sources"] and r["evidence"], r["id"]
    counts = Counter(r["type"] for r in rows)
    assert all(counts[t] >= 3 for t in TYPES), f"unbalanced types: {counts}"


@pytest.fixture(scope="module")
def corpus():
    s = get_settings()
    if not (s.repo_dir / "doc").exists():
        pytest.skip("run `altair-rag ingest` first (needs data/altair-src)")
    from altair_rag.ingest import build_chunks

    return build_chunks(s.repo_dir, s)


def test_expected_sources_exist_and_contain_evidence(corpus):
    problems = []
    for r in load_golden(GOLDEN):
        matched = [c for c in corpus if any(e in c.source for e in r["expected_sources"])]
        missing = [e for e in r["expected_sources"] if not any(e in c.source for c in corpus)]
        if missing:
            problems.append(f"{r['id']}: sources not in corpus: {missing}")
        blob = "\n".join(c.text for c in matched).lower()
        absent = [t for t in r["evidence"] if t.lower() not in blob]
        if absent:
            problems.append(f"{r['id']}: evidence {absent} not found in expected sources")
    assert not problems, "\n" + "\n".join(problems)


def test_no_question_is_trivially_answered_by_every_source(corpus):
    # sanity: expected_sources shouldn't be so broad they match >40% of the corpus
    for r in load_golden(GOLDEN):
        frac = sum(any(e in c.source for e in r["expected_sources"]) for c in corpus) / len(corpus)
        assert frac < 0.4, f"{r['id']} expected_sources too broad ({frac:.0%} of corpus)"
