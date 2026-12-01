# altair-rag

A document-QA / knowledge-base assistant over the **Altair (Python)** docs, built around **hybrid search**
(dense + BM25, fused with RRF, then cross-encoder reranked), with an optional **corrective / self-RAG-style loop**.

```
git repo ──► parse ──► chunk ──► embed (dense + BM25) ──► Qdrant
                                                            │
question ──► embed ──► dense ┐                              │
                             ├─ RRF fusion ─► rerank ─► top-k ─► LLM ─► cited answer
                    BM25   ──┘                                       └─(optional) grade → rewrite → groundedness check
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # add ANTHROPIC_API_KEY (only needed for `ask`)

altair-rag ingest               # clones vega/altair @ v6.3.0, builds ~1.2k chunks, embeds, indexes (few minutes on CPU)
altair-rag stats
altair-rag search "how do I add an interval selection" --show-text   # retrieval only, no API key
altair-rag ask "How do I link two charts with a shared brush?"
altair-rag ask "How do I use selection_single?" --corrective --trace
altair-rag eval                 # dense vs sparse vs hybrid vs hybrid+rerank on eval/golden_set.jsonl
pytest                          # offline tests (fake embedder, in-memory Qdrant, stub LLM)
```

First run downloads three small ONNX models (~200 MB total) from HuggingFace via fastembed.
Qdrant runs **embedded** in `./data/qdrant` by default. For a server instead: `docker compose up -d` and set `QDRANT_URL=http://localhost:6333`.

## Layout

```
src/altair_rag/
  config.py        settings (env / .env)
  models.py        Chunk, Hit
  ingest/
    fetch.py       shallow-clone vega/altair at a pinned tag
    rst.py         RST -> sections (altair-plot/code-block -> fences, admonitions, roles flattened)
    gallery.py     examples/*.py -> title, description, category, code
    api_ref.py     API reference from installed altair via introspection
    chunking.py    code-fence-aware splitter
    __init__.py    build_chunks(): the corpus
  embeddings.py    fastembed dense + BM25 sparse + cross-encoder reranker (lazy-loaded)
  store.py         Qdrant collection (dense + sparse named vectors), hybrid query via RRF
  retrieve.py      Retriever: modes dense | sparse | hybrid, optional rerank, doc_type filter
  llm.py           Anthropic wrapper
  pipeline.py      generate with citations; optional corrective loop
  evaluate.py      hit@k / MRR per retrieval config
  cli.py           ingest | search | ask | eval | stats
eval/golden_set.jsonl   19 starter questions (exact / conceptual / multi_hop / version_trap)
tests/                  offline unit + integration tests
```

## Design decisions worth knowing

- **Three content types, three chunking strategies.** User guide: one chunk per section (split further only if too long),
  keeping code attached to its introducing sentence. Gallery: one chunk per example (title + description + code).
  API: one chunk per method/function (signature + docstring).
- **Breadcrumbs for context.** Each chunk is embedded as `breadcrumb + text` (e.g. `Altair > User Guide > Parameters > Conditions`),
  a cheap alternative to LLM-generated contextual chunking. Upgrade path: generate a 1-2 sentence summary per chunk and prepend it.
- **BM25 uses Qdrant's IDF modifier**, so document-frequency stats update automatically as you add chunks.
- **Pinned corpus version.** `ALTAIR_REF=v6.3.0`; every chunk carries `altair_ref`. API chunks come from the *installed*
  `altair` package, so keep it matching the pinned ref (a warning is printed if not).
- **Gallery "methods syntax" duplicates are skipped** by default (`INCLUDE_METHODS_SYNTAX=true` to include them).
  `configure_*` API methods are skipped (≈100 near-identical setters).
- **The corrective loop is opt-in** because it costs 2-4 extra LLM calls per question.

## Development

`make lint test` runs exactly what CI runs (GitHub Actions, Python 3.10 and 3.12). Tests are fully offline.
See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licensing note

This repo is MIT-licensed and contains **no Altair documentation**: `ingest` clones `vega/altair` (BSD-3-Clause) at runtime into
`data/`, which is git-ignored.

## Known gaps / next steps

1. **Grow the golden set** to 30-50 questions, and add answer-quality evaluation (faithfulness / relevance, e.g. Ragas or an LLM judge).
   Add a no-retrieval baseline to confirm retrieval beats the model's memory, especially on the version-trap questions.
2. Run `altair-rag eval`, read the misses, then tune one thing at a time: `MAX_CHUNK_CHARS`, `PREFETCH_K`, `RERANK_TOP_N`, `FINAL_K`, embedding model.
3. Overlap between chunks is currently zero (sections are self-contained); try small overlap for long prose sections.
4. Log every query + retrieved chunks + answer for failure analysis.
5. Optional: add the Vega-Lite docs as a second source for multi-hop questions; LangGraph if you want the corrective loop as an explicit state graph.
6. Gallery/user-guide URLs are best-effort reconstructions of the docs site paths; the `source` path is authoritative.
