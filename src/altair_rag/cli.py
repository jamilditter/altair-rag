from __future__ import annotations

import argparse
import sys
import time

from .config import get_settings

DOC_TYPES = ["user_guide", "gallery", "api", "getting_started", "case_study", "about"]


def cmd_ingest(args) -> None:
    from . import store
    from .embeddings import Embedder
    from .ingest import build_chunks
    from .ingest.fetch import ensure_repo

    s = get_settings()
    print(f"Fetching Altair {s.altair_ref} ...")
    repo = ensure_repo(s, force=args.refresh_repo)
    chunks = build_chunks(repo, s, include_api=not args.no_api)
    counts: dict[str, int] = {}
    for c in chunks:
        counts[c.doc_type] = counts.get(c.doc_type, 0) + 1
    print(f"Built {len(chunks)} chunks: {counts}")

    emb = Embedder(s.dense_model, s.sparse_model)
    client = store.make_client(s)
    store.recreate_collection(client, s.collection, emb.dim)

    bs, t0 = 64, time.time()
    for i in range(0, len(chunks), bs):
        batch = chunks[i : i + bs]
        dense, sparse = emb.embed_docs([c.embed_text for c in batch])
        store.upsert(client, s.collection, batch, dense, sparse)
        print(f"  indexed {min(i + bs, len(chunks))}/{len(chunks)}  ({time.time() - t0:.0f}s)", end="\r")
    print(f"\nDone. Collection '{s.collection}' ready.")


def _print_hits(hits, show_text: bool = False) -> None:
    for i, h in enumerate(hits, 1):
        p = h.payload
        print(f"[{i}] {h.score:.3f}  {p['doc_type']:<15} {h.source}")
        print(f"     {p['breadcrumb']}  ›  {p.get('section', '')}")
        if show_text:
            print("     " + p["text"][:500].replace("\n", "\n     ") + "\n")


def cmd_search(args) -> None:
    from .retrieve import Retriever
    r = Retriever(get_settings())
    hits = r.retrieve(args.query, mode=args.mode, rerank=not args.no_rerank, doc_type=args.doc_type, k=args.k)
    _print_hits(hits, show_text=args.show_text)


def cmd_ask(args) -> None:
    from .pipeline import RAGPipeline
    pipe = RAGPipeline(get_settings())
    ans = pipe.ask(args.question, mode=args.mode, rerank=not args.no_rerank,
                   doc_type=args.doc_type, corrective=args.corrective)
    print(ans.text)
    print("\nSources:")
    for i, h in enumerate(ans.hits, 1):
        print(f"  [{i}] {h.payload['breadcrumb']} › {h.payload.get('section', '')}  {h.payload.get('url') or h.source}")
    if args.trace:
        print("\nTrace:\n  " + "\n  ".join(ans.trace))


def cmd_eval(args) -> None:
    from .evaluate import CONFIGS, evaluate, load_golden, print_report
    from .retrieve import Retriever
    rows = load_golden(args.golden)
    configs = {k: v for k, v in CONFIGS.items() if not args.configs or k in args.configs}
    results = evaluate(Retriever(get_settings()), rows, k=args.k, configs=configs)
    print_report(results, args.k)


def cmd_stats(args) -> None:
    from . import store
    s = get_settings()
    client = store.make_client(s)
    print(f"collection={s.collection} total={client.count(s.collection).count}")
    for t, n in store.count_by_type(client, s.collection).items():
        print(f"  {t:<16}{n}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="altair-rag", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("ingest", help="fetch docs, chunk, embed, and index (recreates the collection)")
    sp.add_argument("--no-api", action="store_true", help="skip API-reference chunks")
    sp.add_argument("--refresh-repo", action="store_true", help="re-clone the Altair repo")
    sp.set_defaults(fn=cmd_ingest)

    def retrieval_opts(sp):
        sp.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default="hybrid")
        sp.add_argument("--no-rerank", action="store_true")
        sp.add_argument("--doc-type", choices=DOC_TYPES)

    sp = sub.add_parser("search", help="retrieval only (no LLM / API key needed)")
    sp.add_argument("query")
    sp.add_argument("-k", type=int, default=6)
    sp.add_argument("--show-text", action="store_true")
    retrieval_opts(sp)
    sp.set_defaults(fn=cmd_search)

    sp = sub.add_parser("ask", help="answer a question with citations")
    sp.add_argument("question")
    sp.add_argument("--corrective", action="store_true", help="grade chunks, rewrite query, check groundedness")
    sp.add_argument("--trace", action="store_true", help="print pipeline steps")
    retrieval_opts(sp)
    sp.set_defaults(fn=cmd_ask)

    sp = sub.add_parser("eval", help="retrieval metrics on the golden set")
    sp.add_argument("--golden", default="eval/golden_set.jsonl")
    sp.add_argument("-k", type=int, default=6)
    sp.add_argument("--configs", nargs="*", help="subset of: dense sparse hybrid hybrid+rerank")
    sp.set_defaults(fn=cmd_eval)

    sp = sub.add_parser("stats", help="chunk counts per doc type")
    sp.set_defaults(fn=cmd_stats)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
