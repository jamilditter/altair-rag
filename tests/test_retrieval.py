def test_sparse_finds_exact_identifier(retriever):
    hits = retriever.retrieve("transform_calculate", mode="sparse", rerank=False, k=1)
    assert hits[0].source == "api/altair.Chart.transform_calculate"


def test_dense_and_hybrid_return_results(retriever):
    for mode in ("dense", "hybrid"):
        hits = retriever.retrieve("brush a region with selection_interval", mode=mode, rerank=False, k=2)
        assert hits and hits[0].source.endswith("parameters.rst")


def test_hybrid_rerank_returns_k(retriever):
    hits = retriever.retrieve("save a chart to png", mode="hybrid", rerank=True, k=2)
    assert len(hits) == 2 and hits[0].source.endswith("saving_charts.rst")


def test_doc_type_filter(retriever):
    for mode in ("dense", "sparse", "hybrid"):
        hits = retriever.retrieve("chart", mode=mode, rerank=False, doc_type="gallery", k=5)
        assert hits and all(h.payload["doc_type"] == "gallery" for h in hits)
