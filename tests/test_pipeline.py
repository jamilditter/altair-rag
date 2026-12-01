from altair_rag.config import Settings
from altair_rag.pipeline import RAGPipeline, parse_json


def make(retriever, replies):
    from conftest import StubLLM
    llm = StubLLM(replies)
    return RAGPipeline(Settings(collection="t", final_k=3), retriever=retriever, llm=llm), llm


def test_baseline_makes_one_llm_call(retriever):
    pipe, llm = make(retriever, {"documentation assistant": ["Use add_params [1]."]})
    ans = pipe.ask("how do I brush with selection_interval")
    assert ans.text == "Use add_params [1]." and llm.calls == ["documentation assistant"]


def test_corrective_rewrites_then_regenerates_when_ungrounded(retriever):
    pipe, llm = make(retriever, {
        "grade retrieved": ['{"relevant": []}', '{"relevant": [1, 2]}'],  # first pass finds nothing relevant
        "Rewrite the user's question": ["selection_interval add_params"],
        "documentation assistant": ["first draft", "second draft"],
        "fully supported": ['{"grounded": false, "unsupported": "invented a parameter"}'],
    })
    ans = pipe.ask("brush stuff", corrective=True)
    assert ans.text == "second draft"
    assert len(ans.hits) == 2
    joined = " | ".join(ans.trace)
    assert "rewrote query" in joined and "regenerated once" in joined


def test_parse_json_is_forgiving():
    assert parse_json('Sure! {"relevant": [1]} hope that helps', {}) == {"relevant": [1]}
    assert parse_json("no json here", {"x": 1}) == {"x": 1}
