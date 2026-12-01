from altair_rag.ingest.gallery import parse_example

SRC = '''# /// script
# dependencies = ["altair"]
# ///
"""
Stacked Density Estimates
-------------------------
A description
spanning two lines.
"""
# category: distributions

import altair as alt

alt.Chart()
'''


def test_parse_example():
    ex = parse_example(SRC)
    assert ex.title == "Stacked Density Estimates"
    assert ex.description == "A description spanning two lines."
    assert ex.category == "distributions"
    assert ex.code.startswith("import altair as alt")
    assert "category" not in ex.code and "dependencies" not in ex.code


def test_no_docstring_returns_none():
    assert parse_example("import altair as alt\n") is None
