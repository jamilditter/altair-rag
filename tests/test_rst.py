from altair_rag.ingest.rst import rst_to_sections

SAMPLE = """
.. currentmodule:: altair

.. _top:

Page Title
==========

Intro with :func:`~altair.param` and :ref:`a link <somewhere>` and ``literal``.

.. toctree::
   :maxdepth: 1

   other

First Section
~~~~~~~~~~~~~

.. altair-plot::
    :output: none

    import altair as alt
    ---------
    alt.Chart()

.. note::

   Careful with this command::

       alt.renderers.enable("html")

Sub Section
^^^^^^^^^^^

Some text that is long enough to be kept as a real section body here.

Second Section
~~~~~~~~~~~~~~

Another body paragraph that is also long enough to count as content.
"""


def test_sections_and_paths():
    secs = rst_to_sections(SAMPLE)
    paths = [s.path for s in secs]
    assert ["Page Title"] in paths
    assert ["Page Title", "First Section", "Sub Section"] in paths
    assert ["Page Title", "Second Section"] in paths
    sub = next(s for s in secs if s.title == "Sub Section")
    assert sub.level == 3


def test_directives_become_fences_and_noise_is_dropped():
    body = "\n".join(s.body for s in rst_to_sections(SAMPLE))
    assert "```python" in body and "alt.Chart()" in body
    assert ":output:" not in body
    assert "toctree" not in body and "maxdepth" not in body
    assert "currentmodule" not in body
    assert "Note: Careful" in body and 'alt.renderers.enable("html")' in body


def test_code_underlines_are_not_headings():
    secs = rst_to_sections(SAMPLE)
    assert not any(s.title.startswith("import altair") for s in secs)
    assert "---------" in next(s for s in secs if s.title == "First Section").body


def test_inline_roles_flattened():
    intro = next(s for s in rst_to_sections(SAMPLE) if s.title == "Page Title").body
    assert "`param`" in intro and "a link" in intro and ":func:" not in intro and "``" not in intro
