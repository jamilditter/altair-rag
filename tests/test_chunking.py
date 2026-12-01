from altair_rag.ingest.chunking import split_text


def test_short_text_untouched():
    assert split_text("hello\n\nworld", 100) == ["hello\n\nworld"]


def test_code_block_kept_whole_and_attached_to_intro():
    code = "```python\n" + "\n".join(f"x{i} = {i}" for i in range(10)) + "\n```"
    text = "Intro paragraph.\n\n" + "filler " * 40 + "\n\nHere is the code:\n\n" + code
    chunks = split_text(text, 400)
    holder = [c for c in chunks if "x0 = 0" in c]
    assert len(holder) == 1 and "x9 = 9" in holder[0]
    assert "Here is the code:" in holder[0]


def test_oversize_code_block_split_into_valid_fences():
    code = "```python\n" + "\n".join(f"line_{i} = {i}" for i in range(200)) + "\n```"
    chunks = split_text(code, 500)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 500
        assert c.startswith("```python") and c.rstrip().endswith("```")


def test_all_chunks_respect_limit_for_prose():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(30))
    assert all(len(c) <= 400 for c in split_text(text, 400))
