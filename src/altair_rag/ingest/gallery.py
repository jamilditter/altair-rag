"""Parse Altair gallery examples (examples/arguments_syntax/*.py)."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

_CATEGORY = re.compile(r"^#\s*category:\s*(.+)$", re.M)


@dataclass
class Example:
    title: str
    description: str
    category: str
    code: str


def parse_example(src: str) -> Example | None:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    doc = ast.get_docstring(tree)
    if not doc or not tree.body:
        return None

    first = tree.body[0]
    lines = src.splitlines()
    rest = "\n".join(lines[first.end_lineno:]) if isinstance(first, ast.Expr) else src

    cat = _CATEGORY.search(rest)
    category = cat.group(1).strip() if cat else "uncategorized"
    code = _CATEGORY.sub("", rest).strip()

    doc_lines = doc.splitlines()
    title = doc_lines[0].strip()
    body = doc_lines[1:]
    if body and set(body[0].strip()) <= {"-", "="}:
        body = body[1:]
    description = " ".join(" ".join(body).split())
    return Example(title, description, category, code)
