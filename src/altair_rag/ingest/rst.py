"""Minimal reStructuredText -> sectioned Markdown-ish text.

We deliberately avoid a full docutils/Sphinx build (Altair uses custom directives such as
`altair-plot`). Instead we convert the handful of constructs that matter for retrieval:
code-bearing directives become fenced code blocks, admonitions become "Note: ...", pure
layout directives are dropped, inline roles are flattened, and headings define sections.
"""
from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass

CODE_DIRECTIVES = {"altair-plot", "code-block", "code", "sourcecode"}
ADMONITIONS = {
    "note", "warning", "tip", "seealso", "important", "caution",
    "versionadded", "versionchanged", "deprecated",
}
DROP_DIRECTIVES = {
    "toctree", "currentmodule", "module", "autosummary", "autoclass", "automodule",
    "altair-object-table", "altair-minigallery", "altair-code-ref", "altair-theme",
    "altair-gallery", "raw", "image", "figure", "grid", "rst-class", "role", "include",
}

_DIRECTIVE = re.compile(r"^(?P<indent>[ ]*)\.\. (?P<name>[A-Za-z][\w:-]*)::[ ]*(?P<arg>.*)$")
_LABEL = re.compile(r"^[ ]*\.\. _[^:]+:.*$")
_OPTION = re.compile(r"^[ ]*:[\w-]+:.*$")
_ADORN_CHARS = set("=-~^\"'`#*+:._")


@dataclass
class Section:
    level: int
    title: str
    path: list[str]   # titles from the page title down to this section (inclusive)
    body: str


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _gather_block(lines: list[str], start: int, parent_indent: int) -> tuple[list[str], int]:
    """Collect following lines that are blank or indented deeper than parent_indent."""
    j = start
    block: list[str] = []
    while j < len(lines) and (lines[j].strip() == "" or _indent(lines[j]) > parent_indent):
        block.append(lines[j])
        j += 1
    while block and block[-1].strip() == "":
        block.pop()
        j -= 1
    return block, j


def _strip_options(block: list[str]) -> list[str]:
    k = 0
    while k < len(block) and _OPTION.match(block[k]):
        k += 1
    return block[k:]


def _fence(content: list[str], lang: str = "") -> list[str]:
    body = textwrap.dedent("\n".join(content)).strip("\n")
    return ["", f"```{lang}", *body.split("\n"), "```", ""]


def convert_directives(text: str) -> list[str]:
    lines = text.expandtabs(4).split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]

        if _LABEL.match(line):
            i += 1
            continue

        m = _DIRECTIVE.match(line)
        if m:
            name, arg, ind = m["name"].lower(), m["arg"].strip(), len(m["indent"])
            block, i = _gather_block(lines, i + 1, ind)
            if name in CODE_DIRECTIVES:
                lang = "python" if name == "altair-plot" else (arg or "python")
                out += _fence(_strip_options(block), lang)
            elif name in ADMONITIONS:
                raw = textwrap.dedent("\n".join(_strip_options(block))).strip()
                inner = "\n".join(convert_directives(raw)).strip()
                label = name.capitalize()
                out += ["", f"{label}: {(arg + ' ' + inner).strip()}", ""]
            elif name in DROP_DIRECTIVES:
                pass
            else:
                raw = textwrap.dedent("\n".join(_strip_options(block))).strip()
                inner = "\n".join(convert_directives(raw)).strip()
                if inner:
                    out += ["", inner, ""]
            continue

        if line.lstrip().startswith(".. "):  # comment / substitution definition
            i += 1
            continue

        stripped = line.rstrip()
        if stripped.endswith("::") and not stripped.lstrip().startswith(("..", "|")):
            # literal block marker
            ind = _indent(line)
            j = i + 1
            while j < len(lines) and lines[j].strip() == "":
                j += 1
            if j < len(lines) and _indent(lines[j]) > ind:
                block, nxt = _gather_block(lines, j, ind)
                if stripped.strip() != "::":
                    out.append(stripped[:-1])  # "Example::" -> "Example:"
                out += _fence(block)
                i = nxt
                continue
            out.append(stripped[:-1] if stripped.strip() != "::" else "")
            i += 1
            continue

        out.append(line)
        i += 1
    return out


_ROLE = re.compile(r":(?:[\w-]+:)*[\w-]+:`([^`]+)`")
_EXT_LINK = re.compile(r"`([^`<]+?)\s*<([^>]+)>`_{1,2}")


def _flatten_role(m: re.Match) -> str:
    raw = m.group(1)
    role = m.group(0).split("`", 1)[0]
    if "<" in raw and raw.endswith(">"):
        title, target = raw.rsplit("<", 1)
        label = title.strip() or target[:-1]
    else:
        label = raw
        if label.startswith("~"):
            label = label[1:].split(".")[-1]
        label = label.lstrip("~")
    if role in {":ref:", ":doc:", ":term:"}:
        return label
    return f"`{label}`"


_NAMED_REF = re.compile(r"`([^`]+)`_{1,2}(?!\w)")


def clean_inline(line: str) -> str:
    """Flatten inline RST markup. Safe to call on multi-line prose (not on code)."""
    line = _EXT_LINK.sub(r"\1 (\2)", line)
    line = _NAMED_REF.sub(r"`\1`", line)
    line = _ROLE.sub(_flatten_role, line)
    line = re.sub(r"``([^`]+)``", r"`\1`", line)
    return line


def _is_adorn(s: str) -> bool:
    t = s.strip()
    return len(t) >= 3 and len(set(t)) == 1 and t[0] in _ADORN_CHARS and s == s.lstrip()


def rst_to_sections(text: str) -> list[Section]:
    lines = convert_directives(text)

    sections: list[Section] = []
    styles: list[tuple[str, str]] = []
    path: list[str] = []
    cur_level, cur_title = 0, ""
    body: list[str] = []

    def flush() -> None:
        b = "\n".join(body).strip()
        if b:
            sections.append(Section(cur_level, cur_title, list(path), b))

    in_fence = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            in_fence = not in_fence
        heading = None
        if not in_fence:
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            nxt2 = lines[i + 2] if i + 2 < len(lines) else ""
            if _is_adorn(line) and nxt.strip() and not _is_adorn(nxt) and nxt2.strip() == line.strip():
                heading = (("over", line.strip()[0]), nxt.strip(), 3)
            elif (
                line.strip() and line == line.lstrip() and not _is_adorn(line)
                and _is_adorn(nxt) and len(nxt.strip()) >= len(line.strip()) - 4  # real docs have slightly short underlines
                and not line.startswith(("```", "|", "-", "*"))
            ):
                heading = (("under", nxt.strip()[0]), line.strip(), 2)
        if heading:
            style, title, consumed = heading
            flush()
            if style not in styles:
                styles.append(style)
            level = styles.index(style) + 1
            path = path[: level - 1] + [clean_inline(title)]
            cur_level, cur_title = level, path[-1]
            body = []
            i += consumed
            continue
        body.append(clean_inline(line) if not in_fence and not line.startswith("```") else line)
        i += 1
    flush()
    return sections
