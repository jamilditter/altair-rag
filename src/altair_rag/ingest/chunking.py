"""Code-aware text splitting.

Rules: never split inside a fenced code block unless the block alone exceeds the limit;
keep an intro paragraph ("...as follows:") attached to the code block that follows it.
"""
from __future__ import annotations


def _blocks(text: str) -> list[str]:
    """Split into paragraphs and fenced code blocks."""
    blocks: list[str] = []
    cur: list[str] = []
    in_fence = False
    for line in text.split("\n"):
        if line.startswith("```"):
            if not in_fence:
                if cur:
                    blocks.append("\n".join(cur))
                cur = [line]
                in_fence = True
            else:
                cur.append(line)
                blocks.append("\n".join(cur))
                cur = []
                in_fence = False
            continue
        if in_fence:
            cur.append(line)
        elif line.strip() == "":
            if cur:
                blocks.append("\n".join(cur))
                cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append("\n".join(cur) + ("\n```" if in_fence else ""))
    return [b for b in blocks if b.strip()]


def _split_oversize(block: str, limit: int) -> list[str]:
    """Break a single block that is longer than `limit`."""
    if block.startswith("```"):
        lines = block.split("\n")
        opener = lines[0]
        inner = lines[1:-1] if lines[-1].startswith("```") else lines[1:]
        wrap = len(opener) + 5
        parts, cur, size = [], [], 0
        for ln in inner:
            while len(ln) > limit - wrap:  # pathological long line
                parts.append([ln[: limit - wrap]])
                ln = ln[limit - wrap:]
            if size + len(ln) + 1 > limit - wrap and cur:
                parts.append(cur)
                cur, size = [], 0
            cur.append(ln)
            size += len(ln) + 1
        if cur:
            parts.append(cur)
        return [opener + "\n" + "\n".join(p) + "\n```" for p in parts]
    # prose: split on lines, then hard-slice
    out, cur, size = [], [], 0
    for ln in block.split("\n"):
        while len(ln) > limit:
            if cur:
                out.append("\n".join(cur))
                cur, size = [], 0
            out.append(ln[:limit])
            ln = ln[limit:]
        if size + len(ln) + 1 > limit and cur:
            out.append("\n".join(cur))
            cur, size = [], 0
        cur.append(ln)
        size += len(ln) + 1
    if cur:
        out.append("\n".join(cur))
    return out


def split_text(text: str, max_chars: int) -> list[str]:
    text = text.strip("\n")
    if not text.strip():
        return []
    if len(text) <= max_chars:
        return [text]

    units: list[str] = []
    for b in _blocks(text):
        if (
            units
            and b.startswith("```")
            and units[-1].rstrip().endswith(":")
            and not units[-1].startswith("```")
            and len(units[-1]) + len(b) + 2 <= max_chars
        ):
            units[-1] += "\n\n" + b
        else:
            units.append(b)

    pieces: list[str] = []
    for u in units:
        pieces.extend(_split_oversize(u, max_chars) if len(u) > max_chars else [u])

    chunks: list[str] = []
    cur = ""
    for p in pieces:
        if cur and len(cur) + len(p) + 2 > max_chars:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks
