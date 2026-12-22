"""Turn source text into small trees the writer can draw.

Inline:  x_{1}  x^{2}  \\frac{a}{b}  \\sqrt{x}  ~~crossed out~~  **underlined**
Block:   # heading   ## subheading   - bullet   | a | b |   ---  (page break)
"""
from __future__ import annotations

import re
import unicodedata
import warnings
from dataclasses import dataclass, field

from .glyphs import ACCENTS, ALIASES, BELOW, RAW, REPLACE


@dataclass
class Node:
    kind: str                       # char, sub, sup, frac, sqrt
    char: str = ""
    accents: str = ""
    args: list = field(default_factory=list)


@dataclass
class Word:
    nodes: list
    strike: bool = False
    underline: bool = False


@dataclass
class Block:
    kind: str                       # para, heading, subheading, bullet, table, gap, break
    words: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    indent: int = 0


def normalise(text: str) -> str:
    for old, new in REPLACE.items():
        text = text.replace(old, new)
    text = text.replace("\u02d9", "\u0307").replace("\t", "    ")
    return unicodedata.normalize("NFD", text)


def _group(text: str, i: int):
    """Return (contents, next index) of the {...} starting at i, or None."""
    if i >= len(text) or text[i] != "{":
        return None
    depth = 0
    for j in range(i, len(text)):
        depth += (text[j] == "{") - (text[j] == "}")
        if depth == 0:
            return text[i + 1 : j], j + 1
    return None


_missing: set = set()


def parse_inline(text: str) -> list:
    nodes, i = [], 0
    while i < len(text):
        c = text[i]
        if c in "_^" and (g := _group(text, i + 1)):
            nodes.append(Node("sub" if c == "_" else "sup", args=[parse_inline(g[0])]))
            i = g[1]
            continue
        if text.startswith("\\frac", i) and (a := _group(text, i + 5)) and (b := _group(text, a[1])):
            nodes.append(Node("frac", args=[parse_inline(a[0]), parse_inline(b[0])]))
            i = b[1]
            continue
        if text.startswith("\\sqrt", i) and (g := _group(text, i + 5)):
            nodes.append(Node("sqrt", args=[parse_inline(g[0])]))
            i = g[1]
            continue
        i += 1
        if c in ACCENTS or c in BELOW:
            if nodes and nodes[-1].kind == "char":
                nodes[-1].accents += c
            continue
        c = ALIASES.get(c, c)
        if c == " ":
            nodes.append(Node("char", " "))
        elif c in RAW:
            nodes.append(Node("char", c))
        elif not unicodedata.category(c).startswith("C"):
            if c not in _missing:
                _missing.add(c)
                warnings.warn(f"no letterform for {c!r} (U+{ord(c):04X}); writing '?'", stacklevel=2)
            nodes.append(Node("char", "?"))
    return nodes


def split_words(text: str) -> list:
    """Split on spaces, except inside braces."""
    out, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth = max(0, depth + (c == "{") - (c == "}"))
        if c == " " and depth == 0:
            out.append(text[start:i])
            start = i + 1
    out.append(text[start:])
    # An unclosed brace must not swallow the rest of the paragraph.
    return [w for w in (text.split(" ") if depth else out) if w]


def parse_words(text: str) -> list:
    words = []
    strike = underline = False
    for piece in re.split(r"(~~|\*\*)", normalise(text)):
        if piece == "~~":
            strike = not strike
        elif piece == "**":
            underline = not underline
        else:
            for w in split_words(piece):
                nodes = parse_inline(w)
                if nodes:
                    words.append(Word(nodes, strike, underline))
    return words


def parse_document(text: str) -> list:
    blocks, table = [], None
    for raw in text.replace("\r\n", "\n").split("\n"):
        line = raw.rstrip()
        body = line.lstrip()
        if body.startswith("|") and body.endswith("|") and len(body) > 1:
            cells = [c.strip() for c in body[1:-1].split("|")]
            if table is None:
                table = Block("table")
                blocks.append(table)
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                table.rows.append([parse_words(c) for c in cells])
            continue
        table = None
        indent = (len(line) - len(body)) // 2
        if not body:
            blocks.append(Block("gap"))
        elif body == "---":
            blocks.append(Block("break"))
        elif body.startswith("## "):
            blocks.append(Block("subheading", parse_words(body[3:])))
        elif body.startswith("# "):
            blocks.append(Block("heading", parse_words(body[2:])))
        elif body.startswith("- "):
            blocks.append(Block("bullet", parse_words(body[2:]), indent=indent))
        else:
            blocks.append(Block("para", parse_words(body), indent=indent))
    return blocks
