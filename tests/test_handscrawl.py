import re

import numpy as np
import pytest

from handscrawl import Document, Hand, Style
from handscrawl.__main__ import main
from handscrawl.glyphs import RAW
from handscrawl.markup import Node, parse_document, parse_inline, parse_words
from handscrawl.page import INKS
from handscrawl.writer import Writer


def points(doc):
    return np.vstack([ink.pts for page in doc.pages for ink in page])


@pytest.mark.parametrize("hand", range(12))
def test_every_character_draws_with_every_hand(hand):
    writer = Writer(Hand.random(hand), np.random.default_rng(0))
    for char in RAW:
        box = writer.compose([Node("char", char)])
        assert box.width > 0, char
        for path in box.paths:
            ink = writer.ink(path)
            assert np.isfinite(ink.pts).all() and (ink.width > 0).all(), char


def test_a_repeated_letter_is_never_the_same_shape():
    writer = Writer(Hand.random(3), np.random.default_rng(0))
    shapes = set()
    for _ in range(200):
        path = writer.compose([Node("char", "e")]).paths[0]
        shapes.add((path.pts - path.pts[0]).round(4).tobytes())
    assert len(shapes) == 200


def test_seed_repeats_and_no_seed_does_not():
    hand = Hand.random(4)
    a, b = (points(Document("same words", hand, seed=9)) for _ in range(2))
    assert np.array_equal(a, b)
    c, d = (points(Document("same words", hand)) for _ in range(2))
    assert c.shape != d.shape or not np.allclose(c, d)


def test_hands_differ_and_accept_overrides():
    assert Hand.random(1).slant != Hand.random(2).slant
    assert Hand.random(1, slant=0.3).slant == 0.3
    with pytest.raises(TypeError):
        Hand.random(1, nonsense=1)


@pytest.mark.parametrize("hand", range(8))
def test_text_stays_on_the_page(hand):
    text = "Plenty of ordinary words to fill the lines here. " * 110
    doc = Document(text, Hand.random(hand), Style(line=9), seed=hand)
    assert len(doc.pages) > 1
    p = points(doc)
    assert p.min() > 0 and p[:, 0].max() < doc.w_mm and p[:, 1].max() < doc.h_mm


@pytest.mark.parametrize("hand", range(8))
def test_decimal_point_has_clear_space(hand):
    writer = Writer(Hand.random(hand), np.random.default_rng(hand))
    for _ in range(20):
        box = writer.compose(parse_inline("2.8"))
        dot = min(box.paths, key=lambda p: np.ptp(p.pts, axis=0).sum())
        others = np.vstack([writer.ink(p).pts for p in box.paths if p is not dot])
        gaps = np.hypot(*(others[:, None] - dot.pts[None]).reshape(-1, 2).T)
        assert gaps.min() > writer.hand.pen


def test_markup():
    nodes = parse_inline("x_{t-1}^{2}")
    assert [n.kind for n in nodes] == ["char", "sub", "sup"]
    assert parse_inline("\\frac{a}{\\sqrt{b}}")[0].args[1][0].kind == "sqrt"
    assert [w.strike for w in parse_words("a ~~b~~ c")] == [False, True, False]
    assert len(parse_words("\\frac{a + b}{c} = d")) == 3
    kinds = [b.kind for b in parse_document("# T\n\n- x\n| a | b |\n|---|---|\n| 1 | 2 |\n---\nend")]
    assert kinds == ["heading", "gap", "bullet", "table", "break", "para"]


@pytest.mark.parametrize("text", ["", "   ", "_{", "^{}", "\\frac{a}", "| |", "~~", "x_{a", "{ a b", "\\sqrt{}", "\\frac{}{}"])
def test_odd_input_does_not_crash(text):
    Document(text, Hand.random(1), seed=1)


def test_unknown_character_warns():
    with pytest.warns(UserWarning, match="no letterform"):
        parse_inline("\u6f22")


def test_accents_and_table_overflow():
    assert parse_words("\u00fc")[0].nodes[0].accents == "\u0308"
    rows = "\n".join("| a cell with several words in it | another | 1.5 |" for _ in range(40))
    assert len(Document(rows, Hand.random(1), seed=1).pages) > 1


def test_command_line_outputs(tmp_path, capsys):
    src = tmp_path / "in.txt"
    src.write_text("Caf\u00e9 = 2.5\n---\nPage two", encoding="utf-8")
    pdf = tmp_path / "out.pdf"
    assert main([str(src), "-o", str(pdf), "--dpi", "60"]) == 0
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF") and len(re.findall(rb"/Type /Page\b", data)) == 2
    assert main([str(src), "-o", str(tmp_path / "p.svg")]) == 0
    assert (tmp_path / "p-2.svg").read_text().endswith("</svg>")
    assert main([str(tmp_path / "missing.txt")]) == 1
    assert main([str(src), "-o", str(tmp_path / "x.doc")]) == 1
    capsys.readouterr()


@pytest.mark.parametrize("name", INKS)
def test_pen_colour_reaches_the_page(name):
    doc = Document("ink", Hand.random(1), Style(size="a5", ink=name, dpi=100), seed=1)
    px = np.asarray(doc.images()[0]).reshape(-1, 3).astype(int)
    darkest = px[px.sum(axis=1).argmin()]
    assert np.abs(darkest - INKS[name]).max() < 45
    assert f"rgb{INKS[name]}" in doc.svg()


def test_unknown_pen_is_refused():
    with pytest.raises(ValueError, match="ink must be"):
        Style(ink="nope")
