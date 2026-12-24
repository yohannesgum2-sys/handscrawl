"""Command line: handscrawl notes.txt -o notes.pdf"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import Document, Hand, Style, __version__
from .page import INKS, PAPERS, SIZES


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="handscrawl", description="Turn text into realistic handwriting.")
    p.add_argument("input", help="text file to write out, or - for standard input")
    p.add_argument("-o", "--output", default="handwriting.pdf", help=".pdf, .png, .jpg or .svg")
    p.add_argument("--hand", type=int, metavar="N", help="which writer: the same number is the same person")
    p.add_argument("--seed", type=int, help="repeat an exact result")
    p.add_argument("--paper", choices=PAPERS, default="plain")
    p.add_argument("--ink", choices=INKS, default="blue", help="pen colour")
    p.add_argument("--page", choices=SIZES, default="a4", help="paper size")
    p.add_argument("--size", type=float, default=2.1, metavar="MM", help="height of a small letter")
    p.add_argument("--line", type=float, default=8.0, metavar="MM", help="line spacing")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--mistakes", type=float, default=0, metavar="P",
                   help="chance per word of a crossed-out slip, e.g. 0.02")
    p.add_argument("--scan", action="store_true", help="look like a scanned page")
    g = p.add_argument_group("writer (random unless set)")
    g.add_argument("--slant", type=float, help="-0.2 leans left, 0.4 leans right")
    g.add_argument("--cursive", type=float, help="0 prints, 1 joins letters")
    g.add_argument("--loops", type=float, help="0 plain, 1 loopy")
    g.add_argument("--mess", type=float, help="0 tidy, 1 normal, 2 messy")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args(argv)

    fresh = lambda: int(np.random.SeedSequence().entropy % 10**6)
    number = fresh() if a.hand is None else a.hand
    seed = fresh() if a.seed is None else a.seed
    try:
        text = sys.stdin.read() if a.input == "-" else Path(a.input).read_text(encoding="utf-8-sig")
        hand = Hand.random(number, slant=a.slant, cursive=a.cursive, loops=a.loops, mess=a.mess)
        style = Style(size=a.page, paper=a.paper, ink=a.ink, x_height=a.size, line=a.line,
                      mistakes=a.mistakes, scan=a.scan, dpi=a.dpi)
        files = Document(text, hand, style, seed=seed).save(a.output)
    except (OSError, ValueError) as err:
        print(f"handscrawl: {err}", file=sys.stderr)
        return 1
    print("\n".join(map(str, files)))
    print(f"writer: --hand {number}   exact copy: --hand {number} --seed {seed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
