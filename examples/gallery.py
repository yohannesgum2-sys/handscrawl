"""Draw the README pictures: many writers, and one writer repeating a word."""
import sys
from pathlib import Path

from PIL import Image

from handscrawl import Document, Hand, Style
from handscrawl.page import INKS

OUT = Path(__file__).parent
TEXT = ("The quick brown fox jumps over the lazy dog, then sits down and thinks about it for a while. "
        "Error = 3.45 - 2.80 = 0.65")


def strip(text, hand, rows, seed, **style):
    doc = Document(text, hand, Style(margin_top=2, margin_left=12, margin_right=60, **style), seed=seed)
    page = doc.images()[0]
    return page.crop((0, 0, int(page.width * 0.78), int(rows * 8 * doc.style.dpi / 25.4)))


def stack(images, path):
    sheet = Image.new("RGB", (max(i.width for i in images), sum(i.height for i in images)), "white")
    y = 0
    for i in images:
        sheet.paste(i, (0, y))
        y += i.height
    sheet.save(path)


if __name__ == "__main__":
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    stack([strip(TEXT, Hand.random(n), 2.9, 5) for n in range(first, first + 6)], OUT / "writers.png")
    stack([strip("banana letter needed " * 6, Hand.random(first), 3, 5)], OUT / "repeats.png")
    stack([strip(f"This one is written with the {pen} pen.", Hand.random(first), 1.9, 5, ink=pen)
           for pen in INKS], OUT / "colors.png")
