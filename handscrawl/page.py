"""Lay words out on paper and export the pages."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path as FilePath

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .hand import Hand
from .markup import Block, Word, parse_document, parse_words
from .writer import Box, Ink, Writer

INKS = {
    "blue": (28, 42, 132), "black": (32, 32, 38), "red": (178, 30, 40), "green": (18, 98, 62),
    "purple": (92, 38, 140), "pink": (205, 50, 120), "orange": (212, 98, 20), "teal": (10, 112, 122),
}
SIZES = {"a4": (210.0, 297.0), "a5": (148.0, 210.0), "letter": (215.9, 279.4)}
PAPERS = ("plain", "ruled", "grid")


@dataclass
class Style:
    """Page settings. Lengths are millimetres."""
    size: str = "a4"
    paper: str = "plain"
    ink: str | tuple = "blue"
    x_height: float = 2.1
    line: float = 8.0
    margin_left: float = 23.0
    margin_right: float = 13.0
    margin_top: float = 22.0
    margin_bottom: float = 14.0
    mistakes: float = 0.0        # chance per word of a crossed-out false start
    scan: bool = False           # look like a scan instead of clean paper
    dpi: int = 200

    def __post_init__(self):
        if self.size not in SIZES:
            raise ValueError(f"size must be one of {', '.join(SIZES)}")
        if self.paper not in PAPERS:
            raise ValueError(f"paper must be one of {', '.join(PAPERS)}")
        if isinstance(self.ink, str):
            if self.ink not in INKS:
                raise ValueError(f"ink must be one of {', '.join(INKS)} or an (r, g, b) tuple")
            self.ink = INKS[self.ink]
        if min(self.x_height, self.line, self.dpi) <= 0:
            raise ValueError("x_height, line and dpi must be positive")


class Document:
    def __init__(self, text: str, hand: Hand | None = None, style: Style | None = None,
                 seed: int | None = None):
        self.hand = hand or Hand.random()
        self.style = style or Style()
        self.rng = np.random.default_rng(seed)
        self.writer = Writer(self.hand, self.rng)
        self.w_mm, self.h_mm = SIZES[self.style.size]
        self.pages: list[list[Ink]] = [[]]      # ink in mm, y down
        self.y = self.style.margin_top
        self.creep = 0.0                        # left edge wanders down the page
        for block in parse_document(text):
            self._block(block)

    # -------------------------------------------------------------- blocks
    @property
    def _full(self):
        return self.w_mm - self.style.margin_left - self.style.margin_right

    def _new_page(self):
        self.pages.append([])
        self.y = self.style.margin_top
        self.creep = 0.0

    def _block(self, b: Block):
        st = self.style
        if b.kind == "break":
            self._new_page()
        elif b.kind == "gap":
            if self.y > st.margin_top:
                self.y += st.line if st.paper != "plain" else st.line * 0.6
        elif b.kind == "table":
            self._table(b)
        else:
            head = b.kind in ("heading", "subheading")
            scale = {"heading": 1.28, "subheading": 1.1}.get(b.kind, 1.0) * st.x_height
            indent = b.indent * 5.0
            words = b.words
            if b.kind == "bullet":
                words = parse_words("-" if self.hand.seed % 2 else "\u2022") + words
            lines = self._wrap(words, (self._full - indent) / scale, 2.4 if b.kind == "bullet" else 0)
            for i, line in enumerate(lines):
                hang = 5.0 if b.kind == "bullet" and i else 0
                self._line(line, st.margin_left + indent + hang, scale, underline=head)

    def _wrap(self, words: list, width: float, hang: float = 0, slips: bool = True) -> list:
        """Greedy wrapping of already-written words: [[(x, box, word)]]."""
        h, rng = self.hand, self.rng
        lines, line, x = [], [], 0.0
        queue = []
        for w in words:
            if slips and self.style.mistakes and not w.strike and rng.random() < self.style.mistakes:
                if wrong := self.writer.slip(w):
                    queue.append(wrong)
            queue.append(w)
        for w in queue:
            box = self.writer.word(w)
            room = width - (hang if lines else 0)
            # People squeeze a last word in rather than measuring the margin.
            if line and x + box.width > room + min(0.6, 0.02 * room):
                lines.append(line)
                line, x = [], 0.0
            line.append((x, box, w))
            x += box.width + h.word_gap * float(np.clip(np.exp(rng.normal(0, 0.2)), 0.72, 1.7))
        if line:
            lines.append(line)
        return lines

    def _line(self, line: list, left: float, scale: float, underline=False):
        st, rng = self.style, self.rng
        top = max(b.top for _, b, _ in line) * scale
        bottom = min(b.bottom for _, b, _ in line) * scale
        # Leave more room for fractions, in whole rows on lined paper.
        above = max(0.0, top - st.line * 0.72)
        if st.paper != "plain" and above:
            above = np.ceil(above / st.line - 0.15) * st.line
        base = self.y + st.line + above
        if base - bottom > self.h_mm - st.margin_bottom and self.pages[-1]:
            self._new_page()
            base = self.y + st.line + above
        self._place(line, left, base, scale, underline)
        below = max(0.0, -bottom - st.line * 0.2)
        if st.paper != "plain" and below:
            below = np.ceil(below / st.line - 0.15) * st.line
        self.y = base + below + (rng.normal(0, 0.12) * self.hand.drift if st.paper == "plain" else 0)

    def _place(self, line, left, base, scale, underline=False, calm=1.0):
        st, rng, h = self.style, self.rng, self.hand
        self.creep = 0.8 * self.creep + rng.normal(0, 0.55) * h.drift
        x0 = left + self.creep * calm
        guide = {"plain": 1.0, "ruled": 0.45, "grid": 0.45}[st.paper] * h.drift * calm
        slope = rng.normal(0.002, 0.0055) * guide
        knots = np.cumsum(rng.normal(0, 0.2, 12)) * guide
        knots -= knots.mean()
        grid = np.linspace(0, self.w_mm, 12)
        size = scale * np.exp(rng.normal(0, 0.018))
        press = np.exp(rng.normal(0, 0.04)) * (scale / st.x_height) ** 0.2

        def put(path, dx, dy=0.0):
            ink = self.writer.ink(path, press)
            x = x0 + (ink.pts[:, 0] + dx) * size
            rise = (x - left) * slope + np.interp(x, grid, knots)
            y = base - (ink.pts[:, 1] + dy) * size - rise
            self.pages[-1].append(Ink(np.stack([x, y], 1), ink.width * size, ink.dark))

        for x, box, _ in line:
            dy = rng.normal(0, 0.03 * h.bounce)
            for p in box.paths:
                put(p, x, dy)
        spans = []
        if underline:
            spans = [(line[0][0], line[-1][0] + line[-1][1].width)]
        else:
            start = None
            for i, (x, box, w) in enumerate(line):
                if w.underline:
                    start = x if start is None else start
                    if i == len(line) - 1 or not line[i + 1][2].underline:
                        spans.append((start, x + box.width))
                        start = None
        for a, b in spans:
            put(self.writer.line((a - 0.1, -0.5), (b + rng.uniform(0, 0.4), -0.5 + rng.normal(0, 0.08))), 0)

    def _table(self, b: Block):
        st, scale = self.style, self.style.x_height * 0.92
        cols = max(len(r) for r in b.rows) if b.rows else 0
        if not cols:
            return
        rows = [r + [[] for _ in range(cols - len(r))] for r in b.rows]
        pad = 2.2
        want, least = np.full(cols, 8.0), np.full(cols, 8.0)
        for row in rows:
            for c, cell in enumerate(row):
                widths = [self.writer.word(w).width for w in cell]
                if widths:
                    gaps = self.hand.word_gap * 1.15 * (len(widths) - 1)
                    want[c] = max(want[c], (sum(widths) + gaps) * scale * 1.08 + 2 * pad)
                    least[c] = max(least[c], max(widths) * scale * 1.12 + 2 * pad)
        if want.sum() > self._full:
            least *= min(1.0, self._full / least.sum())
            spare = want - least
            want = least + spare * (self._full - least.sum()) / max(spare.sum(), 1e-6)
        edges = st.margin_left + np.r_[0, np.cumsum(want)]
        pitch = st.line if st.paper != "plain" else st.line * 0.92
        self.y += st.line * 0.35 if st.paper == "plain" else 0

        def rule(x1, y1, x2, y2):
            s = st.x_height
            ink = self.writer.ink(self.writer.line((x1 / s, y1 / s), (x2 / s, y2 / s), 1.2), 0.92)
            self.pages[-1].append(Ink(ink.pts * s, ink.width * s, ink.dark))

        fresh = True
        for row in rows:
            cells = [self._wrap(cell, (want[c] - 2 * pad) / scale, slips=False) for c, cell in enumerate(row)]
            tall = 0.0
            plan = []
            for lines in cells:
                y, spots = 0.0, []
                for line in lines:
                    up = max(x.top for _, x, _ in line) * scale
                    y += max(pitch, up + 1.5)
                    spots.append((line, y))
                    y += max(0.0, -min(x.bottom for _, x, _ in line) * scale - pitch * 0.35)
                plan.append(spots)
                tall = max(tall, y)
            tall = max(tall, pitch) + pitch * 0.32
            if self.y + tall > self.h_mm - st.margin_bottom and self.pages[-1]:
                self._new_page()
                fresh = True
            if fresh:
                rule(edges[0] - 0.4, self.y, edges[-1] + 0.6, self.y)
                fresh = False
            for c, spots in enumerate(plan):
                for line, y in spots:
                    self._place(line, edges[c] + pad, self.y + y, scale, calm=0.35)
            for e in edges:
                rule(e, self.y - 0.3, e, self.y + tall + 0.4)
            self.y += tall
            rule(edges[0] - 0.4, self.y, edges[-1] + 0.6, self.y)
        self.y += st.line * 0.3 if st.paper == "plain" else 0

    # -------------------------------------------------------------- output
    def _rulings(self):
        """Printed lines on the paper: (x1, y1, x2, y2, colour) in mm."""
        st = self.style
        if st.paper == "ruled":
            y = st.margin_top
            while y < self.h_mm - 6:
                yield 0, y, self.w_mm, y, (178, 200, 226)
                y += st.line
            yield st.margin_left - 4, 0, st.margin_left - 4, self.h_mm, (232, 160, 165)
        elif st.paper == "grid":
            cell = st.line / 2
            for i in range(int(self.w_mm / cell) + 1):
                yield i * cell, 0, i * cell, self.h_mm, (206, 220, 236)
            y = st.margin_top % cell
            while y < self.h_mm:
                yield 0, y, self.w_mm, y, (206, 220, 236)
                y += cell

    def images(self) -> list:
        return [self._raster(p) for p in self.pages]

    def _raster(self, page: list) -> Image.Image:
        st = self.style
        # Rendering has its own randomness so layout never depends on export.
        rng = np.random.default_rng([self.hand.seed, len(page)])
        k = st.dpi / 25.4
        W, H = round(self.w_mm * k), round(self.h_mm * k)
        ss = 3
        mask = Image.new("L", (W * ss, H * ss), 0)
        d = ImageDraw.Draw(mask)
        for ink in page:
            p = ink.pts * k * ss
            w = np.maximum(ink.width * k * ss, 1.0)
            tone = (ink.dark * 255).astype(int)
            for (x1, y1), (x2, y2), a, t in zip(p[:-1].tolist(), p[1:].tolist(), w.tolist(), tone.tolist()):
                d.line((x1, y1, x2, y2), fill=t, width=max(1, round(a)))
                r = a / 2
                d.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=t)
            (x, y), r = p[-1], w[-1] / 2
            d.ellipse((x - r, y - r, x + r, y + r), fill=int(tone[-1]))
        mask = mask.reduce(ss).filter(ImageFilter.GaussianBlur(0.35 * k / 7.87))
        m = np.asarray(mask, np.float32) / 255

        # Ink takes unevenly on paper fibre, at two grain sizes.
        def grain(cell):
            small = rng.normal(0, 1, (H // cell + 2, W // cell + 2)).astype(np.float32)
            big = Image.fromarray(small).resize((W, H), Image.Resampling.BICUBIC)
            return np.asarray(big, np.float32)
        m = np.clip(m * (0.97 + 0.045 * grain(2) + 0.05 * grain(9)), 0, 1)[..., None]

        sheet = Image.new("RGB", (W, H), (250, 249, 245) if st.scan else (255, 255, 255))
        sd = ImageDraw.Draw(sheet)
        for x1, y1, x2, y2, colour in self._rulings():
            sd.line((x1 * k, y1 * k, x2 * k, y2 * k), fill=colour, width=max(1, round(0.18 * k)))
        paper = np.asarray(sheet, np.float32)
        out = paper * (1 - m * (1 - np.array(st.ink, np.float32) / 255))
        if st.scan:
            shade = 1 - 0.05 * np.linspace(0, 1, W)[None, :, None] ** 3 * rng.uniform(0.3, 1)
            out = out * shade + 1.2 * grain(40)[..., None] + rng.normal(0, 1.8, (H, W, 1))
        img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
        if st.scan:
            img = img.rotate(rng.normal(0, 0.35), Image.Resampling.BICUBIC, fillcolor=(244, 243, 239))
        return img

    def svg(self, page: int = 0) -> str:
        """One page as scalable vector artwork."""
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w_mm}mm" height="{self.h_mm}mm" '
               f'viewBox="0 0 {self.w_mm} {self.h_mm}">', '<rect width="100%" height="100%" fill="#fff"/>']
        for x1, y1, x2, y2, c in self._rulings():
            out.append(f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" stroke="rgb{c}" stroke-width=".18"/>')
        out.append(f'<g fill="none" stroke="rgb{tuple(self.style.ink)}" stroke-linecap="round" stroke-linejoin="round">')
        for ink in self.pages[page]:
            for i in range(0, len(ink.pts) - 1, 3):
                pts = "L".join(f"{x:.2f} {y:.2f}" for x, y in ink.pts[i : i + 4])
                out.append(f'<path d="M{pts}" stroke-width="{ink.width[i:i + 4].mean():.3f}"/>')
        return "\n".join(out + ["</g>", "</svg>"])

    def save(self, path) -> list:
        """Write .pdf, .png, .jpg or .svg. Image formats get one file per page."""
        path = FilePath(path)
        kind = path.suffix.lower()
        if kind not in (".pdf", ".png", ".jpg", ".jpeg", ".svg"):
            raise ValueError("output must end in .pdf, .png, .jpg or .svg")
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == ".pdf":
            pages = self.images()
            pages[0].save(path, "PDF", resolution=self.style.dpi, save_all=True,
                          append_images=pages[1:], quality=92)
            return [path]
        many = len(self.pages) > 1
        names = [path.with_name(f"{path.stem}-{i + 1}{path.suffix}") if many else path
                 for i in range(len(self.pages))]
        for i, name in enumerate(names):
            if kind == ".svg":
                name.write_text(self.svg(i), encoding="utf-8")
            else:
                self._raster(self.pages[i]).save(name, dpi=(self.style.dpi,) * 2, quality=94)
        return names
