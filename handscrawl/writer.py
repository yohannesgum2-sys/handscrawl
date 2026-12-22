"""Move the pen: turn a word into inked strokes, never the same way twice.

Units here are x-heights, with y pointing up and the baseline at 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .glyphs import ACCENTS, BELOW
from .hand import Hand
from .markup import Node, Word

BINS = np.arange(-2.0, 5.0, 0.1)
LOW = set(".,:;_!?")
OPERATORS = set("+-=<>\u2192\u2190\u2194\u21d2\u2264\u2265\u2260\u2248\u00d7\u00f7\u00b1")


@dataclass(eq=False)
class Path:
    """Control points of one stroke, before smoothing."""
    pts: np.ndarray
    corner: np.ndarray
    mark: bool = False


@dataclass
class Ink:
    """A finished stroke: points, line width and darkness at each point."""
    pts: np.ndarray
    width: np.ndarray
    dark: np.ndarray


@dataclass
class Box:
    paths: list
    width: float
    top: float
    bottom: float


def spline(p: np.ndarray, step: float = 0.05) -> np.ndarray:
    """Centripetal Catmull-Rom through p."""
    if len(p) < 2:
        return p
    keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]
    p = p[keep]
    if len(p) < 2:
        return p
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = [p[:1]]
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1 : i + 3]
        t1 = np.hypot(*(b - a)) ** 0.5
        t2 = t1 + np.hypot(*(c - b)) ** 0.5
        t3 = t2 + np.hypot(*(d - c)) ** 0.5
        n = max(2, int(np.hypot(*(c - b)) / step) + 1)
        t = np.linspace(t1, t2, n + 1)[1:, None]
        a1 = (t1 - t) / t1 * a + t / t1 * b
        a2 = (t2 - t) / (t2 - t1) * b + (t - t1) / (t2 - t1) * c
        a3 = (t3 - t) / (t3 - t2) * c + (t - t2) / (t3 - t2) * d
        b1 = (t2 - t) / t2 * a1 + t / t2 * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.vstack(out)


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along axis 0 that leaves the end points in place."""
    n = len(x)
    if sigma < 0.3 or n < 4:
        return x
    r = min(int(3 * sigma) + 1, n - 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    flat = x.reshape(n, -1)
    pad = np.vstack([2 * flat[0] - flat[r:0:-1], flat, 2 * flat[-1] - flat[-2 : -r - 2 : -1]])
    out = np.stack([np.convolve(c, k, "valid") for c in pad.T], axis=1)
    return out.reshape(x.shape)


def wander(rng, n: int, scale: float) -> np.ndarray:
    """Smooth random curve of n samples with unit-ish amplitude."""
    knots = max(2, int(n / scale) + 2)
    return np.interp(np.linspace(0, knots - 1, n), np.arange(knots), rng.normal(size=knots))


class Writer:
    def __init__(self, hand: Hand, rng):
        self.hand, self.rng = hand, rng
        # Moods drift slowly, so neighbouring letters resemble each other
        # more than letters at opposite ends of the page.
        self.mood = np.zeros(4)      # size, slant, height, spacing

    def _step(self):
        self.mood = 0.86 * self.mood + self.rng.normal(0, 0.5, 4)
        return self.mood

    # ------------------------------------------------------------- letters
    def letter(self, node: Node, scale: float) -> list:
        h, rng = self.hand, self.rng
        form = h.pick(node.char, rng)
        size, slant, height, _ = self._step() * h.mess
        paths = [Path(p.copy(), c.copy(), m) for p, c, m in zip(form.strokes, form.corners, form.marks)]

        if node.accents:
            pts = np.vstack([p.pts for p in paths if not p.mark])
            if node.char in "ij":
                paths = [p for p in paths if not p.mark]
            mid, roof = np.ptp(pts[:, 0]) / 2 + pts[:, 0].min(), pts[:, 1].max()
            for a in node.accents:
                below = a in BELOW
                at = (mid + rng.normal(0, 0.05), 0 if below else roof + 0.2 + abs(rng.normal(0, 0.05)))
                f = h.pick(a, rng)
                paths += [Path(p + at, c.copy(), True) for p, c in zip(f.strokes, f.corners)]
                if not below:
                    roof += 0.4

        # One smooth distortion for the whole letter keeps it readable ...
        sx = h.width * np.exp(0.045 * size + rng.normal(0, 0.05 * h.mess))
        sy = np.exp(0.045 * height + 0.03 * size + rng.normal(0, 0.035 * h.mess))
        bend = rng.normal(0, 0.035 * h.mess, 4)
        turn = rng.normal(0, 0.022 * h.mess)
        lift = rng.normal(0, 0.035 * h.bounce)
        free = 1.0 if node.char.isalpha() else 0.6     # symbols must stay readable
        for p in paths:
            x, y = p.pts[:, 0] * sx, p.pts[:, 1] * sy
            y = np.where(y > 1, 1 + (y - 1) * h.tall, y)
            x2 = x + bend[0] * y * y * 0.5 + bend[1] * x * y - turn * y
            y2 = y + bend[2] * x * y + bend[3] * x + turn * x
            shear = h.slant + 0.018 * slant
            x2 = x2 + shear * y2
            pts = np.stack([x2, y2 + lift], 1)
            # ... and small independent slips give each stroke its own shape.
            if p.mark:
                pts = pts + rng.normal(0, 0.05 * h.mess, 2) + (abs(rng.normal(0, 0.05 * h.hurry)), 0)
            elif len(paths) > 1:
                pts = pts + rng.normal(0, 0.02 * h.mess * free, 2)
            if len(pts) > 2:
                pts = pts + rng.normal(0, 0.017 * h.mess * free, pts.shape)
            else:
                pts = pts + rng.normal(0, 0.012 * h.mess, pts.shape)
            p.pts = pts * scale
        return paths

    # -------------------------------------------------------------- layout
    @staticmethod
    def _profile(paths):
        """Leftmost and rightmost ink at each height."""
        left, right = np.full(len(BINS), np.inf), np.full(len(BINS), -np.inf)
        for p in paths:
            a, b = p.pts[:-1], p.pts[1:]
            t = np.linspace(0, 1, 8)[:, None, None]
            pts = (a + (b - a) * t).reshape(-1, 2)
            i = np.clip(((pts[:, 1] + 2) * 10).astype(int), 1, len(BINS) - 2)
            for d in (-1, 0, 1):
                np.minimum.at(left, i + d, pts[:, 0])
                np.maximum.at(right, i + d, pts[:, 0])
        return left, right

    def _join(self, prev: list, nxt: list, scale: float) -> bool:
        """Glide from one letter into the next without lifting the pen."""
        body = [p for p in prev if not p.mark]
        if not body or not nxt or self.rng.random() > self.hand.cursive:
            return False
        a, b = body[-1], nxt[0]
        end, start = a.pts[-1], b.pts[0]
        right = max(p.pts[:, 0].max() for p in body)
        left = b.pts[:, 0].min()
        gap = start - end
        if end[0] < right - 0.22 * scale or start[0] > left + 0.25 * scale:
            return False
        if not (0 < gap[0] < 0.8 * scale and end[1] < 1.1 * scale and end[1] > -0.2 * scale):
            return False
        if gap[1] < -0.3 * scale:          # o, r, v, w leave high: only join to a high start
            return False
        if start[1] > 1.25 * scale and self.hand.loops < 0.45:
            return False
        ease = end + gap * (0.55, 0.32 if gap[1] > 0 else 0.5)
        a.pts = np.vstack([a.pts, ease, b.pts])
        # The pen turns over the top of n, m, r, i, u: a tight turn, not a spike.
        first = b.corner.copy()
        first[0] = gap[1] > 0.4 * scale and self.rng.random() < 0.5
        a.corner = np.r_[a.corner, False, first]
        nxt[0] = a
        prev.remove(a)
        return True

    def compose(self, nodes: list, scale: float = 1.0) -> Box:
        h, rng = self.hand, self.rng
        done, last = [], []
        cursor, right = 0.0, None
        top, bottom = scale, 0.0
        before = None
        script_x = None         # where a sub/superscript pair starts
        for node in nodes:
            if node.kind == "char" and node.char == " ":
                cursor += h.word_gap * scale * rng.uniform(0.6, 1.0)
                done, last, right, before = done + last, [], None, None
                continue
            if node.kind == "char":
                paths = self.letter(node, scale)
                left, new_right = self._profile(paths)
                xmin = min(p.pts[:, 0].min() for p in paths)
                gap = h.letter_gap * scale * np.exp(rng.normal(0, 0.16) + 0.03 * self.mood[3])
                if node.char in OPERATORS or before in OPERATORS:
                    gap *= 1.3
                if right is None:
                    shift = cursor - xmin
                else:
                    both = np.isfinite(left) & np.isfinite(right)
                    box = cursor - xmin
                    snug = np.max(right[both] - left[both]) if both.any() else box - 0.3 * scale
                    if LOW & {node.char, before}:      # keep decimal points clear
                        snug = box
                        gap = max(gap, 0.17 * scale) + 0.07 * scale
                    elif OPERATORS & {node.char, before}:
                        snug = box
                    shift = max(0.65 * snug + 0.35 * box, box - 0.4 * scale) + gap
                for p in paths:
                    p.pts = p.pts + (shift, 0)
                xmax = max(p.pts[:, 0].max() for p in paths)
                right = new_right + shift
                letters = node.char.isalpha() and before is not None and before.isalpha()
                if letters and not node.accents and node.char.isascii() and before.isascii():
                    self._join(last, paths, scale)
                done += last
                last = paths
                cursor = max(xmax, cursor)
                before, script_x = node.char, None
                ys = np.concatenate([p.pts[:, 1] for p in paths])
                top, bottom = max(top, ys.max()), min(bottom, ys.min())
                continue

            # Everything else is a sub-box placed beside what is already there.
            if node.kind in ("sub", "sup"):
                box = self.compose(node.args[0], scale * 0.64)
                x = script_x if script_x is not None else cursor + 0.1 * scale
                script_x = x
                dy = (-0.42 if node.kind == "sub" else 0.98) * scale + rng.normal(0, 0.05) * scale
            elif node.kind == "frac":
                box = self._frac(node, scale)
                x, dy, script_x = cursor + 0.2 * scale, 0, None
            else:
                box = self._sqrt(node, scale)
                x, dy, script_x = cursor + 0.2 * scale, 0, None
            for p in box.paths:
                p.pts = p.pts + (x, dy)
            done += last + box.paths
            last, right, before = [], None, None
            pad = 0.12 if node.kind in ("sub", "sup") else 0.2
            cursor = max(cursor, x + box.width + pad * scale)
            top, bottom = max(top, box.top + dy), min(bottom, box.bottom + dy)
        return Box(done + last, cursor, top, bottom)

    def _frac(self, node, scale):
        num, den = (self.compose(a, scale * 0.86) for a in node.args)
        width = max(num.width, den.width) + 0.35 * scale
        bar = 0.55 * scale
        up = bar + 0.3 * scale - num.bottom
        down = bar - 0.32 * scale - den.top
        for box, dy in ((num, up), (den, down)):
            dx = (width - box.width) / 2 + self.rng.normal(0, 0.05)
            for p in box.paths:
                p.pts = p.pts + (dx, dy)
        line = self.line((0, bar), (width, bar))
        return Box(num.paths + [line] + den.paths, width, num.top + up, den.bottom + down)

    def _sqrt(self, node, scale):
        inner = self.compose(node.args[0], scale)
        roof, lead = inner.top + 0.25 * scale, 0.62 * scale
        for p in inner.paths:
            p.pts = p.pts + (lead + 0.08 * scale, 0)
        width = lead + inner.width + 0.2 * scale
        pts = np.array([(0, 0.55), (0.14, 0.68), (0.32, 0.0)]) * scale
        pts[2, 1] = min(inner.bottom, 0)
        pts = np.vstack([pts, (lead, roof), ((lead + width) / 2, roof), (width, roof + 0.03)])
        pts = pts + self.rng.normal(0, 0.03 * scale, pts.shape)
        hook = Path(pts, np.array([0, 1, 1, 1, 0, 0], bool))
        return Box([hook] + inner.paths, width, roof, inner.bottom)

    def line(self, a, b, wobble: float = 1.0) -> Path:
        """A freehand straight line."""
        a, b = np.array(a, float), np.array(b, float)
        length = np.hypot(*(b - a))
        n = max(3, int(length / 2.5) + 2)
        t = np.linspace(0, 1, n)[:, None]
        pts = a + (b - a) * t
        normal = np.array([-(b - a)[1], (b - a)[0]]) / max(length, 1e-6)
        off = np.cumsum(self.rng.normal(0, 0.03, n))
        off -= np.linspace(off[0], off[-1], n) * 0.7
        pts = pts + normal * (off * wobble)[:, None] + self.rng.normal(0, 0.03, (n, 2))
        return Path(pts, np.zeros(n, bool))

    # ----------------------------------------------------------------- ink
    def ink(self, path: Path, press: float = 1.0) -> Ink:
        h, rng = self.hand, self.rng
        cuts = [0, *(np.flatnonzero(path.corner[1:-1]) + 1), len(path.pts) - 1]
        parts = [spline(path.pts[a : b + 1]) for a, b in zip(cuts, cuts[1:])]
        pts = np.vstack([parts[0]] + [p[1:] for p in parts[1:]])
        pts = smooth(pts, 0.4 + 1.5 * h.hurry)
        n = len(pts)
        if n < 2:
            pts, n = np.vstack([pts, pts + 0.02]), 2
        # Muscles: a slow sway plus a very faint tremor.
        sway = np.stack([wander(rng, n, 12), wander(rng, n, 12)], 1) * 0.009 * h.mess
        pts = pts + sway * np.minimum(1, n / 12)

        step = np.gradient(pts, axis=0)
        speed = np.hypot(*step.T) + 1e-6
        heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
        curve = np.abs(np.gradient(heading)) / speed
        # The hand slows in bends (the "two-thirds power law"), so ink pools.
        slow = np.clip((curve + 0.6) ** (1 / 3) - 1, -0.3, 0.9)
        down = -step[:, 1] / speed
        wave = wander(rng, n, 25)
        force = 1 + h.pressure * (0.45 * slow + 0.5 * down + 0.4 * wave)
        force = smooth(force, 2.0)
        s = np.cumsum(speed)
        s -= s[0]
        # Pen lands and lifts: thin at the ends, more so for a hurried hand.
        ends = np.minimum(0.75 + s / 0.18 * 0.25, 1) * np.minimum(
            0.8 - 0.35 * h.hurry + (s[-1] - s) / 0.3, 1)
        if s[-1] < 0.25:                      # dots are pressed, not flicked
            ends = 1.0
            force = np.full(n, 1.5 + rng.normal(0, 0.12))
        width = h.pen * press * force * ends
        dark = np.clip(0.86 + 0.16 * (force - 1) / max(h.pressure, 0.05) + 0.05 * wander(rng, n, 30), 0.45, 1)
        return Ink(pts, np.clip(width, 0.35 * h.pen, 1.8 * h.pen), dark)

    def cross_out(self, box: Box) -> list:
        rng, w = self.rng, box.width
        if rng.random() < 0.55:
            return [self.line((-0.1, 0.5 + rng.normal(0, 0.1)), (w + 0.15, 0.5 + rng.normal(0, 0.15)), 2)
                    for _ in range(rng.integers(1, 3))]
        n = max(5, int(w / 0.3))
        x = np.linspace(-0.1, w + 0.1, n) + rng.normal(0, 0.06, n)
        y = np.where(np.arange(n) % 2, 0.95, 0.05) + rng.normal(0, 0.12, n)
        return [Path(np.stack([x, y], 1), np.zeros(n, bool))]

    def word(self, word: Word) -> Box:
        box = self.compose(word.nodes)
        if word.strike:
            box.paths += self.cross_out(box)
        return box

    def slip(self, word: Word) -> Word | None:
        """A plausible false start for `word`, crossed out, or None."""
        text = [n for n in word.nodes if n.kind == "char" and n.char.isalpha()]
        if len(text) < 4 or len(text) != len(word.nodes):
            return None
        rng = self.rng
        cut = int(rng.integers(2, len(text)))
        nodes = list(text[: cut + 1])
        if rng.random() < 0.6:
            nodes[cut - 1], nodes[cut] = nodes[cut], nodes[cut - 1]
        return Word(nodes, strike=True)
