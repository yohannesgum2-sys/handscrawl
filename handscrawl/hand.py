"""A `Hand` is one imaginary person: their habits, not their every movement.

Two levels of randomness matter for realism:

* between writers: each hand has its own slant, proportions, favourite form of
  every letter, and its own permanent distortion of that form;
* within a writer: each time a letter is written it comes out differently.
  That part lives in `writer.py`.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, fields

import numpy as np

from .glyphs import ACCENTS, BELOW, RAW


@dataclass
class Form:
    strokes: list      # list of (N, 2) arrays
    corners: list      # list of (N,) bool arrays
    marks: list        # list of bool: late marks such as i-dots
    tag: str = ""


def parse_form(text: str) -> Form:
    tag = ""
    head, bar, rest = text.partition("|")
    if bar:
        tag, text = head, rest
    form = Form([], [], [], tag)
    for part in text.split(";"):
        form.marks.append(part.startswith("+"))
        pts, corners = [], []
        for token in part.lstrip("+").split():
            corners.append(token.endswith("!"))
            x, y = token.rstrip("!").split(",")
            pts.append((float(x), float(y)))
        form.strokes.append(np.array(pts))
        form.corners.append(np.array(corners))
    return form


FORMS = {c: [parse_form(t) for t in v] for c, v in {**RAW, **ACCENTS, **BELOW}.items()}


@dataclass
class Hand:
    """Numbers describing one writer. All are optional overrides of `Hand.random`."""

    seed: int = 0
    slant: float = 0.1          # shear; negative leans left
    width: float = 1.0          # letter width
    tall: float = 1.0           # height of ascenders and capitals
    cursive: float = 0.4        # chance of joining letters that can join
    loops: float = 0.2          # fondness for looped forms
    hurry: float = 0.4          # rounds off corners, 0..1
    mess: float = 1.0           # how much each repeat of a letter differs
    letter_gap: float = 0.2
    word_gap: float = 0.95
    pen: float = 0.14           # line width, in x-heights
    pressure: float = 0.2       # line width variation
    bounce: float = 1.0         # how far letters leave the baseline
    drift: float = 1.0          # how crooked the lines are

    @classmethod
    def random(cls, seed: int | None = None, **overrides) -> "Hand":
        if seed is None:
            seed = int(np.random.SeedSequence().entropy % 10**6)
        r = np.random.default_rng(seed)
        values = dict(
            slant=r.normal(0.13, 0.17), width=r.uniform(0.78, 1.28), tall=r.uniform(0.76, 1.1),
            cursive=r.beta(0.9, 0.9), loops=r.beta(0.7, 1.6), hurry=r.uniform(0.2, 0.8),
            mess=r.uniform(1.0, 1.7), letter_gap=r.uniform(0.12, 0.3),
            word_gap=r.uniform(0.8, 1.15), pen=r.uniform(0.115, 0.165),
            pressure=r.uniform(0.12, 0.3), bounce=r.uniform(0.9, 1.8), drift=r.uniform(0.8, 1.7),
        )
        known = {f.name for f in fields(cls)}
        for key, value in overrides.items():
            if key not in known:
                raise TypeError(f"unknown hand setting: {key}")
            if value is not None:
                values[key] = value
        values.pop("seed", None)
        return cls(seed=seed, **{k: float(v) for k, v in values.items()})

    def __post_init__(self):
        self._habits: dict = {}

    def _rng(self, char: str):
        # crc32, unlike hash(), is the same in every Python process.
        return np.random.default_rng([self.seed, zlib.crc32(char.encode())])

    def habits(self, char: str):
        """This writer's forms of `char`, and how often they use each."""
        if char in self._habits:
            return self._habits[char]
        rng = self._rng(char)
        forms, weights = [], []
        for form in FORMS[char]:
            weight = rng.gamma(0.55) + 0.01       # one clear favourite, some slips
            if form.tag == "loop":
                weight *= 4 * self.loops**1.5
            elif form.tag == "rare":
                weight *= 0.35
            elif len(FORMS[char]) > 1:
                weight *= 1.2 - self.loops * 0.7
            weights.append(weight)
            forms.append(self._personalise(form, rng, 1.0 if char.isalpha() else 0.45))
        w = np.array(weights)
        self._habits[char] = (forms, w / w.sum())
        return self._habits[char]

    def _personalise(self, form: Form, rng, amount: float) -> Form:
        # Digits and symbols bend less: a crooked = must not become >.
        sx, sy = rng.normal(1, 0.1), rng.normal(1, 0.045)
        out = []
        for pts in form.strokes:
            p = pts * (sx, sy)
            if len(p) > 2:
                p = p + rng.normal(0, 0.036 * amount, p.shape)
            out.append(p)
        return Form(out, form.corners, form.marks, form.tag)

    def pick(self, char: str, rng) -> Form:
        forms, weights = self.habits(char)
        return forms[rng.choice(len(forms), p=weights)]
