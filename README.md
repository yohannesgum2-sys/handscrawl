# Handscrawl

Turns text into handwriting that is different every time. No fonts: a simulated pen draws every letter.

![Six different writers](examples/writers.png)

Each strip above is a different made-up writer. Below, one writer repeats the same words, and no two copies match:

![One writer repeating words](examples/repeats.png)

## Use it

Needs Python 3.10 or newer.

```
pip install .
handscrawl examples/notes.txt -o notes.pdf
```

Every run invents a new writer. The command prints the writer's number so you can keep one you like:

```
handscrawl notes.txt -o notes.pdf --hand 11
handscrawl notes.txt -o notes.pdf --hand 11 --paper ruled --ink black --scan
handscrawl notes.txt -o notes.svg --slant 0.3 --cursive 1 --mess 1.8
```

Pick a pen with `--ink`: blue, black, red, green, purple, pink, orange or teal.

![The pen colours](examples/colors.png)

`--hand` keeps the person but still writes fresh each time. Add `--seed` to repeat a page exactly. Output can be `.pdf`, `.png`, `.jpg` or `.svg`. `handscrawl --help` lists everything, including page size, letter size and crossed-out slips (`--mistakes 0.02`).

![A ruled, scanned page](examples/page.png)

## What you can write

| Type | Get |
|---|---|
| `# Title`, `## Section` | underlined headings |
| `- item` | bullets |
| `\| a \| b \|` | hand-drawn tables |
| `x_{t}`, `x^{2}` | subscripts, superscripts |
| `\frac{a}{b}`, `\sqrt{x}` | fractions, roots |
| `**word**`, `~~word~~` | underlined, crossed out |
| `---` | new page |

Each line of the file starts a new line on paper, and two leading spaces indent it. Accented Latin letters, Greek and common maths symbols work. A character with no letterform is written as `?` with a warning.

## From Python

```python
from handscrawl import Document, Hand, Style

hand = Hand.random(11, slant=0.2)
Document("Hello there", hand, Style(paper="grid")).save("hello.pdf")
```

## How it works

`glyphs.py` has a few ways to write each character, stored as points the pen goes through. The writer number picks slant, letter proportions, how often letters join, and which version of each letter that writer usually goes for.

Then every single letter gets nudged and bent a bit when it's drawn, so you never get the same one twice. The pen slows down in curves, presses harder going down and thins out when it lifts. Lines aren't perfectly straight and the margin drifts, like on real paper.

## Contributing

The easiest way to help is to add letterforms: append a path to a character in `handscrawl/glyphs.py`, using the format explained at the top of that file. Run `pip install -e .[dev]` and `pytest` before opening a pull request.

Please don't use this to imitate a real person's handwriting or signature, or to pass off work as something it isn't.

MIT licensed.
