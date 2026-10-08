"""Helpers shared by the line-break tests: rule tags, sentence-boundary
diffs, and the wrapping models used to generate wrapped selections."""

from __future__ import annotations

import difflib
import json
import re
import textwrap
from pathlib import Path

from harkd import chunker, lines
from harkd.textnorm import normalize

FIXTURES = Path(__file__).parent / "fixtures"
DECISION = {lines.SOFT: "SOFT", lines.JOIN: "JOIN", lines.HARD: "HARD", lines.PARA: "PARA"}
WORD = re.compile(r"\w+")


def chunk_texts(raw: str, source: str | None = None) -> list[str]:
    return [c.text for c in chunker.chunk(normalize(raw, source))]


def units(raw: str, source: str | None = None) -> list[str]:
    """normalize() output as a list of unit lines (paragraph breaks ignored)."""
    return normalize(raw, source).replace("\n\n", "\n").split("\n")


def tags(raw: str, source: str | None = None) -> list[tuple[str, str]]:
    """(decision, rule tag) per line break, after headings are marked."""
    _out, _lines, dec, why = lines.structure(raw, source, detail=True)
    return [(DECISION[d], w) for d, w in zip(dec, why)]


def _seg_flags(text: str):
    """Tokens, and 'a sentence ends after this token' flags, as the chunker segments."""
    toks, flags = [], []
    for paragraph in chunker._paragraph_units(text):
        for u in paragraph:
            for s in (chunker.split_sentences(u) if chunker._SEAM.search(u) else [u]):
                ws = WORD.findall(s.lower())
                if ws:
                    toks.extend(ws)
                    flags.extend([False] * len(ws))
                    flags[-1] = True
    return toks, flags


def extra_boundaries(raw: str, ref: str, source: str | None = None) -> list[str]:
    """Sentence boundaries in normalize(raw) that normalize(ref) does not have
    (ref = the same text with every soft wrap joined by a space)."""
    pt, pf = _seg_flags(normalize(raw, source))
    rt, rf = _seg_flags(normalize(ref, source))
    sm = difflib.SequenceMatcher(a=rt, b=pt, autojunk=False)
    m = {b + k: a + k for a, b, n in sm.get_matching_blocks() for k in range(n)}
    return [" ".join(pt[max(0, j - 4):j + 1]) for j, f in enumerate(pf)
            if f and j < len(pf) - 1 and m.get(j) is not None and not rf[m[j]]]


def paragraphs(group: str) -> list[str]:
    return json.loads((FIXTURES / "rewrap_paragraphs.json").read_text(encoding="utf-8"))[group]


# ---------------------------------------------------------------- wrapping models
def wrap_mono(text: str, width: int) -> list[str]:
    """Greedy monospace fill: mail clients, git, man pages, code comments."""
    return textwrap.wrap(text, width, break_long_words=False, break_on_hyphens=False) or [text]


# Glyph advance widths (1/1000 em) of the standard PDF core fonts, from the
# Adobe Font Metrics files. A proportional line is "full" in glyph units,
# not characters, which is what PDF text looks like to the classifier.
HELVETICA = {" ": 278, "!": 278, '"': 355, "#": 556, "$": 556, "%": 889, "&": 667, "'": 191, "(": 333, ")": 333,
             "*": 389, "+": 584, ",": 278, "-": 333, ".": 278, "/": 278, ":": 278, ";": 278, "<": 584, "=": 584,
             ">": 584, "?": 556, "@": 1015, "[": 278, "\\": 278, "]": 278, "^": 469, "_": 556, "`": 333, "{": 334,
             "|": 260, "}": 334, "~": 584}
HELVETICA.update({d: 556 for d in "0123456789"})
HELVETICA.update(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                     [667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667,
                      611, 722, 667, 944, 667, 667, 611]))
HELVETICA.update(zip("abcdefghijklmnopqrstuvwxyz",
                     [556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500,
                      278, 556, 500, 722, 500, 500, 500]))
TIMES = {" ": 250, "!": 333, '"': 408, "#": 500, "$": 500, "%": 833, "&": 778, "'": 333, "(": 333, ")": 333,
         "*": 500, "+": 564, ",": 250, "-": 333, ".": 250, "/": 278, ":": 278, ";": 278, "<": 564, "=": 564,
         ">": 564, "?": 444, "@": 921, "[": 333, "]": 333, "_": 500, "|": 200, "~": 541}
TIMES.update({d: 500 for d in "0123456789"})
TIMES.update(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                 [722, 667, 667, 722, 611, 556, 722, 722, 333, 389, 722, 611, 889, 722, 722, 556, 722, 667, 556,
                  611, 722, 722, 944, 722, 722, 611]))
TIMES.update(zip("abcdefghijklmnopqrstuvwxyz",
                 [444, 500, 444, 500, 444, 333, 500, 500, 278, 278, 500, 278, 778, 500, 500, 500, 500, 333, 389,
                  278, 500, 500, 722, 500, 500, 444]))


def wrap_prop(text: str, width: int, font: dict[str, int]) -> list[str]:
    """Greedy proportional fill at `width` glyph units (24k ~ a 2-column
    paper at 10 pt, 42k ~ one column)."""
    out, cur, curw = [], "", 0
    for word in text.split():
        add = (" " if cur else "") + word
        w = sum(font.get(ch, 500) for ch in add)
        if cur and curw + w > width:
            out.append(cur)
            cur, curw = word, sum(font.get(ch, 500) for ch in word)
        else:
            cur, curw = cur + add, curw + w
    out.append(cur)
    return out


# ---------------------------------------------------------------- sentence drags
# Sentence starts: after .!? (+ closers) and a space, before a capital, digit
# or quote, skipping common abbreviations.
_SENT_BREAK = re.compile(r"[.!?][\"')\]”’]*(\s+)(?=[\"“(A-Z0-9])")
_ABBR = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|No|vs|Fig|Eq|Sec|Inc|Jr|Sr|e\.g|i\.e|al|U\.S|U\.K|E\.U|a\.m|p\.m|approx|ext"
                   r"|Jan|Dec)\.$")


def sentence_spans(p: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in _SENT_BREAK.finditer(p):
        if _ABBR.search(p[max(0, m.start() - 8):m.start() + 1]):
            continue
        spans.append((start, m.start(1)))
        start = m.end()
    spans.append((start, len(p)))
    return spans


def sentence_drags(p: str, wrapped: list[str], rng, prefix: str = "", tries: int = 4):
    """Selections a user makes by dragging over 1-3 whole sentences of the
    wrapped paragraph: they start and end mid-line, and every wrap inside is
    a soft break. Yields (raw selection, the same text unwrapped). With a
    quote/comment `prefix`, the first line has none (the drag starts at the
    sentence's first letter)."""
    offs, pos = [], 0
    for ln in wrapped:
        i = p.find(ln, pos)
        if i < 0:
            return
        offs.append(i)
        pos = i + len(ln)
    spans = sentence_spans(p)
    for _ in range(tries):
        i = rng.randrange(len(spans))
        j = min(len(spans), i + rng.choice((1, 1, 1, 2, 3)))
        s, e = spans[i][0], spans[j - 1][1]
        cuts = [o - 1 for o in offs[1:] if s < o - 1 < e]
        if not cuts:
            continue
        text = list(p[s:e])
        for c in cuts:
            text[c - s] = "\n"
        raw = "".join(text)
        if prefix:
            ls = raw.split("\n")
            raw = "\n".join([ls[0]] + [prefix + x for x in ls[1:]])
        yield raw, p[s:e]
