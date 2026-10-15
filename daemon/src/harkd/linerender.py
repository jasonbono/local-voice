"""Turn classified lines back into text (see lines.py).

* What each unit says: list markers stripped, table cells read as
  "cell, cell, row.", comment gutters and quote prefixes gone, every
  structural break terminated (punct.terminate), wordless units dropped.
* Where paragraphs fall: headings start a paragraph (mark_headings).
* What is never said: a PDF page number (or, in a PDF viewer, a running
  head) that lands in the middle of a sentence.
* Degenerate input: more lines than the classifier handles in budget get
  a plain one-unit-per-line rendering.

Kokoro hears structure only through punctuation: a '.' is a fall plus
375-485 ms of pause, while a heading alone in its own chunk costs ~0.9 s of
edge silence on each side. Hence: periods at hard breaks, and headings that
lead into their paragraph instead of standing alone.

Linear time: one pass over the lines; the only regexes are anchored at the
end of a bounded tail or at the start of a line.
"""

from __future__ import annotations

import re

from . import dehyphen, keys, punct
from .linefeatures import (
    HARD,
    JOIN,
    MIN_WRAP_WIDTH,
    NL,
    PARA,
    SLACK_FRAC,
    SOFT,
    SOFT_SEP,
    STRONG_MARKERS,
    Line,
    heading_like,
)

# ---------------------------------------------------------------- headings


def mark_headings(lines: list[Line], dec: list[int]) -> None:
    """Headings START a paragraph: a PARA before them and a sentence break
    after, so they never ride on the end of the previous chunk and never sit
    alone in their own chunk."""
    m = len(lines)
    hl: list[bool | None] = [None] * m

    def is_head(t: int) -> bool:
        v = hl[t]
        if v is None:
            v = hl[t] = heading_like(lines[t])
        return v

    chain = 0          # first line of the current run of HARD-linked heading lines
    chain_explicit = True   # every line in [chain, i) is an explicit heading
    for i in range(m):
        x = lines[i]
        if x.blank or x.drop:
            continue
        before = dec[i - 1] if i > 0 else PARA
        after = dec[i] if i < m - 1 else None
        if after is None or after in (SOFT, JOIN) or before in (SOFT, JOIN) or not is_head(i):
            chain, chain_explicit = i, True
            continue
        if not (i > 0 and before == HARD and is_head(i - 1)):
            chain, chain_explicit = i, True
        elif chain < i:
            w = lines[i - 1]
            chain_explicit = chain_explicit and (w.kind == "head" or w.setext or w.heading)
        j = i + 1          # next content line (blank runs are collapsed: bounded)
        while j < m and (lines[j].blank or lines[j].drop):
            j += 1
        if j >= m:
            continue
        y = lines[j]
        if after == PARA:
            # A one-line paragraph that looks like a title attaches forward,
            # across one blank line or a setext underline, but only onto body
            # text (terminated, clearly longer, or a multi-line paragraph):
            # three short one-line paragraphs keep their pauses.
            body = y.term or (len(y.content) >= len(x.content) + 10 and len(y.content) >= 1.5 * len(x.content)) \
                or (j < m - 1 and dec[j] in (SOFT, JOIN))
            if body and y.q == x.q and not y.code and j - i <= 3 and \
                    all(lines[t].blank or lines[t].kind == "rule" for t in range(i + 1, j)):
                for t in range(i, j):
                    dec[t] = HARD
                x.heading = True
            continue
        # inside a line-unit region: only clear section headings
        explicit = x.kind == "head" or x.setext or x.heading
        lead = (y.kind in STRONG_MARKERS or y.kind in ("num", "tabnum") or y.term
                or (len(y.content) >= len(x.content) + 10 and len(y.content) >= 1.5 * len(x.content)))
        # An implicit heading must follow a finished sentence: after an
        # unterminated unit line we are inside a glyph-less list, where a short
        # item before a terminated one looks just like a heading, and a false
        # PARA there costs ~1.2 s of silence mid-list. A missed heading only
        # costs a sentence pause instead of a paragraph pause.
        if not explicit and i > 0 and before == HARD and not lines[i - 1].term:
            chain, chain_explicit = i, True
            continue
        if (explicit or (len(x.content.split()) <= 6 and lead)) and i > 0 and before == HARD:
            # a run of heading lines ("3 Results" / "3.1 Latency") starts the
            # paragraph together: the PARA goes before the first one. Only
            # explicit headings extend a run backwards.
            if chain < i and not chain_explicit:
                chain, chain_explicit = i, True
            if chain > 0 and dec[chain - 1] == HARD:
                dec[chain - 1] = PARA
            x.heading = True


# ---------------------------------------------------------------- rendering
# textnorm's old sentence-end test, kept for the final unit only so that
# one-line text normalizes exactly as before; everywhere else
# punct.terminate() decides.
_LEGACY_END = (".", "!", "?", ":", ";", "…", '"', "'", ")")
_MD_LINK_END = re.compile(r"\]\([^()\s]*\)\Z")      # "...](url)" at the end of a unit
# (starts only at the start of a whitespace run: unanchored, "\s*" re-scanned
# the run from every position in it, ~200^2/2 steps per 200-char tail)
_TRAIL_CITATION = re.compile(r"(?<!\s)\s*+(?:\[\d{1,3}\]|\[citation needed\])+\Z", re.IGNORECASE)
# Marker kinds whose unit is terminated even at a paragraph end.
_TERM_ON_END = frozenset(("glyph", "dash", "dashnum", "num", "tabnum", "check", "alpha", "edash", "field"))


def _cell_text(c: str) -> str:
    # a cell that is one shortcut is read whole, like a code span: "| Settings | ⌘, |"
    if c[0] in keys.SHORTCUT_START and (said := keys.shortcut(c)):
        return said
    if c[-1] in ",;" and keys.ends_in_open_chord(c[:-1]):
        return c                        # "| Settings | Cmd+, |": the comma is the key
    return c.strip('"').rstrip(",;:") or c


def _unit_text(x: Line) -> str:
    """Text of a line that starts a unit: marker stripped, table cells joined."""
    if x.cells:
        return ", ".join(_cell_text(c) for c in x.cells)
    if x.code:
        return x.s
    return x.content if x.kind else x.s


def render(lines: list[Line], dec: list[int]) -> str:
    """Join lines per decision: SOFT -> " ", JOIN -> "" (the hyphen stays
    unless dehyphen says it was typesetting), HARD -> terminated unit + "\\n",
    PARA -> "\\n\\n". A blank or dropped line between two content lines
    carries the strongest decision on either side of it."""
    doc: set[str] | None = None
    out: list[str] = []
    cur: list[str] | None = None
    cur_marker = False
    sep: int | None = None
    prev: Line | None = None
    m = len(lines)

    def finish(term: bool, last: bool = False) -> None:
        u = "".join(cur).strip() if cur else ""
        if u[-1:] == "]" and (term or cur_marker):
            # textnorm drops citations later; drop a trailing one now so the
            # period lands on the word ("fact [12]" -> "fact.", not "fact .")
            tail = u[-200:]
            mc = _TRAIL_CITATION.search(tail)
            if mc:
                u = u[: len(u) - len(tail) + mc.start()]     # "" if the unit was only a citation
        if u and term:
            u = punct.terminate(u)
            if not punct.ends_terminal(u):
                u = ""      # wordless ("***", "/**", "|"): nothing to say, no "." to give it
        elif u and cur_marker:
            # a list item at a paragraph end gets a period, as before; the
            # very last unit keeps the old rule so one-line text is unchanged
            if not last:
                u = punct.terminate(u)
            elif not u.endswith(_LEGACY_END) or (u[-1] == ")" and _MD_LINK_END.search(u[-400:])):
                u += "."
        if u:
            out.append(u)

    for i in range(m):
        x = lines[i]
        d_after = dec[i] if i < m - 1 else None
        if x.blank or x.drop:
            if sep is not None and d_after is not None:
                sep = max(sep, d_after)
            continue
        if cur is None:
            cur = [_unit_text(x)]
            cur_marker = x.kind in _TERM_ON_END or bool(x.cells)
        elif sep == SOFT:
            cur.append(" " + (x.s if not (x.cells or x.kind == "gutter") else _unit_text(x)))
        elif sep == JOIN:
            piece = x.s if x.kind != "gutter" else x.content
            if prev is not None and not prev.softhy:
                if doc is None:
                    doc = set(dehyphen.ALPHA_RUN.findall("\n".join(ln.s for ln in lines).lower()))
                if dehyphen.dehyphenate(cur[-1], piece, doc):
                    cur[-1] = cur[-1][:-1]
            cur.append(piece)
        else:
            finish(sep == HARD)
            if out:
                if out[-1] == "\n" or out[-1] == "\n\n":     # previous unit rendered empty
                    if sep != HARD:
                        out[-1] = "\n\n"
                else:
                    out.append("\n" if sep == HARD else "\n\n")
            cur = [_unit_text(x)]
            cur_marker = x.kind in _TERM_ON_END or bool(x.cells)
        prev = x
        sep = d_after
    if cur is not None:
        finish(False, last=True)
    return "".join(out)


# ---------------------------------------------------------------- page furniture
_RUNNING_HEAD = re.compile(r"(?:\d{1,4}[ \t]+[A-Z].{0,70}|[A-Z].{0,70}[ \t]\d{1,4})\Z")


def _running_head(raw: list[str], i: int) -> bool:
    """PDF viewers only (source prior < 0): a page's running head + page
    number landing mid-sentence ("...procedure should\\nChapter 3. Field
    Methods 2\\nconsult Appendix B"). The line must be short where its
    neighbours are full (a wrapped line cannot end early before a lowercase
    word that would have fitted), and the two lines before it full."""
    st = raw[i].strip()
    if len(st) > 72 or len(st.split()) > 9 or not _RUNNING_HEAD.match(st):
        return False
    w = max(len(raw[j].strip()) for j in range(max(0, i - 3), min(len(raw), i + 4)) if j != i)
    if w < MIN_WRAP_WIDTH or i < 2:
        return False
    nx = raw[i + 1].strip()
    fw = len(nx.split(None, 1)[0]) if nx else 0
    full = w - max(1, round(SLACK_FRAC * w))
    return (len(st) + 1 + fw <= full and len(raw[i - 1].strip()) + 1 + fw > full
            and len(raw[i - 2].strip()) >= full - 8)


def drop_page_numbers(raw: list[str], seps: list[int], prior: int = 0) -> tuple[list[str], list[int]]:
    """A PDF page break inside a sentence puts a bare page number on its own
    line ("significant\\n12\\nand we conclude"). Remove such a line when the
    line before is unterminated and the line after continues in lowercase;
    the break that replaces it is SOFT_SEP. Never in an app that cannot
    hold page furniture (prior > 0: Notes, Messages, Slack...), where a
    number on its own line is content ("how many are coming\\n12\\nok")."""
    if prior > 0:
        return raw, seps
    n = len(raw)
    keep = None
    for i in range(1, n - 1):
        r = raw[i]
        if seps[i - 1] != NL or seps[i] != NL:
            continue
        st = r.strip()
        if not st or not (st[0].isdigit() or st[-1].isdigit()):
            continue
        if (len(st) <= 4 and st.isdigit()) or (prior < 0 and _running_head(raw, i)):
            p = raw[i - 1].rstrip()
            nx = raw[i + 1].lstrip()
            if p and nx[:1].islower() and punct.core_end(p) not in punct.SENTENCE_END:
                if keep is None:
                    keep = [True] * n
                keep[i] = False
    if keep is None:
        return raw, seps
    out_r, out_s = [raw[0]], []
    for i in range(1, n):
        if keep[i]:
            out_r.append(raw[i])
            out_s.append(seps[i - 1] if keep[i - 1] else SOFT_SEP)
    return out_r, out_s


# ---------------------------------------------------------------- degenerate input
# The common list markers and checkboxes, stripped even without classification.
_DEG_MARKER = re.compile(r"(?:(?:[-*+>•◦▪‣●○■□➢➤►▸▶"
                         r"→✓✔☐☑☒·]|\d{1,3}[.)])[ \t]+)?(?:\[[ xX]\][ \t]+)?")


def degenerate(raw_lines: list[str]) -> str:
    """Every non-blank line its own unit, terminated; no paragraphs (so the
    chunker merges them into normal-size chunks instead of 50k tiny ones)."""
    units = [u for u in (r.strip() for r in raw_lines) if u]
    if not units:
        return ""
    units = [u[m.end():] if (m := _DEG_MARKER.match(u)) and m.end() < len(u) else u for u in units]
    out = []
    for u in units[:-1]:
        if u[-1].isalnum():
            out.append(u + ".")
        else:
            t = punct.terminate(u)
            if punct.ends_terminal(t):      # wordless lines ("***") are dropped
                out.append(t)
    out.append(units[-1])      # the end of the utterance needs no mark
    return "\n".join(out)
