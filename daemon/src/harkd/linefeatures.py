"""Per-line features for line-break classification (see lines.py).

A Line holds everything the classifier asks about one raw line: indent and
quote depth, its list marker (if any) and the text after it, its visual
width, how it ends (sentence end, ':' or ';', comma, hyphen, a word that
binds forward) and how it starts (lowercase, capital, digit or symbol).

Some readings depend on the rest of the selection: "1 - x" and emoji
bullets are list markers only with a sibling, "a)" only in an a, b, c run,
a block of "# text" lines that reads as prose is a code comment rather
than a stack of headings, and lines between ``` fences are code.
resolve_markers() settles those once for the whole selection.

This module also holds the vocabulary that lines.py and linerender.py
share: separator kinds, break decisions, and the width/heading thresholds.

Linear time: Line() is O(len(line)), every regex is anchored at the line
start (or possessive), and resolve_markers() is O(lines).
"""

from __future__ import annotations

import re
import unicodedata

from . import keys, punct

# Separator kinds (lines.split_lines): plain newline; manual line break
# (Shift-Return: \x0b, U+2028); paragraph separator (U+2029, \x0c, blank line).
NL, LS, PS = 0, 1, 2
# A break known to be soft: the PDF page number between its two halves was removed.
SOFT_SEP = 3

# Break decisions: join with a space; join with no space (line-end hyphen);
# sentence end; paragraph.
SOFT, JOIN, HARD, PARA = 0, 1, 2, 3

MIN_WRAP_WIDTH = 40   # no unwrapping below 40 columns (Apache James UnwrapText)
# Proportional fonts end a full line up to 6-9% of W early (p99): with this
# slack the fit test's false-hard rate on PDF text drops from ~40% to ~1%.
SLACK_FRAC = 0.10
HEADING_MAX_WORDS = 8
HEADING_MAX_CHARS = 60

# ---------------------------------------------------------------- markers
# Strong markers always start a unit; weak ones (numbers, letters, en/em
# dash, "- 3") only when the break before them is hard on other evidence.
STRONG_MARKERS = frozenset(("glyph", "dash", "check", "head", "tabnum", "field"))
_GLYPHS = frozenset("•◦▪▫‣⁃●○■□➢➤►▸▹▶➜➔→⇒✓✔✗✘✅❌❎✖☐☑☒∙·★☆◆◇❖✦✧♦⬥⚬⦿"
                    "\uf0b7\uf0a7\uf0d8\uf0fc\uf076\uf0a8")     # + Symbol/Wingdings bullets (PUA)

_NUM = re.compile(r"\(?(\d{1,3})[.)](?=[ \t]|$)")
_NUMDASH = re.compile(r"(\d{1,3}) [-–—](?=[ \t])")      # "1 - Collect ...": needs a sibling
_TABNUM = re.compile(r"(\d{1,3})[.)]?(?=\t)")
_ALPHA = re.compile(r"\(?(?:[a-zA-Z]|[ivx]{2,5}|[IVX]{2,5})[.)](?=[ \t])")
_HASHNUM = re.compile(r"#(\d{1,3})(?=[ \t])")           # "#1 Collect ...": needs a sibling
# An en dash glued to a number is a minus ("–5 °C", "–$5"), as "-5" is no
# "- " bullet: units.py reads it.
_EN_MINUS = re.compile(r"–[$€£¥]?\.?\d")
# A fence line is only the fence and an info word: "```cmd``` in a
# terminal" and "~~~ tildes in a chat" are text.
_FENCE = re.compile(r"(?:`{3,}|~{3,})[ \t]*+[\w+.#-]*+[ \t]*+\Z")
_CHECK = re.compile(r"(?:[-*+•][ \t]*)?\[[ xX✓✔]\](?=[ \t]|$)")
# reST / Sphinx field lines in docstrings (":param timeout: ...", ":returns: ...",
# ":raises ValueError: ..."): each one starts a unit. A role (":class:`Foo`")
# is not a field.
_FIELD = re.compile(r":(?:param|parameter|arg|argument|key|keyword|type|raises?|except|exception|var|ivar|cvar"
                    r"|vartype|returns?|rtype|yields?|ytype|meta)\b[^:`\n]{0,60}:(?=\s|$)", re.IGNORECASE)
_MARKER_START = frozenset("-*+[#–—(0123456789`~_=/") | _GLYPHS
# Emoji modifiers that may trail a bullet glyph ("▪\ufe0f item"): variation
# selectors, keycap, skin tones.
_EMOJI_TAIL = "\ufe0e\ufe0f\u20e3\U0001f3fb\U0001f3fc\U0001f3fd\U0001f3fe\U0001f3ff"

# ---------------------------------------------------------------- words
# Words that bind forward: a line ending in one does not end a unit. They
# end 43-46% of soft wraps in prose but only 0.8-2.7% of hard breaks.
CONT_WORDS = frozenset("""
a an the this these those my your his her its our their of to for in on at by
with from as than into onto upon and or but nor that which who whose whom is
are was were be been very so not if when while because although via per
about after against among around before behind between beyond during
including like near over since through toward towards under until unlike
within without whether where whereas both either neither each every all such
see using called named
""".split())
# The strongest of them (bind == 2): nothing can end after an article, a
# possessive, "of", "and", "to"... They join even a short line before a
# capital ("between\nJanuary 2023"); weak ones like "in" also end headings
# and items ("three hospitals in" is not one of them).
_STRONG_BIND = frozenset("a an the of and or nor to my your his its our their from with between into than "
                         "whose".split())
# Titles before a name ("...addressed himself to Miss\nBennet"); case-sensitive.
_TITLES = frozenset(("Mr", "Mrs", "Ms", "Miss", "Dr", "Prof", "Sir", "Lady", "Lord", "Madam", "Saint",
                     "Mount", "Uncle", "Aunt", "Captain", "Colonel", "General", "President", "King",
                     "Queen", "Prince", "Princess", "Professor", "Doctor", "Judge"))
# A line starting with one of these continues a sentence.
_FW_START = frozenset("""
the a an and or but nor of to in on at by for with from as than that which who whose whom
into onto upon whether while because although though so yet if when where
""".split())
# A line led by a time, a price, a quantity + unit or a comparison is an
# agenda / recipe / price-list item, not a lowercase-like continuation.
_ITEM_LEAD = re.compile(
    r"(?:[<>≤≥]=? ?\d|\d{1,2}:\d\d(?!\d)|\d{1,2}(?:[:.]\d\d)? ?(?:am|pm|a\.m\.|p\.m\.)(?!\w)|[$€£¥]\d"
    r"|\d{1,4}(?:[./]\d{1,3})?(?: \d{1,2}/\d{1,2})? (?:cups?|tbsp|tablespoons?|tsp|teaspoons?|g|kg|mg|ml|l|oz|lbs?"
    r"|pounds?|grams?|cloves?|large|medium|small|pinch(?:es)?|cans?|slices?|pieces?|sticks?|bunch(?:es)?)(?!\w))",
    re.IGNORECASE)
_MONTHS = frozenset("january february march april may june july august september october november december "
                    "jan feb mar apr jun jul aug sep sept oct nov dec".split())
_MINOR = frozenset("a an the and or nor but of to in on at by for with from as vs via per into".split())
_DIGIT = re.compile(r"\d")
_DIGIT_TOK = re.compile(r"(?<!\S)[^\s\d]*+\d")      # tokens holding a digit (start-anchored: linear)
# ">" + digit / currency / "%" / "=" is a comparison ("> 5 years"), not a quote.
_GT_NOT_QUOTE = frozenset("0123456789$€£%=")
_COLUMNAR = re.compile(r"\S {3,}\S")
_HASH = re.compile(r"[0-9a-f]{7,40}\Z")
_CELL_TAB = re.compile(r"[^ \t]\t|\t[^ \t]")
# "2 Method", "3.2 Naturalness", "4.1.2 Setup": a numbered section heading.
_SECT = re.compile(r"\d{1,2}(?:\.\d{1,2}){0,3}\.?[ \t]+[A-Z][a-z]")
_OPENERS = "\"'“‘(«[¿¡"
_HEX = frozenset("0123456789abcdef")
_SENT_END = frozenset(punct.SENTENCE_END)
_SOFT_END = frozenset(punct.SOFT_TERMINAL)


class Line:
    """Per-line features. Written for speed: a selection can be 6,000 lines."""

    __slots__ = ("raw", "s", "indent", "q", "kind", "num", "mlen", "content",
                 "width", "blank", "drop", "code", "setext", "low", "up", "term", "softterm", "comma",
                 "hyph", "softhy", "bind", "cells", "colsp", "mdbreak", "text_col", "heading",
                 "other", "open", "record", "prompt", "sect", "abbr", "fwc", "numrow", "title", "gtq")

    def __init__(self, raw: str, quote_digit: bool = False):
        # quote_digit: a "> 5"-style line is a quoted line after all (its
        # neighbours are quoted; see lines.classify)
        self.raw = raw
        self.drop = self.code = self.setext = self.heading = False
        self.cells = self.kind = self.num = None
        self.mlen = 0
        r = raw.rstrip()
        self.mdbreak = (len(raw) - len(r) >= 2 and r != "") or r[-1:] == "\\"
        softhy = r[-1:] == "\u00ad"
        if softhy:
            r = r.rstrip("\u00ad").rstrip()
        self.softhy = softhy
        s = r.lstrip()
        nlead = len(r) - len(s)
        indent = nlead + 3 * r.count("\t", 0, nlead) if nlead else 0     # a tab counts as 4
        self.indent = indent
        q = 0
        self.gtq = False
        if s[:1] == ">":
            i, n = 0, len(s)
            while i < n and (s[i] == ">" or (s[i] in " \t" and s[i - 1] == ">")):
                q += s[i] == ">"
                i += 1
            rest = s[i:].lstrip()
            if q == 1 and rest[:1] in _GT_NOT_QUOTE and not quote_digit:
                q = 0             # "> 5 years of experience", ">$100": a comparison...
                self.gtq = True   # ...unless the lines around it are quoted
            else:
                s = rest
        self.q = q
        self.s = s
        ls = len(s)
        # PDFKit can drop every space of a TeX line ("samplesfromforty...");
        # its visual width is still that of a full line: add back the spaces
        # a line of that length would have (only when tokens average > 12 chars).
        sp = s.count(" ") if ls >= 30 else 99
        self.width = indent + ls + (ls // 8 - sp if sp < ls // 12 else 0)
        if not s:
            self.blank = True
            self.content = ""
            self.low = self.up = self.term = self.softterm = self.comma = False
            self.hyph = self.bind = self.colsp = False
            self.other = self.open = self.record = self.prompt = self.sect = self.abbr = False
            self.fwc = self.numrow = self.title = False
            self.text_col = indent
            return
        self.blank = False
        if ls <= 8 and s.isalnum():
            # Fast path for a short plain word ("milk", "a", "2024"): the
            # inputs with the most lines are made of these.
            c0 = s[0]
            self.content = s
            self.text_col = indent
            self.colsp = self.term = self.softterm = self.comma = self.hyph = False
            self.open = self.record = self.prompt = self.sect = self.abbr = False
            self.low, self.up = c0.islower(), c0.isupper()
            self.other = not c0.isalpha()
            sl = s.lower()
            # (a title alone on its line binds nothing: "Settings\nGeneral\nAccount")
            self.bind = (2 if sl in _STRONG_BIND else 1) if sl in CONT_WORDS else 0
            self.numrow = self.title = False
            self.fwc = s in _FW_START
            return
        c0 = s[0]
        kind = None
        mlen = 0
        if c0 in "#*0123456789" and s[1:2] in ("\ufe0f", "\u20e3"):
            kind, mlen = self._symbol(s)      # keycap "1\ufe0f\u20e3 item"
        elif s[1:2] == "\t" and (c0 in "o§" or (c0 not in _MARKER_START and not c0.isalnum() and c0 not in "|\"'(["
                                                and c0 not in keys.GLYPHS)):
            kind, mlen = "glyph", 1           # Word's level-2/3 bullets: "o\t", "§\t", any symbol + tab
        elif (c0 == "-" or c0 == "=") and s[1:3] == "> ":
            kind, mlen = "sym", 2             # "-> item", "=> item"
        elif c0 in _MARKER_START or (c0.isalpha() and s[1:2] in (".", ")", "i", "v", "x", "I", "V", "X")):
            kind, mlen = self._marker(s, c0)
            if kind == "glyph" or kind == "check":
                while s[mlen:mlen + 1] and s[mlen] in _EMOJI_TAIL:
                    mlen += 1                 # "▪\ufe0f item": the variation selector goes too
        elif not c0.isascii() and not c0.isalnum():
            kind, mlen = self._symbol(s)
        elif c0 == ":" and _FIELD.match(s):
            kind, mlen = "field", 0           # the field name is read, not stripped
        self.kind, self.mlen = kind, mlen
        content = s[mlen:].lstrip() if mlen else s
        self.text_col = indent + (len(s) - len(content))
        if not self.drop and ("\t" in content or "|" in content):
            self._cells(content)
        self.colsp = "   " in content and bool(_COLUMNAR.search(content))
        self.content = content
        f = content[:1]
        if f in _OPENERS:
            f = content.lstrip(_OPENERS)[:1]
        self.low = f.islower()
        self.up = f.isupper()
        self.fwc = self.low and content[:12].split(None, 1)[0].lower() in _FW_START
        f0 = c0 if c0 not in _OPENERS else s.lstrip(_OPENERS)[:1]
        # A digit or symbol that is not a list marker continues like
        # lowercase: "(~).", "--flag", "78 to match", "1234-1238", "− / +".
        # Not emoji or other non-ASCII symbols: those are unrecognized
        # bullets far more often (they glued lists).
        self.other = bool(f0) and not f0.isalpha() and kind not in STRONG_MARKERS and kind != "sym" and not (
            (f0.isdigit() or f0 in "<>≤≥") and _ITEM_LEAD.match(content)) and (
            f0.isascii() or f0.isdigit() or unicodedata.category(f0) == "Sm")
        self.open = ("(" in content or "[" in content) and \
            content.count("(") + content.count("[") > content.count(")") + content.count("]")
        if c0 in _HEX and len(s) >= 7:
            fw_raw = s.split(None, 1)[0]
            self.record = bool(_HASH.match(fw_raw)) and not fw_raw.isdigit() and not fw_raw.isalpha()
        else:
            self.record = False
        self.prompt = c0 in "$❯" and s[1:2] == " "
        ce = content.rstrip(punct.CLOSERS)[-1:]
        term = ce in _SENT_END and ce != ""
        softterm = ce in _SOFT_END and ce != ""
        comma = content[-1:] == ","
        self.term, self.softterm, self.comma = term, softterm, comma
        # abbr == 1: never sentence-final ("...said Mr.\nBennet").
        # abbr == 2: may end a sentence, but not before a lowercase or digit
        # word ("in the U.S.\nhave", "e.g.\npandoc", "No.\n5"): the
        # chunker's own abbreviation guard, applied across the break.
        self.abbr = 0
        if term and content[-1] == ".":
            tok = content[-12:-1].rsplit(None, 1)
            if tok:
                w = tok[-1].lstrip(_OPENERS)
                wl = w.lower()
                if wl in punct.NEVER_FINAL:
                    self.abbr = 1
                elif wl in punct.SOMETIMES_FINAL or (len(w) >= 3 and w[-2] == "." and w[-1].isalpha()):
                    self.abbr = 2
        self.hyph = content[-1:] == "-" and len(content) >= 2 and content[-2].isalnum()
        if content[-1:].isalpha():
            lw = content.rsplit(None, 1)[-1]
            lwl = lw.lower()
            lwk = lwl if lwl.isalpha() else lwl.lstrip(_OPENERS)
            if lwk in CONT_WORDS:
                self.bind = 2 if lwk in _STRONG_BIND else 1
            else:
                # a title binds to the name after it ("...to Miss\nBennet"), but
                # not alone on its line ("Queen") or as a label's value
                # ("Artist: Prince")
                self.bind = 2 if (lw in _TITLES and len(lw) < len(content)
                                  and content[:-len(lw)].rstrip()[-1:] != ":") else 0
        else:
            # "salt &", "a +", "x =", "and/" cannot end a unit either
            self.bind = 1 if (content[-1:] in ("&", "+", "=", "/") and len(content) > 1) else 0
        # Computed only when a digit or capital makes them possible, with
        # start-anchored regexes, so line-heavy input stays inside budget.
        self.numrow = self.title = False
        if len(content) <= 60 and " " in content:
            # A row of numbers ("2023 4.2 12%"): most tokens hold a digit.
            ndig = len(_DIGIT_TOK.findall(content)) if _DIGIT.search(content) else 0
            if ndig:
                self.numrow = 2 * ndig >= len(content.split())
            # A Title Case line ("Limitations of the Current Evaluation Setup").
            if self.up and not (term or softterm or comma or self.bind) and "," not in content \
                    and ". " not in content:
                toks = content.split()
                if len(toks) <= 10:
                    sig = [t for t in toks if t.lower() not in _MINOR]
                    self.title = len(sig) >= 2 and all(t[:1].isupper() or t[:1].isdigit() for t in sig)
        # A numbered section heading (PDF papers): short, unterminated, number
        # then a capital word. A day-month date ("28 June 1919, ...") is not
        # one, and neither is a run-in heading whose body text follows on the
        # same line ("2.2 Action Planner. The Action Plan-").
        self.sect = c0.isdigit() and kind is None and len(s) <= 60 and not (term or softterm or comma) \
            and bool(_SECT.match(s)) and len(s.split()) <= 7 and not self.bind and "," not in s \
            and s.split(None, 2)[1].rstrip(".").lower() not in _MONTHS \
            and not (self.hyph or s.find(". ", s.find(" ")) >= 0)

    @staticmethod
    def _symbol(s: str):
        """A symbol / emoji cluster + space at the line start: a candidate
        bullet ("sym"), a list marker only when 2+ lines carry one. Key
        glyphs are words ("⌘ C  Copy"), not bullets."""
        if s[0] in keys.GLYPHS:
            return None, 0
        i, n = 0, min(len(s), 8)
        while i < n and (s[i] in _EMOJI_TAIL or s[i] == "\u200d" or (i == 0 and s[i] in "#*0123456789")
                         or unicodedata.category(s[i]) == "So"):
            i += 1
        if i and s[i:i + 1] in (" ", "\t"):
            return "sym", i
        return None, 0

    def _marker(self, s: str, c0: str):
        """(kind, marker length) for a line starting with a possible marker."""
        if c0 == "/":
            if s[1:2] == "/":
                return "gutter", len(s) - len(s.lstrip("/"))      # // line comment
            if s[1:2] == "*" and "*/" not in s[2:]:
                rest = s[2:].lstrip("*")
                if not rest.strip():
                    self.drop = True
                    return "cstart", 0                            # /** block comment
                return "copen", len(s) - len(rest)                # "/* TODO: ..." keeps its text
            return None, 0
        if c0 == "*" and s[1:2] == "/":
            if not s[2:].strip():
                self.drop = True
                return "cend", 0
            return None, 0                                        # "*/5 * * * *" (cron)
        if c0 in "-*_=~`" and len(s) >= 2:
            if (c0 == "`" or c0 == "~") and _FENCE.match(s):
                self.drop = True
                return "fence", 0
            if not s.strip("-*_= \t") and (s.count("-") + s.count("*") + s.count("_") + s.count("=") >= 3
                                           or s.strip() == "--"):
                self.drop = True
                self.setext = c0 in "=-"
                return "rule", 0
        if c0 in _GLYPHS:
            m = _CHECK.match(s)
            return ("check", m.end()) if m else ("glyph", 1)
        if c0 in "-*+":
            m = _CHECK.match(s)
            if m:
                return "check", m.end()
            if len(s) > 1 and s[1] in " \t":
                return ("dashnum" if s[2:].lstrip()[:1].isdigit() else "dash"), 1
            return None, 0
        if c0 == "[":
            m = _CHECK.match(s)
            return ("check", m.end()) if m else (None, 0)
        if c0 == "#":
            if s[1:2].isdigit():
                m = _HASHNUM.match(s)
                if m:
                    self.num = int(m.group(1))
                    return "num2", m.end()
                return None, 0
            n = len(s) - len(s.lstrip("#"))
            if n <= 6 and (len(s) == n or s[n] in " \t"):
                return "head", n
            return None, 0
        if c0 in "–—":
            if _EN_MINUS.match(s):
                return None, 0
            return "edash", 1
        if c0.isdigit() or c0 == "(":
            m = _TABNUM.match(s)
            if m:
                self.num = int(m.group(1))
                return "tabnum", m.end()
            m = _NUM.match(s)
            if m:
                self.num = int(m.group(1))
                return "num", m.end()
            m = _NUMDASH.match(s)
            if m:
                self.num = int(m.group(1))
                return "num2", m.end()
            if c0 == "(":
                m = _ALPHA.match(s)
                if m:
                    return "alpha", m.end()
            return None, 0
        m = _ALPHA.match(s)
        return ("alpha", m.end()) if m else (None, 0)

    def _cells(self, content: str) -> None:
        # Table rows: tab-separated cells (Safari/Chrome tables, TSV, Excel)
        # or markdown pipes.
        if "\t" in content:
            # a tab with text right next to it (" \t " is just whitespace)
            if _CELL_TAB.search(content):
                cells = [x for x in (y.strip() for y in content.split("\t")) if x]
                if len(cells) >= 2:
                    self.cells = cells
        elif content.count("|") >= 2 and (content[0] == "|" or content[-1] == "|"):
            inner = content.strip("|")
            if not inner.strip("|-: \t"):
                self.drop = True          # |---|:--| separator row
                self.kind = "tsep"
            else:
                cells = [x for x in (y.strip() for y in inner.split("|")) if x]
                if len(cells) >= 2:
                    self.cells = cells


def heading_like(x: Line) -> bool:
    """Could this line be a heading? Explicit ("#", setext, numbered section)
    or short, unterminated, capitalized, with no comma or binding last word."""
    if x.kind == "head" or x.heading:
        return True
    if x.term or x.softterm or x.comma or x.bind or x.hyph or x.low or x.blank:
        return False
    if x.cells or x.code or x.drop or x.kind in STRONG_MARKERS:
        return False
    c = x.content
    if len(c) > HEADING_MAX_CHARS or not any(ch.isalpha() for ch in c):
        return False
    if len(c.split()) > HEADING_MAX_WORDS:
        return False
    f = c.lstrip(_OPENERS + "*_`")[:1]     # "**RCT design**" (bold-only line)
    return f.isupper() or f.isdigit()


# ---------------------------------------------------------------- selection-wide marker readings
def resolve_markers(lines: list[Line]) -> tuple[int, int]:
    """Settle the marker readings that depend on other lines. O(lines).

    Code fences, comment blocks, setext headings, sibling-gated markers
    ("1 - x", "#1 x", emoji bullets need 2+), letter chains (a, b, c) and
    the lone spaced dash. Returns (numbered-marker count, dash-marker count)
    for the classifier's sibling tests.
    """
    kinds = [x.kind for x in lines]
    if "fence" in kinds:
        # lines between ``` fences are code: each line is its own unit
        fence = False
        fidx = [i for i, kd in enumerate(kinds) if kd == "fence"]
        if len(fidx) % 2 == 1 and 0 <= _prose_ratio(lines[:fidx[0]]) < _prose_ratio(lines[fidx[-1] + 1:]):
            # An unpaired fence with code-like text above and prose below is a
            # CLOSING fence: the selection started inside a code block.
            fence = True
        for x in lines:
            if x.kind == "fence":
                fence = not fence
            elif fence:
                x.code = True
                x.drop = False
                x.kind = None
                x.mlen = 0
                x.content = x.s
        kinds = [x.kind for x in lines]
    if "cstart" in kinds or "copen" in kinds or "head" in kinds or "dash" in kinds or "dashnum" in kinds:
        _comment_gutters(lines)
        kinds = [x.kind for x in lines]
    if "rule" in kinds:
        # setext: "Title\n=====" is a heading
        for k in [i for i, x in enumerate(lines) if x.setext and i > 0]:
            if not lines[k - 1].blank and not lines[k - 1].drop:
                lines[k - 1].heading = True
    # global sibling counts (a per-line look-back would be quadratic)
    nnum = kinds.count("num") + kinds.count("tabnum")
    nalpha = kinds.count("alpha")
    ndash = kinds.count("dash") + kinds.count("dashnum")
    nnum2 = kinds.count("num2")
    if nnum2:
        # "1 - x" / "#1 x" are list markers only with a sibling ("5 - 3 is 2", "#1 priority")
        for x in lines:
            if x.kind == "num2":
                if nnum2 >= 2:
                    x.kind = "num"
                else:
                    _unmark(x)
        nnum += nnum2 if nnum2 >= 2 else 0
    nsym = kinds.count("sym")
    if nsym:
        # symbol / emoji bullets: a list only when 2+ lines carry one
        for x in lines:
            if x.kind == "sym":
                if nsym >= 2:
                    x.kind = "glyph"
                else:
                    _unmark(x)
    valid_alpha = _alpha_chains(lines) if nalpha else set()
    fix = [i for i, kd in enumerate(kinds) if kd == "alpha" or kd == "tabnum"] \
        if (nalpha or "tabnum" in kinds) else []
    for i in fix:
        x = lines[i]
        # "J. R. R. Tolkien", "J. Smith\nK. Lee", "A. Vaswani\nN. Shazeer":
        # initials, not a list (no a, b, c run)
        if (x.kind == "alpha" and i not in valid_alpha) or (x.kind == "tabnum" and "\t" in x.content):
            _unmark(x)
    if ndash == 1:
        # A lone "- " line after a full, unterminated prose line, going on in
        # lowercase, is a spaced dash that wrapped to the line start.
        for i in range(1, len(lines)):
            x, p_ = lines[i], lines[i - 1]
            if x.kind == "dash" and x.s[:1] == "-" and x.low and p_.kind is None and not p_.blank \
                    and not (p_.term or p_.softterm or p_.comma) and p_.width >= MIN_WRAP_WIDTH:
                _unmark(x)
                x.other = True
                ndash = 0
    return nnum, ndash


def _gutter(x: Line) -> None:
    """Mark a line as comment text: its marker ("#", "*", "//") is a gutter."""
    x.kind = "gutter"
    if x.content.endswith("*/"):
        x.content = x.content[:-2].rstrip()
    # first-letter features of the comment TEXT (they were computed on "#"/"*")
    f = x.content.lstrip(_OPENERS)[:1]
    x.low, x.up = f.islower(), f.isupper()
    x.other = bool(f) and not f.isalpha()
    x.fwc = x.low and x.content.split(None, 1)[0].lower() in _FW_START


def _unmark(x: Line) -> None:
    """Undo a marker reading: the line is plain text again."""
    x.kind, x.mlen, x.content = None, 0, x.s
    x.text_col = x.indent
    x.cells = None
    if "\t" in x.s or "|" in x.s:
        x._cells(x.s)


_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}


def _alpha_chains(lines: list[Line]) -> set[int]:
    """Indices of letter-marked lines that form a real sequence: a run of
    consecutive letters or roman numerals starting at a / A / i, or any run
    of 3+. O(n)."""
    seq = []
    for i, x in enumerate(lines):
        if x.kind == "alpha":
            t = x.s[:x.mlen].strip("().").strip()
            tl = t.lower()
            if tl in _ROMAN and (len(tl) > 1 or not seq or seq[-1][2] == "r"):
                seq.append((i, _ROMAN[tl], "r"))
            elif len(t) == 1:
                seq.append((i, ord(tl) - 96, "l"))
    ok: set[int] = set()
    run: list[tuple[int, int, str]] = []
    for item in seq + [(-1, -99, "")]:
        if run and item[2] == run[-1][2] and item[1] == run[-1][1] + 1:
            run.append(item)
            continue
        if len(run) >= 3 or (len(run) >= 2 and run[0][1] == 1):
            ok.update(i for i, _, _ in run)
        run = [item]
    return ok


def _comment_gutters(lines: list[Line]) -> None:
    """Comment text is reflowed prose, not list items or headings. O(n).

    * inside /* ... */: " * text" lines (and "/* text", "text */");
    * 4+-indented "# text" (not a markdown heading);
    * a run of 2+ column-0 "# " lines that reads as wrapped prose (a line
      too long for a heading, a lowercase continuation, a binding / comma /
      hyphen line end): markdown never stacks such headings, while Python,
      shell and YAML comment blocks are exactly that;
    * a run of 2+ " * " lines at an odd indent (a JSDoc body selected
      without its "/**" opener), or a single one after an unprefixed,
      unterminated line 0 (a drag that starts inside the comment body).
    """
    incom = False
    n = len(lines)
    for x in lines:
        kd = x.kind
        if kd == "cstart" or kd == "copen":
            incom = True
            if kd == "copen":
                _gutter(x)
        elif kd == "cend":
            incom = False
        elif incom:
            if x.s == "*":
                x.blank = True                    # " *": an empty comment line
                x.content = ""
            elif kd in ("dash", "dashnum") and x.s[:1] == "*":
                x.content = x.s[1:].lstrip()
                _gutter(x)
            elif x.s.endswith("*/"):
                x.s = x.s[:-2].rstrip()
                if not x.kind:
                    x.content = x.s
            if x.raw.rstrip().endswith("*/"):
                incom = False
        elif kd == "head" and x.indent >= 4:
            _gutter(x)
    i = 0
    while i < n:
        x = lines[i]
        if x.kind == "head" and x.mlen == 1:
            j = i
            prose = False
            # a drag that starts mid-comment: line 0 has no "# " of its own
            first = i == 1 and lines[0].kind is None and not lines[0].blank and not lines[0].term
            while j < n and lines[j].kind == "head" and lines[j].mlen == 1 and lines[j].indent == x.indent:
                y = lines[j]
                if len(y.content) > HEADING_MAX_CHARS or ((j > i or first) and (y.low or y.other)) \
                        or y.bind or y.comma or y.hyph:
                    prose = True
                j += 1
            if (j - i >= 2 or first) and prose:
                for t in range(i, j):
                    _gutter(lines[t])
            i = max(j, i + 1)
        elif x.kind in ("dash", "dashnum") and x.s[:1] == "*" and x.indent % 2 == 1:
            j = i
            prose = False
            # a drag that starts inside a JSDoc / HeaderDoc body: line 0 has no
            # " * " of its own, so a single " * " line after an unterminated
            # line 0 is the same comment (a block tag " * @param" is not)
            a0 = lines[0]
            first = i == 1 and a0.kind is None and not a0.blank and not a0.term and not a0.softterm \
                and a0.q == 0 and x.s[1:].lstrip()[:1] != "@"
            while j < n and ((lines[j].kind in ("dash", "dashnum") and lines[j].s[:1] == "*")
                             or lines[j].s == "*") and lines[j].indent == x.indent:
                y = lines[j]
                if len(y.content) > HEADING_MAX_CHARS or ((j > i or first) and (y.low or y.kind == "dashnum")) \
                        or y.bind or y.comma or y.hyph:
                    prose = True
                j += 1
            if (j - i >= 2 or first) and prose:
                for t in range(i, j):
                    y = lines[t]
                    if y.s == "*":
                        y.blank = True
                        y.kind, y.content = None, ""
                    else:
                        y.content = y.s[1:].lstrip()
                        _gutter(y)
            i = max(j, i + 1)
        else:
            i += 1


def _prose_ratio(seg: list[Line]) -> float:
    """Share of non-blank lines that read like prose (6+ words, no code
    punctuation); -1 if there are none. Looks at 50 lines at most."""
    nb = pr = 0
    for x in seg[:50]:
        if x.blank or x.drop:
            continue
        nb += 1
        st = x.s
        if len(st.split()) >= 6 and not any(ch in st for ch in "{};=<>$|\\"):
            pr += 1
    return pr / nb if nb else -1.0
