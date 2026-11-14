"""Text normalization for real-world selected text.

Selected text arrives messy: markdown, URLs, PDF line breaks, bullets,
smart punctuation. Kokoro's misaki G2P handles numbers, dates, and common
abbreviations well — our job is to clean up the *structural* noise before
it gets there, without being clever about things misaki already does. The
exceptions are symbols it spells or drops: key glyphs and chords
(keys.py), and signs and units around numbers (units.py).

Line structure is decided first, on the raw lines (lines.py): line widths,
markers, indentation, quote prefixes and separators are all evidence, and
the markup passes below would destroy it.

Every regex here is written to run in linear time on adversarial input:
selections can be 100k chars, and normalize() runs on the request path.
"""

from __future__ import annotations

import re
import unicodedata

from . import keys, lines, punct, units

# Zero-width characters and bidi controls, C0 controls, and a soft hyphen
# unless it ends a line (there it marks a hyphenated wrap, even with spaces
# after it: lines.Line right-strips before looking). Line and paragraph
# separators (\r \n \x0b \x0c \x1c-\x1e \x85 U+2028 U+2029) are kept:
# lines.py turns them into structure ("Sincerely,\x0bEthan" used to be glued
# into "Sincerely,Ethan").
_CONTROL = re.compile(
    "[\u200b\u200c\u200d\u2060\ufeff\u200e\u200f\u061c\u202a-\u202e\u2066-\u2069]"
    "|\xad(?![ \t\xa0\u1680\u2000-\u200d\u202f\u205f\u2060\u3000\ufeff]*+[\r\n\x0b\x0c\x1c-\x1e\x85\u2028\u2029])"
    "|[\x00-\x08\x0e-\x1b\x7f]"
)

# UAX #15 Stream-Safe Text Format: no real text has more than 30
# non-starters (combining marks) in a row, and CPython's NFC reorders a run
# of them by insertion sort, so an adversarial run of alternating classes
# (U+0323 U+0301 ..., or U+0F73, which decomposes into two) is quadratic:
# 2 s for 100k chars. Runs are cut to 30 marks before NFC. The classes are
# built on the first non-ASCII input (~12 ms). sre checks a BMP class in
# O(1) but a class with astral ranges range by range (~8 ms per 100k chars),
# so the full class is used only when the text holds an astral mark.
_MAX_NONSTARTERS = 30
_ASTRAL = re.compile("[\U00010000-\U0010ffff]")
_nonstarter_runs: tuple[re.Pattern[str], re.Pattern[str], frozenset[str]] | None = None


def _class(cps: list[int]) -> str:
    ranges, i = [], 0
    while i < len(cps):
        j = i
        while j + 1 < len(cps) and cps[j + 1] == cps[j] + 1:
            j += 1
        ranges.append(f"{chr(cps[i])}-{chr(cps[j])}" if j > i else chr(cps[i]))
        i = j + 1
    return "".join(ranges)


def _cap_nonstarter_runs(text: str) -> str:
    global _nonstarter_runs
    if _nonstarter_runs is None:
        cps = []
        for c in range(0x300, 0x20000):         # no combining marks outside this range
            ch = chr(c)
            d = unicodedata.decomposition(ch) if not unicodedata.combining(ch) else ""
            if unicodedata.combining(ch) or (d and d[0] != "<"
                                             and unicodedata.combining(chr(int(d.split(None, 1)[0], 16)))):
                cps.append(c)
        # (start-of-run lookbehind: each run is scanned once)
        run = "(?<![{0}])[{0}]{{{1},}}"
        bmp, every = _class([c for c in cps if c < 0x10000]), _class(cps)
        _nonstarter_runs = (re.compile(run.format(bmp, _MAX_NONSTARTERS + 1)),
                            re.compile(run.format(every, _MAX_NONSTARTERS + 1)),
                            frozenset(chr(c) for c in cps if c >= 0x10000))
    bmp_runs, all_runs, astral_marks = _nonstarter_runs
    astral = _ASTRAL.search(text) is not None and not astral_marks.isdisjoint(_ASTRAL.findall(text))
    pat = all_runs if astral else bmp_runs
    return pat.sub(lambda m: m.group()[:_MAX_NONSTARTERS], text)


# C1 controls (U+0080-009F) only occur as mis-decoded cp1252 ("Team\x92s",
# "Price\x96 $9"): decode them as cp1252 when the text has the telltale
# quotes/dashes, otherwise delete them (U+0085 NEL stays a line separator).
_C1 = re.compile("[\x80-\x9f]")
_CP1252_TELL = re.compile("[\x91-\x97]")
_CP1252 = {c: bytes([c]).decode("cp1252", errors="ignore") for c in range(0x80, 0xA0)}
_C1_DROP = {c: None for c in range(0x80, 0xA0) if c != 0x85}

# Markdown constructs. None of them may cross a line break.
# Possessive and bracket-free, so a run of "[" or "[a](" can't go quadratic.
_MD_LINK = re.compile(r"\[([^\[\]\n]++)\]\([^)\[\]\n]*+\)")
_MD_IMAGE = re.compile(r"!\[([^\[\]\n]*+)\]\([^)\[\]\n]*+\)")
# Emphasis only at word edges, with the *delimiter* char excluded from the
# body (so `**bold_with_snake**` still strips, `my_variable_name` and `2*3*4`
# survive, and unclosed markers can't trigger quadratic backtracking).
_MD_STAR_EMPHASIS = re.compile(r"(?<![\w*])(\*{1,3})(?!\s)([^*\n]+?)(?<!\s)\1(?![\w*])")
_MD_UNDER_EMPHASIS = re.compile(r"(?<![\w_])(_{1,3})(?!\s)([^_\n]+?)(?<!\s)\1(?![\w_])")
# GFM strikethrough, the same way: "~~deleted~~" -> "deleted" (misaki said
# "tilde tilde"). The struck text is read, not dropped: the user selected it,
# screen readers read it, and a joke or a correction needs both words ("I
# ~~hate~~ love it", "~~Tuesday~~ Wednesday"), and a false match loses only
# tildes, never words (JS's "~~a + ~~b" has no pair at word edges). The body
# stops at the first "~", so a run of "~" or of "~~a" is scanned once; a
# single "~" is "about" ("~2 s"), not Slack's strikethrough.
_MD_STRIKE = re.compile(r"(?<![\w~])~~(?![\s~])([^~\n]++)(?<!\s)~~(?![\w~])")
# Inline code delimited by any backtick run ("``x``", Slack's "```cmd```").
# The lookbehind starts a match only at the start of a run, so a long run of
# backticks stays linear.
_MD_INLINE_CODE = re.compile(r"(?<!`)(`++)([^`\n]++)\1(?!`)")

# URLs: read only the domain aloud. The path is taken possessively to the
# end of the token and _url_repl hands back its trailing punctuation run
# (".", ")", …), so sentence-final punctuation survives. (A lazy path with a
# lookahead re-scanned the rest of the token at every step: quadratic.)
# Every sentence end + closer that lines.structure() counted as terminal is
# handed back (a path's ".»" used to be dropped with the path, leaving a
# single "\n" after unterminated text).
_URL_PUNCT = ",;:)]}" + punct.SENTENCE_END + punct.CLOSERS
_URL_TAIL = r"(?:(/\S*+)|(?=[" + re.escape(_URL_PUNCT) + r"]*+(?:\s|$)))"
_URL = re.compile(
    r"https?://(?:www\.)?((?:[\w-]+\.)+[A-Za-z]{2,})(?::\d+)?" + _URL_TAIL,
    re.IGNORECASE,
)
# URLs with userinfo (https://user:token@host/…) — must run BEFORE _EMAIL,
# which would otherwise rewrite the "…@host" part into "… at host".
_URL_CRED = re.compile(
    r"https?://[^\s/@]+@((?:[\w-]+\.)+[A-Za-z]{2,})(?::\d+)?" + _URL_TAIL,
    re.IGNORECASE,
)
# Starts only at the start of a dotted token: with "\b", a match was tried at
# every "www." of a "www.www.www...1x" chain, each walking the rest of it.
_BARE_WWW = re.compile(r"(?<![\w.-])www\.((?:[\w-]+\.)+[A-Za-z]{2,})(?::\d+)?" + _URL_TAIL, re.IGNORECASE)

# Emails. The lookbehind pins matching to the start of a token, so a long
# dotted run with no "@" fails once instead of backtracking per position.
_EMAIL = re.compile(r"(?<![\w.+-])([\w.+-]+)@([\w-]+(?:\.[\w-]+)+)\b")

# Footnote / citation markers: [1], [23], [citation needed].
_CITATION = re.compile(r"\[\d{1,3}\]|\[citation needed\]", re.IGNORECASE)

_SMART_PUNCT = {
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2026": "...",
    "\u2011": "-",  # non-breaking hyphen
    "\ufffc": "",   # object replacement (Notes tables / attachments)
    "\x1f": " ",    # unit separator
}
# One translate() pass: smart punctuation, and every Unicode space -> " ".
_CHAR_MAP = str.maketrans({**_SMART_PUNCT, **{chr(c): v for c, v in punct.SPACE_MAP.items()}})

_AMP = re.compile(r"(?<=\w)[ \t]*&[ \t]*(?=\w)")
_HSPACE = re.compile(r"[ \t]+")
_EDGE_SPACE = re.compile(r" ?\n ?")     # after _HSPACE: at most one space each side
_MULTI_NL = re.compile(r"\n{3,}")


def _url_repl(m: re.Match) -> str:
    path = m.group(2)
    if not path:
        return m.group(1)
    return m.group(1) + path[len(path.rstrip(_URL_PUNCT)):]


def _code_repl(m: re.Match) -> str:
    return keys.shortcut(m.group(2)) or m.group(2)


def _readable_email(match: re.Match) -> str:
    user, domain = match.group(1), match.group(2)
    return f"{user} at {domain}"


def normalize(text: str, source: str | None = None) -> str:
    """Clean structural noise from selected text; returns speakable prose.

    Output contract (see punct.py): whitespace is only " " and "\\n"; "\\n\\n"
    separates paragraphs; every single "\\n" follows a sentence end.
    `source` is the bundle id of the app the text came from, if known: a
    tie-breaker prior for ambiguous line breaks (lines.source_prior).
    """
    if not text.isascii():
        text = unicodedata.normalize("NFC", _cap_nonstarter_runs(text))
    if _C1.search(text):
        text = text.translate(_CP1252 if _CP1252_TELL.search(text) else _C1_DROP)
    text = _CONTROL.sub("", text)
    text = text.translate(_CHAR_MAP)

    text = lines.structure(text, source)
    if "−" in text:
        # minus sign -> "-" only after structure: a line-initial minus is
        # not a "- " bullet
        text = text.replace("−", "-")

    # Inline markdown, before URL handling (link targets shouldn't be read).
    # Each pass is skipped when its trigger character is absent (a C-level
    # substring test), which keeps line-heavy 100k inputs inside budget.
    if "[" in text:
        text = _MD_IMAGE.sub(r"\1", text)
        text = _MD_LINK.sub(r"\1", text)
    if "*" in text:
        text = _MD_STAR_EMPHASIS.sub(r"\2", text)
    if "_" in text:
        text = _MD_UNDER_EMPHASIS.sub(r"\2", text)
    if "~~" in text:
        text = _MD_STRIKE.sub(r"\1", text)
    sym = keys.present(text)
    if "`" in text:
        # a span that is one shortcut ("`⌘,`") reads its punctuation as the key
        text = _MD_INLINE_CODE.sub(_code_repl if sym else r"\2", text)
    if "[" in text:
        text = _CITATION.sub("", text)

    if "://" in text:
        text = _URL_CRED.sub(_url_repl, text)
    if "@" in text:
        text = _EMAIL.sub(_readable_email, text)
    if "://" in text:
        text = _URL.sub(_url_repl, text)
    if "www." in text.lower():
        text = _BARE_WWW.sub(_url_repl, text)

    # A line-final spaced Minus key is glued to its chord first ("Zoom out:
    # Cmd -" -> "Cmd+-"; punct.terminate kept it). Key glyphs and arrows read
    # as words: "⌘⇧Y" -> "Command Shift Y", "Settings → Keyboard" ->
    # "Settings, then Keyboard" (keys.py).
    text = keys.minus_keys(text)
    if sym:
        text = keys.verbalize(text)
    # Chords in words ("Cmd+Shift+P" -> "Command Shift P"), then signs and
    # units around numbers ("~2 s" -> "about 2 seconds", "494 ms" -> "494
    # milliseconds"): misaki spells or drops them (keys.py, units.py).
    text = keys.word_chords(text)
    text = units.verbalize(text)

    # Ampersand between words reads as "and".
    if "&" in text:
        text = _AMP.sub(" and ", text)

    # Tabs and runs of spaces collapse; no space at a line edge; at most one
    # blank line in a row.
    text = _HSPACE.sub(" ", text)
    if "\n" in text:
        text = _EDGE_SPACE.sub("\n", text)
        text = _MULTI_NL.sub("\n\n", text)
    return text.strip()
