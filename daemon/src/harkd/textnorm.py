"""Text normalization for real-world selected text.

Selected text arrives messy: markdown, URLs, PDF line breaks, bullets,
smart punctuation. Kokoro's misaki G2P handles numbers, dates, and common
abbreviations well — our job is to clean up the *structural* noise before
it gets there, without being clever about things misaki already does.

Every regex here is written to run in linear time on adversarial input:
selections can be 100k chars, and normalize() runs on the request path.
"""

from __future__ import annotations

import re
import unicodedata

# Zero-width and control characters (keep \n and \t).
_CONTROL = re.compile(r"[​‌‍⁠﻿­]|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Markdown constructs.
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_CODE_FENCE = re.compile(r"^```[^\n]*$", re.MULTILINE)
_MD_HEADER = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
# Emphasis only at word edges, with the *delimiter* char excluded from the
# body (so `**bold_with_snake**` still strips, `my_variable_name` and `2*3*4`
# survive, and unclosed markers can't trigger quadratic backtracking).
_MD_STAR_EMPHASIS = re.compile(r"(?<![\w*])(\*{1,3})(?!\s)([^*\n]+?)(?<!\s)\1(?![\w*])")
_MD_UNDER_EMPHASIS = re.compile(r"(?<![\w_])(_{1,3})(?!\s)([^_\n]+?)(?<!\s)\1(?![\w_])")
_MD_INLINE_CODE = re.compile(r"`([^`\n]+)`")

# Bullets at line start: -, *, +, •, ◦, ▪, numbered "1." / "1)" lists.
_BULLET = re.compile(r"^\s*(?:[-*+•◦▪‣–—]|\d{1,3}[.)])\s+", re.MULTILINE)

# URLs: read only the domain aloud. The path is matched lazily up to a
# lookahead that leaves sentence-final punctuation (".", ")", …) intact.
_URL_TAIL = r"(?:/\S*?)?(?=[.,;:!?)\]}'\"]*(?:\s|$))"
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
_BARE_WWW = re.compile(r"\bwww\.((?:[\w-]+\.)+[A-Za-z]{2,})(?::\d+)?" + _URL_TAIL, re.IGNORECASE)

# Emails. The lookbehind pins matching to the start of a token, so a long
# dotted run with no "@" fails once instead of backtracking per position.
_EMAIL = re.compile(r"(?<![\w.+-])([\w.+-]+)@([\w-]+(?:\.[\w-]+)+)\b")

# Footnote / citation markers: [1], [23], [citation needed].
_CITATION = re.compile(r"\[\d{1,3}\]|\[citation needed\]", re.IGNORECASE)

_SMART_PUNCT = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "…": "...",
    " ": " ",  # non-breaking space
    "‑": "-",  # non-breaking hyphen
    "−": "-",  # minus sign
}

_SENTENCE_END = (".", "!", "?", ":", ";", "…", '"', "'", ")")


def _readable_email(match: re.Match) -> str:
    user, domain = match.group(1), match.group(2)
    return f"{user} at {domain}"


def normalize(text: str) -> str:
    """Clean structural noise from selected text; returns speakable prose."""
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL.sub("", text)
    for src, dst in _SMART_PUNCT.items():
        text = text.replace(src, dst)

    # Markdown, before URL handling (link targets shouldn't be read).
    text = _MD_IMAGE.sub(r"\1", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _MD_CODE_FENCE.sub("", text)
    text = _MD_HEADER.sub("", text)
    text = _MD_STAR_EMPHASIS.sub(r"\2", text)
    text = _MD_UNDER_EMPHASIS.sub(r"\2", text)
    text = _MD_INLINE_CODE.sub(r"\1", text)
    text = _CITATION.sub("", text)

    text = _URL_CRED.sub(r"\1", text)
    text = _EMAIL.sub(_readable_email, text)
    text = _URL.sub(r"\1", text)
    text = _BARE_WWW.sub(r"\1", text)

    # Bullet lines become their own sentences so lists don't run together.
    lines = text.split("\n")
    out_lines = []
    for raw in lines:
        line = raw
        was_bullet = bool(_BULLET.match(line))
        line = _BULLET.sub("", line).rstrip()
        if was_bullet and line and not line.endswith(_SENTENCE_END):
            line += "."
        out_lines.append(line)
    text = "\n".join(out_lines)

    # Ampersand between words reads as "and".
    text = re.sub(r"(?<=\w)\s*&\s*(?=\w)", " and ", text)

    # Tabs and runs of spaces collapse.
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()
