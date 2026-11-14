"""Punctuation and separator predicates shared by textnorm, lines and chunker.

normalize() and chunk() must agree on what ends a sentence. They used to
keep separate lists and disagreed: textnorm counted ')' '"' ':' as
terminal, while the chunker split only on [.!?].

The contract between normalize() and chunk():

* normalize() output uses only " " and "\\n" as whitespace.
* "\\n\\n" separates paragraphs (a chunk boundary with PARAGRAPH_PAUSE_MS).
* Every single "\\n" follows text that ends_terminal(): normalize()
  guarantees it, so the chunker can treat it as a sentence boundary.
* chunk() still accepts raw text: it canonicalizes separators itself and
  treats a "\\n" after an unterminated line as a soft wrap.

Everything here is O(n): translate tables, one character class, and
checks on the last few characters.
"""

from __future__ import annotations

import re

from . import keys

# Characters that end a sentence, for textnorm and the chunker alike.
SENTENCE_END = ".!?…"
# Closers that may follow sentence-final punctuation: ."  .)  .]  .’
CLOSERS = "\"')]”’»"
# Line-final ':' and ';' fall like '.' inside a chunk (measured on both
# voices), but the chunker's sentence splitter does not split on them.
SOFT_TERMINAL = ":;"

# Abbreviations whose period never ends a sentence ("Dr. Smith"). A line
# ending in one continues on the next line, too.
NEVER_FINAL = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "rev", "hon", "mt",
    "gen", "col", "sgt", "capt", "lt", "cmdr", "adm",
    "vs", "fig", "vol", "ch", "sec", "pp",
})

# Abbreviations that CAN end a sentence: only a lowercase or digit
# continuation keeps them inside it ("in the U.S. have", "No. 5").
SOMETIMES_FINAL = frozenset({
    "sr", "jr", "st", "no", "nos", "etc", "al", "dept", "univ", "inc",
    "ltd", "co", "corp", "est", "approx", "ft",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec", "mon", "tue", "wed", "thu", "fri", "sat", "sun",
})

# Separator canonicalization for raw chunk() callers:
#   manual line break (Word Shift-Return \x0b, U+2028) and \r, \x85 -> "\n"
#   paragraph separators (\x0c, \x1c-\x1e, U+2029)                  -> "\n\n"
#   \x1f (unit separator)                                             -> " "
_CANON = {
    ord("\r"): "\n", ord("\x85"): "\n", ord("\u2028"): "\n", ord("\x0b"): "\n",
    ord("\x0c"): "\n\n", ord("\x1c"): "\n\n", ord("\x1d"): "\n\n", ord("\x1e"): "\n\n",
    ord("\u2029"): "\n\n", ord("\x1f"): " ",
}

# Every Unicode space that is not a line separator -> " " (NBSP, em space,
# narrow NBSP, ideographic space...).
SPACE_MAP = {cp: " " for cp in (0xA0, 0x1680, *range(0x2000, 0x200B), 0x202F, 0x205F, 0x3000)}

# C0 and C1 controls, except the separators handled by _CANON and U+0085.
_CTRL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x84\x86-\x9f]")


def canon_separators(text: str) -> str:
    """\\r\\n, \\r, \\x85, U+2028, \\x0b -> \\n;  \\x0c, \\x1c-\\x1e, U+2029 -> \\n\\n."""
    return text.replace("\r\n", "\n").translate(_CANON)


def strip_controls(text: str) -> str:
    return _CTRL.sub("", text)


def core_end(s: str) -> str:
    """The last char of `s` ignoring trailing closers ('' if none)."""
    s = s.rstrip(CLOSERS)
    return s[-1] if s else ""


def ends_terminal(s: str) -> bool:
    """True if `s` (already right-stripped) ends a sentence: [.!?…] + closers."""
    c = core_end(s)
    return c != "" and c in SENTENCE_END


def ends_hard(s: str) -> bool:
    """A line the chunker may treat as a finished unit before a single \\n."""
    c = core_end(s)
    return c != "" and (c in SENTENCE_END or c in SOFT_TERMINAL)


def terminate(s: str) -> str:
    """Make `s` end a sentence the way Kokoro and the chunker both hear it.

    '.' is the boundary token: a fall plus 375-485 ms of pause on both
    voices. ')' ']' and closing quotes are no boundary for the chunker and
    measured 0-10 ms, so they get '.' appended (').' measured 310-515 ms).
    A trailing ':' ';' ',' is replaced by '.': it sounds the same as an
    in-chunk ':' or ';' and keeps ':.' out of the HUD caption.
    """
    s = s.rstrip()
    if not s:
        return s
    c = core_end(s)
    if c and c in SENTENCE_END:
        return s
    if s[-1] in ",;" and len(s) > 1 and (s[-2] in keys.MODIFIERS or keys.ends_in_open_chord(s[:-1])):
        return s + "."      # "⌘," or "Cmd+," at a line end: the comma is the key
    if s[-1] in ":;,":
        body = s[:-1].rstrip()
        if body and body[-1] not in ":;,":
            return body + "."
        return (body.rstrip(":;, ") + ".") if body.rstrip(":;, ") else s
    if s[-1] in "-–—" and len(s) > 1 and s[-2] == " ":
        if s[-1] == "-" and keys.ends_in_minus_key(s):
            return s + "."      # "Zoom out: Cmd -": the hyphen is the Minus key
        body = s.rstrip("-–— ")
        return body + "." if body else s
    if not any(ch.isalnum() or ch in keys.GLYPHS for ch in s):
        return s  # pure symbols ("***", "→"): nothing to terminate ("⌥⎋" is two words)
    return s + "."
