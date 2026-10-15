"""Keyboard and UI symbols, read as words.

Shortcuts and menu paths in Mac text (and in AI answers about Macs) are
written with glyphs misaki cannot say: it drops "⌘" and "⌥⎋", and reads
"→" as "right arrow" or not at all, depending on the tagger ("words count
mismatch" in the log). normalize() hands them over as words:

* modifier and key glyphs, alone or as a chord: "⌘⇧Y" -> "Command Shift Y",
  "⌥⎋" -> "Option Escape", "⌘-click" / "⌘ + click" -> "Command click",
  "⌘," -> "Command Comma" (when the comma is the key), "⌘/⌃" -> "Command or
  Control". A glyph next to its own name is read once: "Option (⌥)" ->
  "Option". "fn" is a word already.
* an arrow between two words is a connector: "Settings → Keyboard" ->
  "Settings, then Keyboard" (a capitalized label, or a chain of arrows),
  "816 → 494 ms" -> "816 to 494 ms" (a value), "string → int" -> "string to
  int". Glued to a modifier, after a key verb ("press ←") or next to another
  arrow ("↑↓", "←/→") it is a key. "↑" and "↓" otherwise read "up" and
  "down" ("↑12%"). A decorative arrow ("Next →", "← Back") is dropped.

verbalize() runs after line structure: a line-initial "→ " is a bullet
there, and a line of glyphs ("⌥⎋") is a unit with words in it (GLYPHS,
used by punct.terminate). Linear time: the patterns are possessive or start
only at the start of a run, and every look at the context is bounded.
"""

from __future__ import annotations

import re

MODIFIERS = {"⌘": "Command", "⌥": "Option", "⇧": "Shift", "⌃": "Control"}
KEYS = {
    "⎋": "Escape", "⏎": "Return", "↩": "Return", "↵": "Return", "⌤": "Enter", "⌫": "Delete",
    "⌦": "Forward Delete", "⇥": "Tab", "⇪": "Caps Lock", "␣": "Space", "⇞": "Page Up", "⇟": "Page Down",
    "⏏": "Eject",
}
ARROWS = {"←": "Left Arrow", "→": "Right Arrow", "↑": "Up Arrow", "↓": "Down Arrow"}
APPLE = "\uf8ff"        # the Apple logo ("\uf8ff menu"): private use, drawn by every Mac font
# Glyphs that are words: a line of them is not wordless (punct.terminate).
GLYPHS = frozenset(MODIFIERS) | frozenset(KEYS) | {APPLE}
# The first character of a field that may be a shortcut (shortcut()).
SHORTCUT_START = GLYPHS | frozenset(ARROWS)
# Punctuation that is the key of a chord ("⌘,", "⌘[", "⌘=").
PUNCT_KEYS = {
    ",": "Comma", ".": "Period", "/": "Slash", "\\": "Backslash", ";": "Semicolon", "'": "Quote",
    "`": "Backtick", "[": "Left Bracket", "]": "Right Bracket", "=": "Equals", "-": "Minus", "+": "Plus",
}
# Arrows that only ever join two things (never a key name).
CONNECTORS = "⇒⟶➔➜➡"
# What a glyph is also written as, next to it: "Option (⌥)", "⌘ Cmd".
ALIASES = {
    "⌘": ("command", "cmd"), "⌥": ("option", "opt", "alt"), "⇧": ("shift",), "⌃": ("control", "ctrl", "ctl"),
    "⎋": ("escape", "esc"), "⏎": ("return", "enter"), "↩": ("return", "enter"), "↵": ("return", "enter"),
    "⌤": ("enter",), "⌫": ("delete", "backspace", "del"), "⇥": ("tab",), "␣": ("space",),
}

_NAMES = {**MODIFIERS, **KEYS, **ARROWS}
_SELECTORS = "\ufe0e\ufe0f"
_MODS = "".join(MODIFIERS)
_ARROWG = "".join(ARROWS)
_KEYG = "".join(KEYS) + _ARROWG
_VS = "[\ufe0e\ufe0f]*+"            # text / emoji presentation selector ("↩\ufe0e")
_M = f"[{_MODS}]{_VS}"
_K = f"[{_KEYG}]{_VS}"
_JOIN = r"(?:[ \t]++\+[ \t]++|[+-])"    # "⌘+C", "⌘-click", "⌘ + C" ("⌘+ and" is the Plus key)
# A chord: modifiers then at most one key glyph, or a key glyph alone. An
# arrow alone starts a chord only in a list ("←/→"); otherwise _say_arrow
# decides between a connector and a key.
_CHORD = f"(?:{_M}(?:{_JOIN}?{_M})*+(?:{_JOIN}?{_K})?+|[{''.join(KEYS)}]{_VS})"
_MEMBER = f"(?:{_CHORD}|[{_ARROWG}]{_VS})"
# What a chord ends in: keys glued or joined to it ("⌘C", "⌘-click",
# "⌘ + Shift + 4"), or punctuation ("⌘,", "⌘/"); a "/" before another key
# is the "or" of "⌘/⌃".
_TRAIL = (rf"(?:{_JOIN}?[A-Za-z0-9]++(?:(?:[ \t]++\+[ \t]++|\+)[A-Za-z0-9]++)*+"
          rf"|[,.;'`\[\]\\=+-]|/(?![\w{_MODS}{_KEYG}]))?")
_SEP = r"[ \t]*+/[ \t]*+"
_MORE = f"{_SEP}{_MEMBER}{_TRAIL}"
_SEQ = re.compile(f"({_CHORD})({_TRAIL})((?:{_MORE})*+)|[{_ARROWG}]{_VS}(?:{_MORE})++|{APPLE}{_VS}")
_PART = re.compile(f"({_MEMBER})({_TRAIL})")
_KEY_SPLIT = re.compile(r"[ \t+-]+")

_TRIGGER = re.compile(f"[{_MODS}{_KEYG}{CONNECTORS}{APPLE}]")

# A glyph next to its own name: "Option (⌥)", "⌥ (Option)", "⌥ Option".
_DUP_G = "".join(ALIASES)
_DUP = re.compile(rf"(?<![A-Za-z])([A-Za-z]{{2,9}})[ \t]*+\(([{_DUP_G}]){_VS}\)"
                  rf"|([{_DUP_G}]){_VS}(?:[ \t]*+\(([A-Za-z]{{2,9}})\)|[ \t]++([A-Za-z]{{2,9}})(?![A-Za-z]))")

# One arrow and the spaces around it. It starts only at the start of a space
# run (or at the arrow), so a long run of spaces is scanned once. "->" counts
# only with a space on each side ("ptr->next" is code).
_ARROW = re.compile(r"(?:(?<![ \t])[ \t]++)?(?:([←→↑↓" + CONNECTORS + r"])[\ufe0e\ufe0f]*+"
                    r"|(?<=[ \t])(->)(?=[ \t]))[ \t]*+")
_CONNECTOR = re.compile("[→" + CONNECTORS + r"]|(?<=[ \t])->(?=[ \t])")
_CHAIN_BREAK = re.compile(r"[.!?;:,\n]")
_CHAIN_GAP = 80         # "System Settings → Privacy and Security → Accessibility"
_WORD_BEFORE = re.compile(r"(?<![A-Za-z])[A-Za-z]{1,8}\Z")
_WORD_AFTER = re.compile(r"[A-Za-z]{1,5}(?![A-Za-z])")
# The word before an arrow that makes it a key: "press →", "← or →", "the →
# icon", "fn ⌘ ←" (the modifier is a word by then).
_KEY_VERBS = frozenset("press presses pressing hit hits hitting tap taps tapping type use using hold holding "
                       "and or the with plus command option shift control ctrl cmd alt fn".split())

_OPEN = "([{\"'“‘«"
_CLOSE = ")]}\"'”’»"
_SIGNS = "~≈$€£¥+-−±"
_WORDISH = frozenset(_MODS + _KEYG + CONNECTORS + APPLE)


def present(text: str) -> bool:
    """True if verbalize() has anything to do in `text` (a C-speed scan)."""
    return _TRIGGER.search(text) is not None or "->" in text


def _wordish(c: str) -> bool:
    return c.isalnum() or c in _WORDISH


def _punct_is_key(p: str, s: str, start: int, end: int) -> bool:
    """Is the punctuation right after a modifier the key ("⌘,") or the
    sentence's own ("as ⌘.", "hold ⌘, then click")? `start` is where the
    chord starts, `end` where the punctuation ends."""
    if p in "[\\=`+-/":
        return True
    if p == "]":
        return start == 0 or s[start - 1] != "["        # "[⌘]" is a bracketed glyph
    nx = s[end:end + 1]
    if nx and nx in _CLOSE + ".,;:!?":
        return True                     # "(⌘,)", and "⌘,." from punct.terminate
    if p == ",":
        return s.startswith(" to ", end)                 # "⌘, to open Settings"
    return p == "." and nx == " " and s[end + 1:end + 2].islower()       # "⌘. stops it"


def _say_member(member: str, trail: str, s: str, start: int, end: int, field: bool) -> str:
    """One chord and what follows it; `start`/`end` bound it in `s`."""
    names = [_NAMES[c] for c in member if c in _NAMES]
    if trail and member.rstrip(_SELECTORS)[-1] in MODIFIERS:
        if trail[-1].isalnum():
            # "⌘c" -> "Command C", "⌘ + Shift + 4" -> "Command Shift 4"
            names.extend(k.upper() if len(k) == 1 else k for k in _KEY_SPLIT.split(trail) if k)
        elif field or _punct_is_key(trail, s, start, end):
            names.append(PUNCT_KEYS[trail])
        else:
            return " ".join(names) + trail
    elif trail:
        return " ".join(names) + (" " if trail[0].isalnum() else "") + trail
    return " ".join(names)


def _say_seq(m: re.Match, field: bool = False) -> str:
    s, base = m.string, m.start()
    if m.group(1) is not None and not m.group(3):
        words = _say_member(m.group(1), m.group(2), s, base, m.end(), field)        # one chord: the usual case
    elif s[base] == APPLE:
        words = "Apple"
    else:
        words = " or ".join(_say_member(pm.group(1), pm.group(2), s, base + pm.start(), base + pm.end(), field)
                            for pm in _PART.finditer(m.group()))
    lead = " " if base and _wordish(s[base - 1]) else ""
    tail = " " if words[-1].isalnum() and m.end() < len(s) and _wordish(s[m.end()]) else ""
    return lead + words + tail


def shortcut(field: str) -> str | None:
    """A delimited field (inline code, a table cell) that is one shortcut,
    read whole: its punctuation is the key ("`⌘,`" -> "Command Comma") and
    a lone arrow is the arrow key. None if the field is anything else."""
    bare = field.rstrip(_SELECTORS)
    if bare in ARROWS:
        return ARROWS[bare]
    m = _SEQ.fullmatch(field)
    return _say_seq(m, field=True) if m else None


def _dedupe(m: re.Match) -> str:
    g, word = (m.group(2), m.group(1)) if m.group(1) else (m.group(3), m.group(4) or m.group(5))
    return _NAMES[g] if word.lower() in ALIASES[g] else m.group()


def _pad(left: str, word: str, right: str) -> str:
    lead = " " if left and not left.isspace() and left not in _OPEN else ""
    tail = " " if right and not right.isspace() and right not in _CLOSE + ".,;:!?" else ""
    return lead + word + tail


def _say_arrow(m: re.Match, chained: set[int]) -> str:
    s = m.string
    start, end = m.span()
    a = m.group(1) or "->"
    left = s[start - 1] if start else ""
    if left == " " or left == "\t":
        # the spaces went with the arrow before this one ("← →")
        left = s[max(0, start - 4):start].rstrip(" \t")[-1:] or left
    right = s[end] if end < len(s) else ""
    if a in ARROWS:
        if left in ARROWS:
            return _pad(left, "or " + ARROWS[a], right)        # "↑↓" -> "Up Arrow or Down Arrow"
        if (right in ARROWS or left == "/" or right == "/"
                or (left.isalpha() and (w := _WORD_BEFORE.search(s, max(0, start - 9), start))
                    and w.group().lower() in _KEY_VERBS)
                or (right and right in "kK" and (n := _WORD_AFTER.match(s, end))
                    and n.group().lower() in ("key", "keys"))):
            return _pad(left, ARROWS[a], right)
        if a == "↑" or a == "↓":
            return _pad(left, "up" if a == "↑" else "down", right)
    has_left = left.isalnum() or (left != "" and left in _CLOSE + "%")
    has_right = right.isalnum() or (right != "" and right in _OPEN + _SIGNS)
    if not (has_left and has_right):
        # decorative: "Next →", "← Back", "(→ Settings)"
        keep = left and not left.isspace() and left not in _OPEN and right and not right.isspace() \
            and right not in _CLOSE + ".,;:!?"
        return " " if keep else ""
    if a == "←":
        return " from "
    if left.isdigit() or left == "%" or right.isdigit() or (right in _SIGNS and s[end + 1:end + 2].isdigit()):
        return " to "
    pos = m.start(1) if m.group(1) else m.start(2)
    first = s[end:end + 3].lstrip(_OPEN)[:1]
    return ", then " if pos in chained or first.isupper() else " to "


def _chained(s: str) -> set[int]:
    """Positions of connector arrows in a chain ("A → B → C"): two arrows
    close together with no clause punctuation between them."""
    pos = [m.start() for m in _CONNECTOR.finditer(s)]
    out: set[int] = set()
    for a, b in zip(pos, pos[1:]):
        if b - a <= _CHAIN_GAP and not _CHAIN_BREAK.search(s, a + 1, b):
            out.update((a, b))
    return out


def verbalize(text: str) -> str:
    """Key glyphs and arrows -> words (see the module docstring)."""
    if _TRIGGER.search(text):
        text = _DUP.sub(_dedupe, text)
        text = _SEQ.sub(_say_seq, text)
    if "->" in text or _TRIGGER.search(text):
        chained = _chained(text)
        text = _ARROW.sub(lambda m: _say_arrow(m, chained), text)
    return text
