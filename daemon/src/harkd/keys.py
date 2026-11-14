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

Chords written in words are read the same way: "Cmd+Shift+P" -> "Command
Shift P" (misaki spells "C M D plus Shift plus P"), "Ctrl-Alt-Del" ->
"Control Alt Delete", "Cmd/Ctrl+K" -> "Command or Control K", "Cmd+," ->
"Command Comma". A chord needs a joiner ("+", or "-" before a modifier or a
key name: "control-flow" is not a chord), and "Win" is a modifier only
capitalized ("win-win"). Outside a chord only the abbreviations misaki
misreads are expanded: "Cmd", "Esc", "PgUp", "PgDn". A spaced "-" that ends
a line after a modifier is the Minus key ("Zoom out: Cmd -", "⌘ -"):
minus_keys() glues it to the chord.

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


# ---------------------------------------------------------------- chords in words
WORD_MODIFIERS = {
    "cmd": "Command", "command": "Command", "ctrl": "Control", "ctl": "Control", "control": "Control",
    "opt": "Option", "option": "Option", "alt": "Alt", "shift": "Shift", "fn": "Fn", "win": "Windows",
    "super": "Super", "meta": "Meta", "hyper": "Hyper",
}
WORD_KEYS = {
    "esc": "Escape", "escape": "Escape", "enter": "Enter", "return": "Return", "tab": "Tab", "space": "Space",
    "spacebar": "Space", "backspace": "Backspace", "bksp": "Backspace", "delete": "Delete", "del": "Delete",
    "ins": "Insert", "insert": "Insert", "home": "Home", "end": "End", "pgup": "Page Up", "pageup": "Page Up",
    "pgdn": "Page Down", "pagedown": "Page Down", "up": "Up", "down": "Down", "left": "Left", "right": "Right",
    "click": "click", "drag": "drag", "scroll": "scroll",
}
# Abbreviations misaki misreads on their own ("Cmd" -> "C M D"). Not "ESC"
# or "CMD": an acronym, a Dockerfile instruction.
WORD_ALONE = {"Cmd": "Command", "Esc": "Escape", "PgUp": "Page Up", "PgDn": "Page Down"}

_WMOD = (r"(?:cmd|command|ctrl|ctl|control|opt|option|alt|shift|fn|super|meta|hyper|(?-i:Win|WIN))"
         r"(?![\w])")
_WMODS = rf"{_WMOD}(?:/{_WMOD})*+"                  # "Cmd/Ctrl"
_WKEY = (r"(?:esc(?:ape)?|enter|return|tab|space(?:bar)?|backspace|bksp|delete|del|ins(?:ert)?|home|end"
         r"|pg[ \t]?(?:up|dn)|page[ \t]?(?:up|down)|up|down|left|right|click|drag|scroll"
         r"|f(?:1[0-9]|2[0-4]|[1-9])|[a-z0-9])(?![\w])")
_PLUS = r"(?:[ \t]++\+[ \t]++|\+)"                # "Ctrl+C", "Ctrl + C" (not "Cmd +." at a line end)
# "+" takes any key, punctuation too ("Cmd+,"), or keys in a list
# ("Cmd+Shift+3/4"); "-" only a modifier or a named key ("Ctrl-C",
# "Shift-click", not "control-flow").
_WCHORD = (rf"(?:{_WMODS}(?:{_PLUS}(?:{_WMODS}|{_WKEY}(?:/{_WKEY})*+|[,./\\;'`\[\]=+-])|-(?:{_WMODS}|{_WKEY}))++"
           rf"|{_WMOD}(?:/{_WMOD})++)")
_WORDS = re.compile(
    rf"(?<![\w+/-])({_WCHORD}(?:[ \t]*+/[ \t]*+{_WCHORD})*+)"
    rf"|(?<![\w])(?-i:{'|'.join(WORD_ALONE)})(?![\w])",
    re.IGNORECASE,
)
# A chord whose key is still to come: "Cmd+" at the end of "Settings: Cmd+,".
_WOPEN = re.compile(rf"(?<![\w+/-]){_WMODS}(?:(?:{_PLUS}|-)(?:{_WMODS}|{_WKEY}))*+[ \t]*+\+[ \t]*+\Z",
                    re.IGNORECASE)
# The end of a line, after any closers ("Cmd+.'" ends the line's sentence).
_LINE_END = re.compile("[\"')\\]”’»]*+(?:\n|\\Z)")
# Walking a matched chord: a key or modifier, then a joiner, and so on.
_WTOKEN = re.compile(rf"({_WMOD})|({_WKEY})|([,./\\;'`\[\]=+-])", re.IGNORECASE)
_WJOIN = re.compile(rf"({_PLUS})|(-)|[ \t]*+/[ \t]*+")


def _say_words(m: re.Match) -> str:
    chord = m.group(1)
    if chord is None:
        return WORD_ALONE[m.group()]
    out: list[str] = []
    pos = 0
    while pos < len(chord):
        t = _WTOKEN.match(chord, pos)
        if t is None:                               # (cannot happen: _WORDS matched it)
            return m.group()
        mod, key, punct = t.groups()
        if mod is not None:
            out.append(WORD_MODIFIERS[mod.lower()])
        elif key is not None:
            out.append(WORD_KEYS.get(key.lower().replace(" ", "").replace("\t", ""), key.upper()))  # "p" -> "P"
        else:
            out.append(PUNCT_KEYS[punct])           # only ever right after a "+"
        pos = t.end()
        j = _WJOIN.match(chord, pos)
        if j is None:
            break
        if j.group(1) is None and j.group(2) is None:
            out.append("or")                        # "Cmd/Ctrl", "Ctrl+C / Cmd+C", "3/4"
        pos = j.end()
    words = " ".join(out)
    s, end = m.string, m.end()
    if chord[-1] in ".;" and _LINE_END.match(s, end):
        return words + "."              # "Press Cmd+.": the line still ends a sentence
    tail = " " if end < len(s) and s[end].isalnum() and words[-1].isalnum() else ""
    return words + tail


def ends_in_open_chord(s: str) -> bool:
    """True if `s` ends in a word chord waiting for its key ("Settings: Cmd+"),
    so punctuation after it is the key (punct.terminate). Bounded: only the
    last 48 characters are looked at."""
    return s.rstrip(" \t").endswith("+") and _WOPEN.search(s, max(0, len(s) - 48)) is not None


# A spaced "-" at a line end after a modifier is the Minus key: "Zoom out:
# Cmd -", "⌘ -", "Cmd + -". Before it: a modifier glyph, an open chord
# ("Cmd +"), or one of these: a lone modifier that is no English word ("Cmd",
# "Ctrl"; "Opt" and "Alt" capitalized: "users opt -" is a dash), or two or
# more modifiers in any spelling ("Command+Shift -", "Cmd/Ctrl -"). "another
# option -" and "a paradigm shift -" are dashes, and so is a spaced "-"
# inside a line ("Hold Cmd - then click").
_MINUS_LONE = frozenset(("cmd", "ctrl", "ctl"))           # any case
_MINUS_LONE_CAP = frozenset(("Opt", "OPT", "Alt", "ALT"))
_MINUS_CHORD = re.compile(rf"(?<![\w+/-])(?i:{_WMOD}(?:(?:{_PLUS}|[/-]){_WMOD})++)\Z")
_LAST_WORD = re.compile(r"[A-Za-z]{1,8}\Z")
_LINE_MINUS = re.compile("-(?=[.\"')\\]”’»]*+(?:\n|\\Z))")
_MINUS_LOOK = 48


def _minus_chord(s: str, i: int) -> tuple[int, str] | None:
    """If the "-" at `i` is the Minus key of a chord before it: (start, glue),
    where s[start:i + 1] (the spaces, any "+", the "-") becomes glue: "-"
    after a glyph, "+-" after a word. Bounded: at most _MINUS_LOOK back."""
    if i == 0 or s[i - 1] not in " \t":
        return None
    lo = max(0, i - _MINUS_LOOK)
    j = i
    while j > lo and s[j - 1] in " \t":
        j -= 1
    plus = j > lo and s[j - 1] == "+"
    k = j - 1 if plus else j
    while plus and k > lo and s[k - 1] in " \t":
        k -= 1
    g = k - 1 if k > lo and s[k - 1] in _SELECTORS else k
    if g > lo and s[g - 1] in MODIFIERS:
        return k, "-"                   # "⌘ -" -> "⌘-", "⌘ + -" -> "⌘-"
    w = _LAST_WORD.search(s, max(0, k - 8), k)
    if w is None or w.group().lower() not in WORD_MODIFIERS:
        return None                     # (most dashes stop here)
    a, word = w.start(), w.group()
    before = s[a - 1] if a else ""
    if before and (before.isalnum() or before == "_"):
        return None                     # "xCmd -"
    if before and before in "+/-":
        # the last of several modifiers ("Cmd+Shift -", "Cmd/Ctrl + -"): find the chord's start
        if plus:
            hit = _WOPEN.search(s, max(0, j - _MINUS_LOOK), j)      # as ends_in_open_chord
        else:
            hit = _MINUS_CHORD.search(s, max(0, k - _MINUS_LOOK), k)
    elif plus:
        hit = _WOPEN.match(s, a, j)                                 # "Shift + -"
    else:
        hit = word.lower() in _MINUS_LONE or word in _MINUS_LONE_CAP
    return (k, "+-") if hit else None   # "Cmd -" -> "Cmd+-"


def ends_in_minus_key(s: str) -> bool:
    """True if `s` ends in a spaced "-" that is the Minus key ("Zoom out: Cmd
    -"), not a trailing dash (punct.terminate)."""
    return s[-1:] == "-" and _minus_chord(s, len(s) - 1) is not None


def minus_keys(text: str) -> str:
    """Glue a line-final Minus key to its chord ("Cmd -" -> "Cmd+-", "⌘ -" ->
    "⌘-"), so verbalize() and word_chords() read "Command Minus" (misaki
    drops a lone "-")."""
    if "-" not in text:
        return text
    out: list[str] = []
    last = 0
    for m in _LINE_MINUS.finditer(text):
        hit = _minus_chord(text, m.start())
        if hit:
            out.append(text[last:hit[0]])
            out.append(hit[1])
            last = m.end()
    if not out:
        return text
    out.append(text[last:])
    return "".join(out)


def words_present(text: str) -> bool:
    """True if word_chords() may have anything to do: a "+", a modifier word
    before "-" or "/", or an abbreviation read alone (C-speed substring
    tests; a case-insensitive regex scan cost as much as the pass)."""
    if "+" in text or any(w in text for w in WORD_ALONE):
        return True
    if "-" not in text and "/" not in text:
        return False
    low = text.lower()
    return any(w + "-" in low or w + "/" in low for w in WORD_MODIFIERS)


def word_chords(text: str) -> str:
    """Keyboard chords written in words -> key names (see the module docstring)."""
    if not words_present(text):
        return text
    return _WORDS.sub(_say_words, text)


def verbalize(text: str) -> str:
    """Key glyphs and arrows -> words (see the module docstring)."""
    if _TRIGGER.search(text):
        text = _DUP.sub(_dedupe, text)
        text = _SEQ.sub(_say_seq, text)
    if "->" in text or _TRIGGER.search(text):
        chained = _chained(text)
        text = _ARROW.sub(lambda m: _say_arrow(m, chained), text)
    return text
