"""Numbers with a sign or a unit, read as words.

Technical text (and AI answers about it) is full of "~2 s", "494 ms",
"<100 ms" and "16GB". misaki has no unit table: it spells "ms" "em ess",
reads "mm" as "m" and "2s" as "twos", says "tilde" through espeak (a "words
count mismatch" in the log), and silently drops "<" and ">" before a
number, and a negative number in some taggings ("gain of -3 dB" -> "gain of
dee bee"). normalize() hands them over as words:

* a unit after a number: "494 ms" -> "494 milliseconds", "16GB" -> "16
  gigabytes", "1 s" -> "1 second", "a 5-min walk" -> "a 5-minute walk".
  Units misaki already says well ("GHz", "°C") are left to it. A bare "s"
  glued to a number is a plural as often as seconds ("1990s", "in her 30s",
  "1s and 0s", "429s"): it is seconds only with a decimal ("1.5s"), after a
  sign or "=" ("~30s", "timeout=30s"), or for 1-99 that is not a round ten.
* a range before a unit: "2-3 s" -> "2 to 3 seconds" (misaki: "two-three").
* a rate: "400 GB/s" -> "400 gigabytes per second", "$20/month" -> "$20 per
  month", "30 tok/s" -> "30 tokens per second".
* compound durations: "1m30s" -> "1 minute 30 seconds".
* a sign before a number: "~" -> "about", "≈" glued to it -> "about" (a
  spaced "x ≈ 2" is misaki's "approximately"), "<" -> "less than", ">" ->
  "more than" ("greater than" between operands), "-" -> "minus", and an en
  dash used as one ("–5 °C", "(–3 dB)"). Only at the start of a token:
  "~/path", "x~2", "a<b", "UTC-5", "2023-10" and "10–20" keep their signs,
  and so does "10 –20" (a range).

verbalize() runs after line structure and after keys.verbalize() ("816 →
494 ms" is "816 to 494 ms" by then). Linear time: every pattern starts only
at the start of a number (or of its sign), the number is possessive, and
every look at the context is bounded.
"""

from __future__ import annotations

import re

# (singular, plural). Case-sensitive: "MS", "Min" and "S" are not units.
_TIME = {
    "ns": ("nanosecond", "nanoseconds"),
    "µs": ("microsecond", "microseconds"), "μs": ("microsecond", "microseconds"),
    "us": ("microsecond", "microseconds"),       # "30 us": the word "us" never follows a number
    "ms": ("millisecond", "milliseconds"),
    "s": ("second", "seconds"), "sec": ("second", "seconds"), "secs": ("second", "seconds"),
    "min": ("minute", "minutes"), "mins": ("minute", "minutes"),
    "h": ("hour", "hours"), "hr": ("hour", "hours"), "hrs": ("hour", "hours"),
}
# Binary prefixes are read with the familiar names: misaki says "gibibytes"
# with a "j", and a listener needs the size, not the prefix.
_DATA = {
    **dict.fromkeys(("KB", "kB", "kb", "KiB"), ("kilobyte", "kilobytes")),
    **dict.fromkeys(("MB", "mb", "MiB"), ("megabyte", "megabytes")),
    **dict.fromkeys(("GB", "gb", "GiB"), ("gigabyte", "gigabytes")),
    **dict.fromkeys(("TB", "tb", "TiB"), ("terabyte", "terabytes")),
    "PB": ("petabyte", "petabytes"),
    "Kb": ("kilobit", "kilobits"), "Mb": ("megabit", "megabits"), "Gb": ("gigabit", "gigabits"),
    **dict.fromkeys(("kbps", "Kbps"), ("kilobit per second", "kilobits per second")),
    **dict.fromkeys(("Mbps", "mbps"), ("megabit per second", "megabits per second")),
    **dict.fromkeys(("Gbps", "gbps"), ("gigabit per second", "gigabits per second")),
}
_OTHER = {
    "Hz": ("hertz", "hertz"), **dict.fromkeys(("kHz", "KHz", "khz"), ("kilohertz", "kilohertz")),
    "dB": ("decibel", "decibels"),
    "fps": ("frame per second", "frames per second"), "FPS": ("frame per second", "frames per second"),
    "mAh": ("milliamp hour", "milliamp hours"),
    "km": ("kilometer", "kilometers"), "cm": ("centimeter", "centimeters"), "mm": ("millimeter", "millimeters"),
    "kg": ("kilogram", "kilograms"), "mg": ("milligram", "milligrams"), "g": ("gram", "grams"),
    "ml": ("milliliter", "milliliters"), "mL": ("milliliter", "milliliters"),
}
UNITS = {**_TIME, **_DATA, **_OTHER}

# What a rate is per: "GB/s", "$20/month", "tok/s", "s/it".
PER = {
    "s": "second", "sec": "second", "second": "second", "ms": "millisecond",
    "min": "minute", "minute": "minute", "h": "hour", "hr": "hour", "hour": "hour",
    "day": "day", "wk": "week", "week": "week", "mo": "month", "month": "month", "yr": "year", "year": "year",
    "it": "iteration", "tok": "token", "token": "token", "req": "request", "request": "request",
    "frame": "frame", "call": "call", "user": "user", "step": "step", "epoch": "epoch", "sample": "sample",
    "query": "query", "image": "image", "page": "page", "core": "core", "GPU": "GPU", "CPU": "CPU",
}
# Short words that count something per unit: "30 tok/s", "12.3 it/s".
_COUNTS = {"tok": ("token", "tokens"), "req": ("request", "requests"), "it": ("iteration", "iterations")}

_SIGN_WORDS = {"~": "about", "≈": "about", "<": "less than", ">": "more than", "-": "minus"}


def _alt(words) -> str:
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


_NUM = r"(?:\d++(?:[.,]\d++)*+|\.\d++)"
_UNIT_ALT = _alt(UNITS)
_PER_ALT = _alt(PER)


def _tail(named: bool) -> str:
    """What follows the number: a unit (and a rate), a bare rate, or a
    counted word and a rate. Unnamed for the lookahead that requires it."""
    def g(name: str) -> str:
        return f"?P<{name}>" if named else "?:"
    return (rf"(?:({g('usp')}[ \t-]?)({g('unit')}{_UNIT_ALT})(?![\w])(?:/({g('per')}{_PER_ALT})(?![\w]))?"
            rf"|/({g('per2')}{_PER_ALT})(?![\w])"
            rf"|[ \t]?({g('word')}[A-Za-z]{{1,15}})/({g('per3')}{_PER_ALT})(?![\w]))")


_RANGE = rf"(?:-|[ \t]?–[ \t]?){_NUM}"
# A sign starts a token: start of text, a space, or an opening bracket or
# quote before it. "-" must touch the number ("- 3" is a dash); "~", "≈",
# "<" and ">" may have one space ("x ~ 2", "p < 0.05"). An en dash is a
# minus the same way ("–5 °C", "(–3 dB)": typeset text often uses one),
# except after a number or "%" ("10 –20" and "5% –10%" are ranges); "10–20"
# is no token start and "a – b" doesn't touch.
_OPENERS = "\\s(\\[{\"'“‘«"
# (The leading lookahead rejects most positions with one class test before
# the branches and their lookbehinds are tried: 40% faster on prose.)
_UNIT_RE = re.compile(
    rf"(?=[~≈<>\d.–-])"
    rf"(?:(?<![^{_OPENERS}])(?:(?P<sign>[~≈<>])(?P<sp>[ \t]?)|(?P<minus>-|(?<![\d%][ \t])–))"
    rf"(?P<cur>[$€£¥]?)(?=\.?\d)"
    rf"|(?<![\w.,]))"
    rf"(?P<num>{_NUM})(?:(?:-|[ \t]?–[ \t]?)(?P<num2>{_NUM}))?"
    rf"(?(sign)|(?(minus)|(?=(?:{_RANGE})?{_tail(False)})))"
    rf"(?:{_tail(True)})?"
)

# "1h30m", "2h 15m 10s", "1m30s": two or three parts, each glued to its number.
_DURATION_HINT = re.compile(r"\d[hm][ \t]?\d")               # starts with a class: sre skips ahead
_DURATION = re.compile(
    r"(?<![\w.,])(?:(?P<h>\d++)h(?:[ \t]?(?P<hm>\d++)m)?(?:[ \t]?(?P<hs>\d++(?:\.\d++)?)s)?"
    r"|(?P<m>\d++)m[ \t]?(?P<ms>\d++(?:\.\d++)?)s)(?![\w])"
)

_BINARY = re.compile(r"[ \t]++(?:and|or|&)[ \t]++[01]s(?![\w])")       # "1s and 0s"
_BINARY_BEFORE = re.compile(r"(?<![\w])[01]s[ \t]++(?:and|or|&)[ \t]++\Z")
_COMPLEMENT = re.compile(r"[ \t-]?complement")                         # "2s complement"


def _plural(num: str, ranged: bool) -> bool:
    return ranged or num != "1"


def _glued_s_is_seconds(m: re.Match) -> bool:
    """"2s", "1.5s", "~30s" and "timeout=30s" are seconds; "1990s", "her
    30s", "1s and 0s", "429s" and "2s complement" are not."""
    num = m.group("num2") or m.group("num")
    s, end = m.string, m.end()
    if _COMPLEMENT.match(s, end):
        return False
    if m.group("sign") or "." in num or s[m.start() - 1:m.start()] == "=":
        return True
    if "," in num or num.startswith("0"):
        return False
    if num == "1":
        start = m.start("num")
        return not (_BINARY.match(s, end) or _BINARY_BEFORE.search(s, max(0, start - 12), start))
    return len(num) == 1 or (len(num) == 2 and num[1] != "0")


def _sign(m: re.Match) -> str:
    """The word for the sign in `m` ("" if none), with its trailing space."""
    if m.group("minus"):
        return "minus "
    sign = m.group("sign")
    if not sign:
        return ""
    if sign == "≈" and m.group("sp"):
        return "≈ "                     # "x ≈ 2": misaki says "approximately"
    if sign == ">":
        s, at = m.string, m.start()
        if at >= 2 and s[at - 1] in " \t" and (s[at - 2].isalnum() or s[at - 2] in ")]%"):
            return "greater than "      # "x > 5", "(a + b) > 0"
    return _SIGN_WORDS[sign] + " "


def _say(m: re.Match) -> str:
    sign = _sign(m)
    num, num2 = m.group("num"), m.group("num2")
    number = (m.group("cur") or "") + num + (" to " + num2 if num2 else "")
    rest = m.group()[m.end("num2" if num2 else "num") - m.start():]
    unit, per = m.group("unit"), m.group("per") or m.group("per2") or m.group("per3")
    last = num2 or num
    if unit:
        usp = m.group("usp")
        if unit == "s" and not usp and not _glued_s_is_seconds(m):
            return sign + number + rest
        one, many = UNITS[unit]
        if usp == "-":
            return f"{sign}{number}-{one}" + (f" per {PER[per]}" if per else "")       # "a 5-minute walk"
        said = many if _plural(last, bool(num2)) else one
        return f"{sign}{number} {said}" + (f" per {PER[per]}" if per else "")
    if m.group("per2"):
        return f"{sign}{number} per {PER[per]}"
    if m.group("word"):
        word = m.group("word")
        if word in _COUNTS:
            one, many = _COUNTS[word]
            word = many if _plural(last, bool(num2)) else one
        return f"{sign}{number} {word} per {PER[per]}"
    return sign + number


def _say_duration(m: re.Match) -> str:
    parts = []
    for num, (one, many) in ((m.group("h"), _TIME["h"]), (m.group("hm") or m.group("m"), _TIME["min"]),
                             (m.group("hs") or m.group("ms"), _TIME["s"])):
        if num:
            parts.append(f"{num} {one if num == '1' else many}")
    return " ".join(parts)


def present(text: str) -> bool:
    """True if verbalize() may have anything to do (a C-speed scan)."""
    return any(c in text for c in "0123456789")


def verbalize(text: str) -> str:
    """Signs and units around numbers -> words (see the module docstring)."""
    if not present(text):
        return text
    if _DURATION_HINT.search(text):
        text = _DURATION.sub(_say_duration, text)
    return _UNIT_RE.sub(_say, text)
