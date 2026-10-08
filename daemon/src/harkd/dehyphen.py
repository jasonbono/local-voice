"""Line-end hyphenation: "infor-|mation" -> "information", "well-|known" stays.

A hyphen at a line end is either typesetting (the word was split to fill
the line, as in PDFs and justified text) or part of the word (a compound
that happened to wrap at its own hyphen). The oracle is misaki's US
gold + silver lexicon (the G2P Kokoro already uses, so no new dependency),
backed by a suffix-stem fallback and the words of the selection itself.

The lexicon is ~180k entries and takes ~0.1 s to load; the daemon calls
preload() at startup so no request pays for it. If misaki is unavailable,
the oracle falls back to the selection's own words.

The same lexicon also tells a common word from a name (common_word()): its
gold keys are written lowercase for words ("monday" is not one of them) and
capitalized for names ("Elizabeth", "Monday"). lines.py uses that to read
"Departure: we leave at 2" as a new item but "Elizabeth: 'perhaps'" as a
speaker.

O(len(left) + len(right)) per call: one anchored regex and set lookups.
"""

from __future__ import annotations

import json
import re
from importlib import resources

_LEX: frozenset[str] | None = None
_LEX_LOWER: frozenset[str] = frozenset()     # gold keys written lowercase: common words
_LEX_CAPS: frozenset[str] = frozenset()      # gold keys written capitalized: names

ALPHA_RUN = re.compile(r"[A-Za-z]+")
_SUFFIXES = ("s", "es", "ed", "d", "ing", "ly", "er", "ers", "ion", "ions")


# A top-level key of misaki's pretty-printed lexicon files: '  "word": ...'
# at an indent of exactly two (the POS entries of a word's dict sit at four).
_TOP_KEY = re.compile(r'^  "((?:[^"\\\n]|\\.)*+)": ', re.MULTILINE)


def _keys(text: str) -> list[str]:
    """The words of one lexicon file, without building its phoneme values
    (json.loads of both files peaked at ~55 MiB and left harkd's RSS ~70 MiB
    higher for good; only the keys are kept). Falls back to json.loads if
    the file is not laid out as expected."""
    keys = _TOP_KEY.findall(text) if text.startswith("{\n  \"") else []
    if not keys:
        return list(json.loads(text))
    return [json.loads(f'"{k}"') if "\\" in k else k for k in keys]


def _lexicon() -> frozenset[str]:
    """misaki's gold + silver US lexicon, lowercased, as a word oracle."""
    global _LEX, _LEX_LOWER, _LEX_CAPS
    if _LEX is None:
        words: set[str] = set()
        lower: set[str] = set()
        caps: set[str] = set()
        try:
            data = resources.files("misaki").joinpath("data")
            for name in ("us_gold.json", "us_silver.json"):
                keys = _keys(data.joinpath(name).read_text(encoding="utf-8"))
                # (an already-lowercase key is shared, not copied, between the sets)
                words.update(k if k.islower() else k.lower() for k in keys)
                if name == "us_gold.json":
                    lower.update(k for k in keys if k[:1].islower())
                    caps.update(k for k in keys if k[:1].isupper())
                del keys
        except Exception:  # noqa: BLE001 - no lexicon: the selection's own words still help
            pass
        _LEX = frozenset(words)
        _LEX_LOWER, _LEX_CAPS = frozenset(lower), frozenset(caps)
    return _LEX


def common_word(word: str) -> bool:
    """A dictionary word that is not (also) a name: "departure", "note" but
    not "Monday", "Elizabeth", "May". False when the lexicon is unavailable."""
    _lexicon()
    return word.lower() in _LEX_LOWER and word not in _LEX_CAPS


def preload() -> None:
    """Load the lexicon now (daemon startup), not on the first request that
    contains a line-end hyphen."""
    _lexicon()


def _known(word: str, doc: set[str]) -> bool:
    w = word.lower()
    lex = _lexicon()
    if w in lex or w in doc:
        return True
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3 and w[: -len(suf)] in lex:
            return True
    return False


def dehyphenate(left: str, right: str, doc: set[str]) -> bool:
    """Should the hyphen ending `left` be dropped when `right` is joined on?

    True for 'infor-' + 'mation'; False for 'well-' + 'known'. `doc` is the
    set of lowercase words of the whole selection (a word spelled out
    elsewhere in the text is known even if the lexicon lacks it).
    """
    i = len(left) - 1                 # left ends with "-"
    j = i
    while j > 0 and left[j - 1].isascii() and left[j - 1].isalpha():
        j -= 1
    rm = ALPHA_RUN.match(right)
    if not rm or i - j < 2 or rm.end() < 2:
        return False                  # "x-" / "-y": too short to judge, keep the hyphen
    lw, rw = left[j:i], rm.group(0)
    if j > 0 and left[j - 1] == "-":
        return False                  # "time-to-" + "first": the token is already a compound
    if rw[0].isupper() or lw.isupper() or "-" in right.split(None, 1)[0]:
        return False                  # "KOMA-Script", "ATX-style", "markdown-|footnotes-pipe"
    if _known(lw + "-" + rw, doc):
        return False
    if _known(lw + rw, doc):
        return True
    lex = _lexicon()
    # Neither form is known: two real words ("on-device", "open-weight") are
    # a compound; a fragment ("sam-" + "plesfrom...") is a broken word.
    return not (lw.lower() in lex and rw.lower() in lex)
