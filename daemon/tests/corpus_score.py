"""Score normalize() + chunk() against the line-break corpus labels.

Used by test_linebreak_corpus.py; the corpus and its labelling rules are
described in fixtures/README.md.

* Tokens are \\w+ runs, lowercased; the expected and produced token streams
  are aligned with difflib.
* A produced sentence boundary after a word: the word ends in [.!?]
  (optionally followed by closing quotes/brackets), or it is the last word of
  a chunk whose pause is at least SENTENCE_PAUSE_MS. Opener and ramp cuts at
  clause or word seams are latency devices and are ignored.
* MISSED (glue): an expected unit ending in a sentence or paragraph boundary
  whose last token has no produced boundary.
* SPURIOUS (a false period): a produced boundary after a token that neither
  ends a unit nor is followed by [.!?] in the expected text, or after a
  "soft" unit. Inserted tokens count too (a running head ending in '.').
* DANGLING HYPHEN: chunk text containing "word- word" (unjoined line-end
  hyphenation is wrong whether the word is a compound or not).
* DROPPED: expected words missing from the output (text silently deleted:
  an over-eager page-number, running-head or wordless-unit rule). Numbers
  are exempt (the labels keep section numbers, enumerators and page numbers
  that the pipeline drops by design), and so is a word the output spells
  with the same letters split differently ("samplesfromforty" vs
  "sam-plesfromforty").
* The expected text is read with the same word rewrites as normalize()
  ("400 ms" -> "400 milliseconds", "Cmd+Q" -> "Command Q"): they change
  what a token says, not where a line breaks, and the labels keep the raw
  words.
* Lenient: paragraph vs sentence strength is not compared.
"""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

from harkd import chunker, keys, textnorm
from harkd import units as unit_words

CORPUS = Path(__file__).parent / "fixtures" / "linebreak_corpus.json"
WORD = re.compile(r"\w+")
END = re.compile(r"[.!?][\"')\]]*$")
DANGLING = re.compile(r"\w+- +\w+")


def fixtures(tier: str | None = None) -> list[dict]:
    fx = json.loads(CORPUS.read_text(encoding="utf-8"))
    return [f for f in fx if tier is None or f["tier"] == tier]


def produced_stream(raw: str, source: str | None = None):
    text = textnorm.normalize(raw, source)
    chunks = chunker.chunk(text)
    toks, flags = [], []
    for ci, c in enumerate(chunks):
        words = c.text.split()
        chunk_break = c.pause_ms >= chunker.SENTENCE_PAUSE_MS or ci == len(chunks) - 1
        for wi, w in enumerate(words):
            brk = bool(END.search(w)) or (wi == len(words) - 1 and chunk_break)
            parts = WORD.findall(w.lower())
            if not parts:
                if brk and flags:
                    flags[-1] = True
                continue
            toks.extend(parts)
            flags.extend([False] * len(parts))
            if brk:
                flags[-1] = True
    return toks, flags, chunks, text


def _read_words(text: str) -> str:
    return unit_words.verbalize(keys.word_chords(text))


def expected_stream(units):
    toks, kinds = [], []  # kind per token: None | "own_end" | ("unit_end", boundary, own_end)
    for u in units:
        utoks, ukinds = [], []
        for w in _read_words(u["text"]).split():
            parts = WORD.findall(w.lower())
            if not parts:
                if END.search(w) and ukinds:
                    ukinds[-1] = "own_end"
                continue
            utoks.extend(parts)
            ukinds.extend([None] * len(parts))
            if END.search(w):
                ukinds[-1] = "own_end"
        if not utoks:
            continue
        own = ukinds[-1] == "own_end"
        ukinds[-1] = ("unit_end", u["boundary_after"], own)
        toks.extend(utoks)
        kinds.extend(ukinds)
    return toks, kinds


def score(fx: dict, source: str | None = None) -> dict:
    ptoks, pflags, chunks, text = produced_stream(fx["raw"], source)
    etoks, ekinds = expected_stream(fx["expected_units"])
    sm = difflib.SequenceMatcher(a=etoks, b=ptoks, autojunk=False)
    emap = {}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            emap[a + k] = b + k
    missed, spurious, dropped = [], [], []
    # Produced tokens with no expected counterpart (a running head we expected
    # to be dropped) must not introduce a break unless the preceding expected
    # token ends a unit.
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op in ("delete", "replace") and "".join(etoks[a1:a2]) != "".join(ptoks[b1:b2]):
            kept = set(ptoks[b1:b2])
            dropped.extend(t for t in etoks[a1:a2] if not t.isdigit() and t not in kept)
        if op in ("insert", "replace") and any(pflags[b1:b2]) and a1 > 0:
            span = ekinds[a1 - 1:max(a2, a1)]
            ok = any(k == "own_end" or (isinstance(k, tuple) and (k[1] != "soft" or k[2])) for k in span)
            if not ok:
                spurious.append(" ".join(etoks[max(0, a1 - 3):a1]) + " | +[" + " ".join(ptoks[b1:b2]) + "]")
    for i, kind in enumerate(ekinds):
        if i not in emap:
            continue
        has = pflags[emap[i]]
        ctx = " ".join(etoks[max(0, i - 3):i + 1]) + " | " + " ".join(etoks[i + 1:i + 3])
        if isinstance(kind, tuple):
            _, b, own = kind
            if i == len(etoks) - 1:
                continue  # end of text: always fine
            if b in ("sentence", "paragraph"):
                if not has:
                    missed.append(ctx)
            elif has and not own:
                spurious.append(ctx)
        elif kind is None and has:
            spurious.append(ctx)
    dangling = [m.group(0) for c in chunks for m in DANGLING.finditer(c.text)]
    return {
        "id": fx["id"], "missed": missed, "spurious": spurious, "dangling_hyphens": dangling, "dropped": dropped,
        "pass": not missed and not spurious and not dangling and not dropped,
        "normalized": text, "chunks": [c.text for c in chunks],
    }
