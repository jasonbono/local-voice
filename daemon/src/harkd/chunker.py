"""Sentence-aware chunking tuned for streaming TTS.

Goals, in priority order:
1. Tiny first chunk → fast time-to-first-audio.
2. Chunks big enough that prosody doesn't get choppy (merge short sentences).
3. Paragraph boundaries preserved → longer pause between paragraphs.

Input is normally normalize() output (the contract is in punct.py): every
single "\n" ends a unit and is a sentence boundary, with no abbreviation
guard across it. Raw text still works: separators are canonicalized here,
and a "\n" after an unterminated line is a soft wrap.

Everything is O(n): split_sentences() checks a bounded tail per boundary,
_BOUNDARY matches each punctuation run once, and sentence strings are
sliced only when a split actually happens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import punct

# A sentence ends with . ! ? optionally followed by closing quotes/brackets.
# The lookbehind pins each match to the START of a punctuation run and the
# quantifiers are possessive, so "....", "!?!?" or ".)" runs are scanned
# once instead of once per start position (quadratic: 8-10 s at 20k chars).
_BOUNDARY = re.compile(r"(?<![.!?])([.!?]++[\"')\]”’]*+)\s+")
# Cheap pre-check: a unit can only be split where _BOUNDARY could match.
_SEAM = re.compile(r"[.!?][\"')\]”’]*+\s")

# The word right before a period. (?<!\w) keeps "1st." from matching "st".
_LAST_WORD = re.compile(r"(?<!\w)([A-Za-z]\w*)\.$")

# How much context the abbreviation check needs — longest abbrev + slack.
_TAIL_WINDOW = 24

# Time-to-first-audio is the synthesis time of the whole first chunk (Kokoro
# is not autoregressive — nothing plays until the chunk is done), roughly
# 150–200 ms per second of speech on an M4 in Low Power Mode. So the opener
# is cut to a short phrase, and later chunks ramp up in size.
OPENER_TARGET = 32      # ~2 s of speech → first audio in ~200–400 ms
OPENER_SEAM_MAX = 48    # a sentence/clause break this far in beats a word cut
MIN_PIECE = 12          # never split off a fragment shorter than this
RAMP = 3                # each chunk ≤ RAMP × all text before it, so it finishes
                        # synthesizing before the queued audio runs out (holds
                        # while synthesis runs ≥ ~4× realtime)
TARGET_CHUNK = 300      # merge sentences up to roughly this size
MIN_TAIL = 40           # a sentence shorter than this merges into a neighbor
HARD_CHUNK_MAX = 500    # no chunk may exceed this — bounds per-chunk synthesis
                        # time so streaming clients always see steady frames

# Silence appended after a chunk. The engine keeps a short natural margin
# around each chunk's speech (engine.TRIM_TAIL_MS + TRIM_LEAD_MS of the next
# chunk, ~150 ms of near-silence), so a seam's audible gap is that plus the
# pause. Targets are the gaps Kokoro itself leaves inside a chunk: ~0.3–0.6 s
# at a sentence end.
SENTENCE_PAUSE_MS = 250     # seam ≈ 0.4 s
PARAGRAPH_PAUSE_MS = 650    # seam ≈ 0.8 s
CLAUSE_PAUSE_MS = 40        # seam ≈ 0.2 s, after a split at , ; : or a dash

# Clause punctuation followed by whitespace — the next-best seam after a
# sentence end. Not before a digit: "March 3rd, 2026" is one unit.
_CLAUSE_BREAK = re.compile(r"(?:[,;:–—]|\s[–—-])\s++(?!\d)")

# How a piece of text ends, for pause_after().
_ENDS_SENTENCE = re.compile(r"[.!?…][\"')\]”’]*$")
_ENDS_CLAUSE = re.compile(r"[,;:–—-]$")

_WORD = re.compile(r"\S+")

# Words a phrase naturally starts with. Cutting just before one keeps the
# seam at a prosodic boundary when there's no punctuation to use.
_PHRASE_STARTERS = {
    "and", "but", "or", "nor", "so", "yet", "because", "although", "though",
    "while", "whereas", "when", "where", "which", "who", "whom", "whose",
    "that", "if", "unless", "until", "since", "after", "before", "as",
    "with", "without", "in", "on", "at", "for", "from", "to", "of", "by",
    "into", "through", "during", "about", "across", "over", "under",
}

# ...unless the previous word binds forward to it ("for a | while" is not a
# phrase boundary).
_BINDS_FORWARD = {
    "a", "an", "the", "this", "these", "those", "my", "your", "his", "her",
    "its", "our", "their", "some", "any", "no", "every", "each",
    "of", "to", "for", "in", "on", "at", "by", "with", "from", "as", "than",
    "and", "or", "but", "very", "so", "too", "more", "most", "not",
}


@dataclass
class Chunk:
    text: str
    pause_ms: int  # silence to append after this chunk


def pause_after(text: str) -> int:
    """Seam pause after `text`, judged by its final punctuation alone — for
    seams the chunker didn't choose (the engine's own segment splits)."""
    text = text.rstrip()
    if _ENDS_SENTENCE.search(text):
        return SENTENCE_PAUSE_MS
    if _ENDS_CLAUSE.search(text):
        return CLAUSE_PAUSE_MS
    return 0


def _guards_boundary(tail: str, next_char: str) -> bool:
    """True if the period ending `tail` belongs to an abbreviation and
    should NOT be treated as a sentence boundary."""
    m = _LAST_WORD.search(tail)
    if not m:
        return False
    word = m.group(1)
    lower = word.lower()
    idx = m.start(1)
    preceded_by_dot = idx > 0 and tail[idx - 1] == "."

    # Titles & forward references never end a sentence: "Dr. Smith".
    if lower in punct.NEVER_FINAL:
        return True
    # Single initials: "J. R. R. Tolkien" — but not the words "A"/"I",
    # and not the last letter of a dotted acronym ("U.S." ends sentences).
    if len(word) == 1 and word.isupper() and word not in ("A", "I") and not preceded_by_dot:
        return True
    # Sometimes-final abbreviations and dotted acronyms ("U.S.", "e.g.")
    # only guard when a continuation follows: lowercase word, or a digit
    # ("Jan. 15", "No. 5", "approx. 30").
    if next_char.islower() or next_char.isdigit():
        if lower in punct.SOMETIMES_FINAL:
            return True
        if preceded_by_dot:
            return True
    return False


def split_sentences(paragraph: str) -> list[str]:
    """Split one paragraph into sentences, guarding abbreviations & decimals."""
    sentences: list[str] = []
    start = 0
    for m in _BOUNDARY.finditer(paragraph):
        end = m.end(1)
        tail = paragraph[max(start, end - _TAIL_WINDOW):end]
        next_char = paragraph[m.end():m.end() + 1]
        if tail.endswith(".") and _guards_boundary(tail, next_char):
            continue
        sentence = paragraph[start:end].strip()
        if sentence:
            sentences.append(sentence)
        start = m.end()
    tail_text = paragraph[start:].strip()
    if tail_text:
        sentences.append(tail_text)
    return sentences


def _paragraph_units(text: str) -> list[list[str]]:
    """Paragraphs as lists of units. A unit is one line of normalize()
    output; a "\n" after an UNterminated line is a soft wrap (raw callers,
    PDF copies) and joins with a space. O(n)."""
    text = punct.strip_controls(punct.canon_separators(text))
    paragraphs: list[list[str]] = []
    units: list[str] = []
    pending: list[str] = []
    for raw in text.split("\n"):
        line = " ".join(raw.split())          # every Unicode space run -> " "
        if not line:
            if pending:
                units.append(" ".join(pending))
                pending = []
            if units:
                paragraphs.append(units)
                units = []
            continue
        pending.append(line)
        if punct.ends_hard(line):
            units.append(" ".join(pending))
            pending = []
    if pending:
        units.append(" ".join(pending))
    if units:
        paragraphs.append(units)
    return paragraphs


def chunk(text: str) -> list[Chunk]:
    """Turn normalized text into an ordered list of speakable chunks."""
    paragraphs = _paragraph_units(text)
    chunks: list[Chunk] = []

    for p_idx, units in enumerate(paragraphs):
        # A line break is a sentence boundary on its own: no abbreviation
        # guard across it ("Meet with Dr.\ncall the bank" is two items).
        sentences: list[str] = []
        for u in units:
            # most units (one line each) hold a single sentence: skip the
            # regex when no ". " / "! " / "? " can split it
            if _SEAM.search(u):
                sentences.extend(split_sentences(u))
            else:
                sentences.append(u)
        if not sentences:
            continue

        merged: list[str] = []
        for s in sentences:
            # The very first sentence of the utterance stands alone —
            # nothing merges into it — so first audio arrives fast.
            opener_is_open = not chunks and len(merged) == 1 and p_idx == 0
            if not chunks and not merged and p_idx == 0:
                merged.append(s)
                continue
            if merged and not opener_is_open and (
                len(merged[-1]) + len(s) + 1 <= TARGET_CHUNK
                and (len(merged[-1]) < TARGET_CHUNK // 2 or len(s) < MIN_TAIL)
            ):
                merged[-1] = f"{merged[-1]} {s}"
            else:
                merged.append(s)

        last_para = p_idx == len(paragraphs) - 1
        for s_idx, m in enumerate(merged):
            last_in_para = s_idx == len(merged) - 1
            if last_in_para and last_para:
                pause = 0
            elif last_in_para:
                pause = PARAGRAPH_PAUSE_MS
            else:
                pause = SENTENCE_PAUSE_MS
            chunks.append(Chunk(text=m, pause_ms=pause))

    # Bound every chunk. The opener is cut to a short phrase for fast first
    # audio; each later chunk may be at most RAMP× the text queued before it,
    # so synthesis stays ahead of playback; nothing exceeds HARD_CHUNK_MAX
    # (unpunctuated logs/minified prose), so the stream never stalls long.
    bounded: list[Chunk] = []
    queued = 0
    for c in chunks:
        rest: Chunk | None = c
        while rest is not None:
            if not bounded:
                head, rest = _split(rest, OPENER_TARGET, OPENER_SEAM_MAX)
            else:
                limit = min(HARD_CHUNK_MAX, max(OPENER_TARGET, RAMP * queued))
                head, rest = _split(rest, limit, limit)
            bounded.append(head)
            queued += len(head.text)
    return bounded


def _split(c: Chunk, limit: int, seam_limit: int) -> tuple[Chunk, Chunk | None]:
    """Cut a head of at most ~limit chars off `c` at the most natural seam.

    Seams, best first: sentence end, clause punctuation (both may reach out
    to `seam_limit`), just before a phrase-starting word, any space, and as a
    last resort a raw cut. Within a tier the latest seam wins, but none may
    leave a head shorter than MIN_PIECE (or a third of the limit).
    """
    text = c.text
    if len(text) <= seam_limit:
        return c, None
    floor = max(MIN_PIECE, limit // 3)

    def best(positions: list[int], ceiling: int) -> int | None:
        ok = [p for p in positions if floor <= p <= ceiling]
        return max(ok) if ok else None

    def cut(at: int, pause_ms: int) -> tuple[Chunk, Chunk | None]:
        head, tail = text[:at].strip(), text[at:].strip()
        if not tail:
            return c, None
        return Chunk(head, pause_ms), Chunk(tail, c.pause_ms)

    # Every search below looks only at a bounded window, so splitting a huge
    # unpunctuated chunk into many pieces stays linear overall.
    window = text[: seam_limit + _TAIL_WINDOW]

    # 1. Sentence ends (merged chunks hold several sentences). The window's
    # last "sentence" may be cut off mid-way, so it never counts as an end.
    ends, pos = [], 0
    for s in split_sentences(window)[:-1]:
        pos = window.index(s, pos) + len(s)
        ends.append(pos)
    if (at := best(ends, seam_limit)) is not None:
        return cut(at, SENTENCE_PAUSE_MS)

    # 2. Clause punctuation — cut after the mark (and any dash).
    clauses = [m.end() for m in _CLAUSE_BREAK.finditer(window)]
    if (at := best(clauses, seam_limit + 2)) is not None:
        return cut(at, CLAUSE_PAUSE_MS)

    # 3./4. Word boundaries, preferring just before a phrase starter.
    spaces = [m.start() for m in re.finditer(r"\s", window[: limit + 1])]
    starters = [
        p for p in spaces
        if _next_word(window, p + 1).lower().strip("\"'(") in _PHRASE_STARTERS
        and _prev_word(window, p).lower().strip("\"')") not in _BINDS_FORWARD
    ]
    for candidates in (starters, spaces):
        if (at := best(candidates, limit)) is not None:
            return cut(at, 0)

    # 5. No usable space (a giant token): raw cut.
    return cut(limit, 0)


def _prev_word(text: str, end: int) -> str:
    words = text[max(0, end - _TAIL_WINDOW):end].split()
    return words[-1] if words else ""


def _next_word(text: str, start: int) -> str:
    m = _WORD.search(text, start, start + _TAIL_WINDOW)
    return m.group(0) if m else ""
