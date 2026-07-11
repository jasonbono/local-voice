"""Sentence-aware chunking tuned for streaming TTS.

Goals, in priority order:
1. Tiny first chunk → fast time-to-first-audio.
2. Chunks big enough that prosody doesn't get choppy (merge short sentences).
3. Paragraph boundaries preserved → longer pause between paragraphs.

split_sentences() is O(n): boundary checks look at a bounded tail, and
sentence strings are sliced only when a split actually happens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Abbreviations that are (almost) never sentence-final — titles and
# forward references. The period after these never ends a sentence,
# even when a capitalized word follows ("Dr. Smith").
_NEVER_FINAL = {
    "mr", "mrs", "ms", "dr", "prof", "rev", "hon", "mt",
    "gen", "col", "sgt", "capt", "lt", "cmdr", "adm",
    "vs", "fig", "vol", "ch", "sec", "pp",
}

# Abbreviations that CAN end a sentence — only guard them when the next
# word starts lowercase (a continuation, not a new sentence).
_SOMETIMES_FINAL = {
    "sr", "jr", "st", "no", "nos", "etc", "al", "dept", "univ", "inc",
    "ltd", "co", "corp", "est", "approx", "ft",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec", "mon", "tue", "wed", "thu", "fri", "sat", "sun",
}

# A sentence ends with . ! ? optionally followed by closing quotes/brackets.
_BOUNDARY = re.compile(r"([.!?]+[\"')\]]*)\s+")

# The word right before a period. (?<!\w) keeps "1st." from matching "st".
_LAST_WORD = re.compile(r"(?<!\w)([A-Za-z]\w*)\.$")

# How much context the abbreviation check needs — longest abbrev + slack.
_TAIL_WINDOW = 24

FIRST_CHUNK_MAX = 180   # keep the opener small for fast TTFA
TARGET_CHUNK = 300      # merge sentences up to roughly this size
MIN_TAIL = 40           # a sentence shorter than this merges into a neighbor
HARD_CHUNK_MAX = 500    # no chunk may exceed this — bounds per-chunk synthesis
                        # time so streaming clients always see steady frames

SENTENCE_PAUSE_MS = 90
PARAGRAPH_PAUSE_MS = 300


@dataclass
class Chunk:
    text: str
    pause_ms: int  # silence to append after this chunk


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
    if lower in _NEVER_FINAL:
        return True
    # Single initials: "J. R. R. Tolkien" — but not the words "A"/"I",
    # and not the last letter of a dotted acronym ("U.S." ends sentences).
    if len(word) == 1 and word.isupper() and word not in ("A", "I") and not preceded_by_dot:
        return True
    # Sometimes-final abbreviations and dotted acronyms ("U.S.", "e.g.")
    # only guard when a continuation follows: lowercase word, or a digit
    # ("Jan. 15", "No. 5", "approx. 30").
    if next_char.islower() or next_char.isdigit():
        if lower in _SOMETIMES_FINAL:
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


def chunk(text: str) -> list[Chunk]:
    """Turn normalized text into an ordered list of speakable chunks."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []

    for p_idx, para in enumerate(paragraphs):
        # Soft line breaks inside a paragraph (PDF copies) become spaces.
        para = re.sub(r"\s*\n\s*", " ", para)
        sentences = split_sentences(para)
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

    # Unpunctuated text (logs, minified prose) produces oversized "sentences".
    # Hard-split every chunk on word boundaries: the opener to FIRST_CHUNK_MAX
    # for fast first audio, everything to HARD_CHUNK_MAX so a single chunk's
    # synthesis time stays bounded and the stream never goes silent for long.
    bounded: list[Chunk] = []
    for c_idx, c in enumerate(chunks):
        limit = FIRST_CHUNK_MAX if c_idx == 0 else HARD_CHUNK_MAX
        bounded.extend(_hard_split(c, limit, HARD_CHUNK_MAX))
    return bounded


def _hard_split(c: Chunk, first_limit: int, rest_limit: int) -> list[Chunk]:
    """Split one chunk into word-boundary pieces of bounded length."""
    if len(c.text) <= first_limit:
        return [c]
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0
    limit = first_limit
    for word in c.text.split():
        added = len(word) + (1 if current else 0)
        if current and current_len + added > limit:
            pieces.append(" ".join(current))
            current = [word]
            current_len = len(word)
            limit = rest_limit
        else:
            current.append(word)
            current_len += added
    if current:
        pieces.append(" ".join(current))
    return [
        Chunk(text=p, pause_ms=c.pause_ms if i == len(pieces) - 1 else SENTENCE_PAUSE_MS)
        for i, p in enumerate(pieces)
    ]
