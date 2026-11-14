import random

import pytest

from harkd import chunker
from harkd.chunker import (
    CLAUSE_PAUSE_MS,
    HARD_CHUNK_MAX,
    PARAGRAPH_PAUSE_MS,
    SENTENCE_PAUSE_MS,
    Chunk,
    chunk,
    pause_after,
    split_sentences,
)
from harkd.textnorm import normalize

LONG_OPENER = (
    "Despite the unusually heavy rain that had fallen across the valley throughout "
    "the entire week, the farmers gathered at dawn to begin harvesting what remained "
    "of the fragile crop. The work was slow. By noon, the sky had cleared and the mood "
    "lifted considerably, though nobody dared to say aloud that the worst might be over."
)


def test_basic_sentences():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_abbreviations_not_split():
    got = split_sentences("Dr. Smith arrived. He was late.")
    assert got == ["Dr. Smith arrived.", "He was late."]


def test_eg_not_split():
    got = split_sentences("Use tools, e.g. hammers, wisely. Then rest.")
    assert got == ["Use tools, e.g. hammers, wisely.", "Then rest."]


def test_decimals_not_split():
    got = split_sentences("Pi is 3.14 roughly. Tau is bigger.")
    assert got == ["Pi is 3.14 roughly.", "Tau is bigger."]


def test_initials_not_split():
    got = split_sentences("J. R. R. Tolkien wrote it. It was long.")
    assert got[-1] == "It was long."


def test_first_chunk_is_single_sentence():
    text = "Short opener. " + "This much longer sentence keeps going for a while. " * 5
    chunks = chunk(text)
    assert chunks[0].text == "Short opener."


def test_no_text_dropped():
    text = "Alpha beta. Gamma delta! Epsilon? Zeta eta theta. Iota."
    chunks = chunk(text)
    joined = " ".join(c.text for c in chunks)
    for word in ["Alpha", "Gamma", "Epsilon", "Zeta", "Iota"]:
        assert word in joined


def test_paragraph_pause():
    chunks = chunk("First paragraph here.\n\nSecond paragraph here.")
    assert chunks[0].pause_ms == PARAGRAPH_PAUSE_MS
    assert chunks[-1].pause_ms == 0


def test_sentence_pause_within_paragraph():
    chunks = chunk("One sentence. " + "Another follows with more words to avoid merging. " * 8)
    if len(chunks) > 2:
        assert chunks[0].pause_ms == SENTENCE_PAUSE_MS


def test_giant_unpunctuated_line_splits():
    text = "word " * 300
    chunks = chunk(text.strip())
    assert len(chunks) >= 3
    assert all(len(c.text) > 0 for c in chunks)


def test_soft_linebreaks_joined():
    chunks = chunk("This sentence was\nwrapped by a PDF viewer.")
    assert chunks[0].text == "This sentence was wrapped by a PDF viewer."


def test_empty():
    assert chunk("") == []
    assert chunk("   \n\n  ") == []


def test_long_first_sentence_is_never_cut():
    # Kokoro plans a chunk as one utterance: a cut mid-sentence used to give
    # the head a sentence-final fall and a pause ("...have no." | "Windows key").
    # Fast first audio now comes from windowed decoding in the engine.
    chunks = chunk(LONG_OPENER)
    assert chunks[0].text == (
        "Despite the unusually heavy rain that had fallen across the valley throughout "
        "the entire week, the farmers gathered at dawn to begin harvesting what remained "
        "of the fragile crop.")
    assert chunk("Many Windows keyboards have no Windows key on the right side; they have a "
                 "Menu key or Fn there instead.")[0].text.startswith("Many Windows keyboards have no Windows key")


def test_chunks_end_at_sentence_ends():
    text = "Short opener. " + LONG_OPENER * 3
    chunks = chunk(text)
    assert all(len(c.text) <= HARD_CHUNK_MAX for c in chunks)
    for c in chunks:
        assert c.text[-1] in ".!?", c.text
        assert c.pause_ms in (0, SENTENCE_PAUSE_MS, PARAGRAPH_PAUSE_MS)


def test_split_prefers_clause_break():
    c = Chunk("After the long winter ended, the farmers returned to the fields and began "
              "the slow work of planting.", 0)
    head, rest = chunker._split(c, 32, 48)
    assert head.text == "After the long winter ended,"
    assert head.pause_ms == CLAUSE_PAUSE_MS


def test_no_clause_seam_inside_a_date():
    c = Chunk("Dr. Okonkwo arrived in Reykjavik on March 3rd, 2026, carrying a worn copy "
              "of Wittgenstein's Tractatus.", 0)
    head, rest = chunker._split(c, 32, 48)
    assert not head.text.endswith("3rd,")
    assert head.text == "Dr. Okonkwo arrived in Reykjavik"


def test_short_first_sentence_not_split():
    assert chunk("A brief hello to everyone here. More text follows.")[0].text == (
        "A brief hello to everyone here.")


def test_no_seam_after_forward_binding_word():
    c = Chunk("This much longer sentence keeps going for a while and then some more until "
              "it is long enough to need a split somewhere sensible.", 0)
    for limit in range(20, 120, 3):
        head, rest = chunker._split(c, limit, limit)
        assert head.text.split()[-1].lower() not in {"a", "the", "for", "to"}


def test_giant_run_on_is_bounded():
    for text in [("word " * 3000).strip(), ("lorem ipsum, dolor sit amet and so on " * 300).strip()]:
        chunks = chunk(text)
        assert len(chunks) > 1
        assert all(len(c.text) <= HARD_CHUNK_MAX for c in chunks)


def test_splitting_preserves_every_word_in_order():
    for text in [LONG_OPENER, ("lorem ipsum, dolor sit amet and so on " * 300).strip()]:
        assert " ".join(c.text for c in chunk(text)).split() == text.split()


def test_giant_token_is_cut():
    chunks = chunk("x" * 5000)
    assert "".join(c.text for c in chunks) == "x" * 5000
    assert all(len(c.text) <= HARD_CHUNK_MAX for c in chunks)


# ---------------------------------------------------------------- the normalize() contract
def test_line_break_is_a_boundary_without_abbreviation_guard():
    assert chunk("Meet with Dr.\ncall the bank")[0].text == "Meet with Dr."
    assert chunk(normalize("- Meet with Dr.\n- call the bank"))[0].text == "Meet with Dr."
    assert split_sentences("Meet Dr. Smith today.") == ["Meet Dr. Smith today."]


def test_unterminated_line_is_a_soft_wrap_for_raw_callers():
    assert [c.text for c in chunk("one\ntwo\nthree.\nFour.")] == ["one two three.", "Four."]


@pytest.mark.parametrize("sep", ["\r\n", "\r", "\x85", "\u2028", "\x0b"])
def test_raw_separators_are_line_breaks(sep):
    assert [c.text for c in chunk(f"First line.{sep}Second line.")] == ["First line.", "Second line."]


@pytest.mark.parametrize("sep", ["\u2029", "\x0c", "\r\n\r\n"])
def test_raw_paragraph_separators(sep):
    cs = chunk(f"First paragraph.{sep}Second paragraph.")
    assert [c.text for c in cs] == ["First paragraph.", "Second paragraph."] and cs[0].pause_ms == PARAGRAPH_PAUSE_MS


def test_seam_precheck_never_skips_a_split():
    rng = random.Random(3)
    alphabet = ["a", "b", " ", ".", "!", "?", '"', "'", ")", "]", "\u201d", "\u2019", "Dr", "U.S", "3.14"]
    for _ in range(20000):
        u = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 12))).strip()
        if u and not chunker._SEAM.search(u):
            assert split_sentences(u) == [u], u


def test_closing_paren_quote_seam_still_splits():
    assert split_sentences('He said (quote "go.") Then left.') == ['He said (quote "go.")', "Then left."]


# ---------------------------------------------------------------- the user's Apple Notes example
NOTES_CHUNKS = [
    ("RCT design.", SENTENCE_PAUSE_MS),
    ("To cut down on latency, we will secure advance approval to publish the interim results within two "
     "weeks of each analysis. day 1: RR \u00d7/\u00f7 9 (95% CL). day 30: RR \u00d7/\u00f7 3 (95% CL)", 0),
]


@pytest.mark.parametrize("raw", [
    # Apple Notes' storage string (AX selection) for a heading, a paragraph and two label lines
    "RCT design\nTo cut down on latency, we will secure advance approval to publish the interim results within "
    "two weeks of each analysis\nday 1: RR \u00d7/\u00f7 9 (95% CL)\nday 30: RR \u00d7/\u00f7 3 (95% CL)\n",
    "RCT design\nTo cut down on latency,  we will secure advance approval to publish the interim results within "
    "two weeks of each analysis\nday 1: RR \u00d7/\u00f7 9 (95% CL)\nday 30: RR \u00d7/\u00f7 3 (95% CL)",
])
@pytest.mark.parametrize("source", [None, "com.apple.Notes"])
def test_apple_notes_rct_example_exact_chunks(raw, source):
    # Before: "RCT design To cut down on latency," ... "each analysis day 1:" | "RR ..." (heading
    # and label lines glued into the prose).
    assert [(c.text, c.pause_ms) for c in chunk(normalize(raw, source))] == NOTES_CHUNKS


def test_pause_after_reads_final_punctuation():
    for text in ["It rained.", "Did it rain?", "Stop!", "And then…", 'He said "go."',
                 "(It rained.)", "It rained.  "]:
        assert pause_after(text) == SENTENCE_PAUSE_MS, text
    for text in ["however,", "as follows:", "first; ", "and then —"]:
        assert pause_after(text) == CLAUSE_PAUSE_MS, text
    for text in ["and then", "the year 2026", ""]:
        assert pause_after(text) == 0, text


def test_pause_ordering():
    assert 0 < CLAUSE_PAUSE_MS < SENTENCE_PAUSE_MS < PARAGRAPH_PAUSE_MS
