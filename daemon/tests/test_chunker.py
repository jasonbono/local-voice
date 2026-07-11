from harkd.chunker import PARAGRAPH_PAUSE_MS, SENTENCE_PAUSE_MS, chunk, split_sentences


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
    text = "word " * 100
    chunks = chunk(text.strip())
    assert len(chunks) >= 2
    assert all(len(c.text) > 0 for c in chunks)


def test_soft_linebreaks_joined():
    chunks = chunk("This sentence was\nwrapped by a PDF viewer.")
    assert chunks[0].text == "This sentence was wrapped by a PDF viewer."


def test_empty():
    assert chunk("") == []
    assert chunk("   \n\n  ") == []
