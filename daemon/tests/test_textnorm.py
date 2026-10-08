import time
import unicodedata

import pytest

from harkd.textnorm import normalize


def test_markdown_stripped():
    # A one-line title paragraph now STARTS the paragraph after it ("Title."
    # + sentence pause) instead of standing alone in its own chunk, which cost
    # ~0.9 s of Kokoro edge silence on each side.
    assert normalize("# Title\n\n**bold** and *italic* and `code`") == "Title.\nbold and italic and code"


def test_links_read_as_text():
    assert normalize("See [the docs](https://example.com/x) here") == "See the docs here"


def test_bare_url_reads_domain():
    out = normalize("Go to https://www.example.com/path?q=1 now")
    assert "example.com" in out
    assert "path" not in out
    assert "https" not in out


def test_email_readable():
    assert normalize("mail research@lucor.ai today") == "mail research at lucor.ai today"


def test_bullets_become_sentences():
    out = normalize("- first item\n- second item")
    assert out == "first item.\nsecond item."


def test_numbered_list():
    out = normalize("1. alpha\n2) beta")
    assert out == "alpha.\nbeta."


def test_citations_removed():
    assert normalize("Known fact [12] indeed [citation needed].") == "Known fact indeed ."


def test_ampersand():
    assert normalize("salt & pepper") == "salt and pepper"


def test_smart_quotes():
    assert normalize("“Hello” she said…") == '"Hello" she said...'


def test_empty_and_whitespace():
    assert normalize("   \n\n  ") == ""


def test_plain_text_untouched():
    text = "Plain prose, with commas and one number: 42."
    assert normalize(text) == text


def test_hard_wrapped_prose_is_joined_without_periods():
    raw = ("Last spring the committee met in\nParis to go over the proposal, and\nI argued that the launch "
           "timeline,\nnot the budget, was NASA's biggest\nrisk. We agreed to revisit it in\nJune.\n")
    assert normalize(raw) == ("Last spring the committee met in Paris to go over the proposal, and I argued that "
                              "the launch timeline, not the budget, was NASA's biggest risk. We agreed to revisit "
                              "it in June.")


# ---------------------------------------------------------------- separators and characters
@pytest.mark.parametrize("sep", ["\n", "\r", "\r\n", "\u2028", "\x0b"])
def test_line_separators_are_hard_breaks(sep):
    assert normalize(f"RCT design{sep}To cut down on latency.") == "RCT design.\nTo cut down on latency."


@pytest.mark.parametrize("sep", ["\u2029", "\x0c", "\r\n\r\n", "\r\r"])
def test_paragraph_separators(sep):
    assert normalize(f"First paragraph ends here.{sep}Second one.") == "First paragraph ends here.\n\nSecond one."


def test_vertical_tab_no_longer_glues_words():
    assert normalize("Sincerely,\x0bSam Rivera") == "Sincerely.\nSam Rivera"


def test_nbsp_and_unicode_spaces_are_spaces():
    assert normalize("a\xa0\xa0b\u2003c\u3000d") == "a b c d"


def test_cp1252_mojibake_is_decoded_and_c1_controls_dropped():
    assert normalize("Team\x92s plan \x96 $9") == "Team's plan \u2013 $9"
    assert normalize("a\x9db") == "ab"


def test_bidi_controls_are_dropped():
    assert normalize("\u200fhello\u200e world") == "hello world"


# ---------------------------------------------------------------- URLs
@pytest.mark.parametrize("raw,out", [
    ("Go to https://www.example.com/path?q=1 now", "Go to example.com now"),
    ("See https://x.io/a/b).", "See x.io)."),
    ("(https://a.org/x.y.)", "(a.org.)"),
    ("https://user:tok@host.com/p, ok", "host.com, ok"),
    ("www.example.com/a/b.", "example.com."),
    ("Visit WwW.Example.com/docs today", "Visit Example.com today"),
    # every sentence end + closer that structure() counted as terminal comes back
    ("Oat milk https://example.com/a.»\nBread from the bakery", "Oat milk example.com.»\nBread from the bakery"),
    ("see www.example.com/a!»\nBread", "see example.com!»\nBread"),
    ("see https://u:pw@example.com/a.»\nBread", "see example.com.»\nBread"),
    ("go to https://example.com.» now", "go to example.com.» now"),
])
def test_url_reads_the_domain_and_keeps_trailing_punctuation(raw, out):
    assert normalize(raw) == out


def test_bare_www_starts_only_at_the_start_of_a_token():
    assert normalize("(www.example.com) and x.www.example.com") == "(example.com) and x.www.example.com"


def test_url_tail_is_linear():
    t0 = time.perf_counter()
    normalize("see http://a.com/" + "." * 50_000 + "a")
    assert time.perf_counter() - t0 < 0.5          # was quadratic: ~19 s at 50k


def test_inline_code_with_any_backtick_run():
    assert normalize("Run ``make`` or `c` or ```make install``` now") == "Run make or c or make install now"


# ---------------------------------------------------------------- soft hyphen
@pytest.mark.parametrize("ws", ["", " ", "\t", "\xa0", "  ", "\u2009"])
def test_line_end_soft_hyphen_survives_trailing_whitespace(ws):
    raw = f"We present a new infor\xad{ws}\nmation retrieval system for the web."
    assert normalize(raw) == "We present a new information retrieval system for the web."


# ---------------------------------------------------------------- combining marks
def test_runs_of_combining_marks_are_capped_before_nfc():
    # UAX #15 stream-safe: at most 30 non-starters in a row reach NFC
    out = unicodedata.normalize("NFD", normalize("a" + "\u0323\u0301" * 50 + " b"))
    assert out == "a" + "\u0323" * 15 + "\u0301" * 15 + " b"
    assert len(normalize("a" + "\u0f73" * 100)) == 1 + 60      # (U+0F73 decomposes into two marks)
    mixed = unicodedata.normalize("NFD", normalize("a" + "\u0301\U0001d167" * 50))   # BMP + astral marks
    assert len(mixed) == 1 + 30
    assert normalize("Café naïve Việt ạ́") == "Café naïve Việt ạ́"
