"""normalize() + chunk() stay linear on adversarial input.

Selections can be 100k chars and both run on the request path. Each shape
below once was, or could become, a quadratic path: a regex that backtracks
over a run, a per-line look-back, a per-chunk re-scan.

Timing on a loaded laptop is noisy, so the checks measure CPU time (a
scheduler preemption adds wall time, not CPU time), are relative and
generous: best-of-3 (noise only adds time), a 4x larger input may take at
most 8x as long (linear ~4x, quadratic ~16x), a pair is measured up to three
times before failing, and the absolute caps are several times the ~100 ms
budget. A linear path with a large constant is checked against plain
wrapped prose of the same size.
"""

import time

import pytest

from harkd import dehyphen
from harkd.chunker import chunk
from harkd.textnorm import normalize


def rep(unit: str, n: int) -> str:
    return (unit * (n // len(unit) + 1))[:n]


SHAPES = {
    # separators and spaces
    "cr_run": lambda n: "a" + "\r" * n + "b",
    "nbsp_run": lambda n: "a" + "\xa0" * n + "b",
    "ls_run": lambda n: "a" + "\u2028" * n + "b",
    "emspace_run": lambda n: "a" + "\u2003" * n + "b",
    # NFC reorders a run of combining marks by insertion sort
    "combining_alternating": lambda n: "a" + rep("\u0323\u0301", n - 1),
    "combining_decomposing": lambda n: "a" + "\u0f73" * (n - 1),
    "combining_astral": lambda n: "a" + rep("\U0001d165\U0001d167", n - 1),
    "combining_mixed_planes": lambda n: "a" + rep("\u0301\U0001d167", n - 1),
    "newlines": lambda n: "\n" * n,
    "u2029_units": lambda n: rep("a\u2029", n),
    # chunker punctuation runs
    "dots": lambda n: "a" + "." * n + "b",
    "bang_question": lambda n: "a" + "!?" * (n // 2) + "b",
    "dot_paren": lambda n: rep(".)", n),
    "ellipsis_run": lambda n: "a" + "\u2026" * n + "b",
    "dr_seams": lambda n: rep("Dr. ", n),
    # markdown and URLs
    "md_link_opens": lambda n: rep("[a](", n),
    "open_brackets": lambda n: "[" * n,
    "backtick_run": lambda n: "`" * n + "a",
    "backtick_pairs": lambda n: rep("``a", n),
    "stars": lambda n: "*" * n,
    "strike_opens": lambda n: rep("~~a", n),
    "strike_spaced_opens": lambda n: rep("~~a ", n),
    "strike_pairs": lambda n: rep("~~a~~ ", n),
    "strike_unclosed_body": lambda n: "~~" + "a" * (n - 2),
    "strike_space_before_closers": lambda n: rep("~~a ~~", n),
    "url_dots_then_a": lambda n: "see http://a.com/" + "." * n + "a",
    "www_dots_then_a": lambda n: "see www.a.com/" + "." * n + "a",
    "www_host_chain": lambda n: rep("www.", n - 2) + "1x",
    "www_host_chain_after_space": lambda n: "x " + rep("www.", n - 4) + "1x",
    "www_hyphen_chain": lambda n: rep("a-www.", n - 2) + "1x",
    "url_parens": lambda n: "see http://a.co/" + ")" * n,
    "email_lines": lambda n: rep("a@b.co\n", n),
    # line classification
    "one_char_lines": lambda n: rep("a\n", n),
    "digit_lines": lambda n: rep("1\n", n),
    "hyphen_lines": lambda n: rep("a-\n", n),
    "number_markers": lambda n: rep("1. ", n),
    "heading_lines": lambda n: rep("\n   #", n),
    "section_heading_run": lambda n: rep("2.1 Abcdefghijkl\n", n),
    "colon_lines": lambda n: rep("a:\n", n),
    "tsv_near_guard": lambda n: rep("ab\tcd\tef\n", n),
    "numrow_near_guard": lambda n: rep("2023 4.2 12% 5.1\n", n),
    "emoji_near_guard": lambda n: rep("\u25aa\ufe0f ab cdefghijkl\n", n),
    "quote_prefixes": lambda n: rep(">" * 1000 + " x\n", n),
    "many_cells": lambda n: rep("|" + "ab|" * 300 + "\n", n),
    "comment_block": lambda n: rep("# the quick brown fox jumps over the lazy dog and\n", n),
    "jsdoc_lines": lambda n: rep(" * the quick brown fox jumps over the lazy dog and\n *\n", n),
    "wrapped_prose": lambda n: rep("The quick brown fox jumps over the lazy dog and keeps\nrunning far away ", n),
    "long_hyphen_left": lambda n: rep("a" * 1000 + "-\nb ", n),
    "label_line_pairs": lambda n: rep("To keep the trial blinded the statistician will hold the key\nday 1: RR\n"
                                      "day 30: RR\n", n),
    "page_numbers": lambda n: rep("the results were\n12\nand we ", n),
    "citation_tail_spaces": lambda n: rep("a" + " " * 196 + "x]\n", n),
    # keyboard and UI symbols (keys.py)
    "key_glyph_run": lambda n: "⌘" * n,
    "chord_joiners": lambda n: rep("⌘+", n),
    "chord_spaced_joiners": lambda n: rep("⌘ + ", n),
    "chord_slash_list": lambda n: rep("⌘/", n),
    "chord_spaced_slash_list": lambda n: rep("⌘ / ", n),
    "chord_word_keys": lambda n: "⌘" + rep("a+", n - 1),
    "chord_spaced_word_keys": lambda n: "⌘" + rep(" + a", n - 1),
    "chord_space_run": lambda n: "⌘" + " " * (n - 2) + "+",
    "selector_run": lambda n: "⌘" + "\ufe0f" * (n - 1),
    "punct_keys": lambda n: rep("⌘. ⌘, ", n),
    "glyph_lines": lambda n: rep("⌥⎋\n", n),
    "glyph_cells": lambda n: rep("| a | ⌘, |\n", n),
    "glyph_code_spans": lambda n: rep("`⌘,` ", n),
    "glyph_aliases": lambda n: rep("Option (⌥) ⌥ Option ", n),
    "words_after_a_glyph": lambda n: "⌘ " + rep("abcdefghij ", n - 2),
    "arrow_run": lambda n: "→" * n,
    "arrow_chain": lambda n: rep("a → ", n),
    "arrow_spaces": lambda n: rep(" → ", n),
    "arrow_after_space_run": lambda n: "a" + " " * (n - 4) + "→ b",
    "space_run_no_arrow": lambda n: "→ x" + " " * (n - 4) + "b",
    "arrow_keys": lambda n: rep("↑↓←→", n),
    "trend_arrows": lambda n: rep("↑1", n),
    "ascii_arrows": lambda n: rep(" -> a", n),
    # signs and units around numbers (units.py)
    "tilde_run": lambda n: "~" * n,
    "tilde_numbers": lambda n: rep("~1", n),
    "tilde_spaced_numbers": lambda n: rep("~ 1", n),
    "sign_space_run": lambda n: "~" + " " * (n - 2) + "1",
    "minus_run": lambda n: "-" * (n - 1) + "1",
    "minus_numbers": lambda n: rep(" -1", n),
    "less_than_run": lambda n: "<" * (n - 1) + "1",
    "digit_run_then_unit": lambda n: "1" * (n - 2) + " s",
    "comma_number_then_unit": lambda n: rep("1,", n - 2) + " s",
    "dot_number_then_unit": lambda n: rep("1.", n - 1) + "s",
    "range_chain": lambda n: rep("1-", n - 3) + "2 s",
    "en_dash_range_chain": lambda n: rep("1–", n - 3) + "2 s",
    "en_dash_run": lambda n: "–" * (n - 1) + "1",
    "en_dash_minus_numbers": lambda n: rep(" –1", n),
    "en_dash_after_numbers": lambda n: rep("1 –1 ", n),
    "en_dash_minus_lines": lambda n: rep("–5 °C\n", n),
    "glued_units": lambda n: rep("1ms", n),
    "spaced_units": lambda n: rep("1 ms ", n),
    "glued_seconds_plurals": lambda n: rep("1s and 0s ", n),
    "unit_rates": lambda n: rep("1 GB/s ", n),
    "word_rates": lambda n: rep("1 tok/s ", n),
    "slash_chain_after_a_number": lambda n: "1 " + rep("ab/", n - 2),
    "long_word_then_rate": lambda n: "1 " + "a" * (n - 4) + "/s",
    "hour_run": lambda n: rep("1h", n),
    "duration_parts": lambda n: rep("1h1m1s ", n),
    # chords in words (keys.py)
    "word_chord_joiners": lambda n: rep("Cmd+", n),
    "word_chord_spaced_joiners": lambda n: rep("Cmd + ", n),
    "word_chord_hyphens": lambda n: rep("Ctrl-", n),
    "word_chord_slashes": lambda n: rep("Cmd/", n),
    "word_chord_alternatives": lambda n: rep("Cmd+Shift+P / ", n),
    "word_chord_key_list": lambda n: "Cmd+" + rep("a/", n - 4),
    "word_chord_space_run": lambda n: "Cmd" + " " * (n - 6) + "+ P",
    "modifier_words": lambda n: rep("Shift ", n),
    "modifier_words_hyphenated": lambda n: rep("shift-work ", n),
    "key_words_alone": lambda n: rep("Cmd Esc ", n),
    "comma_key_lines": lambda n: rep("Settings: Cmd+,\n", n),
    "minus_key_lines": lambda n: rep("Zoom out: Cmd -\n", n),
    "glyph_minus_key_lines": lambda n: rep("⌘ -\n", n),
    "open_chord_minus_lines": lambda n: rep("Cmd/Ctrl + -\n", n),
    "spaced_dash_line_ends": lambda n: rep("a -\n", n),
    "minus_key_space_run": lambda n: "Cmd" + " " * (n - 4) + "-",
    "minus_key_modifier_chain": lambda n: rep("Cmd+", n - 2) + " -",
    "minus_key_closer_run": lambda n: "Cmd -" + ")" * (n - 5),
}
SOURCED = {  # shapes whose expensive path needs a source hint
    "running_heads": (lambda n: rep("the procedure should\nChapter 3. Field Methods 2\nconsult the appendix ", n),
                      "com.apple.Preview"),
    "reflow_label_pairs": (SHAPES["label_line_pairs"], "com.apple.Notes"),
}


def _best(text: str, source: str | None, k: int = 3) -> float:
    best = float("inf")
    for _ in range(k):
        t0 = time.process_time()
        chunk(normalize(text, source))
        best = min(best, time.process_time() - t0)
    return best


def _assert_linear(gen, source=None, n=12_500):
    dehyphen.preload()
    normalize("é")                     # build textnorm's lazy tables outside the timing
    for _ in range(3):
        small, big = _best(gen(n), source), _best(gen(4 * n), source)
        if big < 0.5 and (big < 0.02 or big / max(small, 0.003) < 8):
            return
    pytest.fail(f"t({n})={small * 1000:.1f} ms, t({4 * n})={big * 1000:.1f} ms (CPU)")


@pytest.mark.parametrize("name", list(SHAPES))
def test_linear_time(name):
    _assert_linear(SHAPES[name])


@pytest.mark.parametrize("name", list(SOURCED))
def test_linear_time_with_source_hint(name):
    gen, source = SOURCED[name]
    _assert_linear(gen, source)


@pytest.mark.parametrize("unit", ["Abcde 12\n", "Dr. Abcd\n", "a) Abcdefghi\n", "Abcdefgh 12\n", "2.1 Abcdefghijkl\n",
                                  "\u25aa\ufe0f ab cdefgh\n"])
def test_inputs_just_under_the_classification_guard_stay_inside_budget(unit):
    # ~100 ms on an M-series Mac in Low Power Mode; the cap leaves room for a busy machine
    dehyphen.preload()
    s = rep(unit, 100_000)
    for source in (None, "com.apple.Preview", "com.apple.Notes"):
        t = _best(s, source, k=2)
        if t >= 0.4:
            t = min(t, _best(s, source))         # one retry: a load spike, or real
        assert t < 0.4, (unit, source, t)


@pytest.mark.parametrize("name", ["citation_tail_spaces"])
def test_linear_paths_with_a_large_constant_cost_about_what_prose_costs(name):
    # A 200-char tail searched by an unanchored "\\s*" regex per unit is linear
    # overall but cost ~100 ms at 100k (10x prose); the ratio is load-proof.
    dehyphen.preload()
    shape, prose = SHAPES[name](100_000), SHAPES["wrapped_prose"](100_000)
    for _ in range(3):
        ratio = _best(shape, None) / max(_best(prose, None), 0.001)
        if ratio < 3:
            return
    pytest.fail(f"{name}: {ratio:.1f}x the cost of wrapped prose")


@pytest.mark.parametrize("name", ["arrow_chain", "punct_keys", "glyph_code_spans", "glyph_cells", "glyph_aliases",
                                  "glued_units", "spaced_units", "word_rates", "word_chord_alternatives",
                                  "key_words_alone", "comma_key_lines", "minus_key_lines", "glyph_minus_key_lines"])
def test_symbol_passes_cost_about_what_their_output_costs(name):
    # A glyph becomes a word ("⌘" -> "Command"), so the text downstream grows
    # up to 15x; compared with prose as long as the output, a per-symbol
    # look-around that scans more than a few characters would show here.
    dehyphen.preload()
    shape = SHAPES[name](100_000)
    prose = SHAPES["wrapped_prose"](len(normalize(shape)))
    for _ in range(3):
        ratio = _best(shape, None) / max(_best(prose, None), 0.001)
        if ratio < 3:
            return
    pytest.fail(f"{name}: {ratio:.1f}x the cost of prose as long as its output")


def test_symbol_dense_text_stays_inside_budget():
    dehyphen.preload()
    s = rep("Press ⌘⇧Y or `⌘,` (⌥⎋ → Hotkey), then System Settings → Keyboard: 816 → 494 ms ↑12%.\n", 100_000)
    t = _best(s, None, k=2)
    if t >= 0.4:
        t = min(t, _best(s, None))               # one retry: a load spike, or real
    assert t < 0.4, t


def test_number_dense_text_stays_inside_budget():
    dehyphen.preload()
    s = rep("Latency ~2 s -> ~0.5 s, 494ms p50 (<100 ms), 16GB at 400 GB/s, -3 dB, 2-3 s; press Cmd+Shift+P "
            "or Ctrl+`, Cmd+,\n", 100_000)
    t = _best(s, None, k=2)
    if t >= 0.4:
        t = min(t, _best(s, None))               # one retry: a load spike, or real
    assert t < 0.4, t


def test_line_heavy_input_is_chunked_into_normal_sized_chunks():
    cs = chunk(normalize("1\n" * 50_000))
    assert all("\n" not in c.text for c in cs) and len(cs) < 1000      # merged, not 50k tiny chunks
