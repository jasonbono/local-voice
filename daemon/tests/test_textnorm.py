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


# ---------------------------------------------------------------- keyboard and UI symbols
# misaki drops "⌘" and "⌥⎋" and says "→" or not depending on the tagger:
# they reach Kokoro as words.
@pytest.mark.parametrize("raw,out", [
    ("doesn't treat either as ⌘.", "doesn't treat either as Command."),
    ("Press ⌥⎋ to read the selection.", "Press Option Escape to read the selection."),
    ("Press ⌘⇧Y or ⌃⌘Q.", "Press Command Shift Y or Control Command Q."),
    ("Press ⌃⌥⌘⎋ to force quit.", "Press Control Option Command Escape to force quit."),
    ("⌘⌫ moves it to the Bin, ⇧⇥ goes back a field.", "Command Delete moves it to the Bin, Shift Tab goes back a field."),
    ("⏎ ↩ ↵ ⌤ ⌦ ⇪ ␣ ⇞ ⇟ ⏏", "Return Return Return Enter Forward Delete Caps Lock Space Page Up Page Down Eject"),
    ("Use ⌘c, then ⌘v.", "Use Command C, then Command V."),                 # a single letter is said as a letter
    ("Use ⌘K ⌘S for the keymap.", "Use Command K Command S for the keymap."),
    ("⌘1 to ⌘9 switch tabs", "Command 1 to Command 9 switch tabs"),
    ("Press ⌘Space.", "Press Command Space."),
    ("the ⌘ key", "the Command key"),
    ("Press⌘C", "Press Command C"),                                           # glued to a word
    ("Press ⌘↩\ufe0e to send.", "Press Command Return to send."),            # text presentation selector
    ("Click the \uf8ff menu.", "Click the Apple menu."),
])
def test_key_glyphs_and_chords_are_read_as_key_names(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    ("⌘-click a link", "Command click a link"),
    ("⌘ + click a link", "Command click a link"),
    ("⌘+⇧+4 takes a screenshot", "Command Shift 4 takes a screenshot"),
    ("⌘ + Shift + 4 takes a screenshot", "Command Shift 4 takes a screenshot"),
    ("Zoom with ⌘+ and ⌘-, reset with ⌘0.", "Zoom with Command Plus and Command Minus, reset with Command 0."),
    ("Use ⌘/⌃ C.", "Use Command or Control C."),
    ("⌘← and ⌥→ move by line and word.", "Command Left Arrow and Option Right Arrow move by line and word."),
    ("Press fn ⌘ ←", "Press fn Command Left Arrow"),
])
def test_chord_joiners(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    # the punctuation after a modifier is the key, or the sentence's own
    ("Open Settings (⌘,) now.", "Open Settings (Command Comma) now."),
    ("Press ⌘, to open Settings.", "Press Command Comma to open Settings."),
    ("Hold ⌘, then click.", "Hold Command, then click."),
    ("Press ⌘. to stop.", "Press Command Period to stop."),
    ("Press ⌘⇧. to show hidden files.", "Press Command Shift Period to show hidden files."),
    ("Press ⌘[ and ⌘] to go back.", "Press Command Left Bracket and Command Right Bracket to go back."),
    ("⌘/ comments a line, ⌘\\ splits, ⌘= zooms, ⌘` cycles", "Command Slash comments a line, Command Backslash "
     "splits, Command Equals zooms, Command Backtick cycles"),
    ("[⌘] and [⌥]", "[Command] and [Option]"),                   # a bracketed glyph, not "⌘]"
    ("the '⌘' key", "the 'Command' key"),
    # a code span or table cell that is one shortcut is read whole
    ("Press `⌘,` to open Settings and `⌘.` to stop.",
     "Press Command Comma to open Settings and Command Period to stop."),
    ("Press `←` or `⌘[` to go back, `⌘C to copy`.", "Press Left Arrow or Command Left Bracket to go back, "
     "Command C to copy."),
    ("| Action | Keys |\n|---|---|\n| Stop | ⌘. |\n| Settings | ⌘, |\n| Back | ← |",
     "Action, Keys.\nStop, Command Period.\nSettings, Command Comma.\nBack, Left Arrow."),
    ("Stop\t⌘.\nSettings\t⌘,", "Stop, Command Period.\nSettings, Command Comma."),
    # "⌘," at a line end: punct.terminate keeps the comma
    ("Settings… ⌘,\nQuit Hark ⌘Q", "Settings... Command Comma.\nQuit Hark Command Q"),
])
def test_punctuation_keys(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    ("Option (⌥) or Command (⌘)", "Option or Command"),
    ("⌘ (Command), ⌥ (Option), ⇧ Shift, ⌃ Ctrl", "Command, Option, Shift, Control"),
    ("Esc (⎋) closes it.", "Escape closes it."),
    ("⌘ Copy", "Command Copy"),                                   # not its name: both read
])
def test_a_glyph_next_to_its_own_name_is_read_once(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    # a capitalized label or a chain: a menu path
    ("menu bar icon → Hotkey:", "menu bar icon, then Hotkey:"),
    ("Open System Settings → Privacy & Security → Accessibility.",
     "Open System Settings, then Privacy and Security, then Accessibility."),
    ("select text → hotkey → audio", "select text, then hotkey, then audio"),
    ("Go to \uf8ff → System Settings.", "Go to Apple, then System Settings."),
    ("Settings ⇒ General ⟶ About ➜ Name", "Settings, then General, then About, then Name"),
    ("⌥⎋ → Hotkey", "Option Escape, then Hotkey"),
    # a value change, or a lowercase target: "to"
    ("Latency 816 → 494 ms.", "Latency 816 to 494 ms."),
    ("816→494 ms", "816 to 494 ms"),
    ("Median first audio ~2 s -> ~0.5 s.", "Median first audio ~2 s to ~0.5 s."),
    ("speed 1x → 1.5x", "speed 1x to 1.5x"),
    ("Renamed old_name → new_name.", "Renamed old_name to new_name."),
    ("a → b, c → d", "a to b, c to d"),                         # a comma ends a chain
    ("x ← x + 1", "x from x + 1"),
    # "->" only between spaces: "ptr->next" is code
    ("a->b and ptr->next", "a->b and ptr->next"),
])
def test_arrows_between_words_are_connectors(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    ("Press → to continue.", "Press Right Arrow to continue."),
    ("Press ↑ twice.", "Press Up Arrow twice."),
    ("Click the → icon.", "Click the Right Arrow icon."),
    ("the ← key", "the Left Arrow key"),
    ("Use ← / → to switch tabs.", "Use Left Arrow or Right Arrow to switch tabs."),
    ("Use ←/→ or ↑↓ to move.", "Use Left Arrow or Right Arrow or Up Arrow or Down Arrow to move."),
    ("← → ← →", "Left Arrow or Right Arrow or Left Arrow or Right Arrow"),
    # "↑" / "↓" otherwise go up and down
    ("Revenue ↑12% and churn ↓ 3%.", "Revenue up 12% and churn down 3%."),
    ("p50 ↓ 30 ms; p95 ↑ 12 ms", "p50 down 30 ms; p95 up 12 ms"),
    ("Scroll ↑ to the top.", "Scroll up to the top."),
])
def test_arrow_keys_and_trends(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    ("Next →", "Next"),
    ("← Back", "Back"),
    ("(→ Settings)", "(Settings)"),
    ("Read more →\nAnother line here.", "Read more.\nAnother line here."),
    ("foo,→ bar", "foo, bar"),
    ("➡\ufe0f Next step", "Next step"),
    ("→", ""),
])
def test_decorative_arrows_are_dropped(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    # a line of glyphs has words in it: it used to be dropped as wordless
    ("Hotkey:\n⌥⎋\nThen it reads.", "Hotkey.\nOption Escape.\nThen it reads."),
    ("Shortcuts\n⌥⎋\n⌘⇧Y\nDone", "Shortcuts.\nOption Escape.\nCommand Shift Y.\nDone"),
    # key glyphs at a line start are words, not bullets; "→ " still is a bullet
    ("⌘ C  Copy\n⌘ V  Paste\n⌘ Z  Undo", "Command C Copy.\nCommand V Paste.\nCommand Z Undo"),
    ("⎋\tClose the window\n⌘\tKeep it open", "Escape, Close the window.\nCommand, Keep it open."),
    ("→ first\n→ second", "first.\nsecond."),
    ("-> first\n-> second", "first.\nsecond."),
])
def test_key_glyph_lines(raw, out):
    assert normalize(raw) == out


def test_key_tables_agree():
    from harkd import keys

    assert set(keys.ALIASES) <= set(keys.MODIFIERS) | set(keys.KEYS)
    assert keys.GLYPHS.isdisjoint(keys.ARROWS) and keys.GLYPHS.isdisjoint(keys.CONNECTORS)
    assert not keys.present("Plain prose, with commas and one number: 42.")
