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


# GFM strikethrough: misaki said "tilde tilde". The struck text is read (the
# user selected it; a correction or a joke needs both words), only the
# delimiters go, at word edges like "*" and "_".
@pytest.mark.parametrize("raw,out", [
    ("This is ~~deleted~~ text.", "This is deleted text."),
    ("I ~~hate~~ love it: ~~$50~~ $30.", "I hate love it: $50 $30."),
    ("**~~both~~**, ~~*both*~~, (~~x~~)", "both, both, (x)"),
    ("~~2 s~~ 3 s", "2 seconds 3 seconds"),                                 # read, then said like any text
    ("~~a ~~b~~", "~~a b"),                                                 # the inner opener is the pair's, as in GFM
    # not strikethrough: inside a word, spaced, unclosed, code, "about"
    ("x~~y~~z, ~~ spaced ~~, ~~open", "x~~y~~z, ~~ spaced ~~, ~~open"),
    ("a = ~~x + ~~y;", "a = ~~x + ~~y;"),
    ("~2 s or ~5 s", "about 2 seconds or about 5 seconds"),
])
def test_strikethrough_delimiters_are_stripped(raw, out):
    assert normalize(raw) == out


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
    ("Latency 816 → 494 ms.", "Latency 816 to 494 milliseconds."),
    ("816→494 ms", "816 to 494 milliseconds"),
    ("Median first audio ~2 s -> ~0.5 s.", "Median first audio about 2 seconds to about 0.5 seconds."),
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
    ("p50 ↓ 30 ms; p95 ↑ 12 ms", "p50 down 30 milliseconds; p95 up 12 milliseconds"),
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


# ---------------------------------------------------------------- chords in words
# misaki spells "Cmd" "C M D" and reads every "+" as "plus": a chord written
# in words is read like a glyph chord.
@pytest.mark.parametrize("raw,out", [
    ("Press Cmd+Shift+P to open the palette.", "Press Command Shift P to open the palette."),
    ("Ctrl+C, Ctrl + V, Ctrl-Z", "Control C, Control V, Control Z"),
    ("Ctrl-Alt-Del", "Control Alt Delete"),
    ("Opt+Click or Option-drag", "Option click or Option drag"),
    ("Alt+Tab, Shift+Enter, Win+R, Fn+F5, Super+L", "Alt Tab, Shift Enter, Windows R, Fn F5, Super L"),
    ("Ctrl+PgUp and Ctrl+Page Down", "Control Page Up and Control Page Down"),
    ("ctrl+shift+t", "Control Shift T"),                                   # a single letter is said as a letter
    ("Use Cmd+1 through Cmd+9.", "Use Command 1 through Command 9."),
    ("Cmd+K Cmd+S opens the keymap.", "Command K Command S opens the keymap."),
    ("Cmd+Shift+3/4 takes a screenshot.", "Command Shift 3 or 4 takes a screenshot."),
    ("Press **Cmd+Shift+P**, type `Reload`.", "Press Command Shift P, type Reload."),
    ("Open it with `Cmd+Shift+P` (`Ctrl+Shift+P` on Windows).",
     "Open it with Command Shift P (Control Shift P on Windows)."),
])
def test_chords_in_words_are_read_as_key_names(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    ("Cmd/Ctrl+K", "Command or Control K"),                                # like "⌘/⌃ K"
    ("Ctrl+Shift+P / Cmd+Shift+P", "Control Shift P or Command Shift P"),
    ("Hold Cmd/Ctrl and click.", "Hold Command or Control and click."),
])
def test_chord_alternatives(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    # after a "+", punctuation is the key
    ("Cmd+, opens Settings.", "Command Comma opens Settings."),
    ("Ctrl+` toggles the terminal, Cmd+/ comments a line.", "Control Backtick toggles the terminal, Command Slash "
     "comments a line."),
    ("Zoom with Cmd++ and Cmd+-, indent with Cmd+].", "Zoom with Command Plus and Command Minus, indent with "
     "Command Right Bracket."),
    ("Press Cmd+.", "Press Command Period."),                               # the key, and still a sentence end
    # at a line end: line structure must not take the key for the line's punctuation
    ("Settings: Cmd+,\nStop: Cmd+.\nComment: Ctrl+Shift+;\nZoom: Cmd + Shift + ,\nQuit: Cmd+Q",
     "Settings: Command Comma.\nStop: Command Period.\nComment: Control Shift Semicolon.\nZoom: Command Shift "
     "Comma.\nQuit: Command Q"),
    ("| Action | Keys |\n|---|---|\n| Settings | Cmd+, |\n| Stop | Cmd+. |\n| Quit | Cmd+Q |",
     "Action, Keys.\nSettings, Command Comma.\nStop, Command Period.\nQuit, Command Q."),
    # a clause comma after a modifier word is not a key
    ("Hold Cmd, then click.", "Hold Command, then click."),
    # a spaced "-" at a line end after a chord is the Minus key, not a trailing dash (misaki drops it)
    ("Zoom out: Cmd -\nZoom out: ⌘ -\nZoom out: Ctrl + -\nZoom out: Cmd+Shift -\nZoom out: Cmd/Ctrl -\n"
     "Zoom out: Alt -\nReset: Cmd+0",
     "Zoom out: Command Minus.\nZoom out: Command Minus.\nZoom out: Control Minus.\nZoom out: Command Shift "
     "Minus.\nZoom out: Command or Control Minus.\nZoom out: Alt Minus.\nReset: Command 0"),
    ("Zoom out: Cmd -", "Zoom out: Command Minus"),                         # the last line too
    ("Zoom out (⌘ -)\nZoom in (`Cmd +`)", "Zoom out (Command Minus).\nZoom in (Command +)"),
    ("| Zoom out | Cmd - |\n| Reset | Cmd+0 |", "Zoom out, Command Minus.\nReset, Command 0."),
    # ...and a dash after a word that is a modifier only in a chord
    ("A paradigm shift -\nAnother option -\nUsers opt -\nNext.", "A paradigm shift.\nAnother option.\nUsers opt."
     "\nNext."),
])
def test_chord_punctuation_keys(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    ("Hold Cmd and click.", "Hold Command and click."),
    ("Press Esc, or Ctrl+ESC.", "Press Escape, or Control Escape."),
    ("PgUp and PgDn", "Page Up and Page Down"),
    ("⌘+Shift+P and Cmd+⇧+P", "Command Shift P and Command Shift P"),       # glyphs and words mixed
    ("Cmd (⌘)", "Command"),
])
def test_key_abbreviations_alone(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw", [
    "control-flow analysis", "a command-line tool", "opt-in", "meta-analysis", "win-win", "Command + Conquer",
    "open cmd", "cmd.exe", 'CMD ["python"]', "the ESC guidelines", "Ctrl alone is read as Control already",
    "a paradigm shift -", "another option -", "users opt -",
])
def test_words_that_are_not_chords(raw):
    assert normalize(raw) == raw


# ---------------------------------------------------------------- signs and units around numbers
# misaki has no unit table ("494 ms" -> "em ess", "3 mm" -> "m"), says
# "tilde" through espeak, and drops "<", ">" and some negative numbers.
@pytest.mark.parametrize("raw,out", [
    ("It took 494 ms.", "It took 494 milliseconds."),
    ("494ms, 30 µs, 30 μs, 30us, 12 ns", "494 milliseconds, 30 microseconds, 30 microseconds, 30 microseconds, "
     "12 nanoseconds"),
    ("Wait 1 s, 2 s, 5 sec, 5 min, 2 h, 3 hrs.", "Wait 1 second, 2 seconds, 5 seconds, 5 minutes, 2 hours, 3 hours."),
    ("512 KB, 256 MB, 16GB, 2 TB, 16 GiB", "512 kilobytes, 256 megabytes, 16 gigabytes, 2 terabytes, 16 gigabytes"),
    ("44.1 kHz, 60 Hz, 3.2 GHz", "44.1 kilohertz, 60 hertz, 3.2 GHz"),     # misaki says "gigahertz" itself
    ("Gain of -3 dB at 60 fps.", "Gain of minus 3 decibels at 60 frames per second."),
    ("10 Mbps, 5000 mAh, 3 mm, 2 km, 200g, 500 ml, 20 °C", "10 megabits per second, 5000 milliamp hours, "
     "3 millimeters, 2 kilometers, 200 grams, 500 milliliters, 20 °C"),
    ("1 ms, 1 fps, 1.0 s, 1,000 ms, .5 s", "1 millisecond, 1 frame per second, 1.0 seconds, 1,000 milliseconds, "
     ".5 seconds"),
    ("a 5-min walk, a 100-ms delay", "a 5-minute walk, a 100-millisecond delay"),
])
def test_units_after_a_number(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    ("It took 2s, then 1.5s, then 15s.", "It took 2 seconds, then 1.5 seconds, then 15 seconds."),
    ("~30s, <10s, wait 1s, timeout=30s", "about 30 seconds, less than 10 seconds, wait 1 second, timeout=30 seconds"),
    # plurals: decades, ages, digits, status codes, GPUs
    ("the 1990s, her 30s, the 80s, 1s and 0s, getting 429s, two 4090s", "the 1990s, her 30s, the 80s, 1s and 0s, "
     "getting 429s, two 4090s"),
    ("2s complement", "2s complement"),
])
def test_a_glued_s_is_seconds_only_where_it_is_not_a_plural(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    # ranges before a unit (misaki: "two-three", "one hundred two hundred")
    ("2-3 s, 100–200 ms, 1-2s, ~2–3 s", "2 to 3 seconds, 100 to 200 milliseconds, 1 to 2 seconds, "
     "about 2 to 3 seconds"),
    ("1m30s, 2h30m, 1h 30m 10s", "1 minute 30 seconds, 2 hours 30 minutes, 1 hour 30 minutes 10 seconds"),
    # rates (misaki: "slash", or nothing)
    ("400 GB/s, 30 tok/s, 12.3 it/s, 1.5 s/it", "400 gigabytes per second, 30 tokens per second, "
     "12.3 iterations per second, 1.5 seconds per iteration"),
    ("$20/month, 5 ms/frame, 24 h/day, 8 GB/GPU", "$20 per month, 5 milliseconds per frame, 24 hours per day, "
     "8 gigabytes per GPU"),
    # not units
    ("2023-10-15, Kokoro-82M, 82M params, 2 m, 5 - 3, 24/7, 3/4 cup", "2023-10-15, Kokoro-82M, 82M params, 2 m, "
     "5 - 3, 24/7, 3/4 cup"),
])
def test_ranges_rates_and_durations(raw, out):
    assert normalize(raw) == out


@pytest.mark.parametrize("raw,out", [
    ("Median first audio ~2 s -> ~0.5 s on an M4.",
     "Median first audio about 2 seconds to about 0.5 seconds on an M4."),
    ("(~$5) and ~10x faster, ~ 3 days", "(about $5) and about 10x faster, about 3 days"),
    ("≈2 s, but x ≈ 2", "about 2 seconds, but x ≈ 2"),                    # spaced: misaki's "approximately"
    ("p < 0.05, x > 5, (a) > 0, <100 ms, >2 s, (<1%)", "p less than 0.05, x greater than 5, (a) greater than 0, "
     "less than 100 milliseconds, more than 2 seconds, (less than 1%)"),
    ("gain of -3 dB, x = -1, (-3), [-1, 1], -$5", "gain of minus 3 decibels, x = minus 1, (minus 3), [minus 1, 1], "
     "minus $5"),
    # an en dash used as a minus (typeset text), touching the number at a token start
    ("It was –5 °C (–3 dB), from –3 to 4, –$5, x = –.5", "It was minus 5 °C (minus 3 decibels), from minus 3 to 4, "
     "minus $5, x = minus .5"),
    ("–5 °C overnight.", "minus 5 °C overnight."),                          # a line-initial one is no dash bullet
    ("The low fell to\n–5 °C overnight.", "The low fell to minus 5 °C overnight."),
    # ...but not a range or a dash
    ("10–20, 10 –20, 5% –10%, a – 3, UTC–5", "10–20, 10 –20, 5% –10%, a – 3, UTC–5"),
    ("– 5 apples\n– 3 pears", "5 apples.\n3 pears."),                      # spaced: en dash bullets
    # not a sign: a path, code, a hyphen, a dash
    ("cd ~/Library, PROGRA~1, x~2, a<b, x>5, ptr->next, UTC-5, a - 3", "cd ~/Library, PROGRA~1, x~2, a<b, x>5, "
     "ptr->next, UTC-5, a - 3"),
])
def test_signs_before_a_number(raw, out):
    assert normalize(raw) == out


def test_a_unit_at_a_sentence_end_ends_the_sentence():
    # "ms." was taken for the "Ms." abbreviation: no sentence boundary before "Then"
    from harkd.chunker import split_sentences

    assert split_sentences(normalize("It took 494 ms. Then it stopped.")) == ["It took 494 milliseconds.",
                                                                               "Then it stopped."]


def test_unit_tables_agree():
    from harkd import keys, units

    assert set(units._COUNTS) <= set(units.PER)
    assert all(len(v) == 2 for v in units.UNITS.values())
    assert set(keys.WORD_ALONE.values()) <= set(keys.WORD_KEYS.values()) | set(keys.WORD_MODIFIERS.values())
    assert not units.present("No digits here.") and not keys.words_present("Plain prose, no chords.")
