"""The normalize() -> chunk() contract, checked on seeded random input, plus
the single-line differential: text without line breaks normalizes exactly as
before line structure existed, except for named fix classes.

Contract (punct.py):
  I1  no exception
  I2  chunk text: non-empty, stripped, no line/paragraph separator or control char
  I3  normalize output: only " " and "\\n" whitespace, no space at a line edge, no "\\n\\n\\n"
  I4  every single "\\n" follows a sentence end ([.!?…] + closers)
  I5  chunk(normalize(x)) drops and adds nothing: non-space characters, in order
Idempotence is NOT part of the contract (normalize runs once per request).
"""

import random
import re

import pytest

from harkd import punct
from harkd.chunker import chunk
from harkd.textnorm import normalize

# ---------------------------------------------------------------- random structured input
PALETTE = ["word", "Word", "the", "and", "a", "I", "Dr.", "Mr.", "U.S.", "12.", "1.", "a)", "(i)", "-", "–",
           "—", "•", "*", "+", "#", "##", ">", "> >", "|", "\t", "  ", "   ", ",", ".", ":", ";", "!", "?",
           ")", "(", '"', "'", "infor-", "mation", "\u00ad", "\u2028", "\u2029", "\r", "\r\n", "\x0b", "\x0c", "\x1c",
           "\x85", "\n", "\n\n", "\xa0", "\u3000", "￼", "```", "---", "===", "[ ]", "[x]", "☐", "✅",
           "→", "\uf0b7", "**Bold**", "https://x.com/a", "a@b.co", "[1]", "Thanks,", "Dear Ms. Patel,", "day 1:",
           "Owners:", "24aa0af", "12:30", "/**", "*/", "//", "…", "...", "&", "\U0001f600", "\x00", "\x1f", "\x7f",
           "\x92", "\x9d", "\u200f", "−", "Chapter 3. Field Methods 2",
           "The quick brown fox jumps over the lazy dog and", "consult the appendix where the model is described",
           "⌘", "⌥⎋", "⌘⇧Y", "⌘,", "`⌘.`", "⌘+", " → ", "←", "↑↓", " -> ", "\uf8ff", "Option (⌥)", "↩\ufe0e",
           "~2 s", "494ms", "<5%", "-3 dB", "2-3 s", "GB/s", "1s", "30s", "Cmd+Shift+P", "Ctrl-C", "Cmd+,", "Cmd+.",
           "Cmd +"]
WORDS = ("the model runs locally and audio starts fast Notes Pages Word heading item Review budget team Schedule "
         "interviews positions über naïve café Ελληνικά "
         "Привет שלום مرحبا "
         "日本語 \U0001f680 ✅ co\u00adoperate data-driven well-known Dr. Mr. U.S. e.g. etc. 3.14 "
         "2024 10:42 9 (95% CL) ×/÷ «quoted» “smart” foo_bar API ⌘C ⌥⎋ ⌘, → ←/→ ↑12% ~0.5 494ms -3 dB "
         "Cmd+Shift+P Ctrl+, Esc").split(" ")
PREFIX = ["", "", "", "", "• ", "- ", "* ", "+ ", "1. ", "12) ", "> ", ">> ", "# ", "### ", "\t•\t", "\t1\t",
          "- [ ] ", "- [x] ", "☐ ", "→ ", "– ", "— ", "   ", "\t", "| ", "\U0001f680 ", "· ",
          "(1) ", "2.1 ", "$ ", "    ", "/* ", "*/ ", "```", "~~~ ", "    # ", " * ", "// ", "o\t", "§\t",
          "▪\ufe0f ", "1\ufe0f\u20e3 ", "> 5 ", "⌘ ", "⌥⎋ ", "← "]
SUFFIX = ["", "", "", ".", ":", ",", ";", "!", "?", ")", ").", '"', "-", "\u00ad", " |", "  ", "\\", " [12]",
          "\u2026", "...", " */", "```", "\t", " https://x.com/a.»", " www.x.com/a!»", " https://u:p@x.com/a?»"]
SEPS = ["\n"] * 10 + ["\r\n", "\r", "\x0b", "\u2028", "\u2029", "\x0c", "\n\n", "\r\n\r\n", "\x85", "\n \n", "\x1e"]
SOURCES = [None, "com.apple.Notes", "com.apple.Preview", "com.google.Chrome"]


def palette_input(rng: random.Random) -> str:
    return "".join(rng.choice(PALETTE) + rng.choice(["", " ", " ", "\n"]) for _ in range(rng.randint(1, 40)))


def lines_input(rng: random.Random) -> str:
    out = []
    for _ in range(rng.randint(1, 12)):
        words = " ".join(rng.choice(WORDS) for _ in range(rng.randint(0, 14)))
        out.append(rng.choice(PREFIX) + words + rng.choice(SUFFIX))
        out.append(rng.choice(SEPS))
    return "".join(out[:-1])


LEAK = re.compile("[\n\r\x0b\x0c\x1c-\x1f\x85\u2028\u2029\x00-\x08\x7f-\x84\x86-\x9f]")
BAD_WS = re.compile("[^\\S \n]")


@pytest.mark.parametrize("gen,seed", [(palette_input, 0), (palette_input, 1), (lines_input, 2), (lines_input, 3)])
def test_contract_on_random_input(gen, seed):
    rng = random.Random(seed)
    for _ in range(2500):
        x = gen(rng)
        source = rng.choice(SOURCES)
        out = normalize(x, source)                                              # I1
        cs = chunk(out)
        for c in cs:
            assert c.text and c.text == c.text.strip() and not LEAK.search(c.text), ("I2", x, c.text)
        assert not BAD_WS.search(out) and "\n\n\n" not in out and out == out.strip(), ("I3", x, out)
        ls = out.split("\n")
        for i, line in enumerate(ls):
            assert line == line.strip(" "), ("I3", x, out)
            if i + 1 < len(ls) and line and ls[i + 1]:
                assert punct.ends_terminal(line), ("I4", x, out, line)
        assert "".join("".join(c.text for c in cs).split()) == "".join(out.split()), ("I5", x, out)


@pytest.mark.parametrize("seed", [4, 5])
def test_a_trailing_line_end_changes_nothing(seed):
    # Selections often end at a line end (46 of the 70 corpus captures); the
    # break into nothing must not count as a break.
    rng = random.Random(seed)
    for _ in range(1500):
        x = lines_input(rng)
        source = rng.choice(SOURCES)
        end = rng.choice(["\n", "\r\n", "\n\n", " \n", "\n \n", "\u2029", "\x0c", "\u2028"])
        assert normalize(x + end, source) == normalize(x, source), (x, end, source)


@pytest.mark.parametrize("raw", ["RCT design\nTo cut\nday 1: RR 9 (95% CL)\nday 30", "Owners:\nEthan\nDana,\nSam",
                                 "Oat milk https://example.com/a.»\nBread from the corner bakery",
                                 "Oat milk www.example.com/a!»\nBread from the corner bakery"])
def test_every_single_newline_follows_a_sentence_end(raw):
    out = normalize(raw)
    assert all(punct.ends_terminal(ln) for ln in out.split("\n")[:-1]), out


@pytest.mark.parametrize("sep", ["\n", "\r\n", "\r", "\x0b", "\x0c", "\x85", "\u2028", "\u2029", "\n\n", "\r\n\r\n"])
def test_chunk_text_never_contains_separators_or_controls(sep):
    raw = sep.join(["RCT design", "To cut down on latency, we will", "secure approval.", "- item (x)", "\tA\tB"])
    for c in chunk(normalize(raw)):
        assert not LEAK.search(c.text)
    for c in chunk(raw):                                                        # raw callers too
        assert not LEAK.search(c.text)


# ---------------------------------------------------------------- single-line differential
# Outputs of the pipeline before line structure (git 24aa0af), frozen.
UNCHANGED = [
    ("- item", "item."), ("* star", "star."), ("• dot", "dot."), ("1. one", "one."), ("12) twelve", "twelve."),
    ("# Head", "Head"), ("### Results:", "Results:"), ("**bold** and _it_ and `code`", "bold and it and code"),
    ("[link](http://x.io/a) here", "link here"), ("![img](a.png) caption", "img caption"),
    ("Go to https://www.example.com/p?q=1 now", "Go to example.com now"),
    ("mail a.b@c.org today", "mail a.b at c.org today"), ("fact [12] here", "fact here"),
    ("salt & pepper", "salt and pepper"), ("“q” ‘s’ …", "\"q\" 's' ..."),
    ("— dash", "dash."), ("J. R. R. Tolkien", "J. R. R. Tolkien"), ("Dr. Who arrived", "Dr. Who arrived"),
    ("pi is 3.14", "pi is 3.14"), ("    indented", "indented"), ("word-", "word-"), ("(paren)", "(paren)"),
    ("1.1 Background", "1.1 Background"), ("--flag", "--flag"), ("$ ls -la", "$ ls -la"),
    ("24aa0af msg", "24aa0af msg"), ("x\u00ady", "xy"), ("\u200bzero", "zero"), ("a + b =", "a + b ="),
    ("U.S.A.", "U.S.A."), ("#tag", "#tag"), ("a) alpha", "a) alpha"), ("(ii) roman", "(ii) roman"),
    ("A. Smith", "A. Smith"), ("*/5 * * * *", "*/5 * * * *"), ("1 - a", "1 - a"),
    ("#1 a", "#1 a"), ("\U0001f680 Launch", "\U0001f680 Launch"), ("-> next", "-> next"),
    ("9:30 Keynote", "9:30 Keynote"), ("28 June 1919", "28 June 1919"),
    ("https://user:tok@host.com/p, ok", "host.com, ok"), ("www.example.com/a/b.", "example.com."),
    ("Known fact [12] indeed [citation needed].", "Known fact indeed ."),
    ("Plain prose, with commas and one number: 42.", "Plain prose, with commas and one number: 42."),
    ("Dr. Smith arrived at 3.14 p.m. and said \"hi\".", "Dr. Smith arrived at 3.14 p.m. and said \"hi\"."),
]


@pytest.mark.parametrize("raw,expected", UNCHANGED)
def test_one_line_text_is_unchanged_from_the_old_pipeline(raw, expected):
    assert normalize(raw) == expected


# The named fix classes: what one-line text now reads differently, and why.
FIXED = [
    ("☐ box", "box.", "new list glyphs stripped"),
    ("✅ done", "done.", "new list glyphs stripped"),
    ("→ arrow", "arrow.", "new list glyphs stripped"),
    ("▪\ufe0f item", "item.", "emoji tail after a glyph"),
    ("o\tsub", "sub.", "Word level-2 bullet"),
    ("§\titem", "item.", "Word level-3 bullet"),
    ("- [ ] todo", "todo.", "checkbox stripped whole"),
    ("- [x] done", "done.", "checkbox stripped whole"),
    ("> quote", "quote", "quote prefix stripped"),
    ("| a | b |", "a, b.", "table row read as cells"),
    ("a\tb", "a, b.", "tab cells read as cells"),
    ("#", "", "wordless line dropped"),
    ("~~~ tildes", "", "fence line dropped"),
    ("/* TODO: fix", "TODO: fix", "comment opener stripped"),
    ("``x``", "x", "multi-backtick inline code"),
    ("```cmd```", "cmd", "multi-backtick inline code"),
    ("￼obj", "obj", "object replacement char deleted"),
    ("a\xa0b", "a b", "Unicode spaces become spaces"),
    ("Team\x92s \x96 plan", "Team's – plan", "cp1252 mojibake decoded"),
    ("\x9d", "", "C1 control deleted"),
    ("\u200fbidi\u200e", "bidi", "bidi controls deleted"),
    ("− minus", "- minus", "a minus sign is not a bullet"),
    ("⌥⎋", "Option Escape", "key glyphs read as words"),
    ("Press ⌘⇧Y.", "Press Command Shift Y.", "key glyphs read as words"),
    ("Settings → Keyboard", "Settings, then Keyboard", "arrows read as connectors"),
    ("Next →", "Next", "decorative arrows dropped"),
    ("> 5 years", "more than 5 years", "signs before a number read as words"),
    ("~2 s", "about 2 seconds", "signs before a number read as words"),
    ("494 ms", "494 milliseconds", "units after a number read as words"),
    ("Cmd+Shift+P", "Command Shift P", "chords in words read as key names"),
]


@pytest.mark.parametrize("raw,expected,why", FIXED, ids=[f"{w}: {r!r}" for r, _, w in FIXED])
def test_one_line_fix_classes(raw, expected, why):
    assert normalize(raw) == expected
