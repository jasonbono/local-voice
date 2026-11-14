"""Rendering of classified lines (harkd/linerender.py, dehyphen.py, punct.py):
what each unit says, how it ends, where paragraphs fall."""

import json
from importlib import resources

import pytest
from linebreak_helpers import chunk_texts

from harkd import dehyphen, punct
from harkd.textnorm import normalize


# ---------------------------------------------------------------- termination
@pytest.mark.parametrize("unit,spoken", [
    ("day 1 (95% CL)", "day 1 (95% CL)."),         # ')' alone is no boundary: ')' -> ').'
    ('He said "go"', 'He said "go".'),
    ("Choose a voice:", "Choose a voice."),           # ':' ';' ',' at a hard break -> '.'
    ("Thanks,", "Thanks."),
    ("Wait;", "Wait."),
    ("Really?", "Really?"),
    ("Done.", "Done."),
    ("Done...", "Done..."),
    ("late -", "late."),                              # a trailing spaced dash
    ("Zoom out: Cmd -", "Zoom out: Cmd -."),          # ...unless a chord makes it the Minus key
    ("Zoom out: ⌘ -", "Zoom out: ⌘ -."),
    ("Zoom out: Cmd + -", "Zoom out: Cmd + -."),
    ("a paradigm shift -", "a paradigm shift."),      # a modifier that is a word is no chord
    ("Zoom out: Cmd –", "Zoom out: Cmd."),            # the key is "-", not a dash
    ("***", "***"),                                   # pure symbols: nothing to terminate
    ("", ""),
])
def test_terminate(unit, spoken):
    assert punct.terminate(unit) == spoken


@pytest.mark.parametrize("s,terminal,hard", [
    ("Done.", True, True), ('He said "go."', True, True), ("Wait:", False, True), ("x)", False, False),
    ("…", True, True), ("", False, False),
])
def test_line_end_predicates(s, terminal, hard):
    assert punct.ends_terminal(s) is terminal and punct.ends_hard(s) is hard


def test_paren_and_quote_endings_get_a_period():
    assert normalize("- day 1 (95% CL)\n- He said \"go\"\n- end") == 'day 1 (95% CL).\nHe said "go".\nend.'


def test_colon_semicolon_comma_lines_end_in_period_at_hard_breaks():
    assert normalize("Choose a voice:\nKokoro\nSoprano") == "Choose a voice.\nKokoro.\nSoprano"
    assert normalize("Thanks,\nEthan") == "Thanks.\nEthan"


def test_colon_at_a_soft_break_stays():
    assert normalize("Her keenest attention was awakened:\nshe longed to hear more") == \
        "Her keenest attention was awakened: she longed to hear more"


def test_the_last_unit_keeps_the_old_rule():
    # one-line text normalizes exactly as before: no period added at the end
    assert normalize("Plain prose without a final period") == "Plain prose without a final period"
    assert normalize("- first item") == "first item."
    assert normalize("- See [the docs](https://example.com/x)") == "See the docs."


# ---------------------------------------------------------------- what units say
def test_tables_cells_and_rows():
    assert normalize("Name\tAge\nAlice\t30") == "Name, Age.\nAlice, 30."
    assert normalize("| Name | Age |\n|---|---|\n| Alice | 30 |") == "Name, Age.\nAlice, 30."


def test_quote_prefix_stripped_and_depth_change_is_a_paragraph():
    assert normalize("> Can we meet\n> tomorrow at ten?\nSure.") == "Can we meet tomorrow at ten?\n\nSure."


@pytest.mark.parametrize("raw", ["- [ ] buy milk\n- [x] call mom", "☐ buy milk\n☑ call mom",
                                 "▸ buy milk\n● call mom", "\t•\tbuy milk\n\t•\tcall mom",
                                 "\t1\tbuy milk\n\t2\tcall mom"])
def test_markers_are_stripped(raw):
    assert normalize(raw) == "buy milk.\ncall mom."


def test_letter_marker_needs_a_run():
    assert normalize("J. R. R. Tolkien wrote it") == "J. R. R. Tolkien wrote it"
    assert normalize("a) apples\nb) pears") == "apples.\npears."


def test_wordless_units_are_dropped_at_hard_breaks():
    out = normalize("```\n/**\nx = 1\n```\nAfter the code.")
    assert "/**" not in out
    ls = out.split("\n")
    for a, b in zip(ls, ls[1:]):
        assert not (a and b) or punct.ends_terminal(a), out


def test_trailing_citation_does_not_leave_a_spaced_period():
    assert normalize("- fact [12]") == "fact."
    assert normalize("Known fact [12]\nNext line here is a sentence.") == "Known fact.\nNext line here is a sentence."
    # unchanged on one line (a known wart, out of scope here)
    assert normalize("Known fact [12] indeed [citation needed].") == "Known fact indeed ."


def test_comment_gutters_are_reflowed():
    assert normalize("/**\n * Cut the opener at the nearest clause boundary so\n * first audio arrives quickly.\n */") \
        == "Cut the opener at the nearest clause boundary so first audio arrives quickly."


def test_line_initial_minus_sign_is_not_a_bullet():
    raw = ("and shared by the menu and HUD. The HUD's single cycle-up button becomes\n− / + steppers "
           "(dimmed at the ends); clicking the number resets to 1x.")
    assert normalize(raw) == ("and shared by the menu and HUD. The HUD's single cycle-up button becomes - / + "
                              "steppers (dimmed at the ends); clicking the number resets to 1x.")


# ---------------------------------------------------------------- headings
def test_heading_starts_its_paragraph():
    cs = chunk_texts("The trial ends in May. More text follows here.\nEndpoints\nPrimary endpoint is mortality at "
                     "30 days.")
    assert cs[-1].startswith("Endpoints. Primary")


def test_blank_separated_title_attaches_forward_onto_body_text():
    assert normalize("Key findings\n\nSea levels rose by 4 mm.") == "Key findings.\nSea levels rose by 4 millimeters."


def test_short_one_line_paragraphs_keep_their_pauses():
    raw = "First paragraph about the launch plan\n\nSecond paragraph about pricing\n\nThird paragraph about support"
    assert normalize(raw) == raw


def test_setext_heading():
    assert normalize("Hark\n====\nLocal text-to-speech for macOS.") == "Hark.\nLocal text-to-speech for macOS."


def test_a_run_of_section_headings_starts_one_paragraph():
    out = normalize("Earlier text ends here.\n3 Results\n3.1 Latency\nMedian time to first audio fell.")
    assert out == "Earlier text ends here.\n\n3 Results.\n3.1 Latency.\nMedian time to first audio fell."


def test_short_items_in_a_glyph_less_list_are_not_headings():
    # Apple Notes AX text: a short item followed by a terminated one looked
    # like a heading run, putting a paragraph gap (~1.2 s) mid-list.
    raw = ("Identify constructive projects with intermediate users (eg phd students)\n"
           "Initial ideas include <fill me in>\n"
           "Establish an adaptive platform trial design\n"
           "Improvement of data collection needs to be considered.")
    out = normalize(raw, "com.apple.Notes")
    assert "\n\n" not in out
    assert out.count(".\n") == 3


def test_title_case_heading_in_a_pdf_column():
    raw = ("the gains hold across all model sizes we tried.\nLimitations of the Current Evaluation Setup\n"
           "Our evaluation relies on automatic metrics that\ndo not fully capture the naturalness of speech")
    for source in (None, "com.apple.Preview"):
        assert normalize(raw, source).split("\n") == [
            "the gains hold across all model sizes we tried.", "Limitations of the Current Evaluation Setup.",
            "Our evaluation relies on automatic metrics that do not fully capture the naturalness of speech"]


# ---------------------------------------------------------------- dehyphenation
def test_dehyphenation_uses_the_lexicon():
    raw = "The so-called time-to-\nfirst-audio metric is well-\nknown, but rarely re-\nported for sys-\ntems."
    assert normalize(raw) == "The so-called time-to-first-audio metric is well-known, but rarely reported for systems."


def test_soft_hyphen_at_line_end_joins():
    assert normalize("infor\u00ad\nmation retrieval") == "information retrieval"


@pytest.mark.parametrize("left,right,drop", [
    ("infor-", "mation", True),
    ("well-", "known", False),          # the hyphenated form is a word
    ("on-", "device", False),           # two words, neither form known: a compound
    ("time-to-", "first", False),       # already a compound
    ("KOMA-", "Script", False),         # capitals keep the hyphen
    ("x-", "ray", False),               # too short to judge
    ("Hark-", "ology", True),           # the document spells "harkology" out
])
def test_dehyphenate(left, right, drop):
    assert dehyphen.dehyphenate(left, right, {"harkology"}) is drop


def test_lexicon_loads():
    dehyphen.preload()
    assert len(dehyphen._lexicon()) > 100_000


def test_lexicon_keys_are_read_without_parsing_the_values():
    # The fast key reader must agree with json.loads on misaki's real files
    # (a misaki upgrade that changes their layout falls back to json.loads).
    data = resources.files("misaki").joinpath("data")
    for name in ("us_gold.json", "us_silver.json"):
        text = data.joinpath(name).read_text(encoding="utf-8")
        assert dehyphen._keys(text) == list(json.loads(text)), name
    compact = '{"caf\\u00e9":"x","Mr":{"DEFAULT":"y","NOUN":null},"well-known":"z"}'
    assert dehyphen._keys(compact) == ["café", "Mr", "well-known"]
    pretty = '{\n  "caf\\u00e9": "x",\n  "Mr": {\n    "DEFAULT": "y",\n    "NOUN": null\n  },\n  "a\\"b": "z"\n}'
    assert dehyphen._keys(pretty) == list(json.loads(pretty)) == ["café", "Mr", 'a"b']


# ---------------------------------------------------------------- page furniture
def test_page_number_inside_a_sentence_is_dropped():
    assert normalize("the results were significant\n12\nand we conclude it.") == \
        "the results were significant and we conclude it."


@pytest.mark.parametrize("source", [None, "com.apple.Preview"])
@pytest.mark.parametrize("hyphen", ["-", "\u00ad"])
def test_word_hyphenated_across_a_page_break_is_dehyphenated(source, hyphen):
    raw = ("In the first trial we enrolled two hundred adults from four clinics and\n"
           f"the participants in the second group showed a much higher rate of recov{hyphen}\n12\n"
           "ery than those in the control group, which we discuss in the next section.")
    for r in (raw, raw.replace("\n12\n", "\nChapter 3. Field Methods 41\n")):
        if "Chapter" in r and source is None:
            continue                                     # running heads go only with the PDF hint
        out = normalize(r, source)
        assert "rate of recovery than" in out, out


@pytest.mark.parametrize("raw,source", [
    ("how many people are coming\n12\nok I'll book a table for us", "com.apple.MobileSMS"),
    ("Room number\n214\nthird floor, east wing", "com.apple.Notes"),
    ("how many tickets do we need\n3\nok booking now", "com.tinyspeck.slackmacgap"),
    ("1\nPreheat the oven to 200 degrees\n2\nmix the flour and the sugar\n3\nbake for twenty minutes",
     "com.apple.Notes"),
])
def test_a_number_on_its_own_line_is_content_in_reflow_apps(raw, source):
    # Notes, Messages and Slack have no page furniture to drop
    out = normalize(raw, source)
    for num in ("12", "214", "3", "2"):
        if f"\n{num}\n" in raw:
            assert f"{num}." in out.split("\n"), out


def test_pdf_viewer_drops_a_running_head_mid_sentence():
    raw = ("the regional average, which may understate local variabil-\n"
           "ity. Readers interested in the imputation procedure should\n"
           "Chapter 3. Field Methods 2\n"
           "consult Appendix B, where the full model is described in\n"
           "detail.")
    out = normalize(raw, "com.apple.Preview")
    assert "Chapter" not in out and "should consult" in out
    assert "Chapter 3" in normalize(raw)                # no hint: never drop content
