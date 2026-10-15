"""Per-rule tests for the line-break classifier (harkd/lines.py, linefeatures.py).

Each case asserts the decision AND the rule tag behind it
(lines.structure(..., detail=True)), so a change that reaches the same output
through a different rule still shows up.
"""

import pytest
from linebreak_helpers import tags, units

from harkd import lines, punct
from harkd.linefeatures import Line
from harkd.textnorm import normalize

SOFT, JOIN, HARD, PARA = "SOFT", "JOIN", "HARD", "PARA"


def rule_cases(*cases):
    """(raw, source, expected (decision, tag) per break); the test id lists the tags."""
    ids = ["+".join(dict.fromkeys(tag for _, tag in c[2])) for c in cases]
    return pytest.mark.parametrize("raw,source,expected", cases, ids=ids)


# ---------------------------------------------------------------- separators
@pytest.mark.parametrize("raw,kinds", [
    ("a\nb\r\nc\rd\x85e", [lines.NL] * 4),
    ("a\x0bb\u2028c", [lines.LS] * 2),
    ("a\x0cb\u2029c\x1cd", [lines.PS] * 3),
])
def test_separator_kinds(raw, kinds):
    parts, seps = lines.split_lines(raw)
    assert seps == kinds and "".join(parts) == "abcde"[:len(parts)]


@pytest.mark.parametrize("raw", ["a\n\nb", "a\r\n \r\nb", "a\n\t\x0bb", "a\u2028\u2028b", "a\r\rb"])
def test_two_separators_with_only_blanks_between_are_a_paragraph(raw):
    parts, seps = lines.split_lines(raw)
    assert parts == ["a", "", "b"] and seps == [lines.NL, lines.NL]


def test_a_newline_run_collapses_to_one_blank_line():
    parts, _ = lines.split_lines("a" + "\n" * 100_000 + "b")
    assert parts == ["a", "", "b"]


# ---------------------------------------------------------------- pass 0: explicit structure
@rule_cases(
    ("the results of the second experiment were clearly significant\n12\nand we conclude that the effect holds.",
     None, [(SOFT, "page-number")]),
    ("the participants in the second group showed a much higher rate of recov-\n12\nery than those in the "
     "control group.", None, [(JOIN, "page-number-hyphen")]),
    ("| Name | Age |\n|---|---|\n| Alice | 30 |", None, [(HARD, "table-separator"), (HARD, "table-separator")]),
    ("First.\n\nSecond.", None, [(PARA, "explicit-para"), (PARA, "explicit-para")]),
    ("```\nx = 1\ny = 2\n```\nAfter.", None,
     [(PARA, "explicit-para"), (HARD, "code"), (PARA, "explicit-para"), (PARA, "explicit-para")]),
    ("well-\x0bknown", None, [(JOIN, "line-separator-hyphen")]),
    ("Annual Report on the State of\x0bOn-Device Speech Synthesis", None, [(SOFT, "line-separator-continues")]),
    ("Private by design,\u2028fast by default", None, [(SOFT, "line-separator-continues")]),
    ("Dear Ms. Patel,\x0bThank you for your letter.", None, [(HARD, "line-separator")]),
    ("# Install\nRun make install.", None, [(HARD, "heading")]),
    ("3.2 Sampling Design\nResearchers collected samples from forty sites.", None, [(HARD, "section-number")]),
    ("The results are below\n3 Results\nMedian latency fell.", None,
     [(PARA, "before-section-number"), (HARD, "section-number")]),
)
def test_pass0_explicit_structure(raw, source, expected):
    assert tags(raw, source) == expected


def test_quote_depth_change_is_a_paragraph():
    assert tags("> Can we meet\n> tomorrow at ten?\nSure.")[1] == (PARA, "quote-depth")


def test_quote_depth_change_after_a_mid_line_drag_start_is_not():
    # a drag that starts mid-line never includes that line's "> "
    raw = "I went through\n> it with Mark yesterday and we are mostly happy with the changes, but we\n> still"
    assert [d for d, _ in tags(raw)] == [SOFT, SOFT]


def test_day_month_date_is_not_a_section_number():
    raw = "The treaty was signed on\n28 June 1919, exactly five years after\nthe assassination in Sarajevo."
    assert "\n" not in normalize(raw)


# ---------------------------------------------------------------- pass 1b: anchors
@rule_cases(
    ("Things to do\n- buy milk\n- call mom", None, [(HARD, "marker"), (HARD, "marker")]),
    ("Name\tAge\nAlice\t30", None, [(HARD, "table")]),
    ("Recent commits\n24aa0af Finer playback speeds\nfc1687e Cut time to first audio", None,
     [(HARD, "record"), (HARD, "record")]),
    ("Run the installer\n$ make install", None, [(HARD, "record")]),
    ("Steps\n1. Download\n2. Install", None, [(HARD, "marker-num"), (HARD, "marker-num")]),
    ("Options\na) apples\nb) pears", None, [(HARD, "marker-alpha"), (HARD, "marker-alpha")]),
    ("Scores\n- 3 points for a win\n- 1 point for a draw", None, [(HARD, "marker-dash"), (HARD, "marker-dash")]),
    ("Quote of the day\n— Ada Brooks", None, [(HARD, "marker-edash")]),
    ("Line one  \nLine two", None, [(HARD, "md-hardbreak")]),
    ("Name     Value     Unit\nWidth    12        cm", None, [(HARD, "columnar")]),
    ("Overview of the plan\nThe plan has two parts\n    First we collect data", None,
     [(HARD, "common-cap"), (HARD, "indent")]),
    ("    - first item in the list\n    and a plain line under it\nBack at column zero", None,
     [(HARD, "unit-region:UL"), (HARD, "outdent")]),
    ("The proposal was well-\nknown to everyone.", None, [(JOIN, "hyphen")]),
    ("infor\u00ad\n...mation", None, [(JOIN, "soft-hyphen")]),
    ("The method (described in the appendix\nTable 3) works.", None, [(SOFT, "open-bracket")]),
    ("Meet with Dr.\nSmith tomorrow at noon in the main office downstairs.", None, [(SOFT, "abbreviation")]),
    ("Mortgage rates in the U.S.\nhave followed Treasury yields higher.", None, [(SOFT, "abbreviation")]),
    ("We went to the\nstore and bought some bread, milk and eggs for breakfast.", None, [(SOFT, "binds-forward")]),
    ("Shopping\nRemember to pick up the\neggs\nCall the plumber about the leaking kitchen sink tomorrow", None,
     [(HARD, "short-line"), (SOFT, "binds-forward-short"), (HARD, "short-line")]),
    ("Participants were recruited from three hospitals in\nBoston, Chicago and San Diego between\n"
     "January 2023 and March 2024.", None, [(SOFT, "binds-forward"), (SOFT, "binds-forward-strong")]),
    ("Year Revenue Growth\n2023 4.2 12%\n2024 5.1 21%", None, [(HARD, "numeric-rows"), (HARD, "numeric-rows")]),
    ("the gains hold across all model sizes we tried.\nLimitations of the Current Evaluation Setup\n"
     "Our evaluation relies on automatic metrics.", None, [(PARA, "before-title-case"), (HARD, "title-case")]),
    ("Tomorrow at ten you have an appointment with Dr.\nMaria Lopez Garcia\nShe asked you to bring your insurance "
     "card.", None, [(SOFT, "abbreviation"), (HARD, "title-case")]),
    ("When the cache is full,\nthe oldest entry is evicted.", None, [(SOFT, "comma-lower")]),
    ("The canal opened on August 15,\n1914 after a decade of work.", None, [(SOFT, "comma-lower")]),
    ("Her keenest attention was awakened:\nshe longed to hear more; and was grateful to her\nuncle for saying",
     None, [(SOFT, "softterm-lower"), (SOFT, "binds-forward")]),
    ("We shipped it on Thursday, three weeks late\n— the payments team needed more time.", None,
     [(SOFT, "dash-continuation")]),
    ("- `FrameReader` is a SwiftNIO handler, so include it in the generated\n  AudioKit glue rather than "
     "hand-writing it.", None, [(SOFT, "hanging")]),
    ("Done.\nNext we discuss the budget for the coming year in detail.", None, [(HARD, "terminal-short")]),
    ("The meeting moved to Thursday afternoon at three\nRoom B\nPlease bring the quarterly numbers", None,
     [(HARD, "unit-region:U"), (HARD, "short-line")]),
    ("Thanks for sending the draft over. I read through it last night and I think\nthe overall structure works, "
     "but the second section needs a clearer\nexplanation of how the latency numbers were measured.", None,
     [(SOFT, "full-lower"), (SOFT, "full-lower")]),
)
def test_pass1_anchors(raw, source, expected):
    assert tags(raw, source) == expected


def test_weak_number_marker_yields_to_continuation():
    # CommonMark 5.2: only a list starting at 1 may interrupt a paragraph. (The
    # text after the marker starts with "The", so the weak binding word "is"
    # does not decide it; the digit start continues like lowercase instead.)
    raw = "The number of windows in my house is\n14. The number of doors is 6."
    assert tags(raw) == [(SOFT, "lower-continuation")]
    assert normalize(raw) == "The number of windows in my house is 14. The number of doors is 6."


def test_a_long_line_without_prose_is_not_a_reflowed_paragraph():
    # a URL wider than any hard wrap has too few spaces to be a reflowed line:
    # the binding word before it still joins
    raw = ("For the details see\nhttps://example.com/docs/guides/networking/configuring-the-proxy-server-for-"
           "corporate-networks-with-authentication-and-custom-certificates#troubleshooting\nwhich covers the "
           "common errors.")
    assert normalize(raw) == "For the details see example.com which covers the common errors."


def test_comment_line_reflows_only_after_half_a_column():
    # 13 of 38 columns is a third: the comment does not continue line 0
    assert normalize("in version 3.\n                # We keep the old path") == "in version 3.\nWe keep the old path"


def test_sha_after_a_binding_word_continues_the_sentence():
    raw = ("The fallback for daemons without a source field was removed back in\n"
           "74fb058c7ed6b382ec92160d4d57f5459d4b8e2d so these flags are no-ops given\n"
           "SpeechClient sends `source` and `via` with every request.")
    assert tags(raw)[0] == (SOFT, "binds-forward")


# ---------------------------------------------------------------- pass 2: regions
@rule_cases(
    ("We measured the latency of the new opener on a dozen long articles last\nNovember and the first audio "
     "arrived in well under half a second on every\none of them.", None,
     [(SOFT, "k0-clause-capital"), (SOFT, "binds-forward")]),
    ("The new opener cut the time to first audio on every long article we tried last\nNovember and it held up "
     "on the short ones too, with no stalls on any of the\nvoices.", None,
     [(SOFT, "wrapped-region:U"), (SOFT, "binds-forward")]),
    ("We should probably look at the numbers again\nbefore Friday", None, [(SOFT, "lower-continuation")]),
    ("Groceries\nmilk\neggs", None, [(HARD, "unit-region:UL"), (HARD, "unit-region:UL")]),
    ("Review the budget\nSchedule interviews\nUpdate the docs", None,
     [(HARD, "common-cap"), (HARD, "unit-region:U")]),
    ("Thanks,\nEthan", None, [(HARD, "unit-region:UC")]),
    ("Agenda\nReview the numbers from the last quarter\nPlan the offsite for the whole team\nBudget\nWrap up",
     None, [(HARD, "short-line"), (HARD, "common-cap"), (HARD, "unit-region:U:listy"),
            (HARD, "short-line")]),
    ("With this change you can set the new options without opening the GitHub\nUI.", None, [(SOFT, "pair-tail:U")]),
    ("- First item in the list\nSomething else entirely", None, [(HARD, "item-end:U")]),
    ("Review the quarterly budget with the finance team\nMembers of the board will join for the last hour", None,
     [(SOFT, "full-pair:U")]),
    ("Review the quarterly budget with the finance team\nSchedule interviews for the two open positions", None,
     [(HARD, "common-cap")]),
    ("Requirements\nmacOS 14 or later on any Apple silicon Mac\nAccessibility permission for reading the selection",
     None, [(HARD, "unit-region:UL"), (HARD, "titled-pair")]),
)
def test_pass2_regions(raw, source, expected):
    assert tags(raw, source) == expected


def test_wrapped_neighbourhood_joins_a_full_capital_break():
    raw = ("We measured the latency of the new opener on a dozen long articles and the\n"
           "first audio arrived in well under half a second on every one of them. Then\n2 GB\n"
           "The second test ran the same articles on battery power with Low Power Mode\n"
           "Kokoro still kept up with playback the whole time on each of the machines.")
    assert tags(raw)[3] == (SOFT, "wrapped-neighbourhood:U")


# ---------------------------------------------------------------- k = 0: selections that start mid-line
@pytest.mark.parametrize("raw,soft", [
    # a multi-word fragment + a wrapped-looking lowercase line: the tail of a line
    ("The database cutover is now\nscheduled for Saturday, March 14 at 10 p.m. Eastern", True),
    # a word that cannot stand alone
    ("She\nnever forgot the day the letter arrived at the house", True),
    # a one-word term is a heading / definition term
    ("Synopsis\npandoc [options] [input-file] and other arguments go here", False),
    # the next line is too short to look wrapped
    ("The database cutover is now\nscheduled for Saturday", False),
])
def test_line_zero_fragment_rule(raw, soft):
    assert (tags(raw)[0][0] == SOFT) is soft, tags(raw)


@pytest.mark.parametrize("raw,expected", [
    # a one-word term before a short lowercase line: no fragment, no clause
    ("Groceries\nmilk and eggs.", "Groceries.\nmilk and eggs."),
    # _k0_word: the lowercase line must read as prose (4+ words)
    ("Discussions\nabout the release.", "Discussions.\nabout the release."),
    ("Discussions\nabout the release happen.", "Discussions about the release happen."),
])
def test_one_word_line_zero_needs_a_prose_continuation(raw, expected):
    assert normalize(raw) == expected


def test_short_first_line_before_a_capital_is_still_a_heading():
    assert normalize("Results\nThe model reached 4.2 on the MOS scale in the held-out test set.") == \
        "Results.\nThe model reached 4.2 on the MOS scale in the held-out test set."


# ---------------------------------------------------------------- lone line pairs
def test_pair_tail_needs_a_terminated_shorter_line():
    assert tags("With this change you can set the new options without opening the GitHub\nUI")[0][0] == HARD


def test_pair_tail_is_capped_at_real_wrap_widths():
    # 121-150 characters: wider than any hard wrap, not yet a reflowed line
    a = ("I pushed the fix for the login timeout to the staging branch this morning and the deploy pipeline picked "
         "it up a few minutes later")
    assert lines.WRAP_MAX < len(a) <= lines.REFLOW_LINE
    assert tags(a + "\nMaria confirmed it works.") == [(HARD, "unit-region:U")]
    assert tags(a[:a.index(" this morning")] + "\nMaria confirmed it works.") == [(SOFT, "pair-tail:U")]


def test_a_line_wider_than_any_hard_wrap_was_reflowed():
    a = "With this change you can set the new options without opening the settings window " * 2
    assert tags(a.strip() + "\nNow.") == [(HARD, "reflowed-line")]


def test_full_pair_only_in_two_or_three_line_selections():
    four = ("Review the quarterly budget with the finance team\nSchedule interviews for the two open positions\n"
            "Update the onboarding documentation for new hires\nBook travel for the offsite")
    assert [d for d, _ in tags(four)] == [HARD, HARD, HARD]


# ---------------------------------------------------------------- peer width and the fit test
def _line(width: int) -> Line:
    words = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore "
             "et dolore magna aliqua enim ad minim veniam quis nostrud exercitation ullamco").split()
    out = ""
    for w in words * 3:
        if len(out) + 1 + len(w) > width:
            break
        out = (out + " " + w).strip()
    x = Line(out + "x" * (width - len(out)))
    assert x.width == width
    return x


def test_peer_width_clips_an_outlier_peer_to_its_far_neighbour():
    # a peer more than OUTLIER x the line beyond it (a URL, a reflowed line) is
    # clipped to that line; the judged line never caps its own peers
    w = lines._peer_widths([_line(60), _line(100), _line(60)])
    assert w[0] == w[2] == int(lines.OUTLIER * 60) and w[1] == 60
    assert lines._peer_widths([_line(60), _line(65), _line(60)])[0] == 65        # within 1.1x: kept


def test_an_outlier_peer_does_not_make_its_neighbour_short():
    # line 1 is wider than 1.25 x its peers; clipped, it still lets line 0 count
    # as full, which makes the reference one wrapped region
    raw = ("P. Lindgren, \u201cEstimating noise using\nspectrograms: Towards a lightweight denoising approach,\u201d "
           "Applied\nSpeech and Audio Letters, vol. 9, no. 2, pp.")
    for source in (None, "com.apple.Preview"):
        assert "\n" not in normalize(raw, source)


def test_the_fit_test_is_strict():
    # line 1 + 1 + the next line's first word == W - slack: the word would have
    # fitted, so line 1 ended early (one character more and it is full)
    l0 = "We measured the first audio latency on a dozen long articles last week"
    l2 = "the second run on battery power showed the same pattern overall."
    short = "and the median dropped by more than a third on each machine"
    full = "and the median dropped by more than a third on every machine"
    w = lines._peer_widths([Line(l0), Line(short), Line(l2)])[1]
    assert len(short) + 1 + len("the") == w - round(0.1 * w)
    assert tags("\n".join([l0, short, l2]))[1] == (HARD, "short-line")
    assert tags("\n".join([l0, full, l2]))[1] == (SOFT, "full-lower")


def test_plainly_wrapped_needs_even_interior_lines():
    even = ["The client retries every failed request with an", "exponential backoff that starts at two hundred",
            "milliseconds and is capped at five seconds for", "each request that the user makes while offline."]
    ragged = even[:2] + ["milliseconds and is capped at", "five seconds for each request."]
    assert lines._plainly_wrapped([Line(x) for x in even])
    assert not lines._plainly_wrapped([Line(x) for x in ragged])        # 29 < 85% of 47


def test_density_of_full_lines_decides_a_comment_witness():
    # two full comment lines among four measurable breaks are not a wrapped
    # region: the code line after the comment stays its own unit
    raw = ("def size(xs):\n    # Guard against a missing list, which callers\n    # sometimes pass after a failed "
           "lookup.\n    if not xs:\n        return 0\n    return len(xs)\n")
    assert units(raw)[2] == "if not xs."


# ---------------------------------------------------------------- witness demotion
USER = ("RCT design\nTo cut down on latency, we will secure advance approval to publish the interim results within "
        "two weeks of each analysis\nTo keep the trial blinded, the statistician will hold the allocation key and "
        "release it only after the final database lock\nday 1: RR ×/÷ 9 (95% CL)\nday 30: RR ×/÷ 3 (95% CL)")


def test_paragraph_followed_by_two_label_lines_is_not_a_wrap():
    # full line + lowercase "day 1:" would be a wrap witness; two short label
    # lines after it make it a paragraph followed by a list
    assert tags(USER)[2] == (HARD, "unit-region:UL")


def test_one_unit_line_after_a_wrapped_paragraph_keeps_the_witness():
    raw = ("To present the deck you do not need to open the editor at all:\n"
           "from a terminal in the project folder, with the virtual\n"
           "environment active and the slides in place, simply\ntype\n```\nmake present\n```")
    assert tags(raw)[1] == (SOFT, "full-lower")


# ---------------------------------------------------------------- source prior
@pytest.mark.parametrize("source,prior", [
    (None, 0), ("", 0), ("com.apple.Notes", 1), ("com.microsoft.Word", 1), ("net.whatsapp.WhatsApp", 1),
    ("com.microsoft.teams2", 1), ("org.whispersystems.signal-desktop", 1), ("com.apple.Preview", -1),
    ("com.adobe.Acrobat.Pro", -1), ("com.apple.Terminal", 0), ("com.google.Chrome", 0), ("com.apple.mail", 0),
    ("com.apple.TextEdit", 0),
])
def test_source_prior(source, prior):
    assert lines.source_prior(source) == prior


def test_reflow_app_makes_witnessless_lowercase_lines_units():
    raw = "call the dentist about moving the appointment\nbook flights for the conference in november"
    assert tags(raw) == [(SOFT, "full-lower")]
    assert tags(raw, "com.apple.Notes") == [(HARD, "unit-region:UL:prior")]


def test_reflow_app_breaks_the_lowercase_tie():
    # a 2-line Notes selection: paragraph tail + label line, or one wrapped sentence?
    raw = "latency, we will secure advance approval to publish the interim results\nday 1: RR \u00d7/\u00f7 9 (95% CL)"
    assert "\n" not in normalize(raw)
    assert "\n" in normalize(raw, "com.apple.Notes")


def test_reflow_app_still_unwraps_pasted_wide_prose():
    raw = ("Thanks for sending the draft over. I read through it last night and I think\nthe overall structure "
           "works, but the second section needs a clearer\nexplanation of how the latency numbers were measured.")
    assert normalize(raw, "com.apple.Notes") == normalize(raw) and "\n" not in normalize(raw)


def test_reflow_app_needs_a_wide_column_for_a_lowercase_witness():
    raw = ("The client retries failed requests up to three\ntimes with exponential backoff, starting at 200\n"
           "ms and capped at 5 seconds for each request.")
    assert [d for d, _ in tags(raw, "com.tinyspeck.slackmacgap")] == [HARD, HARD]


def test_reflow_app_binding_words_join_only_lowercase_continuations():
    assert tags("Bring the slides to\nthe meeting", "com.apple.Notes") == [(SOFT, "binds-forward")]
    assert tags("Meet at the\nCafe on Main", "com.apple.Notes")[0][0] == HARD


def test_pdf_viewer_joins_lowercase_continuations():
    assert normalize("results were\nsignificant across all six tasks", "com.apple.Preview") == \
        "results were significant across all six tasks"


# ---------------------------------------------------------------- abbreviations and titles
def test_never_final_abbreviation_joins_any_continuation():
    assert tags("We met Dr.\nSmith at the station before the train left for the city.") == \
        [(SOFT, "abbreviation")]
    assert normalize("in conversation with the ladies; and said Mr.\nBennet, smiling at them all") == \
        "in conversation with the ladies; and said Mr. Bennet, smiling at them all"
    assert normalize("- Meet with Dr.\n- Smith") == "Meet with Dr.\nSmith."      # markers still win


def test_title_word_binds_forward():
    # a narrow column: no width evidence either way, the title word decides
    assert normalize("and he addressed himself to Miss\nBennet with great civility") == \
        "and he addressed himself to Miss Bennet with great civility"


@pytest.mark.parametrize("raw,expected", [
    ("Settings\nGeneral\nAccount\nPrivacy\nNotifications", "Settings.\nGeneral.\nAccount.\nPrivacy.\nNotifications"),
    ("Song: Purple Rain\nArtist: Prince\nYear: 1984", "Song: Purple Rain.\nArtist: Prince.\nYear: 1984"),
    ("Bohemian Rhapsody\nQueen\nHotel California\nEagles", "Bohemian Rhapsody.\nQueen.\nHotel California.\nEagles"),
    # line 0: a drag can start on the title at the end of a line
    ("Miss\nBennet was in the room.", "Miss Bennet was in the room."),
])
def test_a_title_alone_or_as_a_value_binds_nothing(raw, expected):
    assert normalize(raw) == expected


def test_title_bind_feature():
    assert Line("to Miss").bind == 2 and Line("General").bind == 0 and Line("Professor").bind == 0
    assert Line("Artist: Prince").bind == 0 and Line("presented to Mr").bind == 2


def test_sometimes_final_abbreviation_ends_before_a_capital():
    assert normalize("Mortgage rates rose in the U.S.\nRates in Europe fell.") == \
        "Mortgage rates rose in the U.S.\nRates in Europe fell."


# ---------------------------------------------------------------- markers (selection-wide readings)
@pytest.mark.parametrize("raw,expected", [
    ("\U0001f680 Faster startup\n\U0001f41b Fixed a crash", ["Faster startup.", "Fixed a crash."]),
    ("\U0001f680 Launch day is Friday", ["\U0001f680 Launch day is Friday"]),           # one emoji: no list
    ("1 - Collect\n2 - Label", ["Collect.", "Label."]),
    ("5 - 3 is 2", ["5 - 3 is 2"]),                                          # "1 - x" needs a sibling
    ("#1 priority is speed", ["#1 priority is speed"]),
    ("a) apples\nb) pears", ["apples.", "pears."]),
    ("i. first\nii. second\niii. third", ["first.", "second.", "third."]),
    ("J. Smith\nK. Lee", ["J. Smith.", "K. Lee"]),                          # initials, not a b, c run
    ("Goals\ro\tFix the crash\r§\tAdd a reporter", ["Goals.", "Fix the crash.", "Add a reporter."]),
    ("-> first step\n-> second step", ["first step.", "second step."]),
    ("1\ufe0f\u20e3 first\n2\ufe0f\u20e3 second", ["first.", "second."]),
    ("▪\ufe0f First item here\n▪\ufe0f Second item here", ["First item here.", "Second item here."]),
    ("> 5 years of experience\n> 2 years shipping audio",
     ["more than 5 years of experience.", "more than 2 years shipping audio"]),
    ("> Can we meet tomorrow?\n> Sure.", ["Can we meet tomorrow?", "Sure."]),
])
def test_marker_readings(raw, expected):
    assert units(raw) == expected


def test_lone_spaced_dash_after_a_prose_line_is_a_dash():
    raw = "We finally shipped the new onboarding flow on Thursday, three weeks late\n- the payments team needed it."
    assert normalize(raw) == ("We finally shipped the new onboarding flow on Thursday, three weeks late - "
                              "the payments team needed it.")


@pytest.mark.parametrize("line", ["9:30 Keynote", "9 am Keynote", "2 cups flour", "1/2 teaspoon salt",
                                  "> 5 years", "1. $9 soup of the day"])
def test_item_leads_are_not_continuations(line):
    assert not Line(line).other


@pytest.mark.parametrize("line", ["78 to match", "--flag value", "(~).", "1234-1238", "− / + steppers"])
def test_digits_and_symbols_continue_like_lowercase(line):
    assert Line(line).other


def test_emoji_is_not_lowercase_like():
    assert not Line("\U0001f41b Fixed a crash").other


# ---------------------------------------------------------------- comments and fences
@pytest.mark.parametrize("raw,expected", [
    # a column-0 "# " block that reads as prose is a comment, not headings
    ("# The reader and writer share one buffer so that streaming callers\n# never observe a partially written "
     "frame.", "The reader and writer share one buffer so that streaming callers never observe a partially "
     "written frame."),
    ("# Install deps\n# Run tests", "Install deps.\nRun tests"),
    # " * " lines at an odd indent with prose: a JSDoc body without its opener
    (" * Retries the request with exponential backoff. The delay starts at\n * 200 ms and doubles on every "
     "attempt.", "Retries the request with exponential backoff. The delay starts at 200 milliseconds and doubles on "
     "every attempt."),
    (" * Install\n * Configure", "Install.\nConfigure."),
    ("/* TODO: remove this workaround", "TODO: remove this workaround"),
    ("/**\n * Text here.\n */", "Text here."),
    ("*/5 * * * * /usr/local/bin/backup.sh", "*/5 * * * * /usr/local/bin/backup.sh"),
    ("/* Initialize the audio buffer with zeros so the\n   first chunk never plays garbage */",
     "Initialize the audio buffer with zeros so the first chunk never plays garbage"),
])
def test_comment_gutters(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("Run this:\n```\nmake install\n```\nThen restart.", "Run this:\n\nmake install\n\nThen restart."),
    ("Run ```make install``` in a terminal.", "Run make install in a terminal."),
    ("~~~ this is not a fence, just tildes", "~~~ this is not a fence, just tildes"),
    # an unpaired fence with code above and prose below closes a code block
    ("brew install hark\nhark --version\n```\n\nAfter installing, open Settings and pick a voice from\nthe list. "
     "The default voice works well for long\ndocuments, and you can switch voices at any time.",
     "brew install hark.\nhark --version\n\nAfter installing, open Settings and pick a voice from the list. The "
     "default voice works well for long documents, and you can switch voices at any time."),
])
def test_fences(raw, expected):
    assert normalize(raw) == expected


# ---------------------------------------------------------------- degenerate input
def test_more_than_max_lines_skips_classification_but_keeps_the_contract():
    n = lines.MAX_CLASSIFIED_LINES + 10
    parts = normalize("\n".join(["- [ ] ab"] * n)).split("\n")
    assert len(parts) == n and all(p == "ab." for p in parts[:-1]) and parts[-1] == "ab"


def test_degenerate_path_keeps_the_contract_with_wordless_lines():
    n = lines.MAX_CLASSIFIED_LINES + 10
    out = normalize("\n".join(["***", "ab", "- x", "|"] * (n // 4 + 1)))
    assert all(punct.ends_terminal(x) for x in out.split("\n")[:-1])


@pytest.mark.parametrize("unit,want", [("- [ ] ab", "ab."), ("1. item", "item."), ("• x", "x."),
                                       ("***", None)])
def test_degenerate_path_strips_list_markers_and_drops_wordless_lines(unit, want):
    n = lines.MAX_CLASSIFIED_LINES + 10
    out = normalize("\n".join([unit, "word"] * (n // 2 + 1))).split("\n")
    assert out[0] == (want or "word.")
