"""Regression tests from two adversarial review rounds of the line-break design.

* "false-hard" attacks (FH-n): periods inserted into wrapped prose. Asserted
  as "no sentence boundary that the unwrapped text does not have", under every
  listed source app.
* "missed structure" attacks (MP-n): structure glued, text silently dropped.
  Asserted as the exact unit lines of normalize().
* FIXED attacks assert the corrected behaviour. ACCEPTED ones are strict
  xfails with the reason: if a later change fixes one, the run fails until the
  entry moves to the fixed list.

Third-party excerpts the reviewers used (man pages, CPython and Homebrew
comments and commits) are replaced by self-written text of the same shape.
"""

import random
import re

import pytest
from linebreak_helpers import extra_boundaries, units

from harkd import keys, punct
from harkd.chunker import chunk
from harkd.textnorm import normalize

# ===================================================================== FH team
# (id, raw, reference, sources to check)
FH_FIXED = [
    ("FH-1 mail sentence drag, short first fragment",
     "The database cutover is now\nscheduled for Saturday, March 14 at 10 p.m. Eastern, and we expect the\n"
     "maintenance window to last about four hours.",
     "The database cutover is now scheduled for Saturday, March 14 at 10 p.m. Eastern, and we expect the "
     "maintenance window to last about four hours.", (None, "com.apple.mail")),
    ("FH-2 git log sentence drag (this repo: fc1687e)",
     "Median first\naudio ~2 s -> ~0.5 s on an M4 in Low Power Mode, no playback stalls.",
     "Median first audio ~2 s -> ~0.5 s on an M4 in Low Power Mode, no playback stalls.",
     (None, "com.apple.Terminal")),
    ("FH-2 man page sentence drag",
     "When a new\n     session is started, the first free slot number is assigned to that\n     session.",
     "When a new session is started, the first free slot number is assigned to that session.",
     (None, "com.apple.Terminal")),
    ("FH-3 PDF sentence drag, lowercase continuation (PDFKit)",
     "The primary endpoint\nwas a composite of cardiovascular death, stroke and hospitalization for heart failure, "
     "assessed by\nan independent committee blinded to treatment allocation.",
     "The primary endpoint was a composite of cardiovascular death, stroke and hospitalization for heart failure, "
     "assessed by an independent committee blinded to treatment allocation.",
     (None, "com.google.Chrome", "com.apple.Preview")),
    ("FH-5 quoted mail, mid-line drag drops the first '> '",
     "I went through\n> it with Mark yesterday and we are mostly happy with the changes, but we\n"
     "> still have concerns about the indemnification clause in Section 9.2.",
     "I went through it with Mark yesterday and we are mostly happy with the changes, but we still have "
     "concerns about the indemnification clause in Section 9.2.", (None, "com.google.Chrome")),
    ("FH-6 column-0 '#' comment block",
     "# The FrameReader and FrameWriter classes share a single buffer\n# so that streaming callers never observe a "
     "partially written frame\n# at all. See tests/test_frames.py for an example of how this is\n# done.",
     "The FrameReader and FrameWriter classes share a single buffer so that streaming callers never observe a "
     "partially written frame at all. See tests/test_frames.py for an example of how this is done.",
     (None, "com.microsoft.VSCode")),
    ("FH-9 2-line capitalized tail",
     "With this change you can set the new options without opening the GitHub\nUI.",
     "With this change you can set the new options without opening the GitHub UI.", (None, "com.apple.Terminal")),
    ("FH-10 2-line comma + capital tail (PDFKit)",
     "Please note that the office will be closed on Monday,\nMay 27 for Memorial Day.",
     "Please note that the office will be closed on Monday, May 27 for Memorial Day.",
     (None, "com.apple.Preview")),
    ("FH-11 2-line proper-noun tail (PDFKit)",
     "export the talk as a PDF handout, or as slides in Microsoft\nPowerPoint format.",
     "export the talk as a PDF handout, or as slides in Microsoft PowerPoint format.", (None, "com.apple.Preview")),
    ("FH-12 binding word + capital on a short line (PDFKit)",
     "Participants were recruited from three hospitals in\nBoston, Chicago and San Diego between\n"
     "January 2023 and March 2024.",
     "Participants were recruited from three hospitals in Boston, Chicago and San Diego between "
     "January 2023 and March 2024.", (None, "com.apple.Preview")),
    ("FH-13 hanging bullet, capital continuation",
     "- `FrameReader` is a SwiftNIO handler, so include it in the generated\n  AudioKit glue rather than hand-writing "
     "it.",
     "`FrameReader` is a SwiftNIO handler, so include it in the generated AudioKit glue rather than hand-writing it.",
     (None, "com.apple.Terminal")),
    ("FH-13 hanging bullet + next item",
     "- Fix the race in the playback path where the delegate queue could outlive\n  SpeechClient and fire after "
     "teardown.\n- Cap the MLX buffer cache at 256 MB so the daemon stays small.",
     "Fix the race in the playback path where the delegate queue could outlive SpeechClient and fire after "
     "teardown.\n\nCap the MLX buffer cache at 256 MB so the daemon stays small.", (None,)),
    ("FH-14 TUI list, proper-noun continuation",
     "  - Rewrote the opener logic so the first chunk is cut at the nearest clause boundary\n    Kokoro can "
     "synthesize in under 200 ms.\n  - Capped the MLX buffer cache at 256 MB.",
     "Rewrote the opener logic so the first chunk is cut at the nearest clause boundary Kokoro can synthesize "
     "in under 200 ms.\n\nCapped the MLX buffer cache at 256 MB.", (None, "com.apple.Terminal")),
    ("FH-15 indented '#' comment fit test",
     "    # Strictly speaking an empty frame is legal, which is why it's a really bad\n    # trap, because it may "
     "cause the stream to be drained\n    # frame-by-frame",
     "Strictly speaking an empty frame is legal, which is why it's a really bad trap, because it may cause the "
     "stream to be drained frame-by-frame", (None,)),
    ("FH-16 hanging bullet, comma + capital",
     "- Acme said on Tuesday that it would open a new campus in Austin,\n  Texas, employing as many as 5,000 "
     "people by 2028.\n- Two of its rivals have also expanded in the state.",
     "Acme said on Tuesday that it would open a new campus in Austin, Texas, employing as many as 5,000 people "
     "by 2028.\n\nTwo of its rivals have also expanded in the state.", (None,)),
    ("FH-17 spaced hyphen dash at a line start",
     "We finally shipped the new onboarding flow on Thursday, three weeks late\n- the payments team needed more "
     "time for the Stripe migration - but the\nearly numbers look good.",
     "We finally shipped the new onboarding flow on Thursday, three weeks late - the payments team needed more "
     "time for the Stripe migration - but the early numbers look good.", (None, "com.apple.mail")),
    ("FH-18 U+2212 at a line start (this repo: 24aa0af)",
     "and shared by the menu and HUD. The HUD's single cycle-up button becomes\n− / + steppers (dimmed at "
     "the ends); clicking the number resets to 1x.",
     "and shared by the menu and HUD. The HUD's single cycle-up button becomes − / + steppers (dimmed at "
     "the ends); clicking the number resets to 1x.", (None,)),
    ("FH-19 git SHA after a binding word",
     "The fallback for daemons without a source field was removed back in\n74fb058c7ed6b382ec92160d4d57f5459d4b8e2d "
     "so these flags are no-ops given\nSpeechClient sends `source` and `via` with every request.",
     "The fallback for daemons without a source field was removed back in 74fb058c7ed6b382ec92160d4d57f5459d4b8e2d "
     "so these flags are no-ops given SpeechClient sends `source` and `via` with every request.", (None,)),
    ("FH-20 dotted abbreviation at a line end",
     "Mortgage rates in the U.S.\nhave followed Treasury yields higher.",
     "Mortgage rates in the U.S. have followed Treasury yields higher.", (None, "com.apple.Preview")),
    ("FH-21 colon + lowercase (PDFKit; Pride and Prejudice)",
     "Her keenest attention was awakened:\nshe longed to hear more; and was grateful to her\nuncle for saying",
     "Her keenest attention was awakened: she longed to hear more; and was grateful to her uncle for saying",
     (None, "com.apple.Preview")),
    ("FH-22 day-month date read as a section number",
     "The Treaty of Versailles was signed on\n28 June 1919, exactly five years after\nthe assassination of "
     "Archduke Franz\nFerdinand in Sarajevo.",
     "The Treaty of Versailles was signed on 28 June 1919, exactly five years after the assassination of "
     "Archduke Franz Ferdinand in Sarajevo.", (None, "com.apple.Preview")),
    ("FH-23 JSDoc body without its opener",
     " * Retries the request with exponential backoff. The delay starts at\n * 200 ms and doubles on every "
     "attempt, up to the configured maximum\n * number of retries.",
     "Retries the request with exponential backoff. The delay starts at 200 ms and doubles on every attempt, "
     "up to the configured maximum number of retries.", (None,)),
    # fixed by the real-world red team (k0-comma-capital; the one-word line 0 rule)
    ("FH-8 short fragment ending in a comma + capital",
     "The Portland,\nOregon-based company already employs\nabout 3,000 people in the Denver area, more\nthan "
     "in any city outside its home-state head-\nquarters.",
     "The Portland, Oregon-based company already employs about 3,000 people in the Denver area, more than "
     "in any city outside its home-state headquarters.", (None, "com.apple.Preview")),
    ("FH-1b first fragment is one content word",
     "Participants\nwere recruited from three hospitals in Boston, Chicago and San Diego\nbetween January 2023 and "
     "March 2024.",
     "Participants were recruited from three hospitals in Boston, Chicago and San Diego between January 2023 and "
     "March 2024.", (None, "com.apple.Preview")),
    # the same rule when line 1 ends in a binding word before a capitalized line 2
    ("FH-1b one-word fragment, line 1 binds forward into a proper noun",
     "Participants\nwere recruited from three hospitals in Boston, Chicago and\nSan Diego between January 2023 and "
     "March 2024.",
     "Participants were recruited from three hospitals in Boston, Chicago and San Diego between January 2023 and "
     "March 2024.", (None, "com.apple.Preview", "com.apple.mail", "com.google.Chrome")),
    ("FH-1b one-word fragment, line 1 binds forward into a month",
     "Nobody\nexpected the keynote to be moved to the second day of the conference in\nNovember, but it was.",
     "Nobody expected the keynote to be moved to the second day of the conference in November, but it was.",
     (None, "com.apple.mail", "com.google.Chrome")),
]

FH_ACCEPTED = [
    ("FH-4 short capitalized fragment + proper noun",
     "Analysts at Morgan\nStanley and Goldman Sachs raised their price\ntargets.",
     "Analysts at Morgan Stanley and Goldman Sachs raised their price targets.", "com.apple.Preview",
     "line 0 is indistinguishable from a heading followed by a capitalized sentence; joining would glue "
     "'Results\\nThe model...' (every corpus heading). ~1% of sentence drags."),
    ("FH-7 'I' after a short fragment",
     "To be honest\nI was surprised by how much the numbers moved since the last quarterly\nreview, especially in "
     "the enterprise segment.",
     "To be honest I was surprised by how much the numbers moved since the last quarterly review, especially in "
     "the enterprise segment.", None,
     "same as FH-4: 'Hi Sam\\nI wanted to...' greetings need the break"),
    ("FH-24 Slack hint on pasted narrow hard-wrapped text",
     "The client retries failed requests up to three\ntimes with exponential backoff, starting at 200\nms and "
     "capped at 5 seconds for each request.",
     "The client retries failed requests up to three times with exponential backoff, starting at 200 ms and "
     "capped at 5 seconds for each request.", "com.tinyspeck.slackmacgap",
     "reflow apps treat lowercase starts as items unless W is 60-100 with lexical evidence; pasting 46-column "
     "wrapped text into Slack is rare"),
]


@pytest.mark.parametrize("name,raw,ref,sources", FH_FIXED, ids=[c[0] for c in FH_FIXED])
def test_fh_fixed(name, raw, ref, sources):
    for src in sources:
        assert extra_boundaries(raw, ref, src) == [], (src, normalize(raw, src))


@pytest.mark.parametrize("name,raw,ref,source,reason", FH_ACCEPTED, ids=[c[0] for c in FH_ACCEPTED])
def test_fh_accepted(name, raw, ref, source, reason):
    if extra_boundaries(raw, ref, source):
        pytest.xfail(reason)
    pytest.fail("accepted failure now passes - move it to FH_FIXED: " + name)


# ===================================================================== MP team
USER = ("RCT design\nTo cut down on latency, we will secure advance approval to publish the interim results within "
        "two weeks of each analysis\nTo keep the trial blinded, the statistician will hold the allocation key and "
        "release it only after the final database lock\nday 1: RR ×/÷ 9 (95% CL)\nday 30: RR ×/÷ 3 (95% CL)")

MP_FIXED = [
    # (id, raw, source, expected unit lines of normalize())
    ("MP-1 user's Notes example + one more paragraph, no hint", USER, None,
     ["RCT design.", "To cut down on latency, we will secure advance approval to publish the interim results within "
      "two weeks of each analysis.", "To keep the trial blinded, the statistician will hold the allocation key and "
      "release it only after the final database lock.", "day 1: RR ×/÷ 9 (95% CL).", "day 30: RR ×/÷ 3 (95% CL)"]),
    ("MP-1 user's Notes example + one more paragraph, Notes hint", USER, "com.apple.Notes",
     ["RCT design.", "To cut down on latency, we will secure advance approval to publish the interim results within "
      "two weeks of each analysis.", "To keep the trial blinded, the statistician will hold the allocation key and "
      "release it only after the final database lock.", "day 1: RR ×/÷ 9 (95% CL).", "day 30: RR ×/÷ 3 (95% CL)"]),
    ("MP-2 glyph-less capitalized 4-item list",
     "Review the quarterly budget with the finance team\nSchedule interviews for the two open positions\n"
     "Update the onboarding documentation for new hires\nBook travel for the offsite in Lisbon next month", None,
     ["Review the quarterly budget with the finance team.", "Schedule interviews for the two open positions.",
      "Update the onboarding documentation for new hires.", "Book travel for the offsite in Lisbon next month"]),
    ("MP-3 browser list with a title (Chrome)",
     "Key differences\nLatency: Kokoro starts speaking in about 300 ms on an M4\nQuality: Neural voices sound far "
     "more natural than the system voices\nPrivacy: Everything runs locally and nothing leaves the machine",
     "com.google.Chrome",
     ["Key differences.", "Latency: Kokoro starts speaking in about 300 milliseconds on an M4.",
      "Quality: Neural voices sound far more natural than the system voices.",
      "Privacy: Everything runs locally and nothing leaves the machine"]),
    ("MP-3 titled 2-item list", "Requirements\nmacOS 14 or later on any Apple silicon Mac\nAccessibility "
     "permission for reading the selection", None,
     ["Requirements.", "macOS 14 or later on any Apple silicon Mac.",
      "Accessibility permission for reading the selection"]),
    ("MP-3 Mail rich-text list", "Hi team,\nHere is what is left before launch:\nFinal pass on the onboarding copy "
     "from marketing\nSecurity review of the update mechanism\nPricing page with the annual discount\nThanks,\nEthan",
     "com.apple.mail",
     ["Hi team.", "Here is what is left before launch.", "Final pass on the onboarding copy from marketing.",
      "Security review of the update mechanism.", "Pricing page with the annual discount.", "Thanks.", "Ethan"]),
    ("MP-4 lowercase list with the Notes hint",
     "call the dentist about moving the appointment\nbook flights for the conference in november\nfollow up with "
     "sam about the contract renewal\npick up the dry cleaning before friday", "com.apple.Notes",
     ["call the dentist about moving the appointment.", "book flights for the conference in november.",
      "follow up with sam about the contract renewal.", "pick up the dry cleaning before friday"]),
    ("MP-5 agenda", "Agenda\n9:00 Registration and coffee in the main lobby\n9:30 Opening keynote by the chief "
     "executive officer\n10:15 Breakout sessions on product strategy", "com.apple.Safari",
     ["Agenda.", "9:00 Registration and coffee in the main lobby.", "9:30 Opening keynote by the chief executive "
      "officer.", "10:15 Breakout sessions on product strategy"]),
    ("MP-5 recipe", "Ingredients\n2 cups all-purpose flour, spooned and leveled\n1 teaspoon baking soda\n"
     "1/2 teaspoon fine sea salt", None,
     ["Ingredients.", "2 cups all-purpose flour, spooned and leveled.", "1 teaspoon baking soda.",
      "1/2 teaspoon fine sea salt"]),
    ("MP-6 Keynote title Shift-Return after 'to'", "The fastest way to\u2028hear anything you read",
     "com.apple.iWork.Keynote", ["The fastest way to hear anything you read"]),
    ("MP-6 Word title Shift-Return after 'of'",
     "Annual Report on the State of\x0bOn-Device Speech Synthesis\rPrepared for the board, October 2026",
     "com.microsoft.Word",
     ["Annual Report on the State of On-Device Speech Synthesis.", "Prepared for the board, October 2026"]),
    ("MP-6 TextEdit <br> before 'to'", "We are building the fastest and most private way\u2028to listen to "
     "anything you read on your Mac.", "com.apple.TextEdit",
     ["We are building the fastest and most private way to listen to anything you read on your Mac."]),
    ("MP-6 Pages comma + lowercase at U+2028", "Private by design,\u2028fast by default.", None,
     ["Private by design, fast by default."]),
    ("MP-7 selection starts inside a code block",
     "brew install hark\nhark --version\n```\n\nAfter installing, open Settings and pick a voice from\nthe list. "
     "The default voice works well for long\ndocuments, but you can switch to a warmer voice at any\ntime without "
     "restarting the daemon.", None,
     ["brew install hark.", "hark --version", "After installing, open Settings and pick a voice from the list. The "
      "default voice works well for long documents, but you can switch to a warmer voice at any time without "
      "restarting the daemon."]),
    ("MP-8 emoji bullets", "Release notes for 2.3\n\U0001f680 Faster startup on Apple silicon machines\n"
     "\U0001f41b Fixed a crash when the selection was empty\n⚙\ufe0f Settings now remember your playback speed",
     "com.google.Chrome",
     ["Release notes for 2.3.", "Faster startup on Apple silicon machines.",
      "Fixed a crash when the selection was empty.", "Settings now remember your playback speed."]),
    ("MP-8 middle-dot bullets", "Highlights\n· Faster startup on Apple silicon machines\n· Fixed a "
     "crash when the selection was empty", None,
     ["Highlights.", "Faster startup on Apple silicon machines.", "Fixed a crash when the selection was empty."]),
    ("MP-8 numbered with dashes", "1 - Collect the raw selections from each app\n2 - Label every line break by "
     "hand\n3 - Score the classifier against the labels", None,
     ["Collect the raw selections from each app.", "Label every line break by hand.",
      "Score the classifier against the labels."]),
    ("MP-9 WhatsApp desktop chat", "are we still on for dinner tonight\nyeah 7:30 at the usual place on main "
     "street\ncan you grab a bottle of wine on the way over\nsure, red or white", "net.whatsapp.WhatsApp",
     ["are we still on for dinner tonight.", "yeah 7:30 at the usual place on main street.",
      "can you grab a bottle of wine on the way over.", "sure, red or white"]),
    ("MP-10 wrapped bullet, 'I' continuation", "- The first release should feel instant. When I press the hotkey\n"
     "  I expect audio within a third of a second, even on battery.\n- Long documents should stream without gaps.",
     None, ["The first release should feel instant. When I press the hotkey I expect audio within a third of a "
            "second, even on battery.", "Long documents should stream without gaps."]),
    ("MP-11 PDF numeric table rows with the Preview hint",
     "Table 2: Results by year\nYear Revenue Growth\n2023 4.2 12%\n2024 5.1 21%", "com.apple.Preview",
     ["Table 2: Results by year.", "Year Revenue Growth.", "2023 4.2 12%.", "2024 5.1 21%"]),
    ("MP-12 long unnumbered heading in a 2-column PDF",
     "the gains hold across all model sizes we tried.\nLimitations of the Current Evaluation Setup\nOur evaluation "
     "relies on automatic metrics that\ndo not fully capture the naturalness of speech", "com.apple.Preview",
     ["the gains hold across all model sizes we tried.", "Limitations of the Current Evaluation Setup.",
      "Our evaluation relies on automatic metrics that do not fully capture the naturalness of speech"]),
    ("MP-13 '/* text' is spoken", "/* TODO: remove this workaround once the driver is fixed", None,
     ["TODO: remove this workaround once the driver is fixed"]),
    ("MP-13 '~~~ text' is spoken", "~~~ this is not a fence, just tildes in a chat message", None,
     ["~~~ this is not a fence, just tildes in a chat message"]),
    ("MP-13 cron line is spoken", "*/5 * * * * /usr/local/bin/backup.sh", None,
     ["*/5 * * * * /usr/local/bin/backup.sh"]),
    ("MP-14 '>' meaning greater-than", "Requirements for the role\n> 5 years of experience with Swift and AppKit\n"
     "> 2 years shipping audio or speech products", None,
     ["Requirements for the role.", "more than 5 years of experience with Swift and AppKit.",
      "more than 2 years shipping audio or speech products"]),
    ("MP-14 one-line '>5 years' is not a quote", ">5 years of experience required", None,
     ["more than 5 years of experience required"]),
    ("MP-15 initials are not letter markers", "Team\nJ. Smith, engineering lead\nK. Lee, design lead\n"
     "M. Garcia, product manager", None,
     ["Team.", "J. Smith, engineering lead.", "K. Lee, design lead.", "M. Garcia, product manager"]),
    ("MP-15 real a/b/c list still is", "a) apples\nb) pears\nc) plums", None, ["apples.", "pears.", "plums."]),
    ("MP-16 Word level-2/3 bullets", "Goals\r•\tShip the beta\ro\tFix the crash\r§\tAdd a crash reporter",
     "com.microsoft.Word", ["Goals.", "Ship the beta.", "Fix the crash.", "Add a crash reporter."]),
    ("MP-17 cp1252 mojibake", "Price\x96 $9 per month\x85Team\x92s plan", None, ["Price– $9 per month...Team's plan"]),
    ("MP-18 emoji variation selector after a bullet", "▪\ufe0f First item in the list here\n"
     "▪\ufe0f Second item in the list here", None,
     ["First item in the list here.", "Second item in the list here."]),
    ("MP-18 RLM before a bullet", "\u200f• first item in the list\n\u200f• second item in the list", None,
     ["first item in the list.", "second item in the list."]),
    ("MP-19 short one-line paragraphs keep their pauses",
     "First paragraph about the launch plan\u2029Second paragraph about pricing\u2029Third paragraph about support",
     None, ["First paragraph about the launch plan", "Second paragraph about pricing",
            "Third paragraph about support"]),
    # fixed by the real-world red team (common-cap: "Schedule" + lowercase starts a sentence)
    ("MP-2/3 two similar capitalized items, no hint",
     "Review the quarterly budget with the finance team\nSchedule interviews for the two open positions", None,
     ["Review the quarterly budget with the finance team.", "Schedule interviews for the two open positions"]),
]

MP_ACCEPTED = [
    ("MP-4 lowercase list, no hint",
     "call the dentist about moving the appointment\nbook flights for the conference in november\nfollow up with "
     "sam about the contract renewal\npick up the dry cleaning before friday", None,
     ["call the dentist about moving the appointment.", "book flights for the conference in november.",
      "follow up with sam about the contract renewal.", "pick up the dry cleaning before friday"],
     "full line + lowercase start is the wrap witness; a 'no lexical evidence => list' rule would add a false "
     "period to 4% of 3-break prose runs"),
    ("MP-9 web chat (Chrome), lowercase messages",
     "are we still on for dinner tonight\nyeah 7:30 at the usual place on main street\ncan you grab a bottle of "
     "wine on the way over", "com.google.Chrome",
     ["are we still on for dinner tonight.", "yeah 7:30 at the usual place on main street.",
      "can you grab a bottle of wine on the way over"], "browsers are neutral; same shape as MP-4"),
    ("MP-11 lowercase slide items with the Preview hint",
     "Design goals\nlow latency on every Apple silicon Mac\nno network access, ever\nsmall memory footprint",
     "com.apple.Preview",
     ["Design goals.", "low latency on every Apple silicon Mac.", "no network access, ever.",
      "small memory footprint"],
     "gating the PDF-viewer lowercase rule on W>=40 fixed this but raised PDF false-hard (hint) 2.4->5.2% "
     "on 2-line selections"),
]


@pytest.mark.parametrize("name,raw,source,expected", MP_FIXED, ids=[c[0] for c in MP_FIXED])
def test_mp_fixed(name, raw, source, expected):
    assert units(raw, source) == expected


@pytest.mark.parametrize("name,raw,source,expected,reason", MP_ACCEPTED, ids=[c[0] for c in MP_ACCEPTED])
def test_mp_accepted(name, raw, source, expected, reason):
    if units(raw, source) != expected:
        pytest.xfail(reason)
    pytest.fail("accepted failure now passes - move it to MP_FIXED: " + name)


def test_mp13_comment_block_with_text_on_the_opener():
    out = normalize("/* Initialize the audio buffer with zeros so the\n   first chunk never plays garbage */")
    assert out == "Initialize the audio buffer with zeros so the first chunk never plays garbage"


def test_mp7_inline_fence_keeps_its_words():
    out = normalize("To install, run\n```brew install hark``` in a terminal, then\nopen the settings window.")
    assert "brew install hark" in out and "in a terminal" in out and "`" not in out


def test_mp17_c1_controls_never_reach_chunks():
    for raw in ("a\x9db\x81c", "Team\x92s\x85plan", "x\x80y"):
        for c in chunk(normalize(raw)):
            assert not re.search("[\x80-\x9f]", c.text), (raw, c.text)
    assert not punct.strip_controls("a\x9d").count("\x9d")


# ===================================================================== KEY team
# Keyboard and UI symbols (keys.py): the attacks are punctuation that may or
# may not be the key, code that looks like an arrow, and glyph soup.
# (id, raw, expected unit lines)
KEY_FIXED = [
    ("KEY-1 period key inside a sentence adds no boundary", "Press ⌘. to stop it and go on.",
     ["Press Command Period to stop it and go on."]),
    ("KEY-1 sentence-final period after a glyph stays a sentence end", "Neither is ⌘. Both are taken.",
     ["Neither is Command. Both are taken."]),
    ("KEY-2 clause comma after a modifier", "Hold ⌘, then click each file.", ["Hold Command, then click each file."]),
    ("KEY-2 a list of modifiers", "Any of ⌘, ⌥, or ⇧ works.", ["Any of Command, Option, or Shift works."]),
    ("KEY-2 the comma key before 'to'", "Press ⌘, to open Settings.", ["Press Command Comma to open Settings."]),
    ("KEY-3 bracket and quotes around a glyph", "[⌘] and '⌥' and “⇧”", ["[Command] and 'Option' and \"Shift\""]),
    ("KEY-4 code arrows are not connectors", "ptr->next, x-->y, a=>b and i<-j",
     ["ptr->next, x-->y, a=>b and i<-j"]),
    ("KEY-4 a one-line '-> item' is unchanged", "-> next", ["-> next"]),
    ("KEY-5 a hyphenated modifier word", "⌥-modified keys", ["Option modified keys"]),
    ("KEY-6 shortcut lines are not a bullet list", "⌥⎋ Read aloud\n⌘⇧Y Stop\n⌘Q Quit",
     ["Option Escape Read aloud.", "Command Shift Y Stop.", "Command Q Quit"]),
    ("KEY-7 decorative arrows at line ends keep every line terminated", "Next →\nPrev ←\nMore ↑",
     ["Next.", "Prev.", "More up"]),
    ("KEY-8 the Apple logo alone on a line", "Menus\n\uf8ff\nFile", ["Menus.", "Apple.", "File"]),
    ("KEY-9 wide spaces around an arrow", "a \t   →   \t b", ["a to b"]),
    ("KEY-10 a chain broken by a sentence end", "Open Settings → General. Then about → version.",
     ["Open Settings, then General. Then about to version."]),
    ("KEY-11 a chord in markdown emphasis", "Press **⌘⇧Y** to stop.", ["Press Command Shift Y to stop."]),
]

KEY_ACCEPTED = [
    ("KEY-12 sentence-final period key", "Toggle hidden files with ⌘⇧.",
     ["Toggle hidden files with Command Shift Period."],
     "'⌘⇧.' at a sentence end is the key or the period; reading it as the period loses a key, the other way "
     "reads 'Period' after every glyph that ends a sentence ('as ⌘.')"),
    ("KEY-13 suspended hyphen after a glyph", "⌘- and ⌥-modified keys", ["Command and Option modified keys"],
     "'⌘-' before a space is the Minus key ('zoom out with ⌘-'), far more common than a suspended hyphen"),
    ("KEY-6 comma key before a capitalized label", "⌘, Settings", ["Command Comma Settings"],
     "a comma then a capital is a clause comma in prose ('Hold ⌘, Shift and Option'); label-first menu lines "
     "('Settings… ⌘,') are read right"),
    ("KEY-14 a capitalized conversion target", "JSON → YAML", ["JSON to YAML"],
     "a capitalized target reads as a menu label ('Settings → Keyboard'); 'JSON, then YAML' still makes sense"),
]


@pytest.mark.parametrize("name,raw,expected", KEY_FIXED, ids=[c[0] for c in KEY_FIXED])
def test_key_fixed(name, raw, expected):
    assert units(raw) == expected


@pytest.mark.parametrize("name,raw,expected,reason", KEY_ACCEPTED, ids=[c[0] for c in KEY_ACCEPTED])
def test_key_accepted(name, raw, expected, reason):
    if units(raw) != expected:
        pytest.xfail(reason)
    pytest.fail("accepted failure now passes - move it to KEY_FIXED: " + name)


_KEY_SOUP = ["⌘", "⌥", "⇧", "⌃", "⎋", "⏎", "↩", "⌫", "⇥", "\uf8ff", "←", "→", "↑", "↓", "⇒", "➡", "\ufe0f", "\ufe0e",
             "+", "-", "/", ",", ".", "[", "]", "`", "'", "(", ")", " ", " ", "  ", "\t", " + ", " / ", "->", " -> ",
             "a", "C", "1", "Space", "click", "press", "Option", "the", "key", "\n", "\n\n", "- ", "→ ", "|"]
_SPOKEN = set(keys.GLYPHS) | set(keys.ARROWS) | set(keys.CONNECTORS)


def test_glyph_soup_is_fully_spoken_and_keeps_the_contract():
    rng = random.Random(7)
    for _ in range(3000):
        raw = "".join(rng.choice(_KEY_SOUP) for _ in range(rng.randint(1, 30)))
        out = normalize(raw)
        assert not _SPOKEN.intersection(out), (raw, out)
        assert "  " not in out and "\n\n\n" not in out and out == out.strip(), (raw, out)
        ls = out.split("\n")
        assert all(punct.ends_terminal(ln) for ln, nxt in zip(ls, ls[1:]) if ln and nxt), (raw, out)
        assert "".join("".join(c.text for c in chunk(out)).split()) == "".join(out.split()), (raw, out)


# ===================================================================== UNIT team
# Signs and units around numbers (units.py), chords in words (keys.py) and
# strikethrough (textnorm.py): the attacks are a sign that is code or a
# range, a plural that looks like seconds, a modifier word that is English, a
# key that is the line's punctuation, and tildes that strike nothing.
# (id, raw, expected unit lines)
UNIT_FIXED = [
    ("UNIT-1 a tilde in a path or glued to a word", "Run cd ~/Library, then PROGRA~1 or x~2.",
     ["Run cd ~/Library, then PROGRA~1 or x~2."]),
    ("UNIT-2 comparisons in code", "if a<b and x>5 or i<-j then ptr->next", ["if a<b and x>5 or i<-j then ptr->next"]),
    ("UNIT-3 hyphens that are not minus signs", "UTC-5, 2023-10-15, Kokoro-82M, x-1 and COVID-19",
     ["UTC-5, 2023-10-15, Kokoro-82M, x-1 and COVID-19"]),
    ("UNIT-3 a spaced dash before a number", "It went up - 3 s faster.", ["It went up - 3 seconds faster."]),
    ("UNIT-4 plurals of numbers", "In the 1990s, in her 30s, 1s and 0s, lots of 429s.",
     ["In the 1990s, in her 30s, 1s and 0s, lots of 429s."]),
    ("UNIT-5 a unit at a line end", "Latency: 494 ms\nThroughput: 30 tok/s",
     ["Latency: 494 milliseconds.", "Throughput: 30 tokens per second"]),
    ("UNIT-6 '>' at a line start is a comparison", "> 5 years of experience\n> 2 years shipping audio",
     ["more than 5 years of experience.", "more than 2 years shipping audio"]),
    ("UNIT-7 a unit in markdown emphasis", "**Latency:** ~494ms (was ~2s)",
     ["Latency: about 494 milliseconds (was about 2 seconds)"]),
    ("CHORD-1 hyphenated words with a modifier word", "control-flow, command-line, opt-in, meta-analysis, win-win",
     ["control-flow, command-line, opt-in, meta-analysis, win-win"]),
    ("CHORD-2 a line-final comma key", "Settings: Cmd+,\nQuit: Cmd+Q", ["Settings: Command Comma.", "Quit: Command Q"]),
    ("CHORD-3 a line-final period key keeps the line a sentence", "Stop: Cmd+.\nQuit: Cmd+Q",
     ["Stop: Command Period.", "Quit: Command Q"]),
    ("CHORD-4 a spaced plus before the line's period is the Plus key", "Zoom in with Cmd +.\nThen reset it.",
     ["Zoom in with Command +.", "Then reset it."]),
    ("CHORD-5 a clause comma after a modifier word", "Hold Cmd, then click each file.",
     ["Hold Command, then click each file."]),
    ("CHORD-6 numbered steps with chords", "1. Hold Cmd+Opt+Esc\n2. Pick the app\n3. Click Force Quit",
     ["Hold Command Option Escape.", "Pick the app.", "Click Force Quit."]),
    ("UNIT-12 an en dash used as a minus", "It was –5 °C (–3 dB) overnight.",
     ["It was minus 5 °C (minus 3 decibels) overnight."]),
    ("UNIT-12 an en dash minus at a line start is no dash bullet", "Low:\n–5 °C\n–3 °C",
     ["Low.", "minus 5 °C.", "minus 3 °C"]),
    ("UNIT-13 en dash ranges and dashes keep their sign", "Pages 10–20, 10 –20 and 5% –10%; a – 3 and – 5 more",
     ["Pages 10–20, 10 –20 and 5% –10%; a – 3 and – 5 more"]),
    ("UNIT-13 spaced en dash bullets before a number", "– 5 apples\n– 3 pears", ["5 apples.", "3 pears."]),
    ("CHORD-7 a line-final spaced minus is the Minus key", "Zoom out: Cmd -\nZoom in: Cmd +",
     ["Zoom out: Command Minus.", "Zoom in: Command +"]),
    ("CHORD-7 after a glyph or an open chord", "Zoom out: ⌘ -\nZoom out: Ctrl + -\nReset: ⌘0",
     ["Zoom out: Command Minus.", "Zoom out: Control Minus.", "Reset: Command 0"]),
    ("CHORD-8 a trailing dash after a word that is a modifier only in a chord",
     "We need a paradigm shift -\nThere is another option -\nNext, the plan.",
     ["We need a paradigm shift.", "There is another option.", "Next, the plan."]),
    ("STRIKE-1 struck text is read without its tildes", "The fix is ~~done~~ in review.",
     ["The fix is done in review."]),
    ("STRIKE-1 a correction keeps both words", "Price: ~~$50~~ $30\nDue: ~~Tuesday~~ Wednesday",
     ["Price: $50 $30.", "Due: Tuesday Wednesday"]),
    ("STRIKE-2 tildes that strike nothing", "a = ~~x + ~~y; x~~y~~z and ~~ not ~~ and ~2 s~",
     ["a = ~~x + ~~y; x~~y~~z and ~~ not ~~ and about 2 seconds~"]),
    ("STRIKE-3 an unclosed opener before a pair, as in GFM", "~~a ~~b~~", ["~~a b"]),
]

UNIT_ACCEPTED = [
    ("UNIT-8 a round number of seconds glued to 's'", "Set a 30s timeout.", ["Set a 30-second timeout."],
     "'30s' is a decade or an age as often ('the 80s', 'in her 30s'); a sign, a decimal or '=' marks seconds "
     "('~30s', '1.5s', 'timeout=30s')"),
    ("UNIT-9 an abbreviated unit used as an adjective", "It is a 5 min read.", ["It is a 5-minute read."],
     "'5 min' before a noun is an adjective; telling it from '5 min left' needs a tagger ('5-min' is read right)"),
    ("UNIT-10 a command-line flag", "Run kill -9 on it.", ["Run kill dash 9 on it."],
     "'-9' after a command word is a negative number elsewhere ('set the gain to -9'); misaki dropped it before, "
     "'minus 9' at least keeps it"),
    ("UNIT-11 a heart", "I <3 Hark", ["I love Hark"],
     "'<3' is a heart or 'less than 3'; in text read aloud '<' before a number is a comparison far more often"),
    ("UNIT-14 a sloppy range after a unit", "It takes 5 ms –10 ms.", ["It takes 5 milliseconds to 10 milliseconds."],
     "an en dash touching only the second number is a minus after a word ('fell to –5 °C'); only a number or '%' "
     "right before it is taken for a range ('10 –20', '5% –10%')"),
    ("UNIT-15 a glued en dash bullet before a count", "Packing list:\n–2 shirts\n–3 pairs of socks",
     ["Packing list.", "2 shirts.", "3 pairs of socks"],
     "an en dash glued to a number is a minus ('–5 °C'), as '-5' is; en dash bullets have a space ('– 2 shirts' "
     "is read as a list)"),
    ("CHORD-9 a lone modifier word before a line-final minus", "Zoom out: Command -\nZoom in: Command +",
     ["Zoom out: Command Minus.", "Zoom in: Command +"],
     "'Command', 'Option', 'Shift' and 'Control' are words ('another option -'); a glyph, 'Cmd', 'Ctrl', a "
     "capitalized 'Opt' or 'Alt', or two or more modifiers mark the key"),
    ("CHORD-10 a spaced minus key inside a line", "Press Cmd - to zoom out.", ["Press Command Minus to zoom out."],
     "inside a line a spaced '-' after a modifier is a dash as often ('Hold Cmd - then click'); at a line end it "
     "has nothing to lead into"),
    ("STRIKE-4 strikethrough inside a word", "un~~believ~~able", ["unbelievable"],
     "edge-anchored like '*' and '_', so code ('a~~b~~c') keeps its tildes; GFM would strike inside the word"),
    ("STRIKE-5 single-tilde strikethrough", "That was ~wrong~ right.", ["That was wrong right."],
     "a single '~' is 'about' ('~2 s or ~5 s' would pair up as one struck span); only GFM's '~~' is stripped"),
]


@pytest.mark.parametrize("name,raw,expected", UNIT_FIXED, ids=[c[0] for c in UNIT_FIXED])
def test_unit_fixed(name, raw, expected):
    assert units(raw) == expected


@pytest.mark.parametrize("name,raw,expected,reason", UNIT_ACCEPTED, ids=[c[0] for c in UNIT_ACCEPTED])
def test_unit_accepted(name, raw, expected, reason):
    if units(raw) != expected:
        pytest.xfail(reason)
    pytest.fail("accepted failure now passes - move it to UNIT_FIXED: " + name)


_UNIT_SOUP = ["~", "≈", "<", ">", "-", "–", "$", "=", "(", ")", "/", "+", ",", ".", ";", " ", " ", "\t", "\n", "\n\n",
              "1", "0", "2", "30", "0.5", "1,000", "s", "ms", "µs", "GB", "kHz", "dB", "min", "h", "m", "tok", "it",
              "month", "Cmd", "Ctrl", "Shift", "Opt", "Win", "Esc", "P", "Click", "Page Up", "`", "**", "- ", "> ",
              "the", "and", "complement", "x", "~~", " -", "⌘", "–5", "%"]
_LEFT_UNIT = re.compile(r"(?<![\w.,])\d++(?:[.,]\d++)*+ ?(?:ms|µs|GB|kHz|dB)(?![\w])")


def test_unit_soup_is_fully_spoken_and_keeps_the_contract():
    rng = random.Random(11)
    for _ in range(3000):
        raw = "".join(rng.choice(_UNIT_SOUP) for _ in range(rng.randint(1, 30)))
        out = normalize(raw)
        assert not _LEFT_UNIT.search(out), (raw, out)                   # every unit after a number is said
        assert not re.search(r"(?<![^\s(\[{\"'])~ ?\d", out), (raw, out)  # every "~" before a number is said
        assert not re.search(r"(?<![\w+/-])Cmd(?![\w])", out), (raw, out)
        assert "  " not in out and "\n\n\n" not in out and out == out.strip(), (raw, out)
        ls = out.split("\n")
        assert all(punct.ends_terminal(ln) for ln, nxt in zip(ls, ls[1:]) if ln and nxt), (raw, out)
        assert "".join("".join(c.text for c in chunk(out)).split()) == "".join(out.split()), (raw, out)
