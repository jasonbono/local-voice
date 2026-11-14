"""Regression tests from the two real-world red teams and the learned
tie-breaker experiment.

* Web + chat: rendered web pages, AI chat answers, Notes / Docs / Slack /
  Messages and rich mail, with ground truth from the DOM.
* PDF + mail + terminal + code: PDFKit page text, mailing-list archives,
  man pages, git logs and source comments, with ground truth from each
  source's own structure.
* The learned tie-breaker was not shipped; the two rules distilled from it
  ("lower-continuation:clause", "comment-reflow") were.

FIXED cases assert the unit lines of normalize() and, where it pins the
rule, the rule tag of the first break. GUARDS pin behaviour a fix must not
change. ACCEPTED cases are strict xfails with the reason: measured failures
that were left (a rejected fix, or no rule separates them at an acceptable
false-period cost). All text is self-written, in the shape of the real
selections.
"""

import pytest
from linebreak_helpers import tags, units

from harkd import lines

AI_ITEMS = ("you care most about weight and battery life\nvideo editing is rare and short\n"
            "you would rather spend the money on more storage")
AI_ITEMS_UNITS = ["you care most about weight and battery life.", "video editing is rare and short.",
                  "you would rather spend the money on more storage"]
NARROW_WRAP = ("The client retries every failed request with an\nexponential backoff that starts at two hundred\n"
               "milliseconds and is capped at five seconds for\neach request that the user makes while offline.")
NARROW_WRAP_UNITS = ["The client retries every failed request with an exponential backoff that starts at two "
                     "hundred milliseconds and is capped at five seconds for each request that the user makes "
                     "while offline."]
REFLOWED = ("Orchestra places containers on the nodes that have room for them, and it leaves billing, quotas and "
            "long-term capacity planning to the tools you already use for those jobs.")

# (id, raw, source, expected unit lines, expected (decision, tag) of the first break or None)
FIXED = [
    # -- web + chat: capitalized items glued by the 2-3 line pair rules (common-cap)
    ("common-cap: two bullets of a chat answer (Chrome)",
     'Start with a strong verb, not "responsible for" or "helped with"\n'
     "Put a number in every bullet you can, even a rough one", None,
     ['Start with a strong verb, not "responsible for" or "helped with".',
      "Put a number in every bullet you can, even a rough one"], ("HARD", "common-cap")),
    ("common-cap: closing question of a chat answer",
     "Formal enough for a first email, but it reads as less pushy than the original\n"
     "Want me to make it shorter or warmer?", None,
     ["Formal enough for a first email, but it reads as less pushy than the original.",
      "Want me to make it shorter or warmer?"], ("HARD", "common-cap")),
    ("common-cap: a common-word label starts an item",
     "Check-in opens at 3 pm on the first day of the retreat\nDeparture: we wrap up by noon on the last day",
     None, ["Check-in opens at 3 pm on the first day of the retreat.",
            "Departure: we wrap up by noon on the last day"], ("HARD", "common-cap")),
    ("common-cap: 'Note:' is a common-word label ('Elizabeth:' is a speaker, see GUARDS)",
     "Do not keep me in suspense any longer, she cried, turning to her sister at last\nNote: is it settled?", None,
     ["Do not keep me in suspense any longer, she cried, turning to her sister at last.", "Note: is it settled?"],
     ("HARD", "common-cap")),
    ("common-cap: Notes checklist without its glyphs, no hint",
     "Audit the settings screen for missing labels and hints\nCheck whether every error message says what to do next",
     None, ["Audit the settings screen for missing labels and hints.",
            "Check whether every error message says what to do next"], ("HARD", "common-cap")),
    # -- web + chat: a heading ending in a weak binding word before a sentence start
    ("weak bind before a sentence start: h3 + paragraph",
     "What's going on\nYour component does three things in order:", None,
     ["What's going on.", "Your component does three things in order:"], ("HARD", "short-line")),
    ("weak bind before a sentence start: h2 + list item",
     "A few things to watch out for\nDon't use sudo with pip. It writes into the system Python.", None,
     ["A few things to watch out for.", "Don't use sudo with pip. It writes into the system Python."],
     ("HARD", "short-line")),
    # -- web + chat: a reflowed paragraph is evidence about its neighbours
    ("reflowed-line: heading ending in 'not' over a long paragraph",
     "What the scheduler is not\n" + REFLOWED, None,
     ["What the scheduler is not.", REFLOWED], ("HARD", "reflowed-line")),
    # -- web + chat: AI chat desktop apps reflow (source prior +1)
    ("AI chat app: lowercase items in the Claude app", AI_ITEMS, "com.anthropic.claudefordesktop",
     AI_ITEMS_UNITS, ("HARD", "unit-region:UL:prior")),
    ("AI chat app: lowercase items in the ChatGPT app", AI_ITEMS, "com.openai.codex",
     AI_ITEMS_UNITS, ("HARD", "unit-region:UL:prior")),
    ("AI chat app: lowercase items in ChatGPT Classic", AI_ITEMS, "com.openai.chat",
     AI_ITEMS_UNITS, ("HARD", "unit-region:UL:prior")),
    ("chat app: Telegram Desktop", "running late, be there in 10\ngrab me a coffee if you pass the cafe",
     "com.tdesktop.Telegram", ["running late, be there in 10.", "grab me a coffee if you pass the cafe"],
     ("HARD", "unit-region:UL:prior")),
    # -- ...unless the selection is plainly one hard-wrapped column (pasted text)
    ("plainly wrapped: 47-column text pasted into Notes", NARROW_WRAP, "com.apple.Notes", NARROW_WRAP_UNITS, None),
    ("plainly wrapped: 47-column text pasted into the Claude app", NARROW_WRAP, "com.anthropic.claudefordesktop",
     NARROW_WRAP_UNITS, None),
    # -- learned tie-breaker, distilled: a lowercase line that ends a clause is not a unit
    ("lower-continuation:clause: short comma-ended middle line",
     "The new build is faster\nin most cases,\nbut it uses more memory on large files.", None,
     ["The new build is faster in most cases, but it uses more memory on large files."],
     ("SOFT", "lower-continuation:clause")),
    ("lower-continuation:clause: short ';'-ended middle line",
     "The importer skips rows\nwith missing dates;\nthose are logged separately for review.", None,
     ["The importer skips rows with missing dates; those are logged separately for review."],
     ("SOFT", "lower-continuation:clause")),
    ("comment-reflow: sentences of a '#' comment block",
     "# The worker pool keeps a fixed number of threads alive between jobs.\n"
     "# Jobs run in the order they arrive, so one slow job delays the rest.\n"
     "# Callers that need more throughput can raise the limit at startup.\n# The default is four threads.", None,
     ["The worker pool keeps a fixed number of threads alive between jobs. Jobs run in the order they arrive, so "
      "one slow job delays the rest. Callers that need more throughput can raise the limit at startup. The default "
      "is four threads."], ("SOFT", "comment-reflow:T")),
    # -- PDF: numbered headings wrapped in a two-column paper
    ("section-wrap: numbered heading wrapped onto a second line",
     "3.2 Streaming Speech Synthesis on Small\nDevices\n"
     "Streaming synthesis starts playback before the whole text has been processed.", "com.apple.Preview",
     ["3.2 Streaming Speech Synthesis on Small Devices.",
      "Streaming synthesis starts playback before the whole text has been processed."], ("SOFT", "section-wrap")),
    ("section-wrap: run-in numbered heading + hyphenated body is not a heading line",
     "4.1 Chunk Scheduler. The chunk sched-\nuler decides when each piece of text is sent to the engine.",
     "com.apple.Preview",
     ["4.1 Chunk Scheduler. The chunk scheduler decides when each piece of text is sent to the engine."],
     ("JOIN", "hyphen")),
    # -- code: reST / Sphinx field lists in docstrings
    ("field list: ':param x:' lines are units, field names kept",
     "    :param host: the name or address of the server\n    :param port: the port to connect to\n"
     "    :returns: an open connection", "com.microsoft.VSCode",
     [":param host: the name or address of the server.", ":param port: the port to connect to.",
      ":returns: an open connection."], ("HARD", "marker")),
    # -- PDF / mail / terminal: drags that start inside a sentence (k = 0)
    ("k0-clause-capital: subordinate clause before a capitalized noun",
     "When Spotlight\nIndexing is paused, new files do not show up in search results.", None,
     ["When Spotlight Indexing is paused, new files do not show up in search results."],
     ("SOFT", "k0-clause-capital")),
    ("k0-clause-capital: subject pronoun before a name",
     "We can then apply\nBayes' rule to update the estimate after every new reading.", "com.apple.Preview",
     ["We can then apply Bayes' rule to update the estimate after every new reading."],
     ("SOFT", "k0-clause-capital")),
    ("k0-comma-capital: comma-ended line 0 before a capital (FH-8 shape)",
     "To estimate the total cost,\nFinance multiplies the hourly rate by a factor of 1.4.", None,
     ["To estimate the total cost, Finance multiplies the hourly rate by a factor of 1.4."],
     ("SOFT", "k0-comma-capital")),
    ("k0-comma-capital: a list of names that goes on is one sentence (PDF author lists)",
     "Ana Ruiz, Ben Okafor, Cara Lindqvist,\nDavid Moss and Eve Park wrote the first draft of the report.", None,
     ["Ana Ruiz, Ben Okafor, Cara Lindqvist, David Moss and Eve Park wrote the first draft of the report."],
     ("SOFT", "k0-comma-capital")),
    ("one-word line 0 + lowercase prose",
     "Discussions\nabout the release schedule happen on the team mailing list.", None,
     ["Discussions about the release schedule happen on the team mailing list."],
     ("SOFT", "lower-continuation")),
    ("one-word line 0 + a function word", "According\nto plan.", None, ["According to plan."],
     ("SOFT", "lower-continuation")),
    ("2-line drag ending in a short terminated tail", "Each paid plan now allows\n250 requests per minute.", None,
     ["Each paid plan now allows 250 requests per minute."], ("SOFT", "lower-continuation")),
    ("2-line drag: one-word pronoun line 0 + short tail", "I\nwill try to send the numbers by Friday.", None,
     ["I will try to send the numbers by Friday."], ("SOFT", "lower-continuation")),
    # -- code: a drag that starts inside a JSDoc body
    ("JSDoc body drag: a single ' * ' line after an unprefixed line 0",
     "returns a cached value when one exists,\n     * and otherwise loads it from disk and stores it.",
     "com.microsoft.VSCode",
     ["returns a cached value when one exists, and otherwise loads it from disk and stores it."],
     ("SOFT", "comma-lower")),
    # -- mail: a quoted line that starts with a digit is still quoted
    ("quoted line starting with a commit hash",
     "> The new shortcut is a good idea, and much simpler! Merged in commit\n> 4f2a9c1, with a follow-up in 7d3e2b0.",
     "com.apple.mail",
     ["The new shortcut is a good idea, and much simpler! Merged in commit 4f2a9c1, with a follow-up in 7d3e2b0."],
     ("SOFT", "lower-continuation")),
    # -- terminal: git trailers are records
    ("two 'label:' lines are never a full pair (git trailers)",
     "Signed-off-by: Ann Example <ann@example.com>\nSigned-off-by: Bob Sample <bob@example.org>", "com.apple.Terminal",
     ["Signed-off-by: Ann Example <ann at example.com>.", "Signed-off-by: Bob Sample <bob at example.org>"],
     ("HARD", "unit-region:U")),
]

# (id, raw, source, expected unit lines): behaviour the fixes must not change
GUARDS = [
    ("common-cap: not after a capitalized word (a name wrapped before a sentence starter)",
     "The new build adds an Export button to the toolbar of the Project\nPlan view so the schedule can be shared.",
     None, ["The new build adds an Export button to the toolbar of the Project Plan view so the schedule can be "
            "shared."]),
    ("pair-tail: a product name across the break ('Watch' is no sentence starter)",
     "Turn on the setting for hand washing reminders on your Apple\nWatch is the quickest way to start.", None,
     ["Turn on the setting for hand washing reminders on your Apple Watch is the quickest way to start."]),
    ("common-cap: a mid-sentence acronym",
     "With this change you can set the new options without opening the GitHub\nUI.", None,
     ["With this change you can set the new options without opening the GitHub UI."]),
    ("common-cap: a month after a comma",
     "The office and the warehouse will be closed on Monday,\nMay 27 for the holiday.", None,
     ["The office and the warehouse will be closed on Monday, May 27 for the holiday."]),
    ("common-cap: a name as the label is a speaker, not an item",
     "Do not keep me in suspense any longer, she cried, turning to her sister at last\nElizabeth: is it settled?",
     None,
     ["Do not keep me in suspense any longer, she cried, turning to her sister at last Elizabeth: is it settled?"]),
    ("weak bind: a conjunction still joins", "The check returned false, so\nSkip to step 8 and restart the installer.",
     None, ["The check returned false, so Skip to step 8 and restart the installer."]),
    ("weak bind: a strong binding word still joins",
     "We will meet with the\nBoard of the foundation next week to go over it.", None,
     ["We will meet with the Board of the foundation next week to go over it."]),
    ("reflowed-line: a strong binding word still joins", "The release notes describe the\n" + REFLOWED.lower(), None,
     ["The release notes describe the " + REFLOWED.lower()]),
    ("plainly wrapped: a ragged Notes list keeps its items",
     "call the dentist about moving the appointment\nbook flights for the conference in november\n"
     "follow up with sam about the contract renewal", "com.apple.Notes",
     ["call the dentist about moving the appointment.", "book flights for the conference in november.",
      "follow up with sam about the contract renewal"]),
    ("k0-clause: not before a sentence start",
     "If you are on a Mac\nYou need the command line tools before anything else.", None,
     ["If you are on a Mac.", "You need the command line tools before anything else."]),
    ("k0-comma: an addressee line keeps its break before the message",
     "Acme Corp, Legal Department,\nPlease find the signed contract attached to this message.", None,
     ["Acme Corp, Legal Department.", "Please find the signed contract attached to this message."]),
    ("k0-comma: a list of addressees keeps its break before the message",
     "Mr Smith, Mrs Jones, Dr Brown,\nPlease review the attached minutes before the next meeting.", None,
     ["Mr Smith, Mrs Jones, Dr Brown.", "Please review the attached minutes before the next meeting."]),
    ("k0-comma: a salutation keeps its break",
     "Dear Ms. Rivera,\nThank you for the quick reply and the updated schedule.", None,
     ["Dear Ms. Rivera.", "Thank you for the quick reply and the updated schedule."]),
    ("one-word line 0: a term before a command line", "Synopsis\nreflow [options] [input-file] [output-file]", None,
     ["Synopsis.", "reflow [options] [input-file] [output-file]"]),
    ("JSDoc: a block tag after line 0 is its own unit", "returns the cached value\n     * @param key the cache key",
     "com.microsoft.VSCode", ["returns the cached value.", "@param key the cache key."]),
    ("JSDoc: a block tag that reads as prose is still its own unit",
     "returns the cached value when one exists\n     * @returns the value that was stored for the given key in "
     "the cache", "com.microsoft.VSCode",
     ["returns the cached value when one exists.",
      "@returns the value that was stored for the given key in the cache."]),
    ("quote-digit: a '> 5' comparison list without quoted neighbours",
     "> 5 years of experience with Python\n> 3 references from previous employers", None,
     ["more than 5 years of experience with Python.", "more than 3 references from previous employers"]),
]

# (id, raw, source, expected unit lines, reason)
ACCEPTED = [
    ("lowercase items in a browser (claude.ai / chatgpt.com in Chrome)", AI_ITEMS, "com.google.Chrome",
     AI_ITEMS_UNITS,
     "browsers stay neutral (prior 0): a list of 30-60 character lowercase items is width-identical to a "
     "60-80 column wrap; 3.2% of no-source web selections, the largest residual glue class"),
    ("k0-clause: the cost side - a heading before an imperative that is not a listed starter",
     "If you are on a Mac\nInstall the command line tools before anything else.", None,
     ["If you are on a Mac.", "Install the command line tools before anything else."],
     "UI-label verbs (Install, Save, Start, ...) are deliberately not sentence starters; joining here is "
     "the accepted cost of the k0-clause rule (59 false periods fixed per ~1 glued break on real text)"),
    ("k=0 proper-noun continuation in a PDF",
     "The standoff could last for as long as the United\nStates and its partners each believe they can bear the "
     "costs longer than the other side.", "com.apple.Preview",
     ["The standoff could last for as long as the United States and its partners each believe they can bear the "
      "costs longer than the other side."],
     "a capital after a partial line 0 is a heading + sentence without named-entity knowledge (FH-4 class; "
     "2.6% of real PDF selections)"),
    ("narrow three-column PDF (government register style)",
     "Response: The agency disagrees that catch\nlimits set by this final\nrule are inconsistent with National\n"
     "Standard 6.", "com.apple.Preview",
     ["Response: The agency disagrees that catch limits set by this final rule are inconsistent with National "
      "Standard 6."],
     "36-40 column lines carry too little width evidence; a narrow-next-line rule was rejected (pa reflow FS "
     "+0.3, glued mailing-list separators and man-page lists)"),
    ("PDFKit running head merged into the first line of a page",
     "Proc. Example Conf. 2026, May 3-6, 2026, Springfield, USA Figure 1 shows the input and output of the model. "
     "For one cell of\nthe regional grid (nominally 1 km by 1 km), the\ninput is a 224 by 224 road raster. The "
     "output is a sequence of discrete\nposition tokens that follow the roads in the source\ntrajectories.",
     "com.apple.Preview",
     ["Proc. Example Conf. 2026, May 3-6, 2026, Springfield, USA Figure 1 shows the input and output of the "
      "model. For one cell of the regional grid (nominally 1 km by 1 km), the input is a 224 by 224 road raster. "
      "The output is a sequence of discrete position tokens that follow the roads in the source trajectories."],
     "the edge-peer clip fixed this but glued a figure's example list in the prior-art PDF windows (one break "
     "over the gate's 1 pp tolerance on n=86); low frequency (~100 breaks in 193k real selections)"),
    ("PDF math subscript on its own line fragment",
     "The positive set G+\nm is generated\nunder the correct map image for each region.", "com.apple.Preview",
     ["The positive set G+ m is generated under the correct map image for each region."],
     "PDFKit emits lowered glyphs as separate short lines; 0.6% of PDF selections"),
]


@pytest.mark.parametrize("name,raw,source,expected,tag", FIXED, ids=[c[0] for c in FIXED])
def test_fixed(name, raw, source, expected, tag):
    assert units(raw, source) == expected
    if tag is not None:
        assert tags(raw, source)[0] == tag


@pytest.mark.parametrize("name,raw,source,expected", GUARDS, ids=[c[0] for c in GUARDS])
def test_guard(name, raw, source, expected):
    assert units(raw, source) == expected


# A selection that ends at a line end carries the "\n" (46 of the 70 corpus
# captures): that break leads into nothing and must change nothing.
TRAILING = [c[:4] for c in FIXED] + GUARDS + [
    ("2-line drag from mid-line to a line end",
     "heard her attentively, and then\nsaid that he would call on them tomorrow morning", None,
     ["heard her attentively, and then said that he would call on them tomorrow morning"]),
    ("2-line drag, lowercase tail with no sentence end",
     "Our evaluation shows that the smaller model performs well across\nmost benchmarks we tried", None,
     ["Our evaluation shows that the smaller model performs well across most benchmarks we tried"]),
]


@pytest.mark.parametrize("end", ["\n", "\r\n", "\n\n", " \n", "\u2029"])
@pytest.mark.parametrize("name,raw,source,expected", TRAILING, ids=[c[0] for c in TRAILING])
def test_a_trailing_line_end_changes_nothing(name, raw, source, expected, end):
    assert units(raw + end, source) == expected


@pytest.mark.parametrize("name,raw,source,expected,reason", ACCEPTED, ids=[c[0] for c in ACCEPTED])
def test_accepted(name, raw, source, expected, reason):
    if units(raw, source) != expected:
        pytest.xfail(reason)
    pytest.fail("accepted failure now passes - move it to FIXED: " + name)


def test_ai_chat_apps_are_reflow_sources():
    assert lines.source_prior("com.anthropic.claudefordesktop") == 1
    assert lines.source_prior("com.openai.chat") == 1          # ChatGPT Classic
    assert lines.source_prior("com.openai.codex") == 1         # ChatGPT.app (Chromium, with Codex)


def test_both_telegram_desktop_builds_are_reflow_sources():
    assert lines.source_prior("ru.keepcoder.Telegram") == 1    # Telegram for macOS
    assert lines.source_prior("com.tdesktop.Telegram") == 1    # Telegram Desktop (direct / Homebrew)
    assert lines.source_prior("org.telegram.desktop") == 1     # Telegram Desktop, Mac App Store build
    # browsers stay neutral: they also show plain-text mail and raw files
    assert lines.source_prior("com.google.Chrome") == 0
    assert lines.source_prior("com.apple.Safari") == 0


# Keyboard shortcuts and menu paths, the way AI chat answers and Mac apps
# write them (keys.py). Self-written, in the shape of real selections.
CHAT = "com.anthropic.claudefordesktop"
KEYS = [
    ("chat answer: a shortcut list in code spans",
     "**Shortcuts**\n- `⌥⎋` reads the selection\n- `⌘⇧Y` stops playback\n- `⌘,` opens Settings", CHAT,
     ["Shortcuts.", "Option Escape reads the selection.", "Command Shift Y stops playback.",
      "Command Comma opens Settings."]),
    ("chat answer: a menu path and a lone glyph",
     "To change the hotkey, click the menu bar icon → Hotkey: and press the new shortcut. Hark doesn't treat "
     "either as ⌘.", CHAT,
     ["To change the hotkey, click the menu bar icon, then Hotkey: and press the new shortcut. Hark doesn't "
      "treat either as Command."]),
    ("chat answer: numbered steps with a bold menu path",
     "1. Open **System Settings → Privacy & Security → Accessibility**\n2. Turn on Hark\n"
     "3. Select some text and press ⌥⎋", CHAT,
     ["Open System Settings, then Privacy and Security, then Accessibility.", "Turn on Hark.",
      "Select some text and press Option Escape."]),
    ("chat answer: a shortcut table",
     "| Action | Shortcut |\n|---|---|\n| Read selection | ⌥⎋ |\n| Stop | ⌘. |\n| Settings | ⌘, |", CHAT,
     ["Action, Shortcut.", "Read selection, Option Escape.", "Stop, Command Period.", "Settings, Command Comma."]),
    ("chat answer: before/after numbers",
     "Median time to first audio went from ~2 s → ~0.5 s, and the opener is now 32 chars (was 80 → 32).", CHAT,
     ["Median time to first audio went from about 2 seconds to about 0.5 seconds, and the opener is now 32 chars "
      "(was 80 to 32)."]),
    ("chat answer: chords with named keys",
     "If ⌥⎋ is taken, pick another one in Settings → Hotkey. ⌃⌥Space and ⌘⇧R both work.", CHAT,
     ["If Option Escape is taken, pick another one in Settings, then Hotkey. Control Option Space and "
      "Command Shift R both work."]),
    ("chat answer: arrow keys",
     "Use ↑/↓ to pick a voice and ↩ to confirm.", CHAT,
     ["Use Up Arrow or Down Arrow to pick a voice and Return to confirm."]),
    ("chat answer: a period key in a code span",
     "Show hidden files in Finder with `⌘⇧.`, or take a screenshot with ⌘⇧4.", CHAT,
     ["Show hidden files in Finder with Command Shift Period, or take a screenshot with Command Shift 4."]),
    ("Notes: a menu copied with its shortcuts",
     "Settings…\t⌘,\nHide Hark\t⌘H\nQuit Hark\t⌘Q", "com.apple.Notes",
     ["Settings..., Command Comma.", "Hide Hark, Command H.", "Quit Hark, Command Q."]),
    ("web page: Apple menu path",
     "Open the Apple menu (\uf8ff → System Settings…), then Keyboard → Keyboard Shortcuts → Services.",
     "com.google.Chrome",
     ["Open the Apple menu (Apple, then System Settings...), then Keyboard, then Keyboard Shortcuts, then "
      "Services."]),
]


NUMBERS = [
    ("chat answer: latency before and after",
     "Time to first audio dropped from ~2 s to ~0.5 s (p50 494 ms, p95 <800 ms).", CHAT,
     ["Time to first audio dropped from about 2 seconds to about 0.5 seconds (p50 494 milliseconds, p95 less than "
      "800 milliseconds)."]),
    ("chat answer: a resource list",
     "- Model: 82M params, ~330 MB on disk\n- Peak RSS: 1.2 GB\n- Throughput: ~30 tok/s on an M4", CHAT,
     ["Model: 82M params, about 330 megabytes on disk.", "Peak RSS: 1.2 gigabytes.",
      "Throughput: about 30 tokens per second on an M4."]),
    ("chat answer: chords in code spans",
     "Open the command palette with `Cmd+Shift+P` (`Ctrl+Shift+P` on Windows), then press `Esc`.", CHAT,
     ["Open the command palette with Command Shift P (Control Shift P on Windows), then press Escape."]),
    ("git log: a perf commit subject", "Cut first-audio latency 816 ms -> 494 ms (-40%)", "com.apple.Terminal",
     ["Cut first-audio latency 816 milliseconds to 494 milliseconds (minus 40%)"]),
    ("Notes: a menu copied with word chords", "Settings…\tCmd+,\nHide Hark\tCmd+H\nQuit Hark\tCmd+Q",
     "com.apple.Notes", ["Settings..., Command Comma.", "Hide Hark, Command H.", "Quit Hark, Command Q."]),
    ("web page: audio settings", "Record at 44.1 kHz / 16-bit and keep peaks below -3 dB.", "com.google.Chrome",
     ["Record at 44.1 kilohertz / 16-bit and keep peaks below minus 3 decibels."]),
]


@pytest.mark.parametrize("name,raw,source,expected", NUMBERS, ids=[c[0] for c in NUMBERS])
def test_numbers_units_and_word_chords(name, raw, source, expected):
    assert units(raw, source) == expected
    assert units(raw) == expected                    # no source hint needed


@pytest.mark.parametrize("name,raw,source,expected", KEYS, ids=[c[0] for c in KEYS])
def test_keyboard_symbols(name, raw, source, expected):
    assert units(raw, source) == expected
    assert units(raw) == expected                    # no source hint needed
