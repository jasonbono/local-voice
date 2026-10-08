"""Line-break classification: is each line break a soft wrap or structure?

Selected text reaches harkd with "\\n" for two different things. A soft
wrap comes from PDFs, plain-text email, hard-wrapped .txt / markdown / code
comments and terminals. A structural break comes from Notes, Docs and web
headings, list items, slides, chat lines, addresses and table rows. Kokoro
hears structure only through punctuation, so structure() decides every
break before markup is stripped:

  SOFT  join with " "
  JOIN  join with no space (a line-end hyphen; dehyphen.py decides whether
        the hyphen stays)
  HARD  sentence end (rendered as '.')
  PARA  paragraph

The classifier works in passes:

 pass 0  explicit structure: blank lines and paragraph separators, manual
         line breaks (U+2028 / \\x0b) unless the line plainly continues,
         rules, code, quote-depth changes, headings, section numbers.
 pass 1  local evidence with a *peer* wrap width: W_k is a robust max of
         the widths of the OTHER lines within +-WINDOW (a line cannot vouch
         for its own width: one long Notes paragraph would look "full" to
         a selection-wide W). Each break becomes an anchor (HARD, SOFT,
         JOIN) or stays undecided; width-backed wrap evidence (a full line +
         lowercase continuation, a hyphen, a forward-binding last word) is a
         witness. A prose line wider than any hard wrap (REFLOW_LINE) was
         reflowed by its source, so neither of its breaks is a soft wrap.
 pass 2  regions: runs of lines joined by undecided breaks. A run holding a
         witness is wrapped (its undecided breaks are SOFT). Otherwise it is
         a run of line units (HARD), unless a nearby wrapped neighbourhood,
         a lone full line pair or a selection that starts mid-line says
         otherwise. A next line that opens with a sentence starter ("Your",
         "Check", "Don't", a common-word label) ends the unit before it.

The optional source app (bundle id) breaks ties: in apps that never
hard-wrap (Notes, Pages, Word, chat and AI chat apps) a line with no wrap
witness is a unit, unless the selection is plainly one hard-wrapped column
(pasted text); in PDF viewers a lowercase continuation is a wrap.

Every decision carries a rule tag (classify(..., detail=True)), which the
tests assert.

Linear time: features are O(len(line)), every pass is O(lines * WINDOW),
and more than MAX_CLASSIFIED_LINES lines skip classification entirely.
"""

from __future__ import annotations

import re
from itertools import accumulate

from . import linerender
from .dehyphen import common_word
from .linefeatures import (
    _MINOR,
    _OPENERS,
    _TITLES,
    CONT_WORDS,
    HARD,
    JOIN,
    LS,
    MIN_WRAP_WIDTH,
    NL,
    PARA,
    PS,
    SLACK_FRAC,
    SOFT,
    SOFT_SEP,
    STRONG_MARKERS,
    Line,
    heading_like,
    resolve_markers,
)

# ---------------------------------------------------------------- thresholds
WINDOW = 6              # peer window radius in lines: the wrap width is judged locally
OVERFULL_FRAC = 1.25    # a line wider than 1.25 W + slack was not wrapped at W
OUTLIER = 1.1           # a peer wider than 1.1x its wrapped neighbour is an outlier (URL, equation)
NARROW_WRAP_WIDTH = 20  # 20-39 columns: wrapped only with repeated lexical evidence
LONG_LINE = 30          # a lowercase continuation after a line this long is a wrap (narrow columns)
DENSE_FRAC = 0.5        # greedy wrapping fills >= ~60% of a paragraph's lines; a list ~20-30%
REFLOW_WRAP_WIDTH = 60  # reflow app: full + lowercase is wrap evidence only on wide columns...
REFLOW_WRAP_MAX = 100   # ...up to real hard-wrap widths (a Notes paragraph is 100s of chars)
K0_TAIL_MIN = 30        # a mid-line drag start: line 1 must look like a wrapped line
TAIL_A_MIN = 40         # 2-line selection: a long line + its shorter terminated tail...
WRAP_MAX = 120          # ...no wider than the widest real hard wrap (1-column PDFs: ~115-125)
PAIR_MAX_BREAKS = 2     # a lone full line pair joins in 2-3 line selections only (N-item lists)
REFLOW_LINE = 150       # no hard wrap is wider (1-column PDFs ~125, mail 72-78, man pages 78)

# More lines than this in at most 100k chars (MAX_TEXT_CHARS) means an
# average line under ~17 characters: never wrapped prose (the narrowest real
# columns are 25-30). Such input skips classification so the per-line
# feature pass stays inside the ~100 ms budget.
MAX_CLASSIFIED_LINES = 6_000

# ---------------------------------------------------------------- separators
_SEP_SPLIT = re.compile(r"(\r\n|[\r\n\x0b\x0c\x1c-\x1e\x85\u2028\u2029])")
_SEP_KIND = {"\r\n": NL, "\r": NL, "\n": NL, "\x85": NL, "\x0b": LS, "\u2028": LS,
             "\x0c": PS, "\x1c": PS, "\x1d": PS, "\x1e": PS, "\u2029": PS}
# Two or more separators with only spaces/tabs between them: a blank line,
# i.e. a paragraph break whatever the separator kinds. Collapsing the run up
# front keeps 100k-newline inputs from costing 100k Line objects.
_BLANK_RUN = re.compile(r"(?:\r\n|[\r\n\x0b\x0c\x1c-\x1e\x85\u2028\u2029])"
                        r"(?:[ \t]*+(?:\r\n|[\r\n\x0b\x0c\x1c-\x1e\x85\u2028\u2029]))+")


def split_lines(text: str) -> tuple[list[str], list[int]]:
    """Lines and the separator kind (NL / LS / PS) between each pair."""
    text = _BLANK_RUN.sub("\n\n", text.replace("\r\n", "\n"))
    parts = _SEP_SPLIT.split(text)
    return parts[0::2], [_SEP_KIND[s] for s in parts[1::2]]


# ---------------------------------------------------------------- source prior
# Apps whose text model cannot hard-wrap: a "\n" there is always structural.
REFLOW_APPS = frozenset((
    "com.apple.Notes", "com.apple.iWork.Pages", "com.apple.iWork.Keynote", "com.apple.iWork.Numbers",
    "com.microsoft.Word", "com.microsoft.Excel", "com.microsoft.Powerpoint",
    "com.tinyspeck.slackmacgap", "com.apple.MobileSMS", "com.hnc.Discord", "notion.id",
    "md.obsidian",  # live preview reflows; source mode is markdown
    # chat apps: one message or line per "\n"
    "net.whatsapp.WhatsApp", "desktop.WhatsApp", "com.microsoft.teams2", "com.microsoft.teams",
    # Telegram for macOS; Telegram Desktop (direct download / Homebrew, and its
    # Mac App Store build)
    "ru.keepcoder.Telegram", "com.tdesktop.Telegram", "org.telegram.desktop",
    "org.whispersystems.signal-desktop",
    "com.facebook.archon", "com.facebook.archon.developerID",
    # AI chat apps: rendered markdown, every "\n" ends a block (heading, item,
    # paragraph). Hard-wrapped text pasted into them is the accepted cost; see
    # _plainly_wrapped(). ChatGPT.app (Chromium, with Codex panes) reports
    # com.openai.codex; com.openai.chat is the older native app.
    "com.anthropic.claudefordesktop", "com.openai.codex", "com.openai.chat",
))
# PDF viewers: their selections are hard-wrapped by construction. Everything
# else stays neutral on purpose: browsers show plain-text mail, raw files and
# PDFs; TextEdit opens hard-wrapped .txt; terminals show man pages (wrapped)
# but also tracebacks, logs and code (line-structured).
WRAP_APPS = frozenset((
    "com.apple.Preview", "com.adobe.Reader", "com.adobe.Acrobat.Pro", "com.adobe.Acrobat",
    "net.sourceforge.skim-app.skim", "com.readdle.PDFExpert-Mac",
))


def source_prior(source: str | None) -> int:
    """+1: line-per-unit source; -1: hard-wrapped source; 0: unknown."""
    if not source:
        return 0
    if source in REFLOW_APPS:
        return 1
    if source in WRAP_APPS:
        return -1
    return 0


# ---------------------------------------------------------------- helpers
# Words that cannot stand alone as a one-word line 0 ("She\nnever forgot").
_K0_WORDS = CONT_WORDS | frozenset("""
i you he she it we they there here then now also however thus still yet once please
""".split())


def _k0_frag(a: Line, b: Line | None = None, cont: bool = False) -> bool:
    """Line 0 could be the tail of a sentence's first line (not a term or heading).

    `cont`: the sentence visibly goes on after line 1 (line 1 ends it, or
    wraps on into a lowercase line).
    """
    c = a.content
    if " " not in c:
        # "Synopsis", "lang", "header-html": a term, not a fragment, unless
        # it is a word that cannot stand alone ("She\nnever forgot"), or the
        # drag started on the last word of a line and the sentence visibly
        # goes on: "Discussions\nabout translations happen on the list.",
        # "According\nto this study". ("Requirements\nmacOS 14 ...\n
        # Accessibility ..." is a titled list: that sentence does not go on.)
        if c.lower() in _K0_WORDS:
            return True
        if not cont or b is None:
            return False
        return _k0_word(a, b) or (b.fwc and c.isalpha() and c[:1].isupper() and not c.isupper())
    return True


# a line that reads as code, a command or options, not prose
_PROSE_B = re.compile(r"[\[\]<>{}|=_$#`\\]|--|\s-\w|^\S*[./]\S")


def _k0_word(a: Line, b: Line) -> bool:
    """A one-word Capitalized line 0 before a lowercase line that reads as
    prose: the drag started on the last word of a line. Terms and headings
    before lowercase text are followed by commands, options or code
    ("Synopsis\npandoc [options]", "Usage\nfoo -h"), or are ALL CAPS."""
    c = a.content
    if " " in c or not c.isalpha() or not c[:1].isupper() or c.isupper() or len(c) < 2:
        return False
    bs = b.content
    return b.low and len(bs.split()) >= 4 and not _PROSE_B.search(bs[:40])


# Greetings and closings end in a comma before a capitalized line that does
# not continue them ("Dear Ms. Patel,\nThank you", "Thanks,\nSam").
_SALUTE = frozenset("""
dear hi hello hey greetings thanks thank regards best cheers sincerely yours love dearest kind warm
warmest warmly respectfully cordially good morning afternoon evening all everyone team folks
""".split())


def _k0_comma_start(a: Line, b: Line) -> bool:
    """Line 0 ending in a comma reads as the start of a sentence cut by the
    line end ("To work out the total cost,", "In 2023,"), not a greeting,
    closing or addressee line."""
    ws = a.content.split()
    if not ws or ws[0][:1].isdigit():
        return False
    w0 = ws[0].strip(_OPENERS + ",").lower()
    if w0 in _SALUTE or any(w.strip(",.").lower() in ("dear", "dearest") for w in ws):
        return False              # ("My dear Sister,")
    if len(ws) >= 3 and all(w[:1].isupper() or w[:1].isdigit() for w in ws) and _sentence_start(b):
        # an addressee line before the message ("Acme Corp, Legal Department,\n
        # Please find..."); a list of names that goes on is one sentence ("Ana
        # Ruiz, Ben Okafor, Cara Lindqvist,\nDavid Moss and Eve Park wrote"),
        # and the comma keeps its pause if it is an address after all
        return False
    return len(ws) >= 2 or w0 in _K0_WORDS


_SUBORD = frozenset("if when whenever although though because since unless while whereas whether once".split())
_PRON = frozenset("i we you he she it they".split())


def _k0_clause_start(a: Line, b: Line) -> bool:
    """Line 0 is the start of a sentence cut by the line end before a
    capitalized word: it opens with a subordinator or a subject pronoun
    ("If Disk\nUtility is open", "We can then apply\nBayes' rule to").
    Title Case lines are headings."""
    ws = a.content.split()
    if len(ws) < 2 or a.term or a.softterm or a.comma or a.kind or a.width > WRAP_MAX:
        return False
    c = a.content
    # line 0 ends in a word (not "she said,--", a caption "... ]", a list
    # entry "... 422"), holds no sentence end (a reflowed paragraph), and b
    # opens no quotation
    if not c[-1:].isalpha() or ". " in c or b.content[:1] in _OPENERS:
        return False
    w0 = ws[0].strip(_OPENERS).lower()
    if w0 in _SUBORD:
        return True               # (even "If Disk" looks Title Case)
    if a.title:
        return False
    # (an internal comma is no evidence: "HTML, Slidy, EPUB" is a term line)
    return w0 in _PRON


def _sect_cont(a: Line, b: Line) -> bool:
    """b continues numbered heading a ("2.1 Coordinate-based Trajectory
    Prediction\nModels"): a short unterminated Title Case / ALL CAPS
    remainder, no longer than a, with no marker or number of its own."""
    if b.kind or b.sect or b.blank or b.drop or b.code or b.cells or b.term or b.softterm or b.comma:
        return False
    ws = b.content.split()
    if not 1 <= len(ws) <= 6 or b.width > a.width:
        return False
    if ws[-1].lower() in _MINOR or ws[-1].lower() in CONT_WORDS:
        return False              # ("4.1 The event E" + "For ...": the body's first word, cut by the drag)
    return all(w[:1].isupper() or w[:1].isdigit() or w.lower() in _MINOR for w in ws) and ws[0][:1].isupper()


# A line that starts a sentence or list item: a capitalized closed-class word
# (pronoun, determiner, conjunction, auxiliary, discourse word, common
# imperative) followed by a lowercase word ("Your component does...", "Don't
# use sudo", "Check whether..."), or a common-word label ("Departure: we
# leave at 2"). Never a proper noun, a reference label, "I" or a code
# constant ("Morgan / Stanley", "GitHub / UI", "May 27", "Section 3",
# "None"). Hard-wrapped prose rarely starts a line with one after an
# unterminated line unless a sentence really starts there (comments and man
# pages drop the period); reflowed text (chat answers, Notes, Docs, web
# lists) starts every item with one. UI labels and product words are left
# out ("Save", "Install", "Start", "Watch", "Play", "Search").
_SENT_START = frozenset("""
the a an this that these those it its it's you your you're you'll you'd you've we we're we'll we've
our they they're they'll their he she his her there there's here here's my some any each every both
either neither no many most much more few several such another other others
if when whenever while whether what what's why how where which who whose but and or so then also
however therefore instead otherwise still yet just only even once now later finally first second
third next last overall again often usually sometimes always never maybe perhaps because since
although though unless until after before during for in on at by with without from as about into
over under between within unlike like
do does did don't doesn't didn't is isn't are aren't was wasn't were be been have has had can can't
could couldn't should shouldn't would wouldn't won't might must let let's want will
yes ok okay thanks thank please sure great good hi hello hey well oh note tip sorry anyway
meanwhile alternatively additionally plus basically honestly actually unfortunately fortunately
ideally typically generally currently
use add keep take get run check try put see click choose pick create avoid consider remember read
write call send ask tell give find look turn move remove change follow wait bring grab review test
build plan make carry reinstall point activate adjust allow assign attach borrow buy clean combine
compare confirm contact convert cook cut define describe drink eat enjoy ensure estimate explain
fill fix focus freeze heat hike identify ignore imagine include limit listen measure mention mix
order pack place prepare prioritize protect pull push reach reduce refer register rely rename
repeat replace request reserve restart rinse rotate schedule separate serve skip sleep sort specify
stay stir stretch swap switch talk think track travel treat trust verify visit walk wash wrap drive
fly email text remind rewrite rerun retry resize revert reboot uninstall disable enable configure
deploy merge rebase debug expect aim stick drop leave double-check notice beat
""".split())
# "Departure: we wrap up by 2", "Hands-on: create a user", "Note: the cache..."
_LABEL_START = re.compile(r"[A-Z][a-z'-]*+(?: [a-z'-]++){0,2}:(?: |\Z)")
# A weak binding word that is a conjunction still joins ("...is false, so\nSkip to step 8").
_CONJ = frozenset("but so yet because although though if when while that which who whom whose whether "
                  "where whereas since unless until as than".split())


def _last_word(x: Line) -> str:
    return x.content.rsplit(None, 1)[-1] if x.content else ""


def _sentence_start(x: Line) -> bool:
    """x starts with a sentence starter or a common-word label (see _SENT_START)."""
    c = x.content
    if not c[:1].isupper() or c[:2] == "I " or c[:2] == "I'":
        return False
    sp = c.find(" ")
    if sp <= 0:
        return False
    if ":" in c[:40] and _LABEL_START.match(c):
        # a common word as the label, never a name ("...cried\nElizabeth:
        # 'perhaps'", "...before\nMonday: as soon as", "Miss Bingley:")
        w = c[:c.find(":")].split(None, 1)[0]
        return common_word(w) and w not in _TITLES
    t = c[:sp]
    exclaim = t[-1] in "!?"
    t = t.rstrip(",;:.!?")
    if not t or t[1:] != t[1:].lower():
        return False
    n = c[sp + 1:sp + 4].lstrip(_OPENERS)[:1]
    return (n.islower() or exclaim) and t.lower() in _SENT_START


def _peer_widths(lines: list[Line]) -> list[int]:
    """W_k: the wrap width line k is judged against, from its neighbours only.

    W_k = max width of the OTHER content lines within +-WINDOW. A peer that
    is an outlier (wider than OUTLIER x the wrapped-looking line on its far
    side: a URL, an equation, a reflowed paragraph inside wrapped text) is
    clipped to that line first. "Far side" = away from k, so the line being
    judged never caps its own evidence (a 2-line selection keeps the raw
    width of its other line). All comprehension passes: O(n * WINDOW).
    """
    n = len(lines)
    if n == 0:
        return []
    R = WINDOW            # == 6: the doubling below builds max-of-6 windows
    lim = MIN_WRAP_WIDTH
    w = [0 if (x.blank or x.drop or x.code or x.cells) else x.width for x in lines]
    # peers left of k are clipped against THEIR left neighbour, peers right
    # of k against their right neighbour
    cl = [x if (y < lim or x <= OUTLIER * y) else int(OUTLIER * y) for x, y in zip(w, [0] + w)]
    cr = [x if (y < lim or x <= OUTLIER * y) else int(OUTLIER * y) for x, y in zip(w, w[1:] + [0])]
    z = [0] * (R + 1)

    def max6(c):          # m6[i] = max(cp[i .. i+5]) with cp = z + c + z + z
        cp = z + c + z + z
        m2 = [a if a > b else b for a, b in zip(cp, cp[1:])]
        m4 = [a if a > b else b for a, b in zip(m2, m2[2:])]
        return [a if a > b else b for a, b in zip(m4, m2[4:])]

    ml, mr = max6(cl), max6(cr)
    # left window c[k-6 .. k-1] = cp[k+1 .. k+6] = m6[k+1];
    # right window c[k+1 .. k+6] = cp[k+8 .. k+13] = m6[k+8]
    return [a if a > b else b for a, b in zip(ml[1:n + 1], mr[R + 2:R + 2 + n])]


def _label(x: Line) -> str:
    """'day' for 'day 1: ...', 'todo' for 'todo: ...'; '' if the line has no label."""
    c = x.content
    i = c.find(":", 0, 16)
    return c[:i].split(None, 1)[0].lower() if i > 0 else ""


def _list_pair(a: Line, x: Line, y: Line) -> bool:
    """x, y (after paragraph line a) look like two items of one list: both much
    shorter than a, or both "label: value" lines, or sharing their first word."""
    if 2 * max(x.width, y.width) <= a.width:
        return True
    lx, ly = _label(x), _label(y)
    if lx and ly:
        return True
    fx, fy = x.content.split(None, 1), y.content.split(None, 1)
    return bool(fx and fy) and fx[0].lower() == fy[0].lower() and len(fx[0]) >= 2


def _plainly_wrapped(lines: list[Line]) -> bool:
    """3+ lines that are plainly one hard-wrapped column, even in an app that
    never wraps (text pasted into Notes, Slack or an AI chat app): every
    interior line within 15% of the widest (40-100 characters; the first may
    be a drag's partial line), nothing marked, every unterminated break
    continues (lowercase or symbol start, binding word, comma, hyphen, open
    bracket) and half of them carry lexical evidence. Notes lists and chat
    lines are ragged, start with capitals or carry no lexical continuation.
    At most 400 lines are looked at."""
    xs = [x for x in lines if not x.blank]
    if len(xs) < 3 or len(xs) > 400 or any(x.kind or x.cells or x.code or x.drop for x in xs):
        return False
    w = max(x.width for x in xs[:-1])
    if not 40 <= w <= 100 or xs[-1].width > w:
        return False
    if any(x.width < 0.85 * w for x in xs[1:-1]):
        return False
    lex = run = 0
    for a, b in zip(xs, xs[1:]):
        if a.term or a.softterm:
            continue
        if not (b.low or b.other or a.bind or a.hyph or a.open or a.comma):
            return False          # an unterminated line before a plain capital: a list or heading
        lex += 1 if (a.bind or a.hyph or a.open or (a.comma and b.low) or b.fwc) else 0
        run += 1
    return run >= 2 and 2 * lex >= run


def _requote(lines: list[Line]) -> None:
    """A "> 5"-style line next to a real quote line is a quoted line that
    starts with a digit ("> 92cd5ba, fixed in", "> 28.1 percent"), not a
    comparison ("> 5 years\n> 3 references" keeps its reading). In place."""
    m = len(lines)
    fix = [i for i in range(m) if lines[i].gtq and ((i > 0 and lines[i - 1].q and not lines[i - 1].gtq)
                                                    or (i + 1 < m and lines[i + 1].q and not lines[i + 1].gtq))]
    for i in fix:
        lines[i] = Line(lines[i].raw, quote_digit=True)


# ---------------------------------------------------------------- classifier
def classify(lines: list[Line], seps: list[int], prior: int = 0, detail: bool = False):
    """One decision per break (len(lines) - 1): SOFT / JOIN / HARD / PARA.

    With detail=True, also returns the rule tag behind each decision.
    """
    m = len(lines)
    nb = max(0, m - 1)
    dec: list[int | None] = [None] * nb
    why = [""] * nb
    if m > 1:
        _requote(lines)
        if lines[0].content in _TITLES and lines[0].kind is None:
            # A title alone on its line binds nothing ("Settings\nGeneral\n
            # Account"), except on line 0, where a drag can start on the last
            # word of a line, before the name ("Miss\nBennet was in the room")
            lines[0].bind = 2
    nnum, ndash = resolve_markers(lines)

    # ---- pass 0: explicit structure
    for k in range(nb):
        a, b = lines[k], lines[k + 1]
        if seps[k] == SOFT_SEP:
            if a.hyph or a.softhy:
                # a word hyphenated across the page break ("recov-\n12\nery"):
                # join it so the lexicon can drop the typesetting hyphen
                dec[k], why[k] = JOIN, "page-number-hyphen"
            else:
                dec[k], why[k] = SOFT, "page-number"
        elif (a.kind == "tsep" or b.kind == "tsep") and seps[k] != PS:
            dec[k], why[k] = HARD, "table-separator"
        elif seps[k] == PS or a.blank or b.blank or a.drop or b.drop:
            dec[k], why[k] = PARA, "explicit-para"
        elif a.q != b.q and not (k == 0 and a.q == 0 and not ((a.term and not a.abbr) or a.softterm or a.kind)):
            # (a drag that starts mid-line never includes that line's "> ":
            # an unquoted line 0 before quoted lines is the same paragraph)
            dec[k], why[k] = PARA, "quote-depth"
        elif a.code or b.code:
            dec[k], why[k] = HARD, "code"
        elif seps[k] == LS:
            # A manual line break (Shift-Return, <br>) is structural unless
            # the line plainly continues: "...the State of\x0bOn-Device Speech",
            # "Private by design,\u2028fast by default" (Keynote/Pages titles).
            if (a.hyph or a.softhy) and not a.term:
                dec[k], why[k] = JOIN, "line-separator-hyphen"
            elif not a.term and not b.kind and (a.bind == 2 or a.open or (a.comma and b.low) or b.fwc):
                dec[k], why[k] = SOFT, "line-separator-continues"
            else:
                dec[k], why[k] = HARD, "line-separator"
        elif a.kind == "head" or a.heading:
            dec[k], why[k] = HARD, "heading"
        elif a.sect:
            if _sect_cont(a, b):
                # two-column papers wrap long numbered headings ("2.1 Coordinate-
                # based Trajectory Prediction\nModels"): the heading ends after
                # its continuation line
                dec[k], why[k] = SOFT, "section-wrap"
                b.heading = True
            else:
                dec[k], why[k] = HARD, "section-number"
            a.heading = True
        elif b.sect and not (a.bind or a.open or a.hyph or a.comma):
            dec[k], why[k] = HARD, "before-section-number"

    if prior > 0 and nb >= 2 and _plainly_wrapped(lines):
        prior = 0         # hard-wrapped text pasted into Notes / Slack / an AI chat app

    # ---- pass 1a: local wrap width and fullness. Only breaks whose peer
    # width can carry evidence (W >= 20) are examined: on a 100k selection
    # there are at most ~5k such lines, whatever the line count.
    W = _peer_widths(lines)
    full = [False] * nb
    short = [False] * nb
    ev = [False] * nb
    dense = [False] * nb
    cand = [k for k in range(nb) if W[k] >= NARROW_WRAP_WIDTH]
    nflag = [0] * nb          # narrow-width wrap candidates (20 <= W < 40)
    eflag = [0] * nb          # measurable, non-structural breaks
    fflag = [0] * nb          # ... of which full
    for k in cand:
        a, b = lines[k], lines[k + 1]
        w = W[k]
        slack = max(1, round(SLACK_FRAC * w))
        if a.width > OVERFULL_FRAC * w + slack:
            continue
        bs = b.content if b.kind == "gutter" else b.s     # comment text, not the "#" / "//" gutter
        # the fit test (Apache James UnwrapText, with slack): would b's first
        # word have fitted on line a?
        f = a.width + 1 + (len(bs.split(None, 1)[0]) if bs else 0) > w - slack
        if k == 0 and not f and (b.low or b.other):
            # A selection usually starts mid-line (a drag from a sentence
            # start): line 0's width is then only a lower bound, so "ended
            # early" is no evidence when the next line continues in
            # lowercase. Without this, 47% of mid-line starts in wrapped text
            # got a period after the first line.
            continue
        full[k] = f
        short[k] = not f
        structural = b.kind in STRONG_MARKERS or b.cells or a.cells or b.record
        if dec[k] is None and not structural:
            eflag[k] = 1
            fflag[k] = 1 if f else 0
        if w >= MIN_WRAP_WIDTH:
            ev[k] = True
        elif f and dec[k] is None and not structural and (
                a.bind or a.hyph or a.softhy or a.comma or a.open):
            # narrow columns need LEXICAL continuation evidence: a list of
            # similar-length lowercase items looks "full" at W ~ 30 too
            nflag[k] = 1
    if cand:
        # density of full lines among measurable breaks: greedy wrapping makes
        # every line of a paragraph but the last one full, so a wrapped region
        # is >= ~60% full; a list of varied items is ~20-30%.
        epre = [0, *accumulate(eflag)]
        fpre = [0, *accumulate(fflag)]
        npre = [0, *accumulate(nflag)]
        for k in cand:
            lo, hi = max(0, k - WINDOW), min(nb, k + WINDOW + 1)
            e_n = epre[hi] - epre[lo]
            dense[k] = e_n > 0 and (fpre[hi] - fpre[lo]) >= DENSE_FRAC * e_n
            if not ev[k] and (full[k] or short[k]):
                # 20 <= W < 40: a narrow column only counts as wrapped when
                # >= 2 nearby breaks are full lines with lexical continuation
                if npre[hi] - npre[lo] >= 2 and dense[k]:
                    ev[k] = True
                else:
                    full[k] = short[k] = False

    # Lexical continuation evidence per break. In a reflow app a wrap witness
    # needs some within +-WINDOW: a lowercase Notes list rarely has any,
    # pasted prose has plenty.
    if prior > 0 and nb:
        lpre = [0]
        for k in range(nb):
            a, b = lines[k], lines[k + 1]
            lpre.append(lpre[-1] + (1 if (a.bind or a.comma or a.hyph or a.open or b.fwc) else 0))
    reflow_ok = (lambda k: True) if prior <= 0 else (
        lambda k: REFLOW_WRAP_WIDTH <= W[k] <= REFLOW_WRAP_MAX
        and lpre[min(nb, k + WINDOW + 1)] - lpre[max(0, k - WINDOW)] > 0)

    # A prose line (12+ spaces) wider than any hard wrap was reflowed by its
    # source (a web or Notes paragraph, an unwrapped .md line): neither break
    # around it is a soft wrap. (The outlier clip in _peer_widths would
    # otherwise let a 400-character paragraph vouch for the "fullness" of the
    # list items next to it.)
    rl = [x.width > REFLOW_LINE and not (x.code or x.cells or x.blank) and x.s.count(" ") >= 12
          for x in lines]

    # ---- pass 1b: anchors. witness[k]: 2 = width-backed wrap evidence,
    # 1 = lexical only (soft itself, never propagates to other breaks).
    # An undecided break gets a class for pass 2: T (a terminated), UC
    # (comma), UL (lowercase/digit start), U (anything else).
    cls: list[str] = [""] * nb
    witness = [0] * nb
    for k in range(nb):
        if dec[k] is not None:
            continue
        a, b = lines[k], lines[k + 1]
        f, sh, e = full[k], short[k], ev[k]
        d = None
        c = "U"
        r = ""
        wt = 0
        bk = b.kind
        if bk is not None or b.cells or a.cells or b.record or b.prompt or a.mdbreak or a.colsp:
            # strong markers, records, tables, markdown hard breaks
            if bk in STRONG_MARKERS or b.cells or a.cells:
                d, r = HARD, ("table" if (b.cells or a.cells) else "marker")
            elif (b.record or b.prompt) and not (a.bind or a.open or a.hyph or a.comma):
                # (a SHA after a binding word continues the sentence:
                # "...removed back in\n74fb058c7ed6 so these are")
                d, r = HARD, "record"
            elif a.bind or a.abbr == 1 or a.open or a.hyph or (bk == "edash" and b.low):
                pass      # weak markers yield to continuation evidence ("is\n14. The")
            elif bk in ("num", "tabnum") and (b.num == 1 or nnum >= 2 or a.term or a.softterm or sh or not e):
                # CommonMark 5.2: only a list starting at 1 may interrupt a paragraph
                d, r = HARD, "marker-num"
            elif bk == "alpha":
                d, r = HARD, "marker-alpha"
            elif bk == "dashnum" and (ndash >= 2 or a.term or sh or not e):
                d, r = HARD, "marker-dash"
            elif bk == "edash" and not f:
                d, r = HARD, "marker-edash"
            elif a.mdbreak and not (a.hyph or a.softhy):
                # (spaces after a line-end hyphen are no markdown break: "infor\xad  \n")
                d, r = HARD, "md-hardbreak"
            elif a.colsp and b.colsp:
                d, r = HARD, "columnar"
        hanging = False
        if d is None and (a.indent or b.indent):
            # a hanging indent continues a list or definition item; a deeper
            # indent after aligned lines starts a paragraph or a record
            ai, bi = a.indent, b.indent
            hanging = bi > ai and (bi == a.text_col or (a.colsp and bi >= a.text_col))
            if not hanging and not bk and bi > ai + 1 and not a.kind and k > 0 \
                    and dec[k - 1] is None and lines[k - 1].indent == ai:
                d, r = HARD, "indent"
            elif bi + 1 < ai and not bk and a.kind is None and k > 0 and not hanging \
                    and lines[k - 1].indent == ai and lines[k - 1].text_col != ai:
                d, r = HARD, "outdent"
        if d is None and (rl[k] or rl[k + 1]) and a.q == b.q and not (
                a.hyph or a.softhy or a.bind == 2 or a.open or a.abbr or (a.comma and b.low)):
            # (strong lexical continuation still wins: a commit message whose
            # author wrapped the first lines but not the rest)
            d, r = HARD, "reflowed-line"
        if d is None:
            blow = b.low
            bcont = blow or b.other
            # continuation evidence on the previous line
            if (a.hyph or a.softhy) and (blow or b.up or b.s[:1].isdigit()):
                # "infor-|mation", "well-|known", "KOMA-|Script", "COVID-|19": a
                # letter + "-" at a line end is a wrap; the lexicon decides the hyphen
                d, r, wt = JOIN, "hyphen", 2
            elif a.softhy:
                d, r, wt = JOIN, "soft-hyphen", 2
            elif a.open and not a.term:
                d, r, wt = SOFT, "open-bracket", (2 if f else 1)
            elif a.abbr == 1 or (a.abbr == 2 and (blow or b.s[:1].isdigit())):
                d, r, wt = SOFT, "abbreviation", 1
            elif a.bind and (not sh or (k == 0 and prior <= 0)) and (prior <= 0 or (blow and a.bind == 2)) \
                    and not (a.bind == 1 and b.up and _sentence_start(b) and _last_word(a).lower() not in _CONJ):
                # (a weak binding word before a sentence start ends a heading:
                # "A few things to watch out for\nDon't use sudo"; strong binds -
                # articles, "of", "and", "to" - and conjunctions still join:
                # "...is false, so\nSkip to step 8")
                # (at k == 0 "short" may only mean the selection started
                # mid-line; a forward-binding last word is evidence either way,
                # except in a reflow app, where line 0 is a paragraph tail)
                # (in a reflow app it decides only its own break: a Notes
                # paragraph ending in "is" must not unwrap the ones around it)
                d, r, wt = SOFT, "binds-forward", (2 if (f and bcont and prior <= 0) else 1)
            elif a.bind and blow and (prior <= 0 or a.bind == 2):
                # (in a chat, "...on the way over\nsure" ends a message)
                d, r, wt = SOFT, "binds-forward-short", 1
            elif a.bind == 2 and not bk and prior <= 0 and not b.title:
                # an article, possessive, "of", "and", "between" or a title
                # cannot end a unit: "...between\nJanuary 2023", "...to the\n
                # United States" (but not "...the Paris\nPeace Conference")
                d, r, wt = SOFT, "binds-forward-strong", 1
            elif (a.numrow or a.title) and b.numrow and not a.term:
                # "2023 4.2 12%\n2024 5.1 21%": numeric table rows (PDFKit gives
                # single-spaced cells), or their Title Case header
                d, r = HARD, "numeric-rows"
            elif a.title and k > 0 and lines[k - 1].term and b.up and not a.kind:
                # a Title Case line between a sentence end and a capital is a
                # heading even when it fills a narrow column ("...we tried.\n
                # Limitations of the Current Evaluation Setup\nOur evaluation")
                d, r = HARD, "title-case"
                # (never over a never-final abbreviation: "...appointment with
                # Dr.\nMaria Lopez Garcia\nShe asked" keeps "Dr. Maria")
                if dec[k - 1] in (None, SOFT) and lines[k - 1].term and lines[k - 1].abbr != 1:
                    dec[k - 1], why[k - 1], witness[k - 1] = HARD, "before-title-case", 0
            elif a.comma and (blow or (b.s[:1].isdigit() and not bk)):
                # ("August 15,\n1914", "allow 10pt,\n11pt")
                d, r, wt = SOFT, "comma-lower", (2 if f else 1)
            elif a.softterm and blow and not sh and prior <= 0:
                # "attention was awakened:\nshe longed", "tell us;\nmake haste":
                # the ':' / ';' stays and carries the fall
                d, r, wt = SOFT, "softterm-lower", 1
            elif bk == "edash" and blow and not a.term:
                d, r, wt = SOFT, "dash-continuation", 1
            elif k == 0 and prior <= 0 and b.up and not bk and b.width >= K0_TAIL_MIN \
                    and _k0_clause_start(a, b) and not _sentence_start(b):
                # a drag that starts at a subordinate clause or a subject and
                # wraps before a capitalized word that does not start a sentence:
                # "If Disk\nUtility is open, ...", "We can then apply\nBayes' rule"
                d, r, wt = SOFT, "k0-clause-capital", 1
            elif k == 0 and prior <= 0 and a.comma and b.up and not bk and not a.kind \
                    and b.width >= K0_TAIL_MIN and _k0_comma_start(a, b):
                # a drag that starts at a sentence start and wraps after a comma:
                # "To work out the total cost,\nFinance multiplies ..." (the comma
                # keeps its pause either way; a period there is the costly error)
                d, r, wt = SOFT, "k0-comma-capital", 1
            elif hanging and (bcont or not (sh or bk)):
                # a hanging indent under an item continues it whatever the
                # next word's case ("...in the generated\n  RuboCop RBI rather")
                d, r, wt = SOFT, "hanging", (2 if bcont else 1)
            elif a.term or a.softterm:
                if sh:
                    d, r = HARD, "terminal-short"
                else:
                    c = "T"
            elif sh:
                d, r = HARD, "short-line"
            elif a.comma:
                c = "UC"
            elif f and bcont and dense[k] and reflow_ok(k):
                d, r, wt = SOFT, "full-lower", 2
            elif hanging:
                c = "U"
            elif bcont and (not e or not dense[k] or prior > 0):
                # (in a reflow app a full line + lowercase start is not enough
                # on its own: lowercase list items are common there)
                c = "UL"
        if d is None:
            cls[k] = c
        else:
            dec[k], why[k] = d, r
            witness[k] = wt

    def unit_line(i: int) -> bool:
        x = lines[i]
        return not (x.term or x.softterm or x.comma or x.bind or x.blank or x.drop)

    # A full line + lowercase start is no wrap witness when the next two
    # lines are short list-like units: "...after the final database lock\n
    # day 1: RR 9 (95% CL)\nday 30: ..." is a paragraph followed by label
    # lines, and two long Notes paragraphs must not vouch for each other's
    # width. A single unit line after it is the common wrapped-paragraph end
    # before code or a heading ("...slide show, simply\ntype\n<code>").
    for k in range(nb - 1):
        if witness[k] == 2 and why[k] == "full-lower" and dec[k + 1] in (HARD, PARA) \
                and unit_line(k + 1) and not full[k + 1] and unit_line(k + 2) and not lines[k + 2].kind \
                and _list_pair(lines[k], lines[k + 1], lines[k + 2]):
            dec[k], why[k], witness[k], cls[k] = None, "", 0, "UL"
    # undecided capital-start breaks: two of them in a 3-line selection is a list
    ncap = sum(1 for k in range(nb) if dec[k] is None and cls[k] in ("U", "UC")) if nb <= PAIR_MAX_BREAKS else 99

    # ---- pass 2: regions = runs of lines joined by non-HARD/PARA breaks.
    # A run holding width-backed wrap evidence is a WRAPPED region: its
    # undecided breaks join. Otherwise it is a LINE-UNIT region, unless the
    # neighbourhood is wrapped and the run is not sandwiched between
    # unterminated unit lines (a 2-line paragraph inside wrapped text).
    wpre = [0] * (nb + 1)
    for k in range(nb):
        wpre[k + 1] = wpre[k] + (1 if witness[k] == 2 else 0)

    pairs: list[int] = []
    k = 0
    while k < nb:
        if dec[k] in (HARD, PARA):
            k += 1
            continue
        j = k
        wit = False
        while j < nb and dec[j] not in (HARD, PARA):
            wit = wit or witness[j] == 2
            j += 1
        # the run covers lines k..j
        listy = (k > 0 and dec[k - 1] == HARD and unit_line(k - 1)
                 and j < nb and dec[j] == HARD and unit_line(j + 1) and not full[j])
        # right to left: a lowercase continuation looks at how the NEXT
        # break was resolved ("b is a complete unit line")
        for t in range(j - 1, k - 1, -1):
            if dec[t] is not None:
                continue
            c = cls[t]
            if wit:
                dec[t], why[t] = SOFT, "wrapped-region:" + c
                continue
            if c == "U" and prior <= 0 and _sentence_start(lines[t + 1]) \
                    and not (_last_word(lines[t])[:1].isupper() and " " in lines[t].content):
                # no width witness in the run and the next line starts a
                # sentence: a list item, heading or unpunctuated sentence end,
                # not a 2-line wrap (pair-tail, the full-pair rule and the
                # wrapped neighbourhood glued 2-3 item lists). Not after a
                # capitalized word: "...toolbar of the Project\nPlan view so"
                # wraps inside a name.
                dec[t], why[t] = HARD, "common-cap"
                continue
            # width-backed witnesses within +-WINDOW of this break
            hood = wpre[min(nb, t + WINDOW + 1)] - wpre[max(0, t - WINDOW)]
            if prior > 0:
                dec[t], why[t] = HARD, "unit-region:" + c + ":prior"
                continue
            a, b = lines[t], lines[t + 1]
            # b is itself a complete unit line (unterminated, not full, HARD after it)
            nxt_unit = t + 1 < nb and dec[t + 1] in (HARD, PARA) and unit_line(t + 1) and not full[t + 1]
            if c == "UL":
                # Lowercase continuation with no width evidence. At t == 0 the
                # selection usually starts mid-line (a drag from a sentence
                # start): a multi-word fragment + a wrapped-looking lowercase
                # line is a wrap, not a heading.
                # the sentence visibly goes on: b ends it, or wraps on into a
                # lowercase line or after a binding word ("Participants\nwere
                # recruited from ... Chicago and\nSan Diego between")
                cont = b.term or (t + 1 < nb and dec[t + 1] in (SOFT, JOIN)
                                  and (lines[t + 2].low or lines[t + 2].other or b.bind))
                k0 = t == 0 and prior == 0 and not listy and not nxt_unit and b.width >= K0_TAIL_MIN \
                    and _k0_frag(a, b, cont)
                # A 2-line drag that ends the sentence: a fragment + a short
                # terminated lowercase tail ("Not all users will\nneed it.") -
                # K0_TAIL_MIN only guards open-ended lowercase lines
                k0 = k0 or (nb == 1 and prior <= 0 and b.term and not b.kind and not a.kind
                            and not (a.term or a.softterm) and _k0_frag(a, b, cont))
                if (a.width >= LONG_LINE and not nxt_unit) or (hood and not listy) or a.q or b.q \
                        or (prior < 0 and not listy) \
                        or k0:
                    # (a "> " quote only comes from hard-wrapped plain-text mail)
                    dec[t], why[t] = SOFT, "lower-continuation"
                elif not listy and not a.title and (
                        (b.low and not unit_line(t + 1) and (" " in a.content or _k0_frag(a)))
                        or (b.kind == "gutter" and 2 * a.width > W[t])):
                    # A lowercase line that ends a sentence or a clause (".", ",",
                    # ":", a binding word) is not a unit of its own: the sentence
                    # began on line a. Comment text after a line at least half the
                    # column wide reflows too. (Distilled from a learned
                    # tie-breaker: these two tests reproduce 98.8% of its overrides.)
                    dec[t], why[t] = SOFT, "lower-continuation:clause"
                else:
                    dec[t], why[t] = HARD, "unit-region:UL"
                continue
            if nb == 1 and c != "T" and b.term and not (a.kind or b.kind) and TAIL_A_MIN <= a.width <= WRAP_MAX \
                    and b.width < a.width:
                # A 2-line selection: a long unterminated line and a shorter
                # line ending the sentence is a wrapped sentence's tail ("...use
                # the GitHub\nUI.", "closed on Monday,\nMay 27 for Memorial
                # Day."). The lone pair has no peer width to judge "full" by.
                dec[t], why[t] = SOFT, "pair-tail:" + c
                continue
            if a.kind in STRONG_MARKERS and not b.kind and not full[t]:
                # a bulleted item followed by an unmarked capitalized line with
                # no continuation evidence: the list ended
                dec[t], why[t] = HARD, "item-end:" + c
                continue
            if hood and not listy and not nxt_unit and (full[t] or prior < 0):
                dec[t], why[t] = SOFT, "wrapped-neighbourhood:" + c
                continue
            if full[t] and not listy and not nxt_unit and (prior < 0 or ncap <= 1) \
                    and not (_label(a) and _label(b)):
                # ("Signed-off-by: A\nSigned-off-by: B", "From: ...\nDate: ...":
                # two "label:" lines are records, whatever their widths)
                # No neighbourhood (a 2-3 line selection): a full line is the
                # only width evidence; a hard-wrapping source tips it. A false
                # period costs ~3x a missed one, so a lone full pair joins.
                dec[t], why[t] = SOFT, "full-pair:" + c
                if prior >= 0:
                    pairs.append(t)
                continue
            if not listy and not a.title and a.kind in (None, "gutter") and b.kind == "gutter" \
                    and 2 * a.width > W[t]:
                # a comment line after a line at least half the column wide:
                # comment text reflows
                dec[t], why[t] = SOFT, "comment-reflow:" + c
                continue
            dec[t], why[t] = HARD, "unit-region:" + c + (":listy" if listy else "")
        k = j
    for t in pairs:
        # ...but not right after a heading-like unit line: "Key differences\n
        # Latency: ...\nQuality: ..." is a titled 2-item list (checked once the
        # whole run is resolved: line t-1's break is final now)
        if t > 0 and dec[t - 1] == HARD and heading_like(lines[t - 1]) and not lines[t - 1].term:
            dec[t], why[t] = HARD, "titled-pair"

    out = [HARD if d is None else d for d in dec]
    return (out, why) if detail else out


# ---------------------------------------------------------------- entry point
def structure(text: str, source: str | None = None, detail: bool = False):
    """Split, classify, mark headings, render: text whose single "\\n"s all
    follow a sentence end (see punct.py). `source` is the bundle id of the
    app the selection came from, if known.

    detail=True returns (text, lines, decisions, rule tags) for tests and
    debugging, and always classifies (no degenerate-input shortcut).
    """
    raw_lines, seps = split_lines(text)
    # A selection that ends at a line end carries the separator ("...the
    # GitHub\nUI.\n": 46 of the 70 corpus captures). That break leads into
    # nothing: counted as a break, it disabled the 2-3 line rules and made
    # the last line look like a finished unit, putting periods mid-sentence.
    while len(raw_lines) > 1 and not raw_lines[-1].replace("\u00ad", "").strip():
        raw_lines.pop()
        seps.pop()
    if len(raw_lines) > MAX_CLASSIFIED_LINES and not detail:
        return linerender.degenerate(raw_lines)
    prior = source_prior(source)
    raw_lines, seps = linerender.drop_page_numbers(raw_lines, seps, prior)
    lines = [Line(r) for r in raw_lines]
    dec, why = classify(lines, seps, prior, detail=True)
    linerender.mark_headings(lines, dec)
    out = linerender.render(lines, dec)
    return (out, lines, dec, why) if detail else out
