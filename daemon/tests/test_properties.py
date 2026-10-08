"""Generative properties: hard-wrapped prose must read like the unwrapped
paragraph, and line-per-unit text must keep its breaks.

Hard asserts run on curated paragraphs. The tracked rates run on public-domain
book paragraphs (fixtures/rewrap_paragraphs.json); each threshold sits a little
above the rate measured when it was set, so a regression shows up as a number.
Lower a threshold when a change improves the rate; never raise one to pass.
"""

import random
import re
import textwrap

import pytest
from linebreak_helpers import (
    HELVETICA,
    TIMES,
    extra_boundaries,
    paragraphs,
    sentence_drags,
    wrap_mono,
    wrap_prop,
)

from harkd.textnorm import normalize

MARK = re.compile(r"[.!?;:]")
BOOKS = paragraphs("pride_and_prejudice") + paragraphs("origin_of_species")


def added_marks(raw: str, ref: str, source: str | None = None) -> bool:
    """normalize(raw) has more sentence/clause marks than the unwrapped text."""
    return len(MARK.findall(normalize(raw, source))) > len(MARK.findall(normalize(ref, source)))


# ---------------------------------------------------------------- hard asserts
@pytest.mark.parametrize("width", range(44, 101, 8))
def test_rewrapped_prose_normalizes_like_the_unwrapped_paragraph(width):
    for p in paragraphs("curated"):
        wrapped = "\n".join(wrap_mono(p, width))
        assert normalize(wrapped) == normalize(p), (width, normalize(wrapped))


def test_narrow_column_wrap_adds_no_boundary():
    para = ("To this speech Bingley made no answer; but his sisters gave it their hearty assent, "
            "and indulged their mirth for some time at the expense of their dear friend's vulgar relations.")
    for w in (34, 40):
        wrapped = textwrap.wrap(para, w)
        for k in (2, 3):
            seg = "\n".join(wrapped[:k])
            out = normalize(seg)
            # a line-final ";" may become "." (both fall), but nothing is added
            assert len(re.findall(r"[.;:!?]", out)) == len(re.findall(r"[.;:!?]", seg)), (w, k, out)


@pytest.mark.parametrize("raw", [
    # a drag that starts mid-line: line 0 is the tail of a full line
    "trained the model\nfor twelve hours on eight GPUs and then evaluated it on the held-out\n"
    "test set, which took another two hours to finish completely.",
    "resentfully answered.\n\"You have insulted me, in every possible method. I must beg to\n"
    "return to the house at once, and I shall not stay any longer.\"",
])
def test_selection_starting_mid_line_gets_no_period(raw):
    assert normalize(raw).count(".") == raw.count(".")


def test_reflowed_lines_each_end_a_sentence():
    out = normalize("Groceries\nmilk and eggs\nCall the bank\nBook flights to Denver")
    assert out.count("\n") == 3
    for ln in out.split("\n")[:-1]:
        assert re.search(r"[.!?]$", ln)


# ---------------------------------------------------------------- tracked rates
def _rate(cases, source=None) -> float:
    cases = list(cases)
    assert len(cases) >= 100
    return sum(added_marks(raw, ref, source) for raw, ref in cases) / len(cases)


def test_narrow_monospace_columns():
    cases = [("\n".join(ls), p) for p in BOOKS for w in range(34, 41) if len(ls := wrap_mono(p, w)) > 1]
    assert _rate(cases) <= 0.025         # measured 1.9% (5/259)


def test_proportional_pdf_columns():
    cases = [("\n".join(ls), p) for p in BOOKS for font in (HELVETICA, TIMES)
             for w in (18_000, 24_000, 30_000, 42_000) if len(ls := wrap_prop(p, w, font)) > 1]
    assert _rate(cases) <= 0.031         # measured 2.7% (8/296)


def _mid_line_starts():
    """Each paragraph wrapped at 40-100 columns, the selection starting at a
    random word of the first line."""
    for p in BOOKS:
        rng = random.Random(len(p))
        for w in range(40, 101, 6):
            ls = wrap_mono(p, w)
            first = ls[0].split()
            if len(ls) < 2 or len(first) < 2:
                continue
            ls[0] = " ".join(first[rng.randint(1, len(first) - 1):])
            yield "\n".join(ls), " ".join(ls)


@pytest.mark.parametrize("source", [None, "com.apple.Preview"])
def test_selections_starting_mid_line(source):
    assert _rate(_mid_line_starts(), source) <= 0.01     # measured 0.74% (3/407, both)


DRAG_STYLES = {
    "email72": (lambda p: wrap_mono(p, 72), ""),
    "email66": (lambda p: wrap_mono(p, 66), ""),
    "quoted70": (lambda p: wrap_mono(p, 70), "> "),
    "python-comment72": (lambda p: wrap_mono(p, 72), "    # "),
    "python-comment76-col0": (lambda p: wrap_mono(p, 76), "# "),
    "times-1col": (lambda p: wrap_prop(p, 42_000, TIMES), ""),
    "times-2col": (lambda p: wrap_prop(p, 24_000, TIMES), ""),
    "helvetica-2col": (lambda p: wrap_prop(p, 24_000, HELVETICA), ""),
}


def test_sentence_drags_rarely_get_a_false_period():
    """The common gesture: drag over 1-3 sentences of hard-wrapped text."""
    rng = random.Random(11)
    rates = {}
    total = bad_total = 0
    for name, (wrap, prefix) in DRAG_STYLES.items():
        n = bad = 0
        for p in BOOKS:
            for raw, ref in sentence_drags(p, wrap(p), rng, prefix):
                n += 1
                bad += bool(extra_boundaries(raw, ref))
        rates[name] = bad / n
        total, bad_total = total + n, bad_total + bad
    assert bad_total / total <= 0.022, rates           # measured 1.9% (21/1085)
    assert max(rates.values()) <= 0.09, rates          # measured 0-7.9% per style (quoted70: 11/140)


PROSE = ("Thanks for sending the draft over. I read through it last night and I think the overall structure works, "
         "but the second section needs a clearer explanation of how the latency numbers were measured. The database "
         "cutover is now scheduled for Saturday, and we expect the maintenance window to last about four hours. "
         "If a new tab is opened later on, the lowest free slot number is assigned to it. Participants were "
         "recruited from three hospitals in Boston, Chicago and San Diego between January 2023 and March 2024.")


def test_sentence_drags_from_modern_prose_get_no_false_period():
    sents = re.split(r"(?<=\.) (?=[A-Z])", PROSE)
    bad = n = 0
    for w in (60, 66, 72, 80):
        wrapped = textwrap.wrap(PROSE, w)
        flat = " ".join(wrapped)
        for s in sents:
            i = flat.find(s)
            # rebuild the selection with the wrap breaks that fall inside it
            pos, sel = 0, []
            for ln in wrapped:
                lo, hi = max(pos, i), min(pos + len(ln), i + len(s))
                if lo < hi:
                    sel.append(flat[lo:hi])
                pos += len(ln) + 1
            if len(sel) < 2:
                continue          # (one-word first fragments count too: test_redteam FH-1b)
            n += 1
            bad += bool(extra_boundaries("\n".join(sel), s))
    assert n >= 12 and bad == 0, (bad, n)


ITEMS = ["Review the quarterly budget with the finance team", "Schedule interviews for the two open positions",
         "Update the onboarding documentation for new hires", "Book travel for the offsite in Lisbon next month",
         "Send the signed contract back to legal", "Fix the crash when the selection is empty",
         "Add a setting for the default playback speed", "Migrate the build scripts to the new CI runners",
         "Write release notes for version two point three", "Call the landlord about the broken heater"]


def test_capitalized_glyphless_lists_of_three_or_more_items_are_not_glued():
    rng = random.Random(1)
    glued = total = 0
    for _ in range(200):
        items = rng.sample(ITEMS, rng.randint(3, 6))
        out = normalize("\n".join(items))
        for it in items[:-1]:
            i = out.find(it)
            total += 1
            glued += out[i + len(it):i + len(it) + 1] == " "
    assert glued / total <= 0.02, glued / total        # measured 0%
