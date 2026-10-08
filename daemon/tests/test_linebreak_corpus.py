"""Golden corpus gate: real selected text from 20+ macOS sources with
human-labelled line breaks (fixtures/linebreak_corpus.json, see the README).

Core fixtures are asserted one by one, so a regression names the fixture.
Known failures are strict xfails: fixing one fails the run until its entry is
removed. Stretch fixtures (header removal, code reading, verse...) are a
ratchet. Labels are never edited to make a test pass.
"""

import corpus_score
import pytest
from corpus_score import fixtures, score

# id -> reason
KNOWN_CORE_FAILURES = {
    "notes_ax_partial_start": "2-line Notes selection, a lowercase item after a 72-char line: indistinguishable "
                              "from a wrapped sentence without the source hint",
}
KNOWN_CORE_FAILURES_WITH_HINT: dict[str, str] = {}
STRETCH_PASSING = 8              # raise when a stretch fixture starts passing
STRETCH_PASSING_WITH_HINT = 9


def _params(known):
    return [pytest.param(f, id=f["id"], marks=pytest.mark.xfail(strict=True, reason=known[f["id"]]))
            if f["id"] in known else pytest.param(f, id=f["id"]) for f in fixtures("core")]


@pytest.mark.parametrize("fx", _params(KNOWN_CORE_FAILURES))
def test_core_fixture(fx):
    r = score(fx)
    assert r["pass"], (r["missed"], r["spurious"], r["dangling_hyphens"], r["dropped"], r["normalized"])


@pytest.mark.parametrize("fx", _params(KNOWN_CORE_FAILURES_WITH_HINT))
def test_core_fixture_with_source_hint(fx):
    r = score(fx, fx["app_bundle_id"])
    assert r["pass"], (r["missed"], r["spurious"], r["dangling_hyphens"], r["dropped"], r["normalized"])


def test_no_false_breaks_or_dangling_hyphens_anywhere_in_core():
    # a false period costs ~3x a missed one: even the known failures may only glue
    bad = [(f["id"], r["spurious"], r["dangling_hyphens"]) for f in fixtures("core")
           for r in [score(f)] if r["spurious"] or r["dangling_hyphens"]]
    assert bad == []


def test_stretch_tier_ratchet():
    stretch = fixtures("stretch")
    assert sum(score(f)["pass"] for f in stretch) >= STRETCH_PASSING
    assert sum(score(f, f["app_bundle_id"])["pass"] for f in stretch) >= STRETCH_PASSING_WITH_HINT


def test_corpus_shape():
    fx = fixtures()
    assert len(fx) == 70 and len(fixtures("core")) == 60
    assert len({f["id"] for f in fx}) == len(fx)


def test_dropped_words_fail_a_fixture(monkeypatch):
    # an over-eager rule that deletes every other line used to pass 48 of 59
    # core fixtures: missing expected words now fail
    real = corpus_score.textnorm.normalize
    fx = next(f for f in fixtures("core") if f["id"] == "chrome_headings_paras")
    assert score(fx)["pass"]

    def lossy(raw, source=None):
        out = real(raw, source).split("\n")
        return "\n".join(x for i, x in enumerate(out) if i % 2 == 0 or i == len(out) - 1)

    monkeypatch.setattr(corpus_score.textnorm, "normalize", lossy)
    r = score(fx)
    assert not r["pass"] and r["dropped"]
    monkeypatch.setattr(corpus_score.textnorm, "normalize", real)


@pytest.mark.parametrize("raw,label,dropped", [
    ("alpha gamma", "alpha beta gamma", ["beta"]),
    ("alpha gamma", "1 alpha gamma", []),                        # numbers are exempt
    ("sam-plesfromforty", "samplesfromforty", []),               # same letters, split differently
])
def test_dropped_word_scoring(raw, label, dropped):
    fx = {"id": "x", "raw": raw, "expected_units": [{"text": label, "boundary_after": "paragraph"}]}
    assert score(fx)["dropped"] == dropped
