"""Windowed rendering: the schedule, the stitching, pieces() — with a fake
model, so no weights are loaded. The fake decoder renders every sample as a
fixed function of its position in the segment, the way two windows of the
real decoder render the audio around their cut once they share statistics,
so a correct stitch reproduces the whole-segment signal exactly."""

from __future__ import annotations

import numpy as np
import pytest

from harkd import engine as E
from harkd.chunker import PARAGRAPH_PAUSE_MS, SENTENCE_PAUSE_MS, Chunk
from harkd.engine import SAMPLE_RATE, Engine
from harkd.kokoro import Plan

F = 600                     # samples per frame


def make_plan(words: list[str], frames_per_char: int = 3, bos: int = 16, gap: int = 2,
              pause: int = 8) -> Plan:
    """A Plan whose tokens are the characters of `words` joined by spaces,
    with Kokoro-like durations: a long BOS lead, short word gaps, longer
    pauses at punctuation."""
    tokens = [""]
    dur = [bos]
    for wi, w in enumerate(words):
        if wi:
            tokens.append(" ")
            dur.append(gap)
        for ch in w:
            tokens.append(ch)
            dur.append(pause if ch in E.PAUSE_TOKENS else frames_per_char)
    tokens.append("")
    dur.append(1)
    return Plan("", tokens, np.array(dur), None, None, None, None, None)


def signal(start: int, end: int) -> np.ndarray:
    """The fake decoder's output for samples [start, end) of a segment: a
    tone that never sits below the trim threshold, so trimming keeps it."""
    t = np.arange(start, end) / SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * 180 * t) + 0.05).astype(np.float32)


class FakeKokoro:
    def __init__(self):
        self.calls: list[tuple[int, int, dict]] = []

    def plan(self, ps, pack, speed, gs):
        return make_plan(ps.split(" "))

    def decode(self, plan, lo, hi, prior=None, **kw):
        self.calls.append((lo, hi, kw))
        if kw.get("carry") is not None:
            kw["carry"].append(("stats-at", lo + kw["carry_at"]))
        return signal(lo * F, hi * F)


def fake_engine(segments=None) -> Engine:
    eng = Engine.__new__(Engine)            # skip the model load
    eng.kokoro = FakeKokoro()
    eng.windowed = True
    eng._speed = 8.0
    eng._priors = {}
    eng._pack = lambda voice: None
    eng._prior = lambda voice: None
    eng._segments = segments or (lambda text, voice: [(text, text)])
    return eng


def render(eng: Engine, plan: Plan, produced: int = 0) -> tuple[np.ndarray, list[int]]:
    cuts = []
    real = eng._next_cut

    def spy(*a, **k):
        cuts.append(real(*a, **k))
        return cuts[-1]

    eng._next_cut = spy
    trim = E.trim_silence
    E.trim_silence = lambda pcm, lead=True, tail=True: pcm
    try:
        out = np.concatenate(list(eng._render(plan, None, lambda: produced)))
    finally:
        E.trim_silence = trim
    return out, cuts


LONG = ("Many Windows keyboards have no Windows key on the right side; they have a Menu key "
        "or Fn there instead, and macOS does not treat either as command.").split(" ")


# --- stitching ------------------------------------------------------------------

@pytest.mark.parametrize("produced", [0, SAMPLE_RATE, 30 * SAMPLE_RATE])
def test_windows_stitch_to_the_whole_segment(produced):
    eng = fake_engine()
    plan = make_plan(LONG)
    out, cuts = render(eng, plan, produced)
    # exact but for float rounding in the crossfades: s·(1 − r) + s·r
    np.testing.assert_allclose(out, signal(0, plan.frames * F), rtol=0, atol=1e-6)
    if produced == 0:
        assert len(cuts) >= 2                       # the opener forced a cut


def test_statistics_pool_across_windows_and_only_openers_get_the_prior():
    eng = fake_engine()
    plan = make_plan(LONG)
    render(eng, plan)
    calls = eng.kokoro.calls
    assert len(calls) >= 3
    assert calls[0][2]["pool"] is None
    weights = [kw["pool"].frames for _, _, kw in calls[1:]]
    sizes = [hi - lo for lo, hi, _ in calls]
    assert weights == list(np.cumsum(sizes)[:-1])
    assert calls[-1][2]["pool_out"] is None


def test_a_segment_decoded_whole_gets_no_prior():
    eng = fake_engine()
    seen = []
    real = eng.kokoro.decode
    eng.kokoro.decode = lambda plan, lo, hi, prior=None, **kw: seen.append(prior) or real(plan, lo, hi, **kw)
    list(eng._render(make_plan("Hello there.".split(" ")), "PRIOR", lambda: 0))
    assert seen == [None]
    seen.clear()
    list(eng._render(make_plan(LONG), "PRIOR", lambda: 0))
    assert seen[0] == "PRIOR"


def test_every_window_decodes_context_past_its_cuts():
    eng = fake_engine()
    plan = make_plan(LONG)
    _, cuts = render(eng, plan)
    calls = eng.kokoro.calls
    assert len(calls) == len(cuts)
    edges = [0, *cuts]
    for (lo, hi, _), a, b in zip(calls, edges, edges[1:]):
        assert lo <= max(0, a // F - E.CONTEXT_FRAMES)
        assert hi >= min(plan.frames, -(-b // F) + E.CONTEXT_FRAMES)


def test_each_window_starts_from_the_last_ones_statistics():
    eng = fake_engine()
    plan = make_plan(LONG)
    _, cuts = render(eng, plan)
    calls = eng.kokoro.calls
    assert calls[0][2]["start"] is None
    for (lo, hi, kw), (plo, _, pkw), cut in zip(calls[1:], calls, cuts):
        # handed exactly what the previous window carried out at this cut
        assert kw["start"] == [("stats-at", cut / F)]
        # ...and holds them until the decoder's reach past the cut, so both
        # windows render the audio at the cut alike
        assert lo + kw["ease_from"] == pytest.approx(cut / F + E.EASE_DELAY_FRAMES)
        assert E.EASE_DELAY_FRAMES >= E.CONTEXT_FRAMES
    assert calls[-1][2]["carry"] is None


# --- the schedule -----------------------------------------------------------------

def test_opener_cut_is_a_word_gap_near_the_target():
    eng = fake_engine()
    plan = make_plan(LONG)
    cut = eng._next_cut(plan, 0, opener=True, produced=0)
    speech = plan.span(1)[0] * F
    gaps = {c for c, _ in E._cuts(plan)}
    assert cut in gaps
    lo, hi = (speech + int(s * SAMPLE_RATE) for s in E.OPENER_RANGE_S)
    assert lo <= cut <= hi
    # nothing in range is closer to the target
    target = speech + int(E.OPENER_S * SAMPLE_RATE)
    assert all(abs(cut - target) <= abs(c - target) for c in gaps if lo <= c <= hi)


def test_opener_prefers_a_pause_in_range():
    eng = fake_engine()
    # "one two three four," puts a comma pause ~1.3 s into the speech
    plan = make_plan("one two three four, five six seven eight nine ten eleven twelve thirteen".split(" "))
    cut = eng._next_cut(plan, 0, opener=True, produced=0)
    comma = plan.tokens.index(",")
    s, e = plan.span(comma)
    assert cut == (s + e) * F // 2


def test_short_segment_is_one_window():
    eng = fake_engine()
    plan = make_plan("Hello there.".split(" "))
    assert eng._next_cut(plan, 0, opener=True, produced=0) == plan.frames * F
    assert eng._next_cut(plan, 0, opener=False, produced=0) == plan.frames * F


def test_later_windows_respect_the_ramp_and_never_leave_a_stub():
    eng = fake_engine()
    plan = make_plan(LONG * 3)
    total = plan.frames * F
    for speed in (3.0, 5.0, 8.0, 20.0):
        eng._speed = speed
        ramp = min(max(E.RAMP_SAFETY * (speed - E.ASSUMED_RATE), E.RAMP_MIN), E.RAMP_MAX)
        for produced_s in (0.5, 2.0, 6.0):
            produced = int(produced_s * SAMPLE_RATE)
            budget = min(max(ramp * produced, E.MIN_WINDOW_S * SAMPLE_RATE), E.MAX_WINDOW_S * SAMPLE_RATE)
            cut = 2 * SAMPLE_RATE
            nxt = eng._next_cut(plan, cut, opener=False, produced=produced)
            if nxt < total:
                assert nxt - cut <= budget
                assert total - nxt >= E.MIN_TAIL_S * SAMPLE_RATE


def test_ramp_slows_when_decoding_slows():
    eng = fake_engine()
    plan = make_plan(LONG * 3)
    produced = 3 * SAMPLE_RATE
    eng._speed = 8.0
    fast = eng._next_cut(plan, 0, opener=False, produced=produced)
    eng._speed = 3.0
    slow = eng._next_cut(plan, 0, opener=False, produced=produced)
    assert slow < fast


def test_cuts_sit_mid_gap_or_mid_pause():
    plan = make_plan(["a,", "bc"], pause=8, gap=2)
    cuts = E._cuts(plan)
    comma, space = plan.tokens.index(","), plan.tokens.index(" ")
    assert ((sum(plan.span(comma)) * F // 2), True) in cuts
    assert ((sum(plan.span(space)) * F // 2), False) in cuts


def test_a_short_punctuation_token_is_not_a_pause():
    plan = make_plan(["a,", "b"], pause=E.MIN_PAUSE_FRAMES - 1)
    assert not any(pause for _, pause in E._cuts(plan))


# --- pieces() ---------------------------------------------------------------------

def collect(eng, chunks, speed=1.0):
    return list(eng.pieces(chunks, "af_heart", speed))


def test_every_chunk_yields_and_pauses_follow_audio():
    eng = fake_engine()
    chunks = [Chunk("one two", SENTENCE_PAUSE_MS), Chunk("three four", PARAGRAPH_PAUSE_MS),
              Chunk("five", 0)]
    out = collect(eng, chunks)
    assert [i for i, _ in out] == sorted(i for i, _ in out)
    assert {i for i, _ in out} == {0, 1, 2}
    # each chunk's last piece is its pause
    for i, c in enumerate(chunks):
        last = [p for j, p in out if j == i][-1]
        assert len(last) == int(SAMPLE_RATE * c.pause_ms / 1000)
        assert not last.any()


def test_silent_chunk_yields_one_empty_piece():
    eng = fake_engine(segments=lambda text, voice: [] if text == "…" else [(text, text)])
    out = collect(eng, [Chunk("…", SENTENCE_PAUSE_MS), Chunk("words here", 0)])
    assert [(i, len(p)) for i, p in out if i == 0] == [(0, 0)]


def test_segments_join_with_their_punctuation_pause():
    segs = [("first part;", "first part;"), ("second part", "second part")]
    eng = fake_engine(segments=lambda text, voice: segs)
    out = collect(eng, [Chunk("x", 0)], speed=2.0)
    audio = np.concatenate([p for _, p in out])
    # the one run of silence is the clause pause, scaled with speed, plus
    # the zero sample each trim fade ends on (segment 1's out, segment 2's in)
    runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], audio == 0, [0]]))))[::2]
    assert max(runs) == int(SAMPLE_RATE * E.pause_after("first part;") / 1000 / 2.0) + 2


def test_only_the_first_window_of_an_utterance_is_an_opener():
    eng = fake_engine()
    seen = []
    real = eng._next_cut

    def spy(plan, cut, opener, produced):
        seen.append(opener)
        return real(plan, cut, opener, produced)

    eng._next_cut = spy
    collect(eng, [Chunk(" ".join(LONG), SENTENCE_PAUSE_MS), Chunk(" ".join(LONG), 0)])
    assert seen[0] is True
    assert not any(seen[1:])


def test_fallback_synthesizes_whole_chunks():
    eng = fake_engine()
    eng.windowed = False
    calls = []
    eng.synth_locked = lambda text, voice, speed, pause_ms: calls.append(text) or np.ones(5, np.float32)
    out = collect(eng, [Chunk("a b", 0), Chunk("c d", 0)])
    assert calls == ["a b", "c d"]
    assert [i for i, _ in out] == [0, 1]


# --- priors on disk ---------------------------------------------------------------

def test_prior_cache_round_trip(tmp_path):
    stats = [(np.random.default_rng(i).normal(size=(1, 4, 1)).astype(np.float32),
              np.random.default_rng(i).random((1, 4, 1)).astype(np.float32)) for i in range(3)]
    path = tmp_path / "sub" / "af_heart-x.npz"
    E._save_stats(path, stats)
    back = E._load_stats(path, 3)
    assert len(back) == 3
    for (m, v), (m2, v2) in zip(stats, back):
        assert np.array_equal(m, m2) and np.array_equal(v, v2)


def test_missing_or_corrupt_prior_is_recomputed(tmp_path):
    assert E._load_stats(tmp_path / "nope.npz", 1) is None
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a zip")
    assert E._load_stats(bad, 1) is None
    nan = tmp_path / "nan.npz"
    E._save_stats(nan, [(np.full((1, 2, 1), np.nan, np.float32), np.ones((1, 2, 1), np.float32))])
    assert E._load_stats(nan, 1) is None
    # a prior recorded for a decoder with a different number of norms
    ok = tmp_path / "ok.npz"
    E._save_stats(ok, [(np.zeros((1, 2, 1), np.float32), np.ones((1, 2, 1), np.float32))])
    assert E._load_stats(ok, 1) is not None
    assert E._load_stats(ok, 58) is None


# --- one-sided trimming -----------------------------------------------------------

def test_trim_one_side_only():
    pad = np.zeros(SAMPLE_RATE // 2, np.float32)
    tone = signal(0, SAMPLE_RATE)
    x = np.concatenate([pad, tone, pad])
    lead_only = E.trim_silence(x, lead=True, tail=False)
    tail_only = E.trim_silence(x, lead=False, tail=True)
    assert len(lead_only) < len(x) and lead_only[-1] == x[-1]
    assert len(tail_only) < len(x) and tail_only[0] == x[0]
    assert np.array_equal(E.trim_silence(x, lead=False, tail=False), x)
