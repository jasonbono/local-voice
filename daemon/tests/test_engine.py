"""Edge-silence trimming and segment joins — pure numpy, no model load."""

from types import SimpleNamespace

import numpy as np

from harkd.chunker import CLAUSE_PAUSE_MS, PARAGRAPH_PAUSE_MS, SENTENCE_PAUSE_MS
from harkd.engine import (
    FADE_IN_MS,
    FADE_OUT_MS,
    SAMPLE_RATE,
    TRIM_LEAD_MS,
    TRIM_TAIL_MS,
    Engine,
    trim_silence,
)


def ms(n: float) -> int:
    return int(SAMPLE_RATE * n / 1000)


LEAD, TAIL = ms(TRIM_LEAD_MS), ms(TRIM_TAIL_MS)
FADE_IN, FADE_OUT = ms(FADE_IN_MS), ms(FADE_OUT_MS)


def voiced(dur_ms: float, amp: float = 0.3) -> np.ndarray:
    """A loud, amplitude-modulated tone standing in for speech."""
    t = np.arange(ms(dur_ms)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def floor(dur_ms: float, seed: int = 0) -> np.ndarray:
    """Kokoro's low-level padding floor: ~-70 dBFS, ~57 dB under the speech."""
    return np.random.default_rng(seed).normal(0, 3e-4, ms(dur_ms)).astype(np.float32)


def kokoro_like(speech: np.ndarray) -> tuple[np.ndarray, int]:
    """Speech padded the way Kokoro pads a segment: 365 ms before (digital
    silence, then floor) and 515 ms after (floor, then digital silence).
    Returns the segment and the sample where the speech starts."""
    lead = np.concatenate([np.full(ms(285), 1e-8, np.float32), floor(80, 1)])
    tail = np.concatenate([floor(415, 2), np.zeros(ms(100), np.float32)])
    return np.concatenate([lead, speech, tail]), len(lead)


def test_padding_cut_to_margins_and_speech_untouched():
    speech = voiced(800)
    x, at = kokoro_like(speech)
    out = trim_silence(x)
    assert len(out) == LEAD + len(speech) + TAIL
    # Everything between the fades is the original signal, bit for bit.
    start = at - LEAD
    assert np.array_equal(out[FADE_IN:-FADE_OUT], x[start + FADE_IN:start + len(out) - FADE_OUT])
    assert np.array_equal(out[LEAD:LEAD + len(speech)], speech)


def test_new_edges_are_faded():
    out = trim_silence(kokoro_like(voiced(500))[0])
    assert out[0] == 0.0 and out[-1] == 0.0
    # the fades sit inside the margins, never on the speech
    assert FADE_IN < LEAD and FADE_OUT < TAIL


def test_soft_onset_above_threshold_counts_as_speech():
    # A breathy /h/ 30 dB under the vowel is speech, not padding: the lead
    # margin is measured from it, not from the loud part.
    breath = voiced(60, amp=0.3 * 10 ** (-30 / 20))
    speech = np.concatenate([breath, voiced(600)])
    x, at = kokoro_like(speech)
    out = trim_silence(x)
    assert len(out) == LEAD + len(speech) + TAIL
    assert np.array_equal(out[LEAD:LEAD + len(breath)], breath)


def test_isolated_spike_does_not_raise_the_threshold():
    # The reference is the 95th-percentile frame, so one click 20 dB over
    # the speech can't push a soft onset under the threshold.
    breath = voiced(60, amp=0.3 * 10 ** (-35 / 20))
    vowel = voiced(600)
    vowel[ms(300):ms(305)] = 3.0
    speech = np.concatenate([breath, vowel])
    out = trim_silence(kokoro_like(speech)[0])
    assert len(out) == LEAD + len(speech) + TAIL


def test_threshold_is_relative_to_the_segment():
    x, _ = kokoro_like(voiced(700))
    loud, quiet = trim_silence(x), trim_silence(x * 0.01)
    assert len(loud) == len(quiet)
    np.testing.assert_allclose(quiet, loud * 0.01, rtol=1e-5, atol=1e-9)


def test_interior_pause_is_kept():
    gap = np.zeros(ms(400), np.float32)
    speech = np.concatenate([voiced(500), gap, voiced(500)])
    out = trim_silence(kokoro_like(speech)[0])
    assert len(out) == LEAD + len(speech) + TAIL
    assert np.array_equal(out[LEAD + ms(500):LEAD + ms(900)], gap)


def test_unpadded_segment_loses_nothing():
    x = voiced(400)
    out = trim_silence(x)
    assert len(out) == len(x)
    assert np.array_equal(out[FADE_IN:-FADE_OUT], x[FADE_IN:-FADE_OUT])


def test_silent_segment_is_dropped():
    assert len(trim_silence(np.zeros(ms(900), np.float32))) == 0
    assert len(trim_silence(floor(900) * 0.01)) == 0


def test_degenerate_inputs():
    assert len(trim_silence(np.zeros(0, np.float32))) == 0
    tiny = np.full(50, 0.1, np.float32)  # shorter than one analysis frame
    assert np.array_equal(trim_silence(tiny), tiny)


def test_input_not_mutated_and_output_is_float32():
    x, _ = kokoro_like(voiced(300))
    x64 = x.astype(np.float64)[None, :]  # mlx hands back (1, n)
    before = x64.copy()
    out = trim_silence(x64)
    assert out.dtype == np.float32 and out.ndim == 1
    assert np.array_equal(x64, before)


# --- synth_locked: segment joins and the chunk's trailing pause ---------------


class FakePipeline:
    def __init__(self, segments):
        self.segments = segments

    def __call__(self, text, voice, speed):
        for graphemes, audio in self.segments:
            yield SimpleNamespace(graphemes=graphemes, audio=audio)


def synth(segments, pause_ms=0, speed=1.0):
    engine = Engine.__new__(Engine)  # skip the model load
    engine._pipelines = {"a": FakePipeline(segments)}
    return engine.synth_locked("unused", "af_heart", speed, pause_ms)


def test_chunk_is_trimmed_then_paused():
    speech = voiced(600)
    out = synth([("Hello there.", kokoro_like(speech)[0])], pause_ms=SENTENCE_PAUSE_MS)
    assert len(out) == LEAD + len(speech) + TAIL + ms(SENTENCE_PAUSE_MS)
    assert not out[-ms(SENTENCE_PAUSE_MS):].any()


def test_segments_join_with_the_pause_their_punctuation_calls_for():
    a, b = voiced(500), voiced(700)
    seg = lambda s: kokoro_like(s)[0]
    trimmed = LEAD + len(a) + TAIL + LEAD + len(b) + TAIL
    for ending, pause in [("It rained.", SENTENCE_PAUSE_MS), ("It rained,", CLAUSE_PAUSE_MS),
                          ("It rained and", 0)]:
        out = synth([(ending, seg(a)), ("the end", seg(b))])
        assert len(out) == trimmed + ms(pause), ending


def test_pauses_scale_with_speed():
    a = kokoro_like(voiced(500))[0]
    slow = synth([("One.", a), ("Two.", a)], pause_ms=PARAGRAPH_PAUSE_MS, speed=1.0)
    fast = synth([("One.", a), ("Two.", a)], pause_ms=PARAGRAPH_PAUSE_MS, speed=2.0)
    # the join pause and the trailing pause both halve; the margins don't
    assert len(slow) - len(fast) == ms(SENTENCE_PAUSE_MS / 2) + ms(PARAGRAPH_PAUSE_MS / 2)


def test_silent_segments_add_no_audio_or_pause():
    silent = np.zeros(ms(900), np.float32)
    assert len(synth([("...", silent)], pause_ms=SENTENCE_PAUSE_MS)) == 0
    a = voiced(500)
    out = synth([("One.", kokoro_like(a)[0]), ("...", silent), ("Two.", kokoro_like(a)[0])])
    assert len(out) == 2 * (LEAD + len(a) + TAIL) + ms(SENTENCE_PAUSE_MS)


def test_seams_land_on_kokoros_own_pause_lengths():
    # Measured on af_heart / am_michael: Kokoro leaves ~0.3–0.6 s inside a
    # chunk at a sentence end. A seam is the trim margins plus the pause.
    margin = TRIM_TAIL_MS + TRIM_LEAD_MS
    assert 350 <= margin + SENTENCE_PAUSE_MS <= 450
    assert margin + PARAGRAPH_PAUSE_MS >= 1.5 * (margin + SENTENCE_PAUSE_MS)
    assert margin + CLAUSE_PAUSE_MS <= 250
