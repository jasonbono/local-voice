"""Quality gate for windowed decoding: are the window seams audible?

For each sentence and voice, plans the sentence once and renders it with
the engine's window schedule for an utterance's first sentence (short
opener, then ramped windows). At every cut, both neighboring windows have
decoded the audio around it; output switches from one to the other there,
so what matters is how differently they render it: the level and band
balance (timbre) difference over ±40 ms. The yardstick is Kokoro's own
variability — the same sentence decoded whole with two excitation seeds,
compared the same way at every word gap.

And checks each sentence's loudness, and each window's stretch of it,
against Kokoro's whole decode, so windowing can't make speech quieter.

Also checks the bug this design fixes: the pitch Kokoro plans for the end of
"Many Windows keyboards have no" when that phrase is synthesized alone (the
old opener) vs inside its sentence.

Usage (from daemon/):
  uv run --frozen python scripts/seam_check.py [--voices af_heart,am_michael,bf_emma]

Exit status 1 if any seam's level step or timbre jump exceeds the 95th
percentile of seed-to-seed variation by more than 0.5 dB, or a loudness
gate fails.
"""

from __future__ import annotations

import argparse
import sys

import mlx.core as mx
import numpy as np
from scipy.signal import stft

from harkd import engine as E
from harkd.engine import Engine

SR = E.SAMPLE_RATE

SENTENCES = [
    "Many Windows keyboards have no Windows key on the right side; they have a Menu key or Fn "
    "there instead, and macOS doesn't treat either as command.",
    "The quick brown fox jumps over the lazy dog, and then, without so much as a backward glance, "
    "trots off into the dark forest where nobody can follow it.",
    "If you have ever wondered why the sky is blue, the answer lies in how sunlight scatters off "
    "the molecules in our atmosphere, favoring shorter wavelengths.",
    "Revenue grew twelve percent year over year, driven mostly by the enterprise segment, while "
    "consumer subscriptions were flat for the third straight quarter.",
    "She said she would call back after lunch but the afternoon came and went and the phone never "
    "rang so eventually we gave up waiting and drove over there ourselves.",
    "Despite the unusually heavy rain that had fallen across the valley throughout the entire week, "
    "the farmers gathered at dawn to begin harvesting what remained of the fragile crop, knowing "
    "that another storm could arrive at any moment and that every hour of dry weather mattered.",
    "Yes.",
    "Chapter two.",
    "That is fine by me.",
]
SEGMENT_LEVEL_GATE = 1.5   # dB: a sentence's loudness vs Kokoro's whole decode
WINDOW_LEVEL_GATE = 3.5    # dB: one window's stretch of it (rendered with its own
                           # statistics, like every chunk used to be)


def logspec(x: np.ndarray, nperseg: int = 1024) -> np.ndarray:
    _, _, z = stft(x, fs=SR, nperseg=nperseg, noverlap=nperseg * 3 // 4)
    return 20 * np.log10(np.abs(z) + 1e-5)


def lsd(x: np.ndarray, ref: np.ndarray, floor_db: float) -> float:
    """Mean log-spectral distance over the frames of `ref` louder than
    floor_db (a level relative to the whole sentence, so a seam that falls
    in a pause isn't judged on its noise floor). 0 if no frame is."""
    X, Y = logspec(x), logspec(ref)
    n = min(X.shape[1], Y.shape[1])
    X, Y = X[:, :n], Y[:, :n]
    keep = Y.max(axis=0) > floor_db
    if not keep.any():
        return 0.0
    return float(np.sqrt(np.mean((X[:, keep] - Y[:, keep]) ** 2, axis=0)).mean())


def speech_level(x: np.ndarray) -> float:
    """Loudness of speech: the 90th percentile of 10 ms frame levels."""
    n = len(x) // 240
    f = x[: n * 240].reshape(n, 240)
    return float(np.percentile(10 * np.log10(np.mean(f * f, axis=1) + 1e-12), 90))


def level_db(x: np.ndarray, floor_db: float) -> float:
    """RMS level, floored: differences below the floor are inaudible."""
    return max(20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-9), floor_db)


BANDS = np.geomspace(100, 8000, 9)
HANDOFF_MS = 40         # judged over ± this around a cut (the crossfade is 20 ms)


def timbre_jump(win: np.ndarray, full: np.ndarray, c: int, floor_db: float) -> float:
    """How abruptly the windowed audio's spectral deviation from the full
    decode changes at cut `c`: per band, mean (win − full) dB over 80 ms
    after the cut minus over 80 ms before it, RMS across bands. A window
    that renders a little differently throughout scores 0; a step at the
    seam scores its size."""
    q = SR * 80 // 1000
    f = np.fft.rfftfreq(1024, 1 / SR)

    def deviation(seg: slice) -> np.ndarray | None:
        X, Y = logspec(win[seg]), logspec(full[seg])
        keep = Y.max(axis=0) > floor_db
        if keep.sum() < 2:
            return None
        d = (X - Y)[:, keep].mean(axis=1)
        return np.array([d[(f >= a) & (f < b)].mean() for a, b in zip(BANDS[:-1], BANDS[1:])])

    before, after = deviation(slice(c - q, c)), deviation(slice(c, c + q))
    if before is None or after is None:
        return 0.0
    return float(np.sqrt(np.mean((after - before) ** 2)))


def handoff(a: np.ndarray, b: np.ndarray, floor_db: float) -> np.ndarray:
    """How differently two renderings of the same audio around a cut sound:
    (level difference, RMS band-level difference after removing it), in dB,
    over the frames loud enough to hear. What changes when output switches
    from one to the other there."""
    f = np.fft.rfftfreq(512, 1 / SR)
    A, B = logspec(a, 512), logspec(b, 512)
    keep = np.maximum(A.max(axis=0), B.max(axis=0)) > floor_db
    if keep.sum() < 2:
        return np.zeros(2)
    d = (A - B)[:, keep].mean(axis=1)
    bands = np.array([d[(f >= lo) & (f < hi)].mean() for lo, hi in zip(BANDS[:-1], BANDS[1:])])
    level = float(level_db(a, -200) - level_db(b, -200))
    return np.array([abs(level), float(np.sqrt(np.mean((bands - bands.mean()) ** 2)))])


def seam_metrics(x: np.ndarray, full: np.ndarray, c: int, spec_floor: float, lvl_floor: float) -> np.ndarray:
    """(LSD over ±100 ms, level step, timbre jump) of `x` against `full` at cut c."""
    r, q = SR // 10, SR // 20
    seg = slice(max(0, c - r), c + r)
    step = abs((level_db(x[c:c + q], lvl_floor) - level_db(x[c - q:c], lvl_floor))
               - (level_db(full[c:c + q], lvl_floor) - level_db(full[c - q:c], lvl_floor)))
    return np.array([lsd(x[seg], full[seg], spec_floor), step, timbre_jump(x, full, c, spec_floor)])


def windowed(eng: Engine, plan, prior) -> tuple[np.ndarray, list[int]]:
    """The engine's window schedule for an utterance's first segment, with
    edge trimming off so the result lines up with a full decode."""
    cuts: list[int] = []
    real_next_cut = eng._next_cut

    def spy(*a, **k):
        c = real_next_cut(*a, **k)
        cuts.append(c)
        return c

    eng._next_cut = spy
    raw: list[tuple[int, np.ndarray]] = []
    real_decode = eng.kokoro.decode

    def spy_decode(plan_, lo, hi, *a, **k):
        audio = real_decode(plan_, lo, hi, *a, **k)
        raw.append((lo * 600, audio))
        return audio

    eng.kokoro.decode = spy_decode
    real_trim = E.trim_silence
    E.trim_silence = lambda pcm, lead=True, tail=True: pcm
    try:
        produced = 0
        out = []
        for pcm in eng._render(plan, prior, lambda: produced):
            out.append(pcm)
            produced += len(pcm)
    finally:
        E.trim_silence = real_trim
        eng._next_cut = real_next_cut
        eng.kokoro.decode = real_decode
    cuts = [c for c in cuts if c < plan.frames * 600]
    # each cut's audio as rendered by the window before it and the one after
    r = SR * HANDOFF_MS // 1000
    sides = [(a[c - r - la:c + r - la], b[c - r - lb:c + r - lb])
             for c, (la, a), (lb, b) in zip(cuts, raw, raw[1:])]
    return np.concatenate(out), cuts, sides


def end_pitch(plan, word_tokens: int) -> tuple[float, float]:
    """Mean planned F0 (Hz) over the first and last thirds of the final
    `word_tokens` phonemes before EOS (and any final punctuation)."""
    i1 = len(plan.tokens) - 1
    while plan.tokens[i1 - 1] in E.PAUSE_TOKENS or plan.tokens[i1 - 1] == " ":
        i1 -= 1
    i0 = i1 - word_tokens
    a, b = plan.span(i0)[0], plan.span(i1 - 1)[1]
    f0 = np.array(plan.F0).reshape(-1)[2 * a:2 * b]
    voiced = f0[f0 > 50]
    third = max(1, len(voiced) // 3)
    return float(voiced[:third].mean()), float(voiced[-third:].mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", default="af_heart,am_michael,bf_emma")
    args = ap.parse_args()

    eng = Engine()
    eng.warmup()
    failures, rows, base_rows, worst = 0, [], [], np.zeros(2)
    levels, level_fail = [], 0
    for voice in args.voices.split(","):
        pack = eng._pack(voice)
        if not eng.has_prior(voice):           # the daemon records these when idle
            for _ in eng.prior_steps(voice):
                pass
        prior = eng._prior(voice)
        for si, text in enumerate(SENTENCES):
            (gs, ps), = eng._segments(text, voice)
            mx.random.seed(si)
            plan = eng.kokoro.plan(ps, pack, 1.0, gs)
            full = eng.kokoro.decode(plan, 0, plan.frames)
            win, cuts, sides = windowed(eng, plan, prior)
            alt_plan = eng.kokoro.plan(ps, pack, 1.0, gs)   # same text, new excitation
            alt = eng.kokoro.decode(alt_plan, 0, alt_plan.frames) if alt_plan.frames == plan.frames else None
            assert len(win) == len(full), (len(win), len(full))
            assert alt is not None and len(alt) == len(full)
            spec_floor = np.percentile(logspec(full).max(axis=0), 95) - 40
            lvl_floor = 20 * np.log10(np.percentile(np.abs(full), 99.5)) - 40
            d = speech_level(win) - speech_level(full)
            edges = [0, *cuts, len(full)]
            dw = [speech_level(win[a:b]) - speech_level(full[a:b]) for a, b in zip(edges, edges[1:])]
            worst_w = max(dw, key=abs)
            bad = abs(d) > SEGMENT_LEVEL_GATE or abs(worst_w) > WINDOW_LEVEL_GATE
            level_fail += bad
            levels.append((voice, si, d, worst_w, bad))
            r = SR * HANDOFF_MS // 1000
            for c, (before, after) in zip(cuts, sides):
                m = handoff(before, after, spec_floor)
                b = handoff(alt[c - r:c + r], full[c - r:c + r], spec_floor)
                rows.append((voice, si, c, m, b))
            for c, _ in E._cuts(plan):           # every place a cut could go
                if SR // 10 <= c <= len(full) - SR // 10:
                    base_rows.append(handoff(alt[c - r:c + r], full[c - r:c + r], spec_floor))
    # A seam is inaudible if its numbers sit inside what re-rendering the
    # same sentence with a new excitation does at word gaps and pauses.
    base = np.array(base_rows)
    gate = np.percentile(base, 95, axis=0) + 0.5
    print(f"seed variation at {len(base)} gaps, 95th pct: level {gate[0] - .5:.2f}  "
          f"timbre {gate[1] - .5:.2f} dB")
    print(f"{'voice':11s} {'sent':>4s} {'seam s':>7s}  hand-off level, timbre dB (seed-to-seed there)")
    for voice, si, c, m, b in rows:
        bad = bool(np.any(m > gate))
        failures += bad
        print(f"{voice:11s} {si:4d} {c / SR:7.2f} {m[0]:8.2f} ({b[0]:4.2f}) {m[1]:6.2f} ({b[1]:4.2f})"
              f"{'  FAIL' if bad else ''}")
        worst = np.maximum(worst, m)
    print(f"worst hand-off: level {worst[0]:.2f} dB, timbre {worst[1]:.2f} dB")
    print(f"\nloudness vs Kokoro's whole decode (gates {SEGMENT_LEVEL_GATE} / {WINDOW_LEVEL_GATE} dB):")
    for voice, si, d, dw, bad in levels:
        if bad:
            print(f"  FAIL {voice} sentence {si}: {d:+.2f} dB overall, worst window {dw:+.2f} dB")
    ds, dws = np.array([x[2] for x in levels]), np.array([x[3] for x in levels])
    print(f"  overall: mean {ds.mean():+.2f}, worst {ds[np.argmax(abs(ds))]:+.2f} dB; "
          f"worst window {dws[np.argmax(abs(dws))]:+.2f} dB")
    failures += level_fail

    # The bug: "...have no" planned alone ends like a sentence.
    voice = args.voices.split(",")[0]
    pack = eng._pack(voice)
    (gs, ps), = eng._segments("Many Windows keyboards have no", voice)
    alone = eng.kokoro.plan(ps, pack, 1.0, gs)
    (gs, ps), = eng._segments(SENTENCES[0], voice)
    whole = eng.kokoro.plan(ps, pack, 1.0, gs)
    # "no" ends where the phoneme string has "nˈO" followed by the space
    # before "Windows key" (+1: plan.tokens starts with BOS).
    no_end = "".join(whole.tokens[1:-1]).index("nˈO ") + len("nˈO") + 1
    sub = type(whole)(whole.graphemes, whole.tokens[:no_end] + [""], whole.pred_dur[:no_end + 1],
                      whole.asr, whole.F0, whole.N, whole.style, whole.har)
    a0, a1 = end_pitch(alone, 2)
    w0, w1 = end_pitch(sub, 2)
    gap_alone = alone.pred_dur[-1] + (alone.frames - alone.span(len(alone.tokens) - 2)[1])
    print(f"\n'no' pitch, start→end of word: alone {a0:.0f}→{a1:.0f} Hz ({a1 / a0 - 1:+.0%}), "
          f"in sentence {w0:.0f}→{w1:.0f} Hz ({w1 / w0 - 1:+.0%})")
    print(f"frames after 'no': alone {int(alone.frames - alone.span(len(alone.tokens) - 2)[1])} "
          f"(end padding), in sentence {int(whole.pred_dur[no_end])} (word gap)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
