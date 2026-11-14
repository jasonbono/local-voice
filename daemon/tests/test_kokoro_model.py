"""Windowed decoding against the real model. Loads Kokoro (~10 s), so it only
runs with HARK_MODEL_TESTS=1:

  HARK_MODEL_TESTS=1 uv run --frozen pytest tests/test_kokoro_model.py
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("HARK_MODEL_TESTS") != "1", reason="loads the Kokoro model; set HARK_MODEL_TESTS=1"
)

TEXT = ("Many Windows keyboards have no Windows key on the right side; they have a Menu key "
        "or Fn there instead.")


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    from harkd import engine

    saved = engine.CACHE_DIR
    engine.CACHE_DIR = tmp_path_factory.mktemp("cache")    # keep priors out of ~/Library
    try:
        e = engine.Engine()
        e.warmup()
        yield e
    finally:
        engine.CACHE_DIR = saved


@pytest.fixture(scope="module")
def planned(eng):
    import mlx.core as mx

    (gs, ps), = eng._segments(TEXT, "af_heart")
    mx.random.seed(0)
    return eng.kokoro.plan(ps, eng._pack("af_heart"), 1.0, gs), gs, ps


def test_windowed_decoder_is_in_use(eng):
    assert eng.windowed
    from mlx_audio.tts.models.kokoro.modules import LSTM

    lstms = [m for _, m in eng.model.named_modules() if isinstance(m, LSTM)]
    assert lstms and all(type(m).__name__ == "HarkLSTM" for m in lstms)


def test_plan_and_decoder_match_mlx_audio(eng, planned):
    _, _, ps = planned
    assert eng.kokoro.check(ps, eng._pack("af_heart")) < 1e-5


@pytest.mark.parametrize("voice", ["af_heart", "am_michael"])
@pytest.mark.parametrize("text", ["Yes.", "Hi.", "That is fine by me.", "Chapter two."])
def test_a_sentence_decoded_whole_is_exactly_kokoros(eng, voice, text):
    """A segment that fits one window gets no prior: same audio as
    mlx-audio's whole-chunk synthesis (the prior once made "Yes." 14 dB
    quieter)."""
    import mlx.core as mx
    from harkd.chunker import Chunk

    with eng.lock:
        mx.random.seed(1)
        new = np.concatenate([p for _, p in eng.pieces([Chunk(text, 0)], voice, 1.0)])
        mx.random.seed(1)
        old = eng.synth_locked(text, voice, 1.0, 0)
    assert len(new) == len(old)
    assert np.max(np.abs(new - old)) < 1e-4


def test_a_voice_without_a_prior_still_streams(eng):
    from harkd import chunker, textnorm

    eng._priors.pop("bf_emma", None)
    path = eng._prior_path("bf_emma")
    if path.exists():
        path.unlink()
    assert eng._prior("bf_emma") is None
    chunks = chunker.chunk(textnorm.normalize(TEXT))
    with eng.lock:
        out = np.concatenate([p for _, p in eng.pieces(chunks, "bf_emma", 1.0)])
    assert np.all(np.isfinite(out)) and 0.05 < np.abs(out).max() < 1.5


def test_prior_is_recorded_in_steps(eng):
    eng._priors.pop("bf_emma", None)
    steps = 0
    with eng.lock:
        for _ in eng.prior_steps("bf_emma"):
            steps += 1
    assert steps >= 4                      # plan + one per ~4 s window
    assert eng.has_prior("bf_emma") and eng._prior_path("bf_emma").exists()


def test_plan_and_decode_match_the_pipeline(eng):
    import mlx.core as mx

    pipe = eng._pipeline("a")
    mx.random.seed(3)
    ref = np.array(list(pipe(TEXT, voice="af_heart"))[0].audio).reshape(-1)
    (gs, ps), = eng._segments(TEXT, "af_heart")
    mx.random.seed(3)
    plan = eng.kokoro.plan(ps, eng._pack("af_heart"), 1.0, gs)
    mine = eng.kokoro.decode(plan, 0, plan.frames)
    assert mine.shape == ref.shape
    assert np.max(np.abs(mine - ref)) < 1e-5


def test_shared_statistics_make_windows_exact(eng, planned):
    """Given the whole segment's statistics (held, never eased away), a
    window with 16 frames of context renders its middle like a full decode."""
    plan, _, _ = planned
    full_stats: list = []
    full = eng.kokoro.decode(plan, 0, plan.frames, record=full_stats)
    lo, hi, ctx = 60, 140, 16
    win = eng.kokoro.decode(plan, lo - ctx, hi + ctx, start=full_stats, ease_from=1e9)
    got = win[ctx * 600:(ctx + hi - lo) * 600]
    want = full[lo * 600:hi * 600]
    assert np.max(np.abs(got - want)) < 1e-3 * np.max(np.abs(want))


def test_carried_statistics_are_what_the_next_window_starts_from(eng, planned):
    plan, _, _ = planned
    carry: list = []
    eng.kokoro.decode(plan, 0, 100, carry=carry, carry_at=80.0)
    assert len(carry) == 58
    nxt: list = []
    eng.kokoro.decode(plan, 70, 200, start=carry, ease_from=10.0, carry=nxt, carry_at=100.0)
    assert len(nxt) == 58
    assert all(np.all(np.isfinite(np.array(m))) and np.all(np.array(v) >= 0) for m, v in nxt)


def test_stream_is_finite_and_complete(eng):
    from harkd import chunker, textnorm

    chunks = chunker.chunk(textnorm.normalize(TEXT + " If yours has none, pick another shortcut."))
    with eng.lock:
        out = list(eng.pieces(chunks, "af_heart", 1.0))
    audio = np.concatenate([p for _, p in out])
    assert np.all(np.isfinite(audio)) and 0.05 < np.abs(audio).max() < 1.5
    assert {i for i, _ in out} == set(range(len(chunks)))
    assert len([p for i, p in out if i == 0 and len(p)]) >= 2      # the opener was windowed


def test_prior_is_cached_on_disk(eng):
    path = eng._prior_path("af_heart")
    assert path.exists()
    eng._priors.clear()
    assert len(eng._prior("af_heart")) == 58


def test_baked_kernels_are_what_mlx_audio_computes(eng):
    """Baking folds weight norm into weight_v; mlx-audio still recomputes
    g·v/|v| per call and must get the same kernel back."""
    import mlx.core as mx
    from mlx_audio.tts.models.kokoro.istftnet import ConvWeighted, weight_norm

    convs = [m for _, m in eng.model.decoder.named_modules() if isinstance(m, ConvWeighted)]
    assert convs and all(m.__dict__.get("_hark_baked") for m in convs)
    for m in convs:
        again = weight_norm(m.weight_v, m.weight_g, dim=0)
        assert float(mx.max(mx.abs(again - m.weight_v))) <= 1e-5 * float(mx.max(mx.abs(m.weight_v)))
