"""Kokoro synthesis engine on MLX (Apple Silicon).

Speech is planned a whole segment (normally one sentence) at a time and
rendered in windows: a short first window for fast first audio, then windows
that grow with the audio already handed out. See kokoro.py for why the
windows can't be heard.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, Iterator, Sequence

import numpy as np

from .chunker import Chunk, pause_after

log = logging.getLogger("harkd.engine")

DEFAULT_REPO = "mlx-community/Kokoro-82M-bf16"
SAMPLE_RATE = 24_000

FADE_IN_MS = 5
FADE_OUT_MS = 15

# Kokoro pads every segment it synthesizes: ~250–300 ms of digital silence
# plus ~80 ms of noise floor before the speech, and ~300 ms of floor (−55 to
# −70 dB under the speech) plus ~100 ms of digital silence after it. Left in,
# every chunk seam was ~0.9 s + pause — longer than any pause Kokoro makes
# inside a chunk — and the opener's lead added straight to time-to-first-
# audio. Each segment is cut back to a natural margin around its speech.
TRIM_FRAME_MS = 5
TRIM_THRESHOLD_DB = 45      # a frame is speech within this of the segment's
                            # 95th-percentile frame level (scale-invariant)
TRIM_LEAD_MS = 50           # soft onsets (/h/ /f/ /s/) rise below the threshold
TRIM_TAIL_MS = 100          # the last phoneme's natural decay
SILENT_SEGMENT_DBFS = -70   # p95 frame level below this: nothing audible

# MLX keeps freed GPU buffers in a reuse cache that by default may grow to
# ~95% of RAM. Every new sentence length allocates differently sized buffers,
# so an uncapped cache balloons (17 GB seen on a 24 GB Mac), pushing the whole
# system into swap and paging this idle process out between utterances.
# Capping it costs no measurable synthesis speed.
CACHE_LIMIT_BYTES = 256 << 20
# Keep the weights (~330 MB) wired so the first utterance after a long idle
# doesn't have to page them back in.
WIRED_LIMIT_BYTES = 512 << 20

# Window schedule. Time-to-first-audio is the front end over the first
# segment plus decoding the first window, so that window holds only ~1.6 s
# of speech, cut at a pause or a word gap. After it, a window may hold up to
# ramp× the audio already handed out, and a segment that fits its budget is
# decoded whole, with no seam at all. Growing by r each window never stalls
# while r ≤ speed − rate (speed: decoding, × realtime; rate: playback), so
# ramp = RAMP_SAFETY·(speed − ASSUMED_RATE), with speed measured as we go:
# ~8× in Low Power Mode gives RAMP_MAX, a busy GPU at 4× gives ~1.5.
OPENER_S = 1.6              # target speech in the first window
OPENER_RANGE_S = (0.9, 2.6) # where its cut may fall (seconds of speech)
OPENER_PAUSE_S = (1.0, 2.2) # a punctuation pause here beats a word gap
RAMP_MAX = 3.0
RAMP_MIN = 1.0
RAMP_SAFETY = 0.6
ASSUMED_RATE = 1.5          # the HUD plays up to 3×; most listening is ≤ 1.5×
INITIAL_SPEED = 6.0         # × realtime, until the first decodes are timed
MIN_WINDOW_S = 2.0
MAX_WINDOW_S = 12.0         # bounds a window's decode time and memory (~120 MB/s)
MIN_TAIL_S = 1.0            # a segment's last window is never shorter
CONTEXT_FRAMES = 16         # decoded past each window edge, then discarded: the
                            # decoder's reach; at 10 a seam could step ~1.4 dB
XFADE_MS = 20               # windows overlap by this much at a cut
EASE_DELAY_FRAMES = CONTEXT_FRAMES  # a window holds its predecessor's norm
                            # statistics this far past the cut (kokoro.py)
PAUSE_TOKENS = frozenset(",;:.!?—…")
MIN_PAUSE_FRAMES = 3        # a punctuation token this long is a real pause

# Each voice's decoder norm statistics, recorded once from this passage
# (~18 s; one Kokoro segment) and cached on disk — see kokoro.py. Only the
# first window of a sentence that needs several uses them.
PRIOR_TEXT = (
    "Every morning the market opened at dawn, and by the time the sun had "
    "cleared the rooftops the square was crowded with farmers, fishmongers, "
    "and children running errands for their parents. Prices were shouted, "
    "argued over, and settled with a handshake. Nobody kept written records; "
    "they simply remembered."
)
PRIOR_VERSION = 1
CACHE_DIR = Path(os.environ.get("HARK_CACHE_DIR", "~/Library/Caches/Hark")).expanduser()

# Curated voices. Kokoro voice ids encode language + gender in the prefix:
# a=American, b=British; f=female, m=male. lang_code for the G2P pipeline
# is the first letter of the voice id.
VOICES = [
    {"id": "af_heart",    "name": "Heart",    "flag": "🇺🇸", "gender": "F", "blurb": "Warm, natural — the flagship"},
    {"id": "af_bella",    "name": "Bella",    "flag": "🇺🇸", "gender": "F", "blurb": "Bright and expressive"},
    {"id": "af_nicole",   "name": "Nicole",   "flag": "🇺🇸", "gender": "F", "blurb": "Soft-spoken, ASMR-adjacent"},
    {"id": "af_sky",      "name": "Sky",      "flag": "🇺🇸", "gender": "F", "blurb": "Clear and even"},
    {"id": "am_michael",  "name": "Michael",  "flag": "🇺🇸", "gender": "M", "blurb": "Grounded, friendly"},
    {"id": "am_fenrir",   "name": "Fenrir",   "flag": "🇺🇸", "gender": "M", "blurb": "Deep and resonant"},
    {"id": "am_puck",     "name": "Puck",     "flag": "🇺🇸", "gender": "M", "blurb": "Light, quick"},
    {"id": "bf_emma",     "name": "Emma",     "flag": "🇬🇧", "gender": "F", "blurb": "British, composed"},
    {"id": "bf_isabella", "name": "Isabella", "flag": "🇬🇧", "gender": "F", "blurb": "British, warm"},
    {"id": "bm_george",   "name": "George",   "flag": "🇬🇧", "gender": "M", "blurb": "British, classic narrator"},
    {"id": "bm_fable",    "name": "Fable",    "flag": "🇬🇧", "gender": "M", "blurb": "British, storyteller"},
]

VOICE_IDS = {v["id"] for v in VOICES}
DEFAULT_VOICE = "af_heart"

_FRAME = 600                # samples per Kokoro duration frame (kokoro.FRAME_SAMPLES)
FRAME_RATE = SAMPLE_RATE // _FRAME


class Engine:
    """Owns the Kokoro model, per-language G2P pipelines and voice priors.

    MLX generation is not safe to run concurrently — callers must hold
    `self.lock` around every step of pieces() and around synth_locked().
    """

    def __init__(self, repo: str = DEFAULT_REPO):
        self.repo = repo
        self.lock = threading.Lock()
        self._pipelines: dict[str, object] = {}
        self._priors: dict[str, list] = {}
        self._speed = INITIAL_SPEED     # decode speed, × realtime (moving average)

        t0 = time.time()
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model  # deferred: slow import

        from .kokoro import Kokoro

        mx.set_cache_limit(CACHE_LIMIT_BYTES)
        try:
            mx.set_wired_limit(WIRED_LIMIT_BYTES)
        except Exception as exc:  # older macOS / over the system max
            log.warning("could not wire model memory: %s", exc)

        self.model = load_model(repo)
        # Cleared here or by warmup() if the windowed decoder can't reproduce
        # mlx-audio's: then every chunk is synthesized whole, the old way.
        self.windowed = True
        try:
            self.kokoro = Kokoro(self.model)
        except Exception:
            log.exception("windowed decoder unavailable; synthesizing whole chunks")
            self.kokoro = None
            self.windowed = False
        log.info("model %s loaded in %.1fs", repo, time.time() - t0)

    def _pipeline(self, lang_code: str):
        pipe = self._pipelines.get(lang_code)
        if pipe is None:
            from mlx_audio.tts.models.kokoro import KokoroPipeline

            t0 = time.time()
            pipe = KokoroPipeline(lang_code=lang_code, model=self.model, repo_id=self.repo)
            self._pipelines[lang_code] = pipe
            log.info("pipeline '%s' ready in %.2fs", lang_code, time.time() - t0)
        return pipe

    def warmup(self, voice: str = DEFAULT_VOICE) -> None:
        with self.lock:
            self._self_check(voice)
            if self.windowed and self._prior(voice) is None:
                for _ in self.prior_steps(voice):
                    pass
            for _ in self.pieces([Chunk("Ready.", 0)], voice, 1.0):
                pass

    def _self_check(self, voice: str) -> None:
        """Prove the windowed path matches mlx-audio's before using it."""
        if not self.windowed:
            return
        try:
            (_, ps), = self._segments("Checking, one two.", voice)
            err = self.kokoro.check(ps, self._pack(voice))
        except Exception as exc:
            log.exception("windowed decoder self-check crashed")
            err = repr(exc)
        if isinstance(err, float) and err < 1e-4:
            log.info("windowed path matches mlx-audio (max diff %.1g)", err)
            return
        self.windowed = False
        log.error("windowed decoder disagrees with mlx-audio (%s); synthesizing "
                  "whole chunks instead — expect slower first audio", err)

    def _pack(self, voice: str):
        return self._pipeline(voice[0]).load_voice(voice)

    # -- streaming synthesis ---------------------------------------------------

    def pieces(
        self, chunks: Sequence[Chunk], voice: str, speed: float
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Audio for `chunks` as (chunk index, float32 PCM) pieces, in order.
        Each step is one unit of model work (planning a segment and/or one
        decode window) — hold self.lock around every next(). Every chunk
        yields at least once, an empty array if nothing in it is audible;
        its trailing pause comes as the chunk's last piece."""
        if not self.windowed or voice[0] not in "ab":
            for i, c in enumerate(chunks):
                yield i, self.synth_locked(c.text, voice, speed, c.pause_ms)
            return

        pack = self._pack(voice)
        prior = self._prior(voice)
        produced = 0                # samples handed out so far, pauses included

        for i, c in enumerate(chunks):
            audible = False
            join_ms = 0
            for gs, ps in self._segments(c.text, voice):
                plan = self.kokoro.plan(ps, pack, speed, gs)
                seg_audible = False
                for pcm in self._render(plan, prior, lambda: produced):
                    if not len(pcm):
                        continue
                    if audible and not seg_audible:
                        pcm = np.concatenate([_silence(join_ms, speed), pcm])
                    audible = seg_audible = True
                    produced += len(pcm)
                    yield i, pcm
                if seg_audible:
                    join_ms = pause_after(gs)
            tail = _silence(c.pause_ms, speed) if audible else np.zeros(0, np.float32)
            produced += len(tail)
            yield i, tail

    def _segments(self, text: str, voice: str) -> list[tuple[str, str]]:
        """G2P: (graphemes, phonemes) per Kokoro segment, split exactly as
        KokoroPipeline splits — at newlines, and at punctuation to keep each
        segment within the model's 510 phonemes."""
        pipe = self._pipeline(voice[0])
        out = []
        for graphemes in re.split(r"\n+", text.strip()):
            if not graphemes.strip():
                continue
            _, tokens = pipe.g2p(graphemes)
            for gs, ps, _ in pipe.en_tokenize(tokens):
                if not ps:
                    continue
                if len(ps) > 510:
                    log.warning("truncating a %d-phoneme segment to 510", len(ps))
                    ps = ps[:510]
                out.append((gs, ps))
        return out

    def _render(self, plan, prior, produced: Callable[[], int]) -> Iterator[np.ndarray]:
        """Decode one planned segment window by window. Yields each window's
        new audio (possibly empty), edge padding trimmed.

        Neighboring windows both decode the audio around the cut between
        them, and the later one holds the norm statistics the earlier one
        had there through the decoder's reach (kokoro.py), so they render it
        the same way; output crossfades from one to the other over XFADE_MS
        at the cut."""
        from .kokoro import Pool       # deferred: imports MLX

        total = plan.frames * _FRAME
        x = SAMPLE_RATE * XFADE_MS // 1000
        half = x // 2
        ramp_in = np.linspace(0.0, 1.0, x, dtype=np.float32)
        cut = 0
        held: np.ndarray | None = None  # the last window's audio across the cut
        stats = None                    # its norm statistics at the cut
        pool = None                     # the segment's statistics so far
        lead = True                     # leading padding still to trim
        while cut < total:
            nxt = self._next_cut(plan, cut, opener=produced() == 0 and cut == 0,
                                 produced=produced())
            lo = max(0, cut // _FRAME - CONTEXT_FRAMES)
            hi = min(plan.frames, -(-nxt // _FRAME) + CONTEXT_FRAMES)
            last = nxt >= total
            carry = None if last else []
            pool_out = None if last else []
            t0 = time.perf_counter()
            audio = self.kokoro.decode(
                plan, lo, hi,
                # a segment decoded whole is exactly Kokoro's; only a short
                # first window needs the prior to steady its statistics
                prior=None if last and cut == 0 else prior,
                pool=pool, pool_out=pool_out,
                start=stats, ease_from=cut / _FRAME - lo + EASE_DELAY_FRAMES,
                carry=carry, carry_at=nxt / _FRAME - lo,
            )
            stats = carry
            if pool_out is not None:
                pool = Pool(pool_out, (pool.frames if pool else 0) + hi - lo)
            wall = time.perf_counter() - t0
            if wall > 0 and hi - lo >= FRAME_RATE:     # tiny windows are all overhead
                speed = (hi - lo) / FRAME_RATE / wall
                self._speed += 0.3 * (speed - self._speed)
            log.debug("window %d-%d of %d frames in %.0f ms (%.1fx realtime)",
                      lo, hi, plan.frames, 1000 * wall, self._speed)
            base = lo * _FRAME
            start = cut - half if held is not None else cut
            end = nxt - half if nxt < total else total
            piece = audio[start - base:end - base].copy()
            if held is not None:
                piece[:x] = held * ramp_in[::-1] + piece[:x] * ramp_in
            held = audio[nxt - half - base:nxt + half - base].copy() if nxt < total else None
            if lead or nxt >= total:
                trimmed = trim_silence(piece, lead=lead, tail=nxt >= total)
                if lead and len(trimmed):
                    lead = False
                piece = trimmed
            yield piece
            cut = nxt

    def _next_cut(self, plan, cut: int, opener: bool, produced: int) -> int:
        """Sample where the window starting at `cut` should end."""
        total = plan.frames * _FRAME
        tail = int(MIN_TAIL_S * SAMPLE_RATE)
        if opener:
            speech = plan.span(1)[0] * _FRAME if len(plan.tokens) > 2 else 0
            lo, hi = (speech + int(s * SAMPLE_RATE) for s in OPENER_RANGE_S)
            if total <= hi + tail:
                return total
            target = speech + int(OPENER_S * SAMPLE_RATE)
            p_lo, p_hi = (speech + int(s * SAMPLE_RATE) for s in OPENER_PAUSE_S)
            pauses = [c for c, pause in _cuts(plan) if pause and p_lo <= c <= p_hi]
            gaps = [c for c, _ in _cuts(plan) if lo <= c <= hi]
            for found in (pauses, gaps):
                if found:
                    return min(found, key=lambda c: abs(c - target))
            return target
        ramp = min(max(RAMP_SAFETY * (self._speed - ASSUMED_RATE), RAMP_MIN), RAMP_MAX)
        budget = int(min(max(ramp * produced, MIN_WINDOW_S * SAMPLE_RATE),
                         MAX_WINDOW_S * SAMPLE_RATE))
        if total - cut <= budget + tail:
            return total
        lo, hi = cut + budget // 2, cut + budget
        found = [(pause, c) for c, pause in _cuts(plan) if lo <= c <= hi]
        nxt = max(found)[1] if found else hi
        return total if total - nxt < tail else nxt

    # -- voice priors ----------------------------------------------------------

    def _prior(self, voice: str):
        """The voice's decoder norm statistics, from memory or disk; None
        until prior_steps() has recorded them (an opener then steadies
        itself on its own statistics alone)."""
        prior = self._priors.get(voice)
        if prior is None and self.kokoro is not None:
            stats = _load_stats(self._prior_path(voice), self.kokoro.norms)
            if stats is not None:
                import mlx.core as mx

                prior = self._priors[voice] = [(mx.array(m), mx.array(v)) for m, v in stats]
        return prior

    def has_prior(self, voice: str) -> bool:
        return self._prior(voice) is not None

    def prior_steps(self, voice: str) -> Iterator[None]:
        """Record and cache the voice's prior from PRIOR_TEXT, ~0.5 s of
        work per step (once per voice per machine) — hold self.lock around
        every next()."""
        t0 = time.time()
        (gs, ps), = self._segments(PRIOR_TEXT, voice)
        plan = self.kokoro.plan(ps, self._pack(voice), 1.0, gs)
        yield
        for stats in self.kokoro.record_prior(plan):
            if stats is None:
                yield
        _save_stats(self._prior_path(voice), stats)
        self._priors[voice] = _to_mx(stats)
        log.info("recorded the %s prior in %.1fs", voice, time.time() - t0)

    def _prior_path(self, voice: str) -> Path:
        try:
            from importlib.metadata import version

            mlx_audio = version("mlx-audio")
        except Exception:
            mlx_audio = "unknown"
        key = json.dumps([PRIOR_VERSION, self.repo, mlx_audio, PRIOR_TEXT, voice])
        digest = hashlib.sha256(key.encode()).hexdigest()[:16]
        return CACHE_DIR / "norm-priors" / f"{voice}-{digest}.npz"

    # -- whole-chunk synthesis (fallback) --------------------------------------

    def synth_locked(self, text: str, voice: str, speed: float, pause_ms: int) -> np.ndarray:
        """Synthesize one chunk whole → float32 PCM at 24 kHz, edge padding
        trimmed, followed by `pause_ms` of silence. Caller holds self.lock.
        The fallback when the windowed decoder can't be used."""
        lang_code = voice[0]
        pipe = self._pipeline(lang_code)
        # The pipeline splits text at newlines and splits any piece over 510
        # phonemes at punctuation. Each segment comes padded on both ends, so
        # trim each one and give every join the pause its punctuation calls for.
        parts: list[np.ndarray] = []
        join_ms = 0
        for result in pipe(text, voice=voice, speed=speed):
            seg = trim_silence(np.asarray(result.audio, dtype=np.float32).reshape(-1))
            if not len(seg):
                continue
            if parts:
                parts.append(_silence(join_ms, speed))
            parts.append(seg)
            join_ms = pause_after(result.graphemes)
        if not parts:
            return np.zeros(0, dtype=np.float32)
        parts.append(_silence(pause_ms, speed))
        return np.concatenate(parts)


def _cuts(plan) -> list[tuple[int, bool]]:
    """Places a window may end, as (sample, is_pause): the middle of each
    word gap, or of a punctuation pause (where a seam falls in silence)."""
    out = []
    for i in range(1, len(plan.tokens) - 1):
        tok = plan.tokens[i]
        if tok == " " or tok in PAUSE_TOKENS:
            s, e = plan.span(i)
            pause = tok in PAUSE_TOKENS and e - s >= MIN_PAUSE_FRAMES
            out.append(((s + e) * _FRAME // 2, pause))
    return out


def _silence(pause_ms: int, speed: float) -> np.ndarray:
    """Seam silence, scaled with speed like Kokoro's own in-chunk pauses."""
    return np.zeros(int(SAMPLE_RATE * pause_ms / 1000 / speed), dtype=np.float32)


def trim_silence(pcm: np.ndarray, lead: bool = True, tail: bool = True) -> np.ndarray:
    """Cut a synthesized segment's leading/trailing padding down to
    TRIM_LEAD_MS / TRIM_TAIL_MS around its speech, and fade the new edges so
    the cut can't click. `lead`/`tail` pick the ends to trim (a window in
    the middle of a segment has padding on neither). Returns a new float32
    array; empty if the segment holds nothing audible. Interior pauses are
    left alone."""
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    frame = SAMPLE_RATE * TRIM_FRAME_MS // 1000
    n = len(pcm) // frame
    if n == 0:
        return pcm.copy()
    frames = pcm[: n * frame].reshape(n, frame)
    level_db = 10 * np.log10(np.maximum(np.mean(frames * frames, axis=1), 1e-20))
    ref_db = np.percentile(level_db, 95)
    if ref_db < SILENT_SEGMENT_DBFS:
        return np.zeros(0, dtype=np.float32)
    speech = np.flatnonzero(level_db >= ref_db - TRIM_THRESHOLD_DB)
    start = max(0, speech[0] * frame - SAMPLE_RATE * TRIM_LEAD_MS // 1000) if lead else 0
    end = min(len(pcm), (speech[-1] + 1) * frame + SAMPLE_RATE * TRIM_TAIL_MS // 1000) if tail else len(pcm)
    out = pcm[start:end].copy()
    fade_in = SAMPLE_RATE * FADE_IN_MS // 1000 if lead else 0
    fade_out = SAMPLE_RATE * FADE_OUT_MS // 1000 if tail else 0
    if len(out) > fade_in + fade_out:
        if fade_in:
            out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if fade_out:
            out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return out


def _to_mx(stats):
    import mlx.core as mx

    return [(mx.array(m), mx.array(v)) for m, v in stats]


def _load_stats(path: Path, expected: int) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """A cached prior, or None if missing, unreadable, corrupt, or recorded
    for a decoder with a different number of norms."""
    try:
        with np.load(path) as z:
            n = len(z.files) // 2
            stats = [(z[f"m{i}"], z[f"v{i}"]) for i in range(n)]
    except FileNotFoundError:
        return None
    except Exception as exc:
        log.warning("ignoring unreadable prior %s: %s", path, exc)
        return None
    if len(stats) != expected or not all(
        np.all(np.isfinite(m)) and np.all(np.isfinite(v)) and np.all(v >= 0) for m, v in stats
    ):
        log.warning("ignoring corrupt or mismatched prior %s", path)
        return None
    return stats


def _save_stats(path: Path, stats: list[tuple[np.ndarray, np.ndarray]]) -> None:
    arrays = {}
    for i, (m, v) in enumerate(stats):
        arrays[f"m{i}"], arrays[f"v{i}"] = m, v
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    except OSError as exc:  # read-only home, full disk: just recompute next time
        log.warning("could not cache prior at %s: %s", path, exc)
