"""Kokoro synthesis engine on MLX (Apple Silicon)."""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from .chunker import pause_after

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


class Engine:
    """Owns the Kokoro model and per-language pipelines.

    MLX generation is not safe to run concurrently — callers must hold
    `self.lock` around synth() calls.
    """

    def __init__(self, repo: str = DEFAULT_REPO):
        self.repo = repo
        self.lock = threading.Lock()
        self._pipelines: dict[str, object] = {}

        t0 = time.time()
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model  # deferred: slow import

        mx.set_cache_limit(CACHE_LIMIT_BYTES)
        try:
            mx.set_wired_limit(WIRED_LIMIT_BYTES)
        except Exception as exc:  # older macOS / over the system max
            log.warning("could not wire model memory: %s", exc)

        self.model = load_model(repo)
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
            self.synth_locked("Ready.", voice, 1.0, pause_ms=0)

    def synth_locked(self, text: str, voice: str, speed: float, pause_ms: int) -> np.ndarray:
        """Synthesize one chunk → float32 PCM at 24 kHz, edge padding trimmed,
        followed by `pause_ms` of silence. Caller holds self.lock."""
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


def _silence(pause_ms: int, speed: float) -> np.ndarray:
    """Seam silence, scaled with speed like Kokoro's own in-chunk pauses."""
    return np.zeros(int(SAMPLE_RATE * pause_ms / 1000 / speed), dtype=np.float32)


def trim_silence(pcm: np.ndarray) -> np.ndarray:
    """Cut a synthesized segment's leading/trailing padding down to
    TRIM_LEAD_MS / TRIM_TAIL_MS around its speech, and fade the new edges so
    the cut can't click. Returns a new float32 array; empty if the segment
    holds nothing audible. Interior pauses are left alone."""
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
    start = max(0, speech[0] * frame - SAMPLE_RATE * TRIM_LEAD_MS // 1000)
    end = min(len(pcm), (speech[-1] + 1) * frame + SAMPLE_RATE * TRIM_TAIL_MS // 1000)
    out = pcm[start:end].copy()
    fade_in = SAMPLE_RATE * FADE_IN_MS // 1000
    fade_out = SAMPLE_RATE * FADE_OUT_MS // 1000
    if len(out) > fade_in + fade_out:
        out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return out
