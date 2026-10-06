"""Kokoro synthesis engine on MLX (Apple Silicon)."""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

log = logging.getLogger("harkd.engine")

DEFAULT_REPO = "mlx-community/Kokoro-82M-bf16"
SAMPLE_RATE = 24_000

FADE_IN_MS = 5
FADE_OUT_MS = 15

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
        """Synthesize one chunk → float32 PCM at 24 kHz. Caller holds self.lock."""
        lang_code = voice[0]
        pipe = self._pipeline(lang_code)
        parts: list[np.ndarray] = []
        for result in pipe(text, voice=voice, speed=speed):
            parts.append(np.asarray(result.audio, dtype=np.float32).reshape(-1))
        if not parts:
            return np.zeros(0, dtype=np.float32)
        pcm = np.concatenate(parts) if len(parts) > 1 else parts[0]
        return _postprocess(pcm, pause_ms)


def _postprocess(pcm: np.ndarray, pause_ms: int) -> np.ndarray:
    """Fade edges to kill boundary clicks; append inter-chunk silence."""
    pcm = pcm.copy()
    fade_in = int(SAMPLE_RATE * FADE_IN_MS / 1000)
    fade_out = int(SAMPLE_RATE * FADE_OUT_MS / 1000)
    if len(pcm) > fade_in + fade_out:
        pcm[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        pcm[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    if pause_ms > 0:
        pcm = np.concatenate([pcm, np.zeros(int(SAMPLE_RATE * pause_ms / 1000), dtype=np.float32)])
    return pcm
