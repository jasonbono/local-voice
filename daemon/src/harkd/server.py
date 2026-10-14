"""harkd — local streaming TTS daemon.

Binds to 127.0.0.1 only. Speech streams over a length-prefixed frame
protocol so clients can start playback the moment the first sentence
is synthesized:

    frame := magic(4) length(u32 big-endian) payload
    magic "HKM1" → payload is UTF-8 JSON metadata
    magic "HKA1" → payload is float32-LE PCM at 24 kHz mono

Stream layout for POST /speak:
    HKM1 {"type":"start","sr":24000,"voice":...,"chunks":[{"i","text"}...]}
    per chunk: HKM1 {"type":"chunk","i","samples"}  then one or more HKA1 <pcm>
    HKM1 {"type":"end","samples"}

A chunk is a sentence or a few short ones; its audio arrives in pieces as
it is decoded (the first one fast), and "samples" counts the first piece.

Request body: {"text", "voice"?, "speed"?, "source"?, "via"?}. `source` is
the bundle id of the app the selection came from and `via` how it was read
("ax" or "clipboard"); both are optional, so older apps keep working, and
unknown fields are ignored, so older daemons accept newer apps.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import struct
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncIterator, Iterator, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import chunker, dehyphen, textnorm
from .engine import DEFAULT_VOICE, SAMPLE_RATE, VOICE_IDS, VOICES, Engine

log = logging.getLogger("harkd")

MAGIC_META = b"HKM1"
MAGIC_AUDIO = b"HKA1"

MAX_TEXT_CHARS = 100_000


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # The dehyphenation lexicon takes ~0.1 s to load: do it before serving,
    # off the event loop, so no request pays for it.
    await asyncio.get_running_loop().run_in_executor(None, dehyphen.preload)
    yield


app = FastAPI(title="harkd", docs_url=None, redoc_url=None, lifespan=_lifespan)

_engine: Optional[Engine] = None
_engine_error: Optional[str] = None
_started = time.time()
_last_request = time.monotonic()   # start or end of the latest request
_active = 0                         # requests synthesizing right now

# Each voice's decoder prior (engine.PRIOR_TEXT) takes ~2.5 s to record,
# then lives on disk; until then a voice's openers do without. After
# startup the missing ones for the curated voices are recorded in short
# steps while nobody is listening.
PRIOR_IDLE_S = 10.0


def _load_engine(repo: Optional[str]) -> None:
    global _engine, _engine_error
    try:
        kwargs = {"repo": repo} if repo else {}
        engine = Engine(**kwargs)
        engine.warmup()
        _engine = engine
        log.info("engine warm and ready")
    except Exception as exc:  # pragma: no cover - startup failure path
        _engine_error = f"{type(exc).__name__}: {exc}"
        log.exception("engine failed to load")
        return
    _record_priors(engine)


def _record_priors(engine: Engine) -> None:
    """Record missing voice priors one short step at a time, only while no
    request has run for PRIOR_IDLE_S (runs on the engine-loading thread). A
    request that lands mid-step waits for that step alone (~0.5 s)."""
    if not engine.windowed:
        return
    for v in VOICES:
        if engine.has_prior(v["id"]):
            continue
        steps, done = engine.prior_steps(v["id"]), object()
        while True:
            while _active or time.monotonic() - _last_request < PRIOR_IDLE_S:
                time.sleep(1.0)
            with engine.lock:
                try:
                    if next(steps, done) is done:
                        break
                except Exception:
                    log.exception("could not record the %s prior", v["id"])
                    return


def _frame(magic: bytes, payload: bytes) -> bytes:
    return magic + struct.pack(">I", len(payload)) + payload


def _meta(obj: dict) -> bytes:
    return _frame(MAGIC_META, json.dumps(obj, ensure_ascii=False).encode("utf-8"))


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    voice: str = DEFAULT_VOICE
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    # Bundle id of the source app: a tie-breaker for ambiguous line breaks
    # (Notes never hard-wraps, Preview always does; see lines.source_prior).
    source: str | None = Field(default=None, max_length=256)
    # How the app read the selection ("ax" / "clipboard"); informational.
    via: str | None = Field(default=None, max_length=16)


@app.get("/health")
def health() -> JSONResponse:
    if _engine is not None:
        status = "ok"
    elif _engine_error is not None:
        status = "error"
    else:
        status = "loading"
    return JSONResponse(
        {
            "status": status,
            "error": _engine_error,
            "uptime_s": round(time.time() - _started, 1),
            "sample_rate": SAMPLE_RATE,
        }
    )


@app.get("/voices")
def voices() -> JSONResponse:
    return JSONResponse({"default": DEFAULT_VOICE, "voices": VOICES})


def _validate(req: SpeakRequest) -> list[chunker.Chunk]:
    """CPU-bound (regex over up to 100k chars) — call via run_in_executor."""
    if _engine is None:
        detail = _engine_error or "model still loading"
        raise HTTPException(status_code=503, detail=detail)
    if req.voice not in VOICE_IDS:
        raise HTTPException(status_code=400, detail=f"unknown voice '{req.voice}'")
    log.debug("normalizing %d chars from %s via %s", len(req.text), req.source, req.via)
    text = textnorm.normalize(req.text, req.source)
    chunks = chunker.chunk(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="nothing speakable in text")
    return chunks


@app.post("/speak")
async def speak(req: SpeakRequest) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    chunks = await loop.run_in_executor(None, _validate, req)
    engine = _engine
    assert engine is not None

    pieces = engine.pieces(chunks, req.voice, req.speed)

    async def stream() -> AsyncIterator[bytes]:
        with _busy():
            async for frame in frames():
                yield frame

    async def frames() -> AsyncIterator[bytes]:
        t0 = time.time()
        yield _meta(
            {
                "type": "start",
                "sr": SAMPLE_RATE,
                "voice": req.voice,
                "chunks": [{"i": i, "text": c.text} for i, c in enumerate(chunks)],
            }
        )
        total_samples = 0
        current = -1
        try:
            while (item := await loop.run_in_executor(None, _step, engine, pieces)) is not None:
                i, pcm = item
                if i != current:
                    current = i
                    yield _meta({"type": "chunk", "i": i, "samples": len(pcm)})
                elif not len(pcm):
                    continue
                total_samples += len(pcm)
                yield _frame(MAGIC_AUDIO, pcm.tobytes())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("synthesis failed mid-stream")
            yield _meta({"type": "error", "detail": f"{type(exc).__name__}: {exc}"})
            return
        wall = time.time() - t0
        dur = total_samples / SAMPLE_RATE
        log.info(
            "spoke %d chunks, %.1fs audio in %.2fs (%.0fx realtime), voice=%s",
            len(chunks), dur, wall, dur / wall if wall > 0 else 0, req.voice,
        )
        yield _meta({"type": "end", "samples": total_samples})

    return StreamingResponse(stream(), media_type="application/octet-stream")


@app.post("/wav")
async def wav(req: SpeakRequest, request: Request) -> Response:
    """Whole utterance as a WAV file — for previews, curl, and scripting."""
    loop = asyncio.get_running_loop()
    chunks = await loop.run_in_executor(None, _validate, req)
    engine = _engine
    assert engine is not None

    # One executor job per window: the engine lock is released between them
    # (so /speak isn't starved) and a disconnect stops further synthesis.
    pieces = engine.pieces(chunks, req.voice, req.speed)
    parts: list[np.ndarray] = []
    with _busy():
        while True:
            if await request.is_disconnected():
                raise HTTPException(status_code=499, detail="client disconnected")
            item = await loop.run_in_executor(None, _step, engine, pieces)
            if item is None:
                break
            parts.append(item[1])

    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.concatenate(parts), SAMPLE_RATE, format="WAV")
    return Response(content=buf.getvalue(), media_type="audio/wav")


@contextmanager
def _busy() -> Iterator[None]:
    """Mark a request as synthesizing (event-loop thread only), so background
    prior recording waits for a quiet spell."""
    global _active, _last_request
    _active += 1
    _last_request = time.monotonic()
    try:
        yield
    finally:
        _active -= 1
        _last_request = time.monotonic()


def _step(engine: Engine, pieces: Iterator[tuple[int, np.ndarray]]):
    """Advance a pieces() stream by one unit of model work, under the engine
    lock — blocking, so call it via run_in_executor."""
    with engine.lock:
        return next(pieces, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hark TTS daemon")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--model", default=None, help="HF repo of an MLX Kokoro model")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    threading.Thread(target=_load_engine, args=(args.model,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
