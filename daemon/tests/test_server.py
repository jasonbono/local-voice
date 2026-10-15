"""SpeakRequest compatibility and the source hint, without loading the model."""

import asyncio

import pytest
from pydantic import ValidationError

from harkd import server

LIST = "call the dentist about moving the appointment\nbook flights for the conference in november"


def test_requests_from_older_apps_still_parse():
    req = server.SpeakRequest.model_validate({"text": "Hello", "voice": "af_heart", "speed": 1.0})
    assert req.source is None and req.via is None


def test_unknown_fields_are_ignored():
    req = server.SpeakRequest.model_validate({"text": "Hello", "source": "com.apple.Notes", "future": 1})
    assert req.source == "com.apple.Notes"


@pytest.mark.parametrize("field,limit", [("source", 256), ("via", 16)])
def test_source_and_via_are_length_limited(field, limit):
    server.SpeakRequest.model_validate({"text": "Hello", field: "x" * limit})
    with pytest.raises(ValidationError):
        server.SpeakRequest.model_validate({"text": "Hello", field: "x" * (limit + 1)})


def test_the_source_reaches_normalize(monkeypatch):
    monkeypatch.setattr(server, "_engine", object())       # "loaded"; synthesis is never called
    hinted = server._validate(server.SpeakRequest(text=LIST, source="com.apple.Notes", via="ax"))
    plain = server._validate(server.SpeakRequest(text=LIST))
    assert hinted[0].text.endswith("appointment.")           # Notes never hard-wraps: two items
    assert not any(c.text.endswith("appointment.") for c in plain)


def test_lifespan_preloads_the_lexicon(monkeypatch):
    calls = []
    monkeypatch.setattr(server.dehyphen, "preload", lambda: calls.append(1))

    async def start_and_stop():
        async with server._lifespan(server.app):
            pass

    asyncio.run(start_and_stop())
    assert calls == [1]


# --- /speak framing over windowed pieces ------------------------------------------

class FakeEngine:
    """pieces() as the engine yields them: several per chunk, an empty
    first piece (a silent first window), a silent chunk, trailing pauses."""

    def __init__(self, script):
        import threading

        self.lock = threading.Lock()
        self.script = script

    def pieces(self, chunks, voice, speed):
        import numpy as np

        for i, n in self.script:
            yield i, np.full(n, 0.1, np.float32)


def parse(body: bytes) -> list[tuple[str, object]]:
    import json
    import struct

    out, pos = [], 0
    while pos < len(body):
        magic, n = body[pos:pos + 4], struct.unpack(">I", body[pos + 4:pos + 8])[0]
        payload = body[pos + 8:pos + 8 + n]
        out.append(("meta", json.loads(payload)) if magic == b"HKM1" else ("audio", n // 4))
        pos += 8 + n
    return out


def test_speak_sends_one_chunk_header_then_its_audio(monkeypatch):
    from fastapi.testclient import TestClient

    script = [(0, 0), (0, 100), (0, 50), (0, 0), (1, 0), (2, 30), (2, 0)]
    monkeypatch.setattr(server, "_engine", FakeEngine(script))
    text = "One sentence here. Then a second one! And a third?"
    with TestClient(server.app) as client:
        body = client.post("/speak", json={"text": text}).content
    frames = parse(body)
    assert frames[0][1]["type"] == "start"
    assert frames[-1] == ("meta", {"type": "end", "samples": 180})
    seq = [(k, v["i"] if k == "meta" else v) for k, v in frames[1:-1]]
    # every chunk gets its header and at least one audio frame (possibly
    # empty, as before); later empty pieces are not sent
    assert seq == [("meta", 0), ("audio", 0), ("audio", 100), ("audio", 50),
                   ("meta", 1), ("audio", 0),
                   ("meta", 2), ("audio", 30)]
    assert server._active == 0


def test_wav_joins_every_piece(monkeypatch):
    from fastapi.testclient import TestClient
    import io

    import soundfile as sf

    monkeypatch.setattr(server, "_engine", FakeEngine([(0, 100), (0, 0), (1, 50)]))
    with TestClient(server.app) as client:
        wav = client.post("/wav", json={"text": "One. Two."}).content
    audio, sr = sf.read(io.BytesIO(wav))
    assert sr == 24_000 and len(audio) == 150
    assert server._active == 0
