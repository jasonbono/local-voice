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
