"""Keyed cassette matching (``match="keyed"``): a request is answered by an equal recorded
one wherever it is in the file, so concurrent calls replay in any order."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest

from kit.testing.cassettes import Cassette, CassetteMismatch, CassetteTransport, request_key

URL = "http://127.0.0.1:11434/v1/chat/completions"


def interaction(prompt: str, answer: str) -> dict[str, Any]:
    return {
        "request": {"method": "POST", "url": URL, "body": {"messages": [prompt]}},
        "response": {"status": 200, "body": {"answer": answer}},
    }


def cassette(tmp_path: Path, *pairs: tuple[str, str], meta: Any = None) -> Path:
    path = tmp_path / "keyed.json"
    data: dict[str, Any] = {
        "source": "recorded",
        "interactions": [interaction(p, a) for p, a in pairs],
    }
    if meta is not None:
        data["meta"] = meta
    path.write_text(json.dumps(data))
    return path


async def ask(client: httpx2.AsyncClient, prompt: str) -> str:
    response = await client.post(URL, json={"messages": [prompt]})
    return response.json()["answer"]


async def test_any_order_and_concurrent(tmp_path: Path) -> None:
    t = CassetteTransport(
        cassette(tmp_path, ("a", "A"), ("b", "B"), ("c", "C")), mode="replay", match="keyed"
    )
    async with httpx2.AsyncClient(transport=t) as client:
        assert await ask(client, "c") == "C"
        answers = await asyncio.gather(ask(client, "b"), ask(client, "a"))
    assert answers == ["B", "A"]
    t.finish()
    assert t.remaining == 0


async def test_equal_requests_answered_in_recorded_order(tmp_path: Path) -> None:
    path = cassette(tmp_path, ("same", "first"), ("other", "X"), ("same", "second"))
    t = CassetteTransport(path, mode="replay", match="keyed")
    async with httpx2.AsyncClient(transport=t) as client:
        got = [await ask(client, "same"), await ask(client, "other"), await ask(client, "same")]
    assert got == ["first", "X", "second"]
    t.finish()


async def test_missing_request_fails_and_is_kept(tmp_path: Path) -> None:
    t = CassetteTransport(cassette(tmp_path, ("a", "A")), mode="replay", match="keyed")
    async with httpx2.AsyncClient(transport=t) as client:
        with pytest.raises(CassetteMismatch, match="no equal request recorded"):
            await ask(client, "changed prompt")
        assert await ask(client, "a") == "A"
        with pytest.raises(CassetteMismatch, match="all already played"):
            await ask(client, "a")
    assert len(t.failures) == 2
    with pytest.raises(CassetteMismatch):
        t.finish()


async def test_unplayed_interactions_fail_finish(tmp_path: Path) -> None:
    t = CassetteTransport(cassette(tmp_path, ("a", "A"), ("b", "B")), mode="replay", match="keyed")
    async with httpx2.AsyncClient(transport=t) as client:
        assert await ask(client, "b") == "B"
    assert t.remaining == 1
    with pytest.raises(CassetteMismatch, match="1 of 2 interaction"):
        t.finish()


def test_key_ignores_json_key_order_and_credentials() -> None:
    from kit.testing.cassettes import RecordedRequest

    one = RecordedRequest(method="post", url=URL + "?b=2&a=1&key=s1", body={"x": 1, "y": [1, 2]})
    two = RecordedRequest(method="POST", url=URL + "?a=1&b=2&key=s2", text='{"y": [1, 2], "x": 1}')
    other = RecordedRequest(method="POST", url=URL, body={"x": 1, "y": [2, 1]})
    assert request_key(one) == request_key(two)
    assert request_key(one) != request_key(other)


def test_meta_round_trips(tmp_path: Path) -> None:
    path = cassette(tmp_path, ("a", "A"), meta={"prompts": {"p": "v1"}})
    loaded = Cassette.load(path)
    assert loaded.meta == {"prompts": {"p": "v1"}}
    loaded.dump(tmp_path / "again.json")
    assert Cassette.load(tmp_path / "again.json").meta == {"prompts": {"p": "v1"}}


async def test_record_then_keyed_replay(tmp_path: Path) -> None:
    def live(request: httpx2.Request) -> httpx2.Response:
        prompt = json.loads(request.content)["messages"][0]
        return httpx2.Response(200, json={"answer": prompt.upper()})

    path = tmp_path / "rec.json"
    rec = CassetteTransport(
        path, mode="record", match="keyed", live_transport=httpx2.MockTransport(live)
    )
    async with httpx2.AsyncClient(transport=rec) as client:
        await asyncio.gather(ask(client, "x"), ask(client, "y"))
    rec.cassette.meta = {"note": "kept"}
    rec.finish()
    replay = CassetteTransport(path, mode="replay", match="keyed")
    async with httpx2.AsyncClient(transport=replay) as client:
        assert [await ask(client, "y"), await ask(client, "x")] == ["Y", "X"]
    replay.finish()
    assert replay.cassette.meta == {"note": "kept"}
