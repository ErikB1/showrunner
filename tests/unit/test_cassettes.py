"""Cassette replay/record, driven both directly and through the three real provider SDKs."""

from __future__ import annotations

import json
import socket
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import openai
import pytest
import yaml
from google import genai
from google.genai import types as genai_types

from kit.testing.cassettes import (
    REDACTED,
    Cassette,
    CassetteError,
    CassetteMismatch,
    CassetteTransport,
    SSEEvent,
    cassette_mode,
    normalize_url,
    parse_sse,
    render_sse,
    scrub,
)

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"


def write(tmp_path: Path, data: dict[str, Any], name: str = "c.yaml") -> Path:
    p = tmp_path / name
    if name.endswith(".json"):
        p.write_text(json.dumps(data))
    else:
        p.write_text(yaml.safe_dump(data, sort_keys=False))
    return p


def anthropic_message(text: str = "pong") -> dict[str, Any]:
    return {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 3},
    }


ANTHROPIC_BODY = {
    "model": "claude-test",
    "max_tokens": 16,
    "messages": [{"role": "user", "content": "ping"}],
}


#: The SDK sends this header; it is a matched semantic header, so cassettes must carry it.
ANTHROPIC_VERSION = anthropic.AsyncAnthropic(api_key="x").default_headers["anthropic-version"]
HDRS = {"anthropic-version": str(ANTHROPIC_VERSION)}


def anthropic_cassette(**extra: Any) -> dict[str, Any]:
    return {
        "version": 1,
        "provider": "anthropic",
        "scenario": "unit",
        "source": "authored-from-docs",
        "interactions": [
            {
                "request": {
                    "method": "POST",
                    "url": ANTHROPIC_URL,
                    "headers": HDRS,
                    "body": ANTHROPIC_BODY,
                },
                "response": {
                    "status": 200,
                    "headers": {"request-id": "req_abc"},
                    "body": anthropic_message(),
                },
            }
        ],
        **extra,
    }


def anthropic_client(transport: CassetteTransport) -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(
        api_key="sk-ant-test",
        http_client=httpx2.AsyncClient(transport=transport),
        max_retries=0,
    )


# ---------------------------------------------------------------------- real SDK replay


async def test_anthropic_sdk_json_replay(tmp_path: Path) -> None:
    t = CassetteTransport(write(tmp_path, anthropic_cassette()))
    msg = await anthropic_client(t).messages.create(**ANTHROPIC_BODY)
    assert msg.content[0].text == "pong"
    assert msg.usage.input_tokens == 12
    assert t.source == "authored-from-docs"
    t.finish()


async def test_anthropic_sdk_sse_replay(tmp_path: Path) -> None:
    def ev(name: str, data: dict[str, Any]) -> dict[str, Any]:
        return {"event": name, "data": {"type": name, **data}}

    start = anthropic_message("")
    start.update(content=[], stop_reason=None)
    sse = [
        ev("message_start", {"message": start}),
        ev("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ev("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Hel"}}),
        ev("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "lo"}}),
        ev("content_block_stop", {"index": 0}),
        ev(
            "message_delta",
            {
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
        ),
        ev("message_stop", {}),
    ]
    data = anthropic_cassette()
    data["interactions"][0]["request"]["body"] = {**ANTHROPIC_BODY, "stream": True}
    data["interactions"][0]["response"] = {"status": 200, "sse": sse}
    t = CassetteTransport(write(tmp_path, data))
    stream = await anthropic_client(t).messages.create(**ANTHROPIC_BODY, stream=True)
    texts = [
        e.delta.text
        async for e in stream
        if e.type == "content_block_delta" and e.delta.type == "text_delta"
    ]
    assert texts == ["Hel", "lo"]
    t.finish()


async def test_openai_sdk_sse_replay_with_done_sentinel(tmp_path: Path) -> None:
    body = {"model": "gpt-test", "messages": [{"role": "user", "content": "hi"}], "stream": True}

    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "data": {
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-test",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
        }

    data = {
        "source": "authored-from-docs",
        "interactions": [
            {
                "request": {"method": "POST", "url": OPENAI_URL, "body": body},
                "response": {
                    "status": 200,
                    "sse": [
                        chunk({"role": "assistant", "content": "Hi"}),
                        chunk({"content": " there"}),
                        chunk({}, "stop"),
                        {"data_text": "[DONE]"},
                    ],
                },
            }
        ],
    }
    t = CassetteTransport(write(tmp_path, data))
    client = openai.AsyncOpenAI(
        api_key="sk-test", http_client=httpx2.AsyncClient(transport=t), max_retries=0
    )
    stream = await client.chat.completions.create(
        model="gpt-test", messages=[{"role": "user", "content": "hi"}], stream=True
    )
    parts = [c.choices[0].delta.content async for c in stream if c.choices[0].delta.content]
    assert "".join(parts) == "Hi there"
    t.finish()


async def test_gemini_sdk_replay_ignores_api_key_header(tmp_path: Path) -> None:
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    data = {
        "source": "authored-from-docs",
        "interactions": [
            {
                "request": {
                    "method": "POST",
                    "url": url,
                    "body": {"contents": [{"parts": [{"text": "hi"}], "role": "user"}]},
                },
                "response": {
                    "status": 200,
                    "body": {
                        "candidates": [
                            {
                                "content": {"role": "model", "parts": [{"text": "hello"}]},
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 2,
                            "candidatesTokenCount": 1,
                            "totalTokenCount": 3,
                        },
                    },
                },
            }
        ],
    }
    t = CassetteTransport(write(tmp_path, data))
    client = genai.Client(
        api_key="AIza-test",
        http_options=genai_types.HttpOptions(
            api_version="v1beta", httpx_async_client=httpx2.AsyncClient(transport=t)
        ),
    )
    resp = await client.aio.models.generate_content(model="gemini-test", contents="hi")
    assert resp.text == "hello"
    t.finish()


async def test_sdk_error_status_replayed(tmp_path: Path) -> None:
    data = anthropic_cassette()
    data["interactions"][0]["response"] = {
        "status": 429,
        "headers": {"retry-after": "3"},
        "body": {"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}},
    }
    t = CassetteTransport(write(tmp_path, data))
    with pytest.raises(anthropic.RateLimitError) as ei:
        await anthropic_client(t).messages.create(**ANTHROPIC_BODY)
    assert ei.value.response.headers["retry-after"] == "3"
    t.finish()


async def test_simulated_timeout(tmp_path: Path) -> None:
    data = anthropic_cassette()
    data["interactions"][0].pop("response")
    data["interactions"][0]["error"] = "timeout"
    t = CassetteTransport(write(tmp_path, data))
    with pytest.raises(anthropic.APITimeoutError):
        await anthropic_client(t).messages.create(**ANTHROPIC_BODY)
    t.finish()


# ---------------------------------------------------------------------- strictness


async def test_body_mismatch_fails_with_readable_diff(tmp_path: Path) -> None:
    t = CassetteTransport(write(tmp_path, anthropic_cassette()))
    with pytest.raises(anthropic.APIConnectionError):  # the SDK wraps transport errors...
        await anthropic_client(t).messages.create(
            model="claude-test", max_tokens=16, messages=[{"role": "user", "content": "PONG?"}]
        )
    with pytest.raises(CassetteMismatch) as ei:  # ...so finish() re-raises the real cause
        t.finish()
    msg = str(ei.value)
    assert "request #1 does not match" in msg
    assert '-      "content": "ping",' in msg
    assert '+      "content": "PONG?",' in msg


def test_url_and_method_mismatch(tmp_path: Path) -> None:
    t = CassetteTransport(write(tmp_path, anthropic_cassette()))
    with httpx2.Client(transport=t) as c, pytest.raises(CassetteMismatch) as ei:
        c.get("https://api.anthropic.com/v1/models?b=2&a=1")
    assert "method: expected POST, got GET" in str(ei.value)
    assert "url: expected https://api.anthropic.com/v1/messages" in str(ei.value)


def test_extra_request_fails(tmp_path: Path) -> None:
    t = CassetteTransport(write(tmp_path, anthropic_cassette()))
    with httpx2.Client(transport=t) as c:
        assert c.post(ANTHROPIC_URL, json=ANTHROPIC_BODY, headers=HDRS).status_code == 200
        with pytest.raises(CassetteMismatch, match="unexpected request #2"):
            c.post(ANTHROPIC_URL, json=ANTHROPIC_BODY, headers=HDRS)


def test_unplayed_interactions_fail_finish(tmp_path: Path) -> None:
    data = anthropic_cassette()
    data["interactions"].append(data["interactions"][0])
    t = CassetteTransport(write(tmp_path, data))
    with httpx2.Client(transport=t) as c:
        c.post(ANTHROPIC_URL, json=ANTHROPIC_BODY, headers=HDRS)
    with pytest.raises(CassetteMismatch, match="1 of 2 interaction"):
        t.finish()


def test_json_key_order_and_whitespace_ignored(tmp_path: Path) -> None:
    t = CassetteTransport(write(tmp_path, anthropic_cassette()))
    reordered = (
        '{ "messages": [{"content": "ping", "role": "user"}], "max_tokens": 16,'
        ' "model": "claude-test" }'
    )
    with httpx2.Client(transport=t) as c:
        r = c.post(
            ANTHROPIC_URL,
            content=reordered,
            headers={"content-type": "application/json", "x-api-key": "whatever", **HDRS},
        )
    assert r.json()["id"] == "msg_01"
    assert r.headers["request-id"] == "req_abc"
    t.finish()


def test_json_cassette_file_loads(tmp_path: Path) -> None:
    t = CassetteTransport(write(tmp_path, anthropic_cassette(), "c.json"))
    with httpx2.Client(transport=t) as c:
        assert c.post(ANTHROPIC_URL, json=ANTHROPIC_BODY, headers=HDRS).status_code == 200
    t.finish()


def test_missing_cassette_explains_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(CassetteError, match="authored-from-docs"):
        CassetteTransport(tmp_path / "nope.yaml")


def test_interaction_needs_response_xor_error(tmp_path: Path) -> None:
    data = anthropic_cassette()
    data["interactions"][0]["error"] = "timeout"
    with pytest.raises(ValueError, match="exactly one"):
        Cassette.load(write(tmp_path, data))


def test_normalize_url_drops_credentials_and_sorts_query() -> None:
    assert normalize_url("https://H.com/p?key=SECRET&b=2&a=1") == "https://h.com/p?a=1&b=2"


def test_mode_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SHOWRUNNER_CASSETTES", raising=False)
    assert cassette_mode() == "replay"
    monkeypatch.setenv("SHOWRUNNER_CASSETTES", "record")
    assert cassette_mode() == "record"
    monkeypatch.setenv("SHOWRUNNER_CASSETTES", "capture")
    assert cassette_mode() == "capture"
    monkeypatch.setenv("SHOWRUNNER_CASSETTES", "bogus")
    with pytest.raises(CassetteError):
        cassette_mode()


# ---------------------------------------------------------------------- SSE helpers


def test_sse_parse_render_round_trip() -> None:
    text = (
        ": keep-alive comment\n\n"
        'event: message_start\ndata: {"a": 1}\n\n'
        "data: line one\ndata: line two\n\n"
        "id: 7\ndata: [DONE]\n\n"
    )
    events = parse_sse(text)
    assert events == [
        SSEEvent(event="message_start", data={"a": 1}),
        SSEEvent(data_text="line one\nline two"),
        SSEEvent(id="7", data_text="[DONE]"),
    ]
    assert parse_sse(render_sse(events)) == events


# ---------------------------------------------------------------------- recording


SECRET = "sk-ant-api03-SUPERSECRET"


def _live_handler(request: httpx2.Request) -> httpx2.Response:
    if request.headers.get("accept") == "text/event-stream":
        body = 'event: ping\ndata: {"n": 1}\n\ndata: [DONE]\n\n'
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)
    return httpx2.Response(
        429,
        headers={
            "retry-after": "5",
            "set-cookie": "session=abc",
            "request-id": "req_1",
            "anthropic-organization-id": "org-123",
        },
        json={"error": {"message": f"key {SECRET} is rate limited"}},
    )


async def test_record_mode_scrubs_and_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    path = tmp_path / "rec.yaml"
    rec = CassetteTransport(
        path,
        mode="record",
        live_transport=httpx2.MockTransport(_live_handler),
        provider="anthropic",
        scenario="unit",
    )
    async with httpx2.AsyncClient(transport=rec) as c:
        r1 = await c.post(
            ANTHROPIC_URL + "?key=" + SECRET,
            json=ANTHROPIC_BODY,
            headers={
                "x-api-key": SECRET,
                "authorization": f"Bearer {SECRET}",
                **HDRS,
            },
        )
        r2 = await c.post(
            ANTHROPIC_URL,
            json={**ANTHROPIC_BODY, "stream": True},
            headers={"accept": "text/event-stream"},
        )
    assert r1.status_code == 429  # the live answer is passed through while recording
    assert r2.text.startswith("event: ping")
    rec.finish()

    text = path.read_text()
    assert SECRET not in text
    assert "<REDACTED>" in text  # the key echoed in the body was replaced
    for leaked in ("x-api-key", "authorization", "set-cookie", "org-123", "key="):
        assert leaked not in text
    saved = Cassette.load(path)
    assert saved.source == "recorded"
    assert saved.provider == "anthropic"
    first, second = saved.interactions
    assert first.request.headers == {
        "accept": "*/*",
        "content-type": "application/json",
        **HDRS,
    }
    assert first.response is not None
    assert first.response.headers["retry-after"] == "5"
    assert second.response is not None
    assert second.response.sse == [
        SSEEvent(event="ping", data={"n": 1}),
        SSEEvent(data_text="[DONE]"),
    ]

    # and the recording replays strictly
    replay = CassetteTransport(path, mode="replay")
    async with httpx2.AsyncClient(transport=replay) as c:
        r1 = await c.post(ANTHROPIC_URL, json=ANTHROPIC_BODY, headers=HDRS)
        r2 = await c.post(ANTHROPIC_URL, json={**ANTHROPIC_BODY, "stream": True})
    assert r1.status_code == 429
    assert r1.headers["retry-after"] == "5"
    assert parse_sse(r2.text)[0].data == {"n": 1}
    replay.finish()


def test_record_mode_records_transport_errors(tmp_path: Path) -> None:
    def boom(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    path = tmp_path / "err.yaml"
    rec = CassetteTransport(path, mode="record", live_transport=httpx2.MockTransport(boom))
    with httpx2.Client(transport=rec) as c, pytest.raises(httpx2.ConnectError):
        c.post(ANTHROPIC_URL, json=ANTHROPIC_BODY, headers=HDRS)
    rec.finish()
    assert Cassette.load(path).interactions[0].error == "connect"


# ---------------------------------------------------------------------- offline guard


def test_network_is_blocked_in_tests() -> None:
    with pytest.raises(RuntimeError, match="network access in tests is disabled"):
        socket.create_connection(("127.0.0.1", 9), timeout=0.1)


# ---------------------------------------------------------- review fixes (MINOR 17, MAJOR 6)


def test_source_is_required(tmp_path: Path) -> None:
    data = anthropic_cassette()
    del data["source"]
    with pytest.raises(ValueError, match="source"):
        Cassette.load(write(tmp_path, data))


def test_semantic_header_mismatch_fails(tmp_path: Path) -> None:
    t = CassetteTransport(write(tmp_path, anthropic_cassette()))
    with httpx2.Client(transport=t) as c, pytest.raises(CassetteMismatch) as ei:
        c.post(
            ANTHROPIC_URL,
            json=ANTHROPIC_BODY,
            headers={**HDRS, "anthropic-beta": "some-beta-2026-01-01"},
        )
    assert "header anthropic-beta: expected None, got 'some-beta-2026-01-01'" in str(ei.value)


async def test_captured_bodies_expose_what_the_sdk_sent(tmp_path: Path) -> None:
    t = CassetteTransport(write(tmp_path, anthropic_cassette()))
    await anthropic_client(t).messages.create(**ANTHROPIC_BODY)
    assert t.captured_bodies == [ANTHROPIC_BODY]
    assert t.captured[0].headers["anthropic-version"] == ANTHROPIC_VERSION
    t.finish()


def test_scrub_walks_the_data_structure() -> None:
    data = {
        "headers": {"Authorization": "Bearer abc", "x-goog-api-key": "AIza1"},
        "body": {"nested": [{"api_key": "k1"}, "token sk-secret-1 inside"]},
    }
    out = scrub(data, ["sk-secret-1"])
    assert out == {
        "headers": {"Authorization": REDACTED, "x-goog-api-key": REDACTED},
        # bodies are scrubbed by secret value only (R2 MINOR 2)
        "body": {"nested": [{"api_key": "k1"}, f"token {REDACTED} inside"]},
    }
    assert data["headers"]["Authorization"] == "Bearer abc"  # input untouched


async def test_capture_mode_writes_stubs_turn_by_turn(tmp_path: Path) -> None:
    path = tmp_path / "fixtures" / "anthropic" / "text_basic.yaml"
    # 1st run: no file yet -> the first request is captured with a todo, SDK sees 599
    t = CassetteTransport(path, mode="capture", provider="anthropic", scenario="text_basic")
    with pytest.raises(anthropic.APIStatusError) as ei:
        await anthropic_client(t).messages.create(**ANTHROPIC_BODY)
    assert ei.value.status_code == 599
    t.finish()
    stub = Cassette.load(path)
    assert stub.source == "authored-from-docs"
    assert stub.interactions[0].todo is not None
    assert stub.interactions[0].request.body == ANTHROPIC_BODY
    assert stub.interactions[0].request.headers["anthropic-version"] == ANTHROPIC_VERSION
    # replay refuses an unfinished stub
    r = CassetteTransport(path, mode="replay")
    with pytest.raises(anthropic.APIConnectionError):
        await anthropic_client(r).messages.create(**ANTHROPIC_BODY)
    with pytest.raises(CassetteMismatch, match="unfinished capture stub"):
        r.finish()
    # the author writes the response from the API reference ...
    raw = yaml.safe_load(path.read_text())
    raw["interactions"][0].pop("todo")
    raw["interactions"][0]["response"] = {"status": 200, "body": anthropic_message()}
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    # ... 2nd capture run replays turn 1 and captures turn 2
    t2 = CassetteTransport(path, mode="capture")
    client = anthropic_client(t2)
    first = await client.messages.create(**ANTHROPIC_BODY)
    assert first.id == "msg_01"
    second_body = {**ANTHROPIC_BODY, "max_tokens": 32}
    with pytest.raises(anthropic.APIStatusError):
        await client.messages.create(**second_body)
    t2.finish()
    final = Cassette.load(path)
    assert [i.todo is None for i in final.interactions] == [True, False]
    assert final.interactions[1].request.body == second_body


async def test_record_through_anthropic_sdk_then_replay(tmp_path: Path) -> None:
    def live(request: httpx2.Request) -> httpx2.Response:
        sent = request.headers.get("x-api-key") or request.headers.get("authorization", "")
        assert "sk-ant-REAL-KEY" in sent  # the real key goes out live...
        return httpx2.Response(
            200, json=anthropic_message("recorded"), headers={"request-id": "req_live"}
        )

    path = tmp_path / "a.yaml"
    rec = CassetteTransport(
        path,
        mode="record",
        live_transport=httpx2.MockTransport(live),
        scrub_values=["sk-ant-REAL-KEY"],
    )
    client = anthropic.AsyncAnthropic(
        api_key="sk-ant-REAL-KEY", max_retries=0, http_client=httpx2.AsyncClient(transport=rec)
    )
    assert (await client.messages.create(**ANTHROPIC_BODY)).content[0].type == "text"
    rec.finish()
    assert "sk-ant-REAL-KEY" not in path.read_text()  # ...but never into the file
    replay = CassetteTransport(path)
    msg = await anthropic_client(replay).messages.create(**ANTHROPIC_BODY)
    assert msg.content[0].type == "text"
    assert msg.content[0].text == "recorded"
    replay.finish()


async def test_record_through_gemini_sdk_then_replay(tmp_path: Path) -> None:
    body = {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP"}
        ]
    }

    def live(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=body)

    def client(transport: CassetteTransport) -> genai.Client:
        return genai.Client(
            api_key="AIza-REAL",
            http_options=genai_types.HttpOptions(
                api_version="v1beta", httpx_async_client=httpx2.AsyncClient(transport=transport)
            ),
        )

    path = tmp_path / "g.yaml"
    rec = CassetteTransport(
        path, mode="record", live_transport=httpx2.MockTransport(live), scrub_values=["AIza-REAL"]
    )
    await client(rec).aio.models.generate_content(model="gemini-test", contents="hi")
    rec.finish()
    assert "AIza-REAL" not in path.read_text()
    replay = CassetteTransport(path)
    resp = await client(replay).aio.models.generate_content(model="gemini-test", contents="hi")
    assert resp.text == "hi"
    replay.finish()


# ---------------------------------------------------------------------- review round 2


def test_scrub_keeps_body_fields_named_key() -> None:  # R2 MINOR 2
    data = {
        "request": {
            "headers": {"x-api-key": "sk-1", "content-type": "application/json"},
            "body": {"input": {"key": "user-supplied-value"}, "note": "token sk-secret here"},
        }
    }
    out = scrub(data, ["sk-secret"])
    assert out["request"]["body"]["input"] == {"key": "user-supplied-value"}
    assert out["request"]["body"]["note"] == f"token {REDACTED} here"
    assert out["request"]["headers"]["x-api-key"] == REDACTED
    assert out["request"]["headers"]["content-type"] == "application/json"


async def test_capture_on_recorded_cassette_marks_it_authored(tmp_path: Path) -> None:  # R2 MINOR 1
    data = anthropic_cassette(source="recorded")
    path = write(tmp_path, data)
    t = CassetteTransport(path, mode="capture")
    client = anthropic_client(t)
    await client.messages.create(**ANTHROPIC_BODY)  # replayed
    with pytest.raises(anthropic.APIStatusError):
        await client.messages.create(**{**ANTHROPIC_BODY, "max_tokens": 8})  # captured stub
    t.finish()
    saved = Cassette.load(path)
    assert saved.source == "authored-from-docs"
    assert saved.interactions[1].authored is True
    # flipping it back to "recorded" by hand is refused
    raw = yaml.safe_load(path.read_text())
    raw["source"] = "recorded"
    raw["interactions"][1].pop("todo")
    raw["interactions"][1]["response"] = {"status": 200, "body": anthropic_message()}
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(CassetteError, match="authored"):
        CassetteTransport(path)


# ---------------------------------------------------------------------- review round 3


def _anthropic_sse_cut(then_error: str) -> dict[str, Any]:
    def ev(name: str, data: dict[str, Any]) -> dict[str, Any]:
        return {"event": name, "data": {"type": name, **data}}

    start = anthropic_message("")
    start.update(content=[], stop_reason=None)
    data = anthropic_cassette()
    data["interactions"][0]["request"]["body"] = {**ANTHROPIC_BODY, "stream": True}
    data["interactions"][0]["response"] = {
        "status": 200,
        "sse": [
            ev("message_start", {"message": start}),
            ev("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ev("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Hi"}}),
        ],
        "then_error": then_error,
    }
    return data


@pytest.mark.parametrize(
    ("kind", "exc"),
    [
        ("read", httpx2.ReadError),
        ("timeout", httpx2.ReadTimeout),
        ("protocol", httpx2.RemoteProtocolError),
    ],
)
async def test_then_error_drops_the_stream_after_events(
    tmp_path: Path, kind: str, exc: type[Exception]
) -> None:  # R3 MAJOR A: the anthropic SDK lets the raw transport error through
    t = CassetteTransport(write(tmp_path, _anthropic_sse_cut(kind)))
    stream = await anthropic_client(t).messages.create(**ANTHROPIC_BODY, stream=True)
    seen: list[str] = []
    with pytest.raises(exc):  # noqa: PT012 - the iteration is what is tested
        async for e in stream:
            seen.append(e.type)
    assert "content_block_delta" in seen  # events arrived before the drop
    t.finish()


def test_then_error_sync_client(tmp_path: Path) -> None:
    t = CassetteTransport(write(tmp_path, _anthropic_sse_cut("read")))

    def read_all() -> None:
        with (
            httpx2.Client(transport=t) as c,
            c.stream(
                "POST", ANTHROPIC_URL, json={**ANTHROPIC_BODY, "stream": True}, headers=HDRS
            ) as r,
        ):
            for _ in r.iter_lines():
                pass

    with pytest.raises(httpx2.ReadError):
        read_all()


async def test_gemini_sdk_unwrapped_connect_error_is_classified(tmp_path: Path) -> None:
    """google-genai does not wrap transport errors; the base class classifies them."""
    from kit.llm.adapters.base import classify_transport_error

    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    data = {
        "source": "authored-from-docs",
        "interactions": [
            {
                "request": {
                    "method": "POST",
                    "url": url,
                    "body": {"contents": [{"parts": [{"text": "hi"}], "role": "user"}]},
                },
                "error": "connect",
            }
        ],
    }
    t = CassetteTransport(write(tmp_path, data))
    client = genai.Client(
        api_key="AIza-test",
        http_options=genai_types.HttpOptions(
            api_version="v1beta", httpx_async_client=httpx2.AsyncClient(transport=t)
        ),
    )
    with pytest.raises(httpx2.ConnectError) as ei:  # raw, unwrapped
        await client.aio.models.generate_content(model="gemini-test", contents="hi")
    assert type(classify_transport_error(ei.value)).__name__ == ("LLMConnectionError")
    t.finish()


async def test_record_mode_keeps_a_body_cut_mid_way(tmp_path: Path) -> None:
    class Cut(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'event: ping\ndata: {"n": 1}\n\n'
            raise httpx2.ReadError("reset")

    def live(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=Cut())

    path = tmp_path / "cut.yaml"
    rec = CassetteTransport(path, mode="record", live_transport=httpx2.MockTransport(live))
    async with httpx2.AsyncClient(transport=rec) as c:
        with pytest.raises(httpx2.ReadError):
            await c.post(ANTHROPIC_URL, json=ANTHROPIC_BODY)
    rec.finish()
    saved = Cassette.load(path).interactions[0].response
    assert saved is not None
    assert saved.then_error == "read"
    assert saved.sse == [SSEEvent(event="ping", data={"n": 1})]


async def test_record_keeps_the_gemini_service_tier_header(tmp_path: Path) -> None:
    def live(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={"ok": True},
            headers={"x-gemini-service-tier": "priority", "set-cookie": "s=1"},
        )

    path = tmp_path / "tier.yaml"
    rec = CassetteTransport(path, mode="record", live_transport=httpx2.MockTransport(live))
    async with httpx2.AsyncClient(transport=rec) as c:
        await c.post(ANTHROPIC_URL, json=ANTHROPIC_BODY)
    rec.finish()
    saved = Cassette.load(path).interactions[0].response
    assert saved is not None
    assert saved.headers.get("x-gemini-service-tier") == "priority"
    assert "set-cookie" not in saved.headers


async def test_capture_under_a_retrying_wrapper_writes_one_stub(tmp_path: Path) -> None:
    """The 599 stub answer is a retryable server error; retries must not add stubs."""
    from kit.llm.adapters.anthropic import AnthropicAdapter
    from kit.llm.errors import ServerError
    from kit.llm.retry import RetryingModel, RetryPolicy
    from kit.llm.types import Message, Request

    path = tmp_path / "anthropic" / "text_basic.yaml"
    t = CassetteTransport(path, mode="capture", provider="anthropic", scenario="text_basic")
    client = anthropic.AsyncAnthropic(
        api_key="test-key", http_client=httpx2.AsyncClient(transport=t), max_retries=0
    )
    model = RetryingModel(
        AnthropicAdapter("claude-haiku-5-5", client=client),
        RetryPolicy(max_attempts=3, base_delay=0, jitter="none"),
    )
    req = Request(messages=[Message.user("Reply with exactly the word: pong")])
    with pytest.raises(ServerError):
        await model.complete(req)
    assert len(t.captured) == 3  # three attempts reached the transport...
    t.finish()
    saved = Cassette.load(path)
    assert [i.todo is not None for i in saved.interactions] == [True]  # ...one stub
    # (a *different* request is still captured: test_capture_dedups_only_identical_requests)


async def test_capture_dedups_only_identical_requests(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    t = CassetteTransport(path, mode="capture")
    async with httpx2.AsyncClient(transport=t) as c:
        for _ in range(3):
            assert (await c.post(ANTHROPIC_URL, json=ANTHROPIC_BODY)).status_code == 599
        await c.post(ANTHROPIC_URL, json={**ANTHROPIC_BODY, "max_tokens": 99})
    t.finish()
    bodies = [i.request.body for i in Cassette.load(path).interactions]
    assert bodies == [ANTHROPIC_BODY, {**ANTHROPIC_BODY, "max_tokens": 99}]
