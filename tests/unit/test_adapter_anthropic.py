"""Unit tests for the Anthropic adapter: what the contract suite does not pin down.

Everything runs offline against ``httpx2.MockTransport`` (responses written in the shape
of the Messages API reference / the SDK's response types).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import BaseModel, Field, RootModel

from kit.llm.adapters.anthropic import (
    ANTHROPIC_MODELS,
    CLAUDE_HAIKU_5_5,
    CLAUDE_SONNET_5_5,
    AnthropicAdapter,
    anthropic_capabilities,
)
from kit.llm.adapters.base import UsageRecord
from kit.llm.errors import (
    AdapterError,
    AuthError,
    BadRequestError,
    ConflictError,
    ContextLengthError,
    LLMConnectionError,
    LLMTimeoutError,
    ModelNotFoundError,
    OverloadedError,
    ProviderError,
    QuotaExhaustedError,
    RateLimitError,
    ServerError,
    StreamInterruptedError,
    UnsupportedCapability,
)
from kit.llm.streaming import (
    BlockStart,
    MessageEnd,
    MessageStart,
    MessageStop,
    ReasoningDelta,
    StreamAccumulator,
    TextDelta,
    ToolCallArgsDelta,
)
from kit.llm.types import (
    CacheBreakpoint,
    CacheHints,
    ImageBlock,
    Message,
    OutputSchema,
    ReasoningBlock,
    Request,
    Response,
    StopReason,
    TextBlock,
    ToolCallBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    Usage,
)

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
WEATHER = ToolSpec(
    name="get_weather",
    description="Weather for a city.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)
SWATCH = ToolSpec(name="get_swatch", parameters={"type": "object", "properties": {}})
SIG_A = "EqQBCkgIBxABGAIqQKl" + "A" * 120
SIG_B = "EqQBCkgIBxABGAIqQKm" + "B" * 120


# ---------------------------------------------------------------------- helpers

Handler = Callable[[httpx2.Request], httpx2.Response]


def adapter(
    handler: Handler | None = None, model: str = HAIKU, **kw: Any
) -> tuple[AnthropicAdapter, list[dict[str, Any]]]:
    """An adapter whose HTTP traffic goes to ``handler``; also returns the sent bodies."""
    sent: list[dict[str, Any]] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        if handler is None:
            raise AssertionError("no HTTP call expected")
        return handler(request)

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(record))
    client = anthropic.AsyncAnthropic(api_key="test-key", http_client=http, max_retries=0)
    return AnthropicAdapter(model, client=client, **kw), sent


def wire(a: AnthropicAdapter, request: Request) -> dict[str, Any]:
    """The payload the adapter would send (after the capability checks)."""
    a.check(request)
    return a._compile(a.prepare(request))


def usage_json(
    inp: int = 10,
    out: int = 5,
    *,
    read: int = 0,
    w5: int = 0,
    w1h: int = 0,
    thinking: int = 0,
    tier: str = "standard",
) -> dict[str, Any]:
    return {
        "cache_creation": {"ephemeral_1h_input_tokens": w1h, "ephemeral_5m_input_tokens": w5},
        "cache_creation_input_tokens": w5 + w1h,
        "cache_read_input_tokens": read,
        "input_tokens": inp,
        "output_tokens": out,
        "output_tokens_details": {"thinking_tokens": thinking},
        "service_tier": tier,
    }


def message_json(
    content: list[dict[str, Any]], stop: str | None = "end_turn", **usage: Any
) -> dict[str, Any]:
    return {
        "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
        "type": "message",
        "role": "assistant",
        "model": HAIKU,
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "stop_details": None,
        "usage": usage_json(**usage),
    }


def json_handler(body: dict[str, Any], status: int = 200, **headers: str) -> Handler:
    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json=body, headers={"request-id": "req_011CTest", **headers})

    return handle


def sse_text(events: list[tuple[str, dict[str, Any]]]) -> str:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


def sse_handler(events: list[tuple[str, dict[str, Any]]]) -> Handler:
    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            content=sse_text(events).encode(),
            headers={"content-type": "text/event-stream", "request-id": "req_011CStream"},
        )

    return handle


def stream_events_for(
    content: list[dict[str, Any]], stop: str, start_usage: dict[str, Any], delta_usage: dict
) -> list[tuple[str, dict[str, Any]]]:
    start = message_json([], None)
    start["usage"] = start_usage
    ev: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"type": "message_start", "message": start}),
        ("ping", {"type": "ping"}),
    ]
    for i, b in enumerate(content):

        def delta(d: dict[str, Any], i: int = i) -> tuple[str, dict[str, Any]]:
            return ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": d})

        if b["type"] == "text":
            ev.append(_block_start(i, {"type": "text", "text": ""}))
            half = len(b["text"]) // 2
            ev.append(delta({"type": "text_delta", "text": b["text"][:half]}))
            ev.append(delta({"type": "text_delta", "text": b["text"][half:]}))
        elif b["type"] == "thinking":
            ev.append(_block_start(i, {"type": "thinking", "thinking": "", "signature": ""}))
            ev.append(delta({"type": "thinking_delta", "thinking": b["thinking"]}))
            ev.append(delta({"type": "signature_delta", "signature": b["signature"]}))
        elif b["type"] == "redacted_thinking":
            ev.append(_block_start(i, b))
        elif b["type"] == "tool_use":
            ev.append(_block_start(i, {**b, "input": {}}))
            s = json.dumps(b["input"])
            ev.append(delta({"type": "input_json_delta", "partial_json": ""}))
            ev.append(delta({"type": "input_json_delta", "partial_json": s[:5]}))
            ev.append(delta({"type": "input_json_delta", "partial_json": s[5:]}))
        ev.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    ev.append(
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop, "stop_sequence": None},
                "usage": delta_usage,
            },
        )
    )
    ev.append(("message_stop", {"type": "message_stop"}))
    return ev


def _block_start(i: int, block: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return (
        "content_block_start",
        {"type": "content_block_start", "index": i, "content_block": block},
    )


async def stream_all(a: AnthropicAdapter, request: Request) -> tuple[list[Any], Response]:
    events = [e async for e in a.stream(request)]
    assert isinstance(events[-1], MessageEnd)
    return events, events[-1].response


def ask(text: str = "hi", **kw: Any) -> Request:
    return Request(messages=[Message.user(text)], max_output_tokens=256, **kw)


def thinking(sig: str, text: str = "") -> ReasoningBlock:
    return ReasoningBlock(
        text=text,
        provider="anthropic",
        raw={"type": "thinking", "thinking": text, "signature": sig},
    )


def call(cid: str, city: str = "Paris", provider: str | None = "anthropic") -> ToolCallBlock:
    return ToolCallBlock(id=cid, name="get_weather", arguments={"city": city}, provider=provider)


# ---------------------------------------------------------------------- construction


def test_known_models_have_declared_capabilities() -> None:
    assert anthropic_capabilities(HAIKU) is CLAUDE_HAIKU_5_5
    assert anthropic_capabilities(SONNET) is CLAUDE_SONNET_5_5
    assert set(ANTHROPIC_MODELS) == {HAIKU, SONNET}
    for caps in (CLAUDE_HAIKU_5_5, CLAUDE_SONNET_5_5):
        assert caps.context_window == 1_000_000
        assert caps.max_output_tokens == 128_000
        assert caps.sampling_params == frozenset({"stop"})
        assert caps.max_cache_breakpoints == 4
    assert CLAUDE_HAIKU_5_5.forced_tool_choice
    assert not CLAUDE_SONNET_5_5.forced_tool_choice
    assert "none" in CLAUDE_HAIKU_5_5.effort_levels
    assert "none" not in CLAUDE_SONNET_5_5.effort_levels


def test_unknown_model_requires_explicit_capabilities() -> None:
    with pytest.raises(ValueError, match="pass capabilities= explicitly"):
        AnthropicAdapter("claude-future-9", api_key="k")
    a = AnthropicAdapter("claude-future-9", api_key="k", capabilities=CLAUDE_SONNET_5_5)
    assert a.capabilities is CLAUDE_SONNET_5_5
    assert a.provider == "anthropic"


def test_sdk_retries_are_disabled_on_an_injected_client() -> None:
    client = anthropic.AsyncAnthropic(api_key="k", max_retries=3)
    a = AnthropicAdapter(HAIKU, client=client)
    assert a._client.max_retries == 0
    assert client.max_retries == 3  # the caller's client is not mutated


def _read_connect(t: httpx2.Timeout) -> tuple[float | None, float | None]:
    return t.read, t.connect


def test_timeout_is_always_passed_to_the_sdk() -> None:
    a, _ = adapter()
    assert _read_connect(wire(a, ask())["timeout"].sdk(streaming=False)) == (600.0, 5.0)
    explicit = wire(a, ask(timeout_s=12.5))["timeout"]
    assert _read_connect(explicit.sdk(streaming=False)) == (12.5, 5.0)
    assert _read_connect(explicit.sdk(streaming=True)) == (12.5, 5.0)
    assert _read_connect(wire(a, ask(timeout_s=2.0))["timeout"].sdk(streaming=True)) == (2.0, 2.0)
    b, _ = adapter(default_timeout_s=90.0)
    assert _read_connect(wire(b, ask())["timeout"].sdk(streaming=False)) == (90.0, 5.0)


# ---------------------------------------------------------------------- compile: messages


def test_system_is_a_block_list_and_messages_use_block_lists() -> None:
    a, _ = adapter()
    payload = wire(a, ask("hello", system="Be brief."))
    assert payload["system"] == [{"type": "text", "text": "Be brief."}]
    assert payload["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    assert payload["max_tokens"] == 256
    assert "tools" not in payload
    assert "tool_choice" not in payload
    assert "thinking" not in payload
    assert "output_config" not in payload


def test_default_max_tokens_comes_from_the_capabilities() -> None:
    a, _ = adapter()
    payload = wire(a, Request(messages=[Message.user("hi")]))
    assert payload["max_tokens"] == CLAUDE_HAIKU_5_5.default_max_output_tokens


def test_tool_message_merges_with_a_following_user_message_results_first() -> None:
    a, _ = adapter()
    c = call("toolu_1")
    req = Request(
        tools=[WEATHER],
        messages=[
            Message.user("weather?"),
            Message.assistant(c),
            Message.tool(ToolResultBlock.of(c, "18°C")),
            Message.user("and tomorrow?"),
            Message.user("thanks"),
        ],
    )
    msgs = wire(a, req)["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": [{"type": "text", "text": "18°C"}],
        },
        {"type": "text", "text": "and tomorrow?"},
        {"type": "text", "text": "thanks"},
    ]


def test_tool_result_with_image_error_and_empty_content() -> None:
    a, _ = adapter()
    c1, c2 = call("toolu_1"), call("toolu_2", "Rome")
    img = ImageBlock(media_type="image/png", data="iVBORw0KGgo=")
    req = Request(
        tools=[WEATHER],
        messages=[
            Message.user("weather?"),
            Message.assistant(c1, c2),
            Message.tool(
                ToolResultBlock.of(c1, [TextBlock(text="map:"), img], is_error=True),
                ToolResultBlock(tool_call_id="toolu_2", content=[]),
            ),
        ],
    )
    results = wire(a, req)["messages"][2]["content"]
    assert results[0] == {
        "type": "tool_result",
        "tool_use_id": "toolu_1",
        "content": [
            {"type": "text", "text": "map:"},
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
            },
        ],
        "is_error": True,
    }
    assert results[1] == {"type": "tool_result", "tool_use_id": "toolu_2"}


def test_url_images() -> None:
    a, _ = adapter()
    req = ask().model_copy(
        update={"messages": [Message.user(ImageBlock(url="https://x.test/a.png"), "what?")]}
    )
    content = wire(a, req)["messages"][0]["content"]
    assert content[0] == {"type": "image", "source": {"type": "url", "url": "https://x.test/a.png"}}


def test_thinking_blocks_replay_in_order_across_a_multi_step_tool_loop() -> None:
    a, _ = adapter()
    c1, c2 = call("toolu_1"), call("toolu_2", "Rome")
    redacted = ReasoningBlock(
        redacted=True, provider="anthropic", raw={"type": "redacted_thinking", "data": "EmwKAhgB"}
    )
    req = Request(
        tools=[WEATHER],
        messages=[
            Message.user("Paris then Rome"),
            Message.assistant(thinking(SIG_A, "plan"), redacted, c1),
            Message.tool(ToolResultBlock.of(c1, "18")),
            Message.assistant(
                thinking(SIG_B), TextBlock(text="Now Rome.", provider="anthropic"), c2
            ),
            Message.tool(ToolResultBlock.of(c2, "22")),
        ],
    )
    msgs = wire(a, req)["messages"]
    assert msgs[1]["content"] == [
        {"type": "thinking", "thinking": "plan", "signature": SIG_A},
        {"type": "redacted_thinking", "data": "EmwKAhgB"},
        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
    ]
    assert msgs[3]["content"] == [
        {"type": "thinking", "thinking": "", "signature": SIG_B},
        {"type": "text", "text": "Now Rome."},
        {"type": "tool_use", "id": "toolu_2", "name": "get_weather", "input": {"city": "Rome"}},
    ]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]


def test_foreign_history_mid_tool_loop_is_sent_without_reasoning_and_with_mapped_ids() -> None:
    """Router fallback mid-loop: an OpenAI turn (reasoning + a call whose id is not a valid
    Anthropic id). Adaptive thinking accepts tool_use without thinking, so the request is
    sent (not refused); foreign reasoning is dropped and the id mapped consistently."""
    a, _ = adapter()
    foreign = ToolCallBlock(
        id="call:abc/1",
        name="get_weather",
        arguments={"city": "Paris"},
        provider="openai",
        raw={"index": 0},
    )
    req = Request(
        tools=[WEATHER],
        effort="high",
        messages=[
            Message.user("weather?"),
            Message.assistant(
                ReasoningBlock(text="thoughts", provider="openai", raw={"encrypted_content": "x"}),
                foreign,
            ),
            Message.tool(ToolResultBlock.of(foreign, "18°C")),
        ],
    )
    payload = wire(a, req)
    use = payload["messages"][1]["content"]
    assert len(use) == 1
    assert use[0]["type"] == "tool_use"
    mapped = use[0]["id"]
    assert mapped != "call:abc/1"
    assert mapped.startswith("call_abc_1_")
    assert payload["messages"][2]["content"][0]["tool_use_id"] == mapped
    assert payload["output_config"] == {"effort": "high"}
    # deterministic: the same history maps to the same id
    assert wire(a, req)["messages"][1]["content"][0]["id"] == mapped


def test_own_reasoning_without_raw_is_not_sent() -> None:
    a, _ = adapter()
    req = Request(
        messages=[
            Message.user("a"),
            Message.assistant(ReasoningBlock(text="?", provider="anthropic"), "answer"),
            Message.user("b"),
        ],
    )
    msgs = wire(a, req)["messages"]
    assert msgs[1]["content"] == [{"type": "text", "text": "answer"}]


def test_prefill_is_refused_before_any_call() -> None:
    a, sent = adapter()
    req = Request(messages=[Message.user("hi"), Message.assistant("The answer is")])
    with pytest.raises(UnsupportedCapability) as ei:
        a.check(req)
    assert ei.value.capability == "assistant_prefill"
    assert sent == []


# ---------------------------------------------------------------------- compile: tools


@pytest.mark.parametrize(
    ("choice", "parallel", "expected"),
    [
        (None, None, None),
        (None, True, None),
        (None, False, {"type": "auto", "disable_parallel_tool_use": True}),
        (ToolChoice.auto(), None, {"type": "auto"}),
        (ToolChoice.auto(), False, {"type": "auto", "disable_parallel_tool_use": True}),
        (ToolChoice.none(), None, {"type": "none"}),
        (ToolChoice.none(), False, {"type": "none"}),
        (ToolChoice.required(), None, {"type": "any"}),
        (ToolChoice.required(), False, {"type": "any", "disable_parallel_tool_use": True}),
        (ToolChoice.tool("get_swatch"), None, {"type": "tool", "name": "get_swatch"}),
        (
            ToolChoice.tool("get_swatch"),
            False,
            {"type": "tool", "name": "get_swatch", "disable_parallel_tool_use": True},
        ),
    ],
)
def test_tool_choice_encoding(
    choice: ToolChoice | None, parallel: bool | None, expected: dict[str, Any] | None
) -> None:
    a, _ = adapter()
    req = ask(tools=[WEATHER, SWATCH], tool_choice=choice, parallel_tool_calls=parallel)
    payload = wire(a, req)
    assert payload.get("tool_choice") == expected
    assert payload["tools"] == [
        {
            "name": "get_weather",
            "description": "Weather for a city.",
            "input_schema": WEATHER.parameters,
        },
        {"name": "get_swatch", "input_schema": {"type": "object", "properties": {}}},
    ]


def test_tool_choice_without_tools_is_not_sent() -> None:
    a, _ = adapter()
    assert "tool_choice" not in wire(a, ask(tool_choice=ToolChoice.none()))


@pytest.mark.parametrize("choice", [ToolChoice.required(), ToolChoice.tool("get_weather")])
def test_sonnet_refuses_forced_tool_choice(choice: ToolChoice) -> None:
    a, _ = adapter(model=SONNET)
    with pytest.raises(UnsupportedCapability) as ei:
        a.check(ask(tools=[WEATHER], tool_choice=choice))
    assert ei.value.capability == "forced_tool_choice"


def test_haiku_accepts_forced_tool_choice_with_effort() -> None:
    """Adaptive thinking supports forced tool use on Haiku 5.5 (the manual-thinking
    restriction does not apply), so this combination is not refused."""
    a, _ = adapter()
    payload = wire(a, ask(tools=[WEATHER], tool_choice=ToolChoice.required(), effort="high"))
    assert payload["tool_choice"] == {"type": "any"}
    assert payload["output_config"] == {"effort": "high"}


# ---------------------------------------------------------------------- compile: effort


@pytest.mark.parametrize("level", ["low", "medium", "high", "xhigh", "max"])
@pytest.mark.parametrize("model", [HAIKU, SONNET])
def test_effort_levels_compile_to_output_config(level: str, model: str) -> None:
    a, _ = adapter(model=model)
    payload = wire(a, ask(effort=level))
    assert payload["output_config"] == {"effort": level}
    assert "thinking" not in payload  # adaptive thinking is the default on these models


def test_effort_none_disables_thinking_on_haiku() -> None:
    a, _ = adapter()
    payload = wire(a, ask(effort="none"))
    assert payload["thinking"] == {"type": "disabled"}
    assert "output_config" not in payload  # default effort (medium) is within "high or below"


def test_effort_none_and_minimal_are_refused_where_unsupported() -> None:
    sonnet, _ = adapter(model=SONNET)
    with pytest.raises(UnsupportedCapability, match="cannot turn reasoning off"):
        sonnet.check(ask(effort="none"))
    haiku, _ = adapter()
    with pytest.raises(UnsupportedCapability) as ei:
        haiku.check(ask(effort="minimal"))
    assert ei.value.capability == "effort"


def test_effort_none_is_refused_when_caller_capabilities_claim_it_for_an_unknown_model() -> None:
    a = AnthropicAdapter("claude-future-9", api_key="k", capabilities=CLAUDE_HAIKU_5_5)
    with pytest.raises(UnsupportedCapability):
        a.check(ask(effort="none"))


def test_thinking_display_option() -> None:
    a, _ = adapter(thinking_display="summarized")
    assert wire(a, ask(effort="low"))["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert wire(a, ask(effort="none"))["thinking"] == {"type": "disabled"}  # display invalid there


def test_sampling_params_are_refused_and_stop_is_sent() -> None:
    a, _ = adapter()
    for param, value in (("temperature", 0.2), ("top_p", 0.9), ("top_k", 5), ("seed", 1)):
        with pytest.raises(UnsupportedCapability):
            a.check(ask().model_copy(update={param: value}))
    payload = wire(a, ask(stop=["END", "###"]))
    assert payload["stop_sequences"] == ["END", "###"]
    assert not {"temperature", "top_p", "top_k"} & set(payload)


# ---------------------------------------------------------------------- compile: schema


class Report(BaseModel):
    city: str
    temp_c: int = Field(ge=-90, le=60)
    note: str | None = None


def test_output_schema_is_strict_and_cleaned_of_unsupported_keywords() -> None:
    a, _ = adapter()
    payload = wire(a, ask(output_schema=OutputSchema.from_model(Report)))
    fmt = payload["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    schema = fmt["schema"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["city", "temp_c", "note"]  # strict: every property required
    temp = schema["properties"]["temp_c"]
    assert temp["type"] == "integer"
    assert "minimum" not in temp
    assert "maximum" not in temp
    assert "minimum: -90" in temp["description"]  # moved into the description by the SDK


def test_non_object_output_schema_is_wrapped() -> None:
    a, _ = adapter()
    schema = OutputSchema.from_json_schema({"type": "array", "items": {"type": "string"}})
    sent = wire(a, ask(output_schema=schema))["output_config"]["format"]["schema"]
    assert sent["type"] == "object"
    assert sent["required"] == ["value"]
    assert sent["properties"]["value"]["type"] == "array"


def test_map_schema_is_refused() -> None:
    a, _ = adapter()
    schema = OutputSchema.from_json_schema(
        {"type": "object", "additionalProperties": {"type": "integer"}}
    )
    with pytest.raises(UnsupportedCapability) as ei:
        a.check(ask(output_schema=schema))
    assert ei.value.capability == "structured_output.schema"


def test_schema_and_effort_share_output_config() -> None:
    a, _ = adapter()
    payload = wire(a, ask(output_schema=OutputSchema.from_model(Report), effort="low"))
    assert set(payload["output_config"]) == {"effort", "format"}


# ---------------------------------------------------------------------- compile: caching


def _bp(after: str, index: int | None = None, ttl: str = "short") -> CacheBreakpoint:
    return CacheBreakpoint(after=after, message_index=index, ttl=ttl)  # type: ignore[arg-type]


def test_cache_breakpoints_after_tools_system_and_message() -> None:
    a, _ = adapter()
    req = ask(
        "hello",
        system="sys",
        tools=[WEATHER, SWATCH],
        cache_hints=CacheHints(
            breakpoints=[_bp("tools", ttl="long"), _bp("system", ttl="long"), _bp("message", -1)]
        ),
    )
    payload = wire(a, req)
    assert "cache_control" not in payload["tools"][0]
    assert payload["tools"][1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert payload["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert payload["messages"][0]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_cache_breakpoint_skips_thinking_blocks_and_maps_tool_messages() -> None:
    a, _ = adapter()
    c = call("toolu_1")
    req = Request(
        tools=[WEATHER],
        messages=[
            Message.user("q"),
            Message.assistant(c, thinking(SIG_A)),  # last block is not cacheable
            Message.tool(ToolResultBlock.of(c, "18")),
            Message.user("more"),
        ],
        cache_hints=CacheHints(breakpoints=[_bp("message", 1), _bp("message", 2)]),
    )
    msgs = wire(a, req)["messages"]
    assert msgs[1]["content"][0]["cache_control"] == {"type": "ephemeral"}  # the tool_use
    assert "cache_control" not in msgs[1]["content"][1]  # never on a thinking block
    # message 2 (tool) and 3 (user) share one wire message; the marker ends message 2
    assert msgs[2]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in msgs[2]["content"][1]


def test_cache_breakpoint_without_system_falls_back_and_duplicates_merge() -> None:
    a, _ = adapter()
    req = ask(
        tools=[WEATHER],
        cache_hints=CacheHints(
            breakpoints=[_bp("system"), _bp("tools", ttl="long"), _bp("message", 0)]
        ),
    )
    payload = wire(a, req)
    # "after system" with no system = the tools prefix; the long TTL wins on that block
    assert payload["tools"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert payload["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    # nothing to cache: no marker, no error
    assert "cache_control" not in str(wire(a, ask(cache_hints=CacheHints.prefix(system=True))))


def test_cache_ttl_order_and_breakpoint_limit_are_refused() -> None:
    a, sent = adapter()
    bad_order = ask(
        system="sys",
        tools=[WEATHER],
        cache_hints=CacheHints(breakpoints=[_bp("tools"), _bp("system", ttl="long")]),
    )
    with pytest.raises(UnsupportedCapability) as ei:
        a.check(bad_order)
    assert ei.value.capability == "cache_hints.ttl_order"
    too_many = ask(
        system="sys",
        tools=[WEATHER],
        cache_hints=CacheHints(breakpoints=[_bp("tools"), _bp("system"), *[_bp("message", 0)] * 3]),
    )
    with pytest.raises(UnsupportedCapability) as ei:
        a.check(too_many)
    assert ei.value.capability == "max_cache_breakpoints"
    assert sent == []


# ---------------------------------------------------------------------- parse


async def test_parse_text_thinking_redacted_and_tool_use() -> None:
    content = [
        {"type": "thinking", "thinking": "first", "signature": SIG_A},
        {
            "type": "redacted_thinking",
            "data": "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3",
        },
        {"type": "thinking", "thinking": "", "signature": SIG_B},
        {"type": "text", "text": "Let me check."},
        {"type": "tool_use", "id": "toolu_01A", "name": "get_weather", "input": {"city": "Paris"}},
    ]
    body = message_json(content, "tool_use", inp=50, out=80, thinking=40)
    a, _ = adapter(json_handler(body))
    r = await a.complete(ask(tools=[WEATHER]))
    blocks = r.message.content
    assert [b.type for b in blocks] == ["reasoning", "reasoning", "reasoning", "text", "tool_call"]
    assert all(b.provider == "anthropic" for b in blocks)
    first, red, second = blocks[0], blocks[1], blocks[2]
    assert isinstance(first, ReasoningBlock)
    assert first.text == "first"
    assert first.raw == {"type": "thinking", "thinking": "first", "signature": SIG_A}
    assert isinstance(red, ReasoningBlock)
    assert red.redacted
    assert red.text == ""
    assert red.raw == {"type": "redacted_thinking", "data": content[1]["data"]}
    assert isinstance(second, ReasoningBlock)
    assert second.raw["signature"] == SIG_B
    tool = blocks[4]
    assert isinstance(tool, ToolCallBlock)
    assert (tool.id, tool.name, tool.arguments) == ("toolu_01A", "get_weather", {"city": "Paris"})
    assert tool.arguments_text == '{"city": "Paris"}'
    assert tool.raw == content[4]  # every block keeps its raw for exact replay
    assert blocks[3].raw == content[3]
    assert r.stop_reason is StopReason.TOOL_USE
    assert r.raw_stop_reason == "tool_use"
    assert r.request_id == "req_011CTest"
    assert r.model == HAIKU
    assert r.usage == Usage(input_tokens=50, output_tokens=80, reasoning_tokens=40)


async def test_parsed_turn_round_trips_unchanged_into_the_next_request() -> None:
    content = [
        {"type": "thinking", "thinking": "", "signature": SIG_A},
        {"type": "redacted_thinking", "data": "EmwKAhgB"},
        {"type": "tool_use", "id": "toolu_01A", "name": "get_weather", "input": {"city": "Paris"}},
    ]
    a, _ = adapter(json_handler(message_json(content, "tool_use")))
    req = ask(tools=[WEATHER])
    r = await a.complete(req)
    follow = req.model_copy(
        update={
            "messages": [
                *req.messages,
                r.message,
                Message.tool(ToolResultBlock.of(r.tool_calls[0], "18")),
            ]
        }
    )
    assert wire(a, follow)["messages"][1]["content"] == content


async def test_empty_text_blocks_are_kept_with_raw_and_refusal_content_may_be_empty() -> None:
    """Append-only history: an own empty text block carries raw, so it is kept and sent
    back exactly as received (the empty-text rule only drops blocks without raw)."""
    content = [
        {"type": "text", "text": ""},
        {"type": "tool_use", "id": "toolu_01A", "name": "get_weather", "input": {"city": "Rome"}},
    ]
    a, _ = adapter(json_handler(message_json(content, "tool_use")))
    req = ask(tools=[WEATHER])
    r = await a.complete(req)
    assert [b.type for b in r.message.content] == ["text", "tool_call"]
    follow = req.model_copy(
        update={
            "messages": [
                *req.messages,
                r.message,
                Message.tool(ToolResultBlock.of(r.tool_calls[0], "22")),
            ]
        }
    )
    assert wire(a, follow)["messages"][1]["content"] == content
    details = {"type": "refusal", "category": "cyber", "explanation": "declined"}
    body = message_json([], "refusal", out=0) | {"stop_details": details}
    b, _ = adapter(json_handler(body))
    r = await b.complete(ask())
    assert r.stop_reason is StopReason.REFUSAL
    assert r.message.content == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("end_turn", StopReason.END_TURN),
        ("tool_use", StopReason.TOOL_USE),
        ("max_tokens", StopReason.MAX_TOKENS),
        ("stop_sequence", StopReason.STOP_SEQUENCE),
        ("refusal", StopReason.REFUSAL),
        ("pause_turn", StopReason.PAUSE),
        ("model_context_window_exceeded", StopReason.CONTEXT_LENGTH),
        ("something_new", StopReason.OTHER),
    ],
)
async def test_stop_reason_mapping(raw: str, expected: StopReason) -> None:
    a, _ = adapter(json_handler(message_json([{"type": "text", "text": "x"}], raw)))
    r = await a.complete(ask())
    assert r.stop_reason is expected
    assert r.raw_stop_reason == raw


@pytest.mark.parametrize(
    "block",
    [
        {"type": "server_tool_use", "id": "srvtoolu_01", "name": "web_search", "input": {}},
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_01", "content": []},
        {"type": "fallback", "from": {"model": "x"}, "to": {"model": "y"}},
        {"type": "brand_new_block"},
    ],
)
async def test_unsupported_blocks_raise_adapter_error(block: dict[str, Any]) -> None:
    a, _ = adapter(json_handler(message_json([block])))
    with pytest.raises(AdapterError) as ei:
        await a.complete(ask())
    provider_executed = block["type"] in ("server_tool_use", "web_search_tool_result")
    # unknown provider content may be served by another provider; our own refusal to
    # run server-side tools may not
    assert ei.value.fallback_ok is not provider_executed
    assert not ei.value.retryable
    if provider_executed:
        assert "provider-executed" in str(ei.value)


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        (
            {"inp": 14, "out": 4, "w5": 12_516},
            Usage(input_tokens=14, cache_write_tokens=12_516, output_tokens=4),
        ),
        (
            {"inp": 14, "out": 4, "read": 12_516},
            Usage(input_tokens=14, cache_read_tokens=12_516, output_tokens=4),
        ),
        (
            {"inp": 6, "out": 4, "w5": 12_532, "w1h": 598, "read": 100, "thinking": 2},
            Usage(
                input_tokens=6,
                cache_read_tokens=100,
                cache_write_tokens=12_532,
                cache_write_long_tokens=598,
                output_tokens=4,
                reasoning_tokens=2,
            ),
        ),
    ],
)
async def test_usage_cache_read_and_write_split_by_ttl(kw: dict[str, int], expected: Usage) -> None:
    counts: dict[str, Any] = dict(kw)
    a, _ = adapter(json_handler(message_json([{"type": "text", "text": "ok"}], **counts)))
    r = await a.complete(ask())
    assert r.usage == expected
    assert r.usage.total_input_tokens == kw["inp"] + kw.get("read", 0) + kw.get("w5", 0) + kw.get(
        "w1h", 0
    )


async def test_usage_without_ttl_breakdown_counts_writes_as_short() -> None:
    body = message_json([{"type": "text", "text": "ok"}])
    body["usage"] = {"input_tokens": 5, "output_tokens": 2, "cache_creation_input_tokens": 700}
    a, _ = adapter(json_handler(body))
    r = await a.complete(ask())
    assert r.usage == Usage(input_tokens=5, output_tokens=2, cache_write_tokens=700)
    assert r.service_tier == "standard"


@pytest.mark.parametrize("tier", ["priority", "batch", "standard"])
async def test_service_tier_reaches_the_response_and_the_usage_hook(tier: str) -> None:
    a, _ = adapter(json_handler(message_json([{"type": "text", "text": "ok"}], tier=tier)))
    records: list[UsageRecord] = []
    a.add_usage_hook(records.append)
    r = await a.complete(ask())
    assert r.service_tier == tier
    assert records[0].service_tier == tier
    assert records[0].model == HAIKU


# ---------------------------------------------------------------------- streaming


EXCHANGE = [
    {"type": "thinking", "thinking": "Check the tool.", "signature": SIG_A},
    {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix"},
    {"type": "text", "text": "Checking the weather."},
    {"type": "tool_use", "id": "toolu_01A", "name": "get_weather", "input": {"city": "Paris"}},
    {"type": "tool_use", "id": "toolu_01B", "name": "get_weather", "input": {"city": "Tokyo"}},
]


def _without_args_text(r: Response) -> list[Any]:
    return [
        b.model_copy(update={"arguments_text": None}) if isinstance(b, ToolCallBlock) else b
        for b in r.message.content
    ]


async def test_stream_accumulates_to_the_same_answer_as_complete() -> None:
    final = usage_json(600, 120, w5=40, w1h=500, read=30, thinking=60, tier="priority")
    start = usage_json(600, 3, w5=40, w1h=500, read=30, tier="priority")
    delta = {
        "input_tokens": 600,
        "cache_creation_input_tokens": 540,
        "cache_read_input_tokens": 30,
        "output_tokens": 120,
        "output_tokens_details": {"thinking_tokens": 60},
    }
    a, _ = adapter(
        json_handler(
            message_json(
                EXCHANGE,
                "tool_use",
                **{
                    "inp": 600,
                    "out": 120,
                    "w5": 40,
                    "w1h": 500,
                    "read": 30,
                    "thinking": 60,
                    "tier": "priority",
                },
            )
        )
    )
    done = await a.complete(ask(tools=[WEATHER]))
    b, _ = adapter(sse_handler(stream_events_for(EXCHANGE, "tool_use", start, delta)))
    events, streamed = await stream_all(b, ask(tools=[WEATHER]))
    assert _without_args_text(streamed) == _without_args_text(done)
    assert (
        streamed.usage
        == done.usage
        == Usage(
            input_tokens=600,
            cache_read_tokens=30,
            cache_write_tokens=40,
            cache_write_long_tokens=500,
            output_tokens=120,
            reasoning_tokens=60,
        )
    )
    assert final["service_tier"] == streamed.service_tier == done.service_tier == "priority"
    assert streamed.stop_reason is done.stop_reason is StopReason.TOOL_USE
    assert streamed.request_id == "req_011CStream"
    starts = [e for e in events if isinstance(e, MessageStart)]
    stops = [e for e in events if isinstance(e, MessageStop)]
    assert starts[0].service_tier == "priority"
    assert stops[0].service_tier == "priority"
    kinds = [(e.kind, e.redacted) for e in events if isinstance(e, BlockStart)]
    assert kinds == [
        ("reasoning", False),
        ("reasoning", True),
        ("text", False),
        ("tool_call", False),
        ("tool_call", False),
    ]
    assert "".join(e.text for e in events if isinstance(e, ReasoningDelta)) == "Check the tool."
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Checking the weather."
    args = "".join(e.delta for e in events if isinstance(e, ToolCallArgsDelta) and e.index == 3)
    assert json.loads(args) == {"city": "Paris"}
    # the accumulator replays to the same final message
    acc = StreamAccumulator()
    for e in events[:-1]:
        acc.add(e)
    assert acc.build().message == streamed.message


async def test_streamed_signature_is_replayed_in_the_next_request() -> None:
    content = [EXCHANGE[0], EXCHANGE[3]]
    start = usage_json(100, 1)
    delta = {"output_tokens": 50}
    a, _ = adapter(sse_handler(stream_events_for(content, "tool_use", start, delta)))
    req = ask(tools=[WEATHER], effort="medium")
    _, r = await stream_all(a, req)
    follow = req.model_copy(
        update={
            "messages": [
                *req.messages,
                r.message,
                Message.tool(ToolResultBlock.of(r.tool_calls[0], "18")),
            ]
        }
    )
    assert wire(a, follow)["messages"][1]["content"] == content


async def test_stream_usage_snapshots_are_cumulative() -> None:
    start = usage_json(21, 1, w1h=300)
    delta = {"output_tokens": 5, "cache_creation_input_tokens": 350}
    events_in = stream_events_for([{"type": "text", "text": "pong"}], "end_turn", start, delta)
    a, _ = adapter(sse_handler(events_in))
    _, r = await stream_all(a, ask())
    # the delta has no TTL breakdown: the 1h part from message_start is kept
    assert r.usage == Usage(
        input_tokens=21, cache_write_tokens=50, cache_write_long_tokens=300, output_tokens=5
    )


async def test_in_stream_overload_error_after_text() -> None:
    events = stream_events_for(
        [{"type": "text", "text": "pong"}], "end_turn", usage_json(21, 1), {}
    )
    cut = [e for e in events if e[0] not in ("message_delta", "message_stop")][:-1]
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    a, _ = adapter(sse_handler([*cut, ("error", error)]))
    records: list[UsageRecord] = []
    a.add_usage_hook(records.append)
    seen: list[Any] = []
    with pytest.raises(OverloadedError) as ei:  # noqa: PT012 - the loop is what is tested
        async for e in a.stream(ask()):
            seen.append(e)
    assert any(isinstance(e, TextDelta) for e in seen)
    assert ei.value.retryable
    assert ei.value.status_code == 200
    assert ei.value.provider == "anthropic"
    assert records
    assert records[0].partial
    assert records[0].request_id == "req_011CStream"


@pytest.mark.parametrize(
    ("error_type", "cls"),
    [
        ("api_error", ServerError),
        ("rate_limit_error", RateLimitError),
        ("invalid_request_error", BadRequestError),
        ("authentication_error", AuthError),
        ("billing_error", QuotaExhaustedError),
        ("timeout_error", LLMTimeoutError),
        ("brand_new_error", ProviderError),
    ],
)
async def test_in_stream_errors_are_classified_by_type(error_type: str, cls: type) -> None:
    start = message_json([], None)
    error = {"type": "error", "error": {"type": error_type, "message": "boom"}}
    a, _ = adapter(
        sse_handler(
            [("message_start", {"type": "message_start", "message": start}), ("error", error)]
        )
    )
    with pytest.raises(cls) as ei:
        async for _ in a.stream(ask()):
            pass
    assert type(ei.value) is cls


async def test_stream_cut_mid_tool_call_is_interrupted_with_partial_usage() -> None:
    events = stream_events_for([EXCHANGE[3]], "tool_use", usage_json(600, 2), {"output_tokens": 50})
    cut = events[: 2 + 3]  # message_start, ping, block start, two arg deltas
    assert cut[-1][0] == "content_block_delta"
    a, _ = adapter(sse_handler(cut))
    records: list[UsageRecord] = []
    a.add_usage_hook(records.append)
    with pytest.raises(StreamInterruptedError) as ei:
        async for _ in a.stream(ask(tools=[WEATHER])):
            pass
    assert ei.value.retryable
    assert records[0].partial
    assert records[0].usage.input_tokens == 600


async def test_connection_drop_mid_stream_is_a_stream_interruption() -> None:
    events = stream_events_for([{"type": "text", "text": "pong"}], "end_turn", usage_json(), {})
    head = sse_text(events[:4]).encode()

    async def body() -> AsyncIterator[bytes]:
        yield head
        raise httpx2.ReadError("connection reset by peer")

    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=body(), headers={"content-type": "text/event-stream"})

    a, _ = adapter(handle)
    with pytest.raises(StreamInterruptedError):
        async for _ in a.stream(ask()):
            pass


async def test_unsupported_block_in_stream_is_an_adapter_error() -> None:
    start = message_json([], None)
    block = {"type": "server_tool_use", "id": "srvtoolu_01", "name": "web_search", "input": {}}
    a, _ = adapter(
        sse_handler(
            [("message_start", {"type": "message_start", "message": start}), _block_start(0, block)]
        )
    )
    with pytest.raises(AdapterError, match="provider-executed"):
        async for _ in a.stream(ask()):
            pass


# ---------------------------------------------------------------------- errors


def _err(etype: str, message: str = "boom", code: str | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"type": etype, "message": message}
    if code:
        error["details"] = {"error_code": code}
    return {"type": "error", "error": error, "request_id": "req_011CBody"}


@pytest.mark.parametrize(
    ("status", "body", "headers", "cls", "retryable"),
    [
        (429, _err("rate_limit_error"), {"retry-after": "7"}, RateLimitError, True),
        (
            429,
            _err("rate_limit_error", code="ramp_limit_exceeded"),
            {"retry-after": "3"},
            RateLimitError,
            True,
        ),
        (
            429,
            _err("rate_limit_error", "spend cap", "enforced_spend_limit_reached"),
            {},
            QuotaExhaustedError,
            False,
        ),
        (
            429,
            _err("rate_limit_error", code="contract_spend_limit_reached"),
            {},
            QuotaExhaustedError,
            False,
        ),
        (
            400,
            _err(
                "invalid_request_error",
                "You have reached your specified API usage limits. Access resumes 2026-12-01.",
            ),
            {},
            QuotaExhaustedError,
            False,
        ),
        (
            400,
            _err(
                "invalid_request_error",
                "You have reached your specified workspace API usage limits.",
            ),
            {},
            QuotaExhaustedError,
            False,
        ),
        (
            400,
            _err("invalid_request_error", "prompt is too long: 1048576 tokens > 1000000 maximum"),
            {},
            ContextLengthError,
            False,
        ),
        (400, _err("invalid_request_error", "messages: bad"), {}, BadRequestError, False),
        (401, _err("authentication_error"), {}, AuthError, False),
        (402, _err("billing_error"), {}, QuotaExhaustedError, False),
        (403, _err("permission_error"), {}, AuthError, False),
        (404, _err("not_found_error", "model: claude-nope"), {}, ModelNotFoundError, False),
        (408, _err("timeout_error"), {}, LLMTimeoutError, True),
        (409, _err("conflict_error"), {}, ConflictError, True),
        (413, _err("request_too_large"), {}, BadRequestError, False),
        (500, _err("api_error"), {}, ServerError, True),
        (500, _err("timeout_error"), {}, LLMTimeoutError, True),
        (503, _err("overloaded_error"), {}, OverloadedError, True),
        (529, _err("overloaded_error", "Overloaded"), {"retry-after": "2"}, OverloadedError, True),
        (504, _err("timeout_error"), {}, LLMTimeoutError, True),
        (500, _err("api_error"), {"x-should-retry": "false"}, ServerError, False),
        (418, {"weird": True}, {}, ProviderError, False),
    ],
)
async def test_http_error_mapping(
    status: int, body: Any, headers: dict[str, str], cls: type, retryable: bool
) -> None:
    a, _ = adapter(json_handler(body, status, **headers))
    with pytest.raises(cls) as ei:
        await a.complete(ask())
    err = ei.value
    assert type(err) is cls
    assert err.retryable is retryable
    assert err.status_code == status
    assert err.provider == "anthropic"
    assert err.model == HAIKU
    if "retry-after" in headers:
        assert err.retry_after == float(headers["retry-after"])
    if isinstance(body, dict) and "error" in body:
        assert err.request_id == "req_011CTest"  # the request-id header


async def test_streaming_request_errors_map_the_same_way() -> None:
    a, _ = adapter(json_handler(_err("rate_limit_error"), 429, **{"retry-after": "7"}))
    with pytest.raises(RateLimitError) as ei:
        async for _ in a.stream(ask()):
            pass
    assert ei.value.retry_after == 7.0


@pytest.mark.parametrize(
    ("exc", "cls"),
    [
        (httpx2.ConnectError("refused"), LLMConnectionError),
        (httpx2.ReadTimeout("slow"), LLMTimeoutError),
    ],
)
async def test_transport_failures(exc: Exception, cls: type) -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        raise exc

    a, _ = adapter(handle)
    with pytest.raises(cls) as ei:
        await a.complete(ask())
    assert ei.value.retryable


def test_map_error_for_sdk_exceptions_without_a_response() -> None:
    a, _ = adapter()
    assert isinstance(a._map_error(anthropic.CredentialsError("no key")), AuthError)
    assert isinstance(a._map_error(anthropic.AnthropicError("odd")), ProviderError)
    # raw transport errors are left to the base class (it knows if events had arrived)
    assert a._map_error(httpx2.RemoteProtocolError("eof")) is None
    assert a._map_error(KeyError("not ours")) is None


async def test_a_billed_response_that_fails_to_parse_still_reports_usage() -> None:
    block = {"type": "server_tool_use", "id": "srvtoolu_01", "name": "web_search", "input": {}}
    body = message_json([block], "end_turn", inp=40, out=12, w5=600, tier="batch")
    a, _ = adapter(json_handler(body))
    records: list[UsageRecord] = []
    a.add_usage_hook(records.append)
    with pytest.raises(AdapterError):
        await a.complete(ask())
    assert len(records) == 1
    assert records[0].partial
    assert records[0].usage == Usage(input_tokens=40, cache_write_tokens=600, output_tokens=12)
    assert records[0].service_tier == "batch"  # via _service_tier_of


def test_summarized_and_omitted_display_compile() -> None:
    a, _ = adapter(thinking_display="omitted")
    assert wire(a, ask())["thinking"] == {"type": "adaptive", "display": "omitted"}
    assert wire(a, ask(effort="max"))["output_config"] == {"effort": "max"}


# ---------------------------------------------------------------------- review 1 fixes


def test_http_500_with_overloaded_type_is_an_overload() -> None:
    """B1: error types are classified with the Anthropic table on the HTTP path too."""
    a, _ = adapter()
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(500, request=request, headers={"request-id": "req_011CX"})
    exc = anthropic.InternalServerError(
        "overloaded", response=response, body=_err("overloaded_error", "Overloaded")
    )
    err = a._map_error(exc)
    assert type(err) is OverloadedError
    assert err.status_code == 500


async def test_type_array_schemas_compile_to_any_of_and_are_sent() -> None:
    """M1: ``"type": [..., "null"]`` (documented as accepted) is rewritten to an
    equivalent anyOf instead of crashing the SDK transform."""
    schema = OutputSchema.from_json_schema(
        {
            "type": "object",
            "properties": {
                "note": {"type": ["string", "null"], "description": "optional note"},
                "count": {"type": ["integer", "null"], "minimum": 0},
                "kind": {"type": ["string", "null"], "enum": ["a", "b", None]},
                "meta": {
                    "type": ["object", "null"],
                    "properties": {"k": {"type": "string"}},
                },
            },
        },
        name="typed",
    )
    body = message_json(
        [{"type": "text", "text": '{"note": null, "count": 1, "kind": "a", "meta": null}'}]
    )
    a, sent = adapter(json_handler(body))
    r = await a.complete(ask(output_schema=schema))
    assert r.parsed == {"note": None, "count": 1, "kind": "a", "meta": None}
    props = sent[0]["output_config"]["format"]["schema"]["properties"]
    assert props["note"] == {
        "anyOf": [{"type": "string"}, {"type": "null"}],
        "description": "optional note",
    }
    assert props["count"]["anyOf"][1] == {"type": "null"}
    assert props["count"]["anyOf"][0]["type"] == "integer"
    assert "minimum" not in props["count"]["anyOf"][0]  # cleaned by the SDK transform
    assert props["kind"] == {"enum": ["a", "b", None]}
    meta = props["meta"]["anyOf"]
    assert meta[0]["type"] == "object"
    assert meta[0]["additionalProperties"] is False
    assert meta[0]["required"] == ["k"]
    assert meta[1] == {"type": "null"}


def test_no_schema_preparation_error_escapes_the_taxonomy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1: anything the schema preparation raises (even AssertionError) is refused."""

    def boom(schema: Any) -> Any:
        raise AssertionError("Expected code to be unreachable")

    monkeypatch.setattr(anthropic, "transform_schema", boom)
    a, sent = adapter()
    with pytest.raises(UnsupportedCapability) as ei:
        a.check(ask(output_schema=OutputSchema.from_model(Report)))
    assert ei.value.capability == "structured_output.schema"
    assert sent == []


class Node(BaseModel):
    name: str
    children: list[Node]


class ManyOptional(BaseModel):
    f0: str | None = None
    f1: str | None = None
    f2: str | None = None
    f3: str | None = None
    f4: str | None = None
    f5: str | None = None
    f6: str | None = None
    f7: str | None = None
    f8: str | None = None
    f9: str | None = None
    f10: str | None = None
    f11: str | None = None
    f12: str | None = None
    f13: str | None = None
    f14: str | None = None
    f15: str | None = None
    f16: str | None = None


def test_recursive_and_over_complex_schemas_are_refused() -> None:
    """m1: documented 400s are refused before the call."""
    a, _ = adapter()
    with pytest.raises(UnsupportedCapability, match="recursive"):
        a.check(ask(output_schema=OutputSchema.from_model(Node)))
    with pytest.raises(UnsupportedCapability, match="17 union-typed parameters"):
        a.check(ask(output_schema=OutputSchema.from_model(ManyOptional)))
    sixteen = {f"f{i}": {"type": ["string", "null"]} for i in range(16)}
    a.check(ask(output_schema={"type": "object", "properties": sixteen}))  # at the limit


@pytest.mark.parametrize("media_type", ["image/bmp", "image/tiff", "image/svg+xml"])
def test_unsupported_image_media_types_are_refused(media_type: str) -> None:
    """m2: the API reference allows jpeg, png, gif and webp only."""
    a, _ = adapter()
    img = ImageBlock(media_type=media_type, data="Qk0eAAAA")
    with pytest.raises(UnsupportedCapability) as ei:
        a.check(ask().model_copy(update={"messages": [Message.user(img, "what?")]}))
    assert ei.value.capability == "input_modalities.image.media_type"
    c = call("toolu_1")
    in_result = Request(
        tools=[WEATHER],
        messages=[
            Message.user("q"),
            Message.assistant(c),
            Message.tool(ToolResultBlock.of(c, [img])),
        ],
    )
    with pytest.raises(UnsupportedCapability):
        a.check(in_result)


@pytest.mark.parametrize("media_type", ["image/jpeg", "image/png", "image/gif", "image/webp"])
def test_supported_image_media_types_pass(media_type: str) -> None:
    a, _ = adapter()
    img = ImageBlock(media_type=media_type, data="Qk0eAAAA")
    a.check(ask().model_copy(update={"messages": [Message.user(img, "what?")]}))
    a.check(ask().model_copy(update={"messages": [Message.user(ImageBlock(url="https://x/y"))]}))


async def test_streamed_tool_call_raw_keeps_every_field_like_parse() -> None:
    """m3: a field the API sends on tool_use (e.g. ``caller``) survives in raw whether the
    turn was streamed or not, so replay does not depend on how it was received."""
    block = {
        "type": "tool_use",
        "id": "toolu_01A",
        "name": "get_weather",
        "input": {"city": "Paris"},
        "caller": {"type": "direct"},
    }
    a, _ = adapter(json_handler(message_json([block], "tool_use")))
    done = await a.complete(ask(tools=[WEATHER]))
    b, _ = adapter(sse_handler(stream_events_for([block], "tool_use", usage_json(), {})))
    _, streamed = await stream_all(b, ask(tools=[WEATHER]))
    assert done.tool_calls[0].raw == block
    assert streamed.tool_calls[0].raw == block


async def test_organization_on_hold_allows_fallback() -> None:
    """m4: an account block is not a malformed request."""
    body = _err("invalid_request_error", "organization disabled", "organization_on_hold")
    a, _ = adapter(json_handler(body, 400))
    with pytest.raises(AuthError) as ei:
        await a.complete(ask())
    assert ei.value.fallback_ok
    assert not ei.value.retryable


@pytest.mark.parametrize(
    ("max_tokens", "timeout_s", "expected"),
    [
        (16_000, None, 600.0),
        (21_333, None, 600.0),
        (64_000, None, 1800.0),
        (128_000, None, 3600.0),
        (128_000, 30.0, 30.0),  # the caller's explicit timeout is authoritative
    ],
)
async def test_default_timeout_scales_like_the_sdk_estimate(
    max_tokens: int, timeout_s: float | None, expected: float
) -> None:
    """m5 / round-2 m-1: the read timeout of a non-streaming call scales with max_tokens
    like the SDK's estimate; connect stays short; a stream's read timeout is not scaled
    (it bounds the wait per chunk). Checked on the HTTP requests actually sent."""
    seen: list[dict[str, float | None]] = []

    def capture(handler: Handler) -> Handler:
        def handle(request: httpx2.Request) -> httpx2.Response:
            seen.append(dict(request.extensions["timeout"]))
            return handler(request)

        return handle

    req = Request(messages=[Message.user("hi")], max_output_tokens=max_tokens, timeout_s=timeout_s)
    a, _ = adapter(capture(json_handler(message_json([{"type": "text", "text": "ok"}]))))
    await a.complete(req)
    events = stream_events_for([{"type": "text", "text": "ok"}], "end_turn", usage_json(), {})
    b, _ = adapter(capture(sse_handler(events)))
    await stream_all(b, req)
    plain, streamed = seen
    assert plain["read"] == pytest.approx(expected, abs=0.1)
    assert plain["connect"] == 5.0
    assert streamed["read"] == (timeout_s if timeout_s is not None else 600.0)
    assert streamed["connect"] == 5.0


def test_cache_marker_goes_on_the_last_block_of_a_multi_block_message() -> None:
    """m6 (M9)."""
    a, _ = adapter()
    img = ImageBlock(media_type="image/png", data="iVBORw0KGgo=")
    req = Request(
        messages=[Message.user(img, "first", "second")],
        cache_hints=CacheHints(breakpoints=[_bp("message", 0)]),
    )
    content = wire(a, req)["messages"][0]["content"]
    assert [("cache_control" in b) for b in content] == [False, False, True]


def test_empty_text_never_carries_a_cache_marker() -> None:
    """m6 (M29): an own empty text block (kept for exact replay) is not cacheable."""
    a, _ = adapter()
    empty = TextBlock(text="", provider="anthropic", raw={"type": "text", "text": ""})
    req = Request(
        messages=[Message.user("q"), Message.assistant("answer", empty), Message.user("more")],
        cache_hints=CacheHints(breakpoints=[_bp("message", 1)]),
    )
    assistant = wire(a, req)["messages"][1]["content"]
    assert assistant == [
        {"type": "text", "text": "answer", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": ""},
    ]


async def test_unknown_stream_delta_type_is_an_adapter_error() -> None:
    """m6 (M33): content we cannot represent is never dropped silently."""
    start = message_json([], None)
    events = [
        ("message_start", {"type": "message_start", "message": start}),
        _block_start(0, {"type": "text", "text": ""}),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "brand_new_delta"}},
        ),
    ]
    a, _ = adapter(sse_handler(events))
    with pytest.raises(AdapterError, match="brand_new_delta"):
        async for _ in a.stream(ask()):
            pass


async def test_unknown_top_level_stream_events_are_ignored() -> None:
    """Per the streaming docs' versioning note, a new *event* type (not content) is
    skipped."""
    events = stream_events_for([{"type": "text", "text": "pong"}], "end_turn", usage_json(), {})
    events.insert(2, ("brand_new_event", {"type": "brand_new_event", "detail": 1}))
    a, _ = adapter(sse_handler(events))
    _, r = await stream_all(a, ask())
    assert r.text == "pong"


def test_own_text_is_replayed_from_raw_with_every_field() -> None:
    """Mutation M23: own text goes back from raw (fields beyond ``text`` survive)."""
    a, _ = adapter()
    raw = {"type": "text", "text": "See [1].", "citations": [{"type": "char_location"}]}
    req = Request(
        messages=[
            Message.user("q"),
            Message.assistant(TextBlock(text="See [1].", provider="anthropic", raw=raw)),
            Message.user("ok"),
        ]
    )
    assert wire(a, req)["messages"][1]["content"] == [raw]


def test_usage_of_without_usage_is_none() -> None:
    """n1."""
    a, _ = adapter()

    class NoUsage:
        usage = None

    assert a._usage_of(NoUsage()) is None


async def test_refusal_details_are_kept_in_response_raw() -> None:
    """n5: the canonical Response has no refusal-detail field; ``raw`` keeps it."""
    details = {"type": "refusal", "category": "reasoning_extraction", "explanation": "x"}
    body = message_json([], "refusal", out=0) | {"stop_details": details}
    a, _ = adapter(json_handler(body))
    r = await a.complete(ask())
    assert r.raw == {"stop_details": details}
    b, _ = adapter(json_handler(message_json([{"type": "text", "text": "ok"}])))
    assert (await b.complete(ask())).raw is None


def test_required_cache_hints_with_nothing_to_cache_are_refused() -> None:
    """n8: required caching never silently skips a breakpoint."""
    a, _ = adapter()
    hints = CacheHints(breakpoints=[_bp("tools")], required=True)
    with pytest.raises(UnsupportedCapability) as ei:
        a.check(ask(cache_hints=hints))
    assert ei.value.capability == "cache_hints"
    relaxed = CacheHints(breakpoints=[_bp("tools")])
    assert "cache_control" not in str(wire(a, ask(cache_hints=relaxed)))


# ---------------------------------------------------------------------- review 2 fixes


class Item(BaseModel):
    name: str


class Items(RootModel[list[Item]]):
    pass


async def test_non_object_root_schema_end_to_end() -> None:
    """A RootModel[list[...]] schema: the base class wraps it (object root), the adapter
    sends it as given, and the answer is unwrapped exactly once into the model."""
    answer = '{"value": [{"name": "a"}, {"name": "b"}]}'
    a, sent = adapter(json_handler(message_json([{"type": "text", "text": answer}])))
    r = await a.complete(ask(output_schema=OutputSchema.from_model(Items)))
    assert isinstance(r.parsed, Items)
    assert [i.name for i in r.parsed.root] == ["a", "b"]
    schema = sent[0]["output_config"]["format"]["schema"]
    assert schema["type"] == "object"
    assert schema["required"] == ["value"]
    assert schema["properties"]["value"]["type"] == "array"
    assert "value" not in schema["properties"]["value"]  # wrapped exactly once
    assert CLAUDE_HAIKU_5_5.structured_output_object_root


@pytest.mark.parametrize("model", [HAIKU, SONNET])
def test_both_profiles_declare_an_object_root(model: str) -> None:
    assert anthropic_capabilities(model).structured_output_object_root


async def test_unknown_service_tier_is_reported_as_unknown() -> None:
    a, _ = adapter(json_handler(message_json([{"type": "text", "text": "ok"}], tier="flex_v2")))
    records: list[UsageRecord] = []
    a.add_usage_hook(records.append)
    r = await a.complete(ask())
    assert r.service_tier == "unknown"
    assert records[0].service_tier == "unknown"
    events = stream_events_for(
        [{"type": "text", "text": "ok"}], "end_turn", usage_json(tier="flex_v2"), {}
    )
    b, _ = adapter(sse_handler(events))
    _, streamed = await stream_all(b, ask())
    assert streamed.service_tier == "unknown"


@pytest.mark.parametrize(
    ("error_type", "cls"),
    [("timeout_error", LLMTimeoutError), ("conflict_error", ConflictError)],
)
async def test_in_stream_timeout_and_conflict_are_classified_uniformly(
    error_type: str, cls: type
) -> None:
    start = message_json([], None)
    error = {"type": "error", "error": {"type": error_type, "message": "boom"}}
    a, _ = adapter(
        sse_handler(
            [("message_start", {"type": "message_start", "message": start}), ("error", error)]
        )
    )
    with pytest.raises(cls) as ei:
        async for _ in a.stream(ask()):
            pass
    assert type(ei.value) is cls
    assert ei.value.status_code == 200
    assert ei.value.request_id == "req_011CStream"


async def test_timeout_error_honours_retry_headers() -> None:
    """Every error, including timeout_error, goes through error_from_status."""
    a, _ = adapter(
        json_handler(_err("timeout_error"), 500, **{"x-should-retry": "false", "retry-after": "4"})
    )
    with pytest.raises(LLMTimeoutError) as ei:
        await a.complete(ask())
    assert not ei.value.retryable
    assert ei.value.retry_after == 4.0
    assert ei.value.request_id == "req_011CTest"


class Pair(BaseModel):
    a: str | None = None
    b: str | None = None


class NinePairs(BaseModel):
    p0: Pair
    p1: Pair
    p2: Pair
    p3: Pair
    p4: Pair
    p5: Pair
    p6: Pair
    p7: Pair
    p8: Pair


def test_union_count_expands_definitions_per_use() -> None:
    """m-2: 9 uses of a definition with 2 unions are 18 union-typed parameters."""
    a, _ = adapter()
    with pytest.raises(UnsupportedCapability, match="18 union-typed parameters"):
        a.check(ask(output_schema=OutputSchema.from_model(NinePairs)))


def _expand_wire(schema: dict[str, Any]) -> dict[str, Any]:
    a, _ = adapter()
    return wire(a, ask(output_schema=OutputSchema.from_json_schema(schema)))["output_config"][
        "format"
    ]["schema"]


@pytest.mark.parametrize(
    ("schema", "reason"),
    [
        (
            {
                "type": "object",
                "properties": {
                    "x": {"type": ["string", "null"], "anyOf": [{"minLength": 2}, {"type": "null"}]}
                },
            },
            "type array next to anyOf",
        ),
        (
            {"type": "object", "properties": {"x": {"type": ["string", "null"], "const": 1}}},
            "const 1",
        ),
        (
            {"type": "object", "properties": {"x": {"type": ["string", "null"], "enum": [1, 2]}}},
            "no enum value",
        ),
        (
            {"type": "object", "properties": {"x": {"$ref": "https://example.com/s.json"}}},
            "external",
        ),
        (
            {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "$defs": {"Loop": {"type": "array", "items": {"$ref": "#/$defs/Loop"}}},
            },
            "recursive",
        ),
        (
            {
                "type": "object",
                "properties": {
                    "x": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "properties": {"k": {"type": "string"}},
                    }
                },
            },
            "anyOf next to",
        ),
    ],
)
def test_schemas_without_an_exact_wire_form_are_refused(
    schema: dict[str, Any], reason: str
) -> None:
    """m-3 / m-4: no silent relaxation; the documented 400 shapes are refused."""
    a, sent = adapter()
    with pytest.raises(UnsupportedCapability, match=reason) as ei:
        a.check(ask(output_schema=OutputSchema.from_json_schema(schema)))
    assert ei.value.capability == "structured_output.schema"
    assert sent == []


def test_type_array_rewrite_keeps_contains_bounds_and_filters_enum() -> None:
    """m-3: minContains/maxContains go with contains; enum keeps only values of the
    listed types (the dropped ones were never valid)."""
    wire_schema = _expand_wire(
        {
            "type": "object",
            "properties": {
                "xs": {
                    "type": ["array", "null"],
                    "contains": {"type": "integer"},
                    "minContains": 2,
                    "maxContains": 3,
                },
                "e": {"type": ["string", "null"], "enum": ["a", 1, None]},
            },
        }
    )
    props = wire_schema["properties"]
    array_branch = props["xs"]["anyOf"][0]
    assert array_branch["type"] == "array"
    assert "minContains: 2" in array_branch["description"]  # moved with contains, then
    assert "maxContains: 3" in array_branch["description"]  # cleaned by the SDK transform
    assert "description" not in props["xs"]
    assert props["e"] == {"enum": ["a", None]}


def test_type_array_branches_carry_items_and_properties() -> None:
    """m-5 (N2, N3): full branches for ``["array","null"]`` and ``["object","null"]``."""
    props = _expand_wire(
        {
            "type": "object",
            "properties": {
                "tags": {"type": ["array", "null"], "items": {"type": "string"}},
                "meta": {"type": ["object", "null"], "properties": {"k": {"type": "integer"}}},
            },
        }
    )["properties"]
    assert props["tags"] == {
        "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]
    }
    assert props["meta"] == {
        "anyOf": [
            {
                "type": "object",
                "properties": {"k": {"type": "integer"}},
                "additionalProperties": False,
                "required": ["k"],
            },
            {"type": "null"},
        ]
    }


def test_type_arrays_inside_definitions_are_rewritten() -> None:
    """m-5 (N4): a nullable field in a $defs entry is expanded, not refused."""
    wire_schema = _expand_wire(
        {
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/Sub"}, "b": {"$ref": "#/$defs/Sub"}},
            "$defs": {"Sub": {"type": "object", "properties": {"n": {"type": ["string", "null"]}}}},
        }
    )
    sub = wire_schema["$defs"]["Sub"]
    assert sub["properties"]["n"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}


def test_cache_breakpoint_walks_back_to_an_earlier_message() -> None:
    """m-5 (N12): a message with nothing cacheable (only thinking) moves the marker to the
    last cacheable block of the previous message, not to system or tools."""
    a, _ = adapter()
    req = Request(
        system="sys",
        tools=[WEATHER],
        messages=[
            Message.user("first", "second"),
            Message.assistant(thinking(SIG_A)),
            Message.user("next"),
        ],
        cache_hints=CacheHints(breakpoints=[_bp("message", 1)]),
    )
    payload = wire(a, req)
    assert payload["messages"][0]["content"][1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in payload["system"][0]
    assert "cache_control" not in payload["tools"][0]


def test_long_then_short_ttl_on_one_block_keeps_the_long_ttl() -> None:
    """m-5 (N15): a later short-TTL breakpoint never downgrades a long one."""
    a, _ = adapter()
    req = ask(
        "hello",
        cache_hints=CacheHints(breakpoints=[_bp("message", 0, ttl="long"), _bp("message", 0)]),
    )
    content = wire(a, req)["messages"][0]["content"]
    assert content[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_url_image_with_a_declared_unsupported_type_is_refused() -> None:
    """n-1."""
    a, _ = adapter()
    img = ImageBlock(url="https://x.test/a.bmp", media_type="image/bmp")
    with pytest.raises(UnsupportedCapability) as ei:
        a.check(ask().model_copy(update={"messages": [Message.user(img, "what?")]}))
    assert ei.value.capability == "input_modalities.image.media_type"


async def test_unknown_stream_delta_allows_fallback_but_not_retry() -> None:
    """n-2: unknown provider content fails (never dropped) but may be served elsewhere."""
    start = message_json([], None)
    events = [
        ("message_start", {"type": "message_start", "message": start}),
        _block_start(0, {"type": "text", "text": ""}),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "brand_new_delta"}},
        ),
    ]
    a, _ = adapter(sse_handler(events))
    with pytest.raises(AdapterError) as ei:
        async for _ in a.stream(ask()):
            pass
    assert ei.value.fallback_ok
    assert not ei.value.retryable
    assert not ei.value.trips_breaker
