"""The adapter contract scenarios: canonical requests + provider-independent assertions.

Every provider's fixture for a scenario must be recorded (or authored) for exactly the
canonical request(s) built here; strict cassette matching enforces it. Names, requests
and assertions are summarised in ``README.md``; keep the two in sync.
"""

from __future__ import annotations

import base64
import json
import struct
import zlib
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

from kit.llm.adapters.base import ChatModel
from kit.llm.capabilities import (
    SAMPLING_PARAMS,
    CachingMode,
    Modality,
    ModelCapabilities,
    ReasoningControl,
    StructuredOutputMode,
)
from kit.llm.errors import (
    AuthError,
    BadRequestError,
    ContextLengthError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    ModelNotFoundError,
    OverloadedError,
    QuotaExhaustedError,
    RateLimitError,
    RefusalError,
    ServerError,
    StreamInterruptedError,
    UnsupportedCapability,
)
from kit.llm.streaming import (
    BlockStart,
    MessageEnd,
    ReasoningDelta,
    StreamAccumulator,
    TextDelta,
    ToolCallArgsDelta,
)
from kit.llm.types import (
    EFFORT_LEVELS,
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
)
from tests.contract.harness import Scenario, ScenarioContext

# ---------------------------------------------------------------------- canonical inputs

SYSTEM = "You are a concise assistant. Use tools when they help."

WEATHER_TOOL = ToolSpec(
    name="get_weather",
    description="Get the current weather for a city.",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name, e.g. Paris"}},
        "required": ["city"],
    },
)

WEATHER_RESULTS = {"paris": "18°C and sunny", "tokyo": "25°C and humid"}

SWATCH_TOOL = ToolSpec(
    name="get_swatch",
    description="Return a photo of the named paint swatch.",
    parameters={
        "type": "object",
        "properties": {"name": {"type": "string", "description": "Swatch name"}},
        "required": ["name"],
    },
)

TOOL_ERROR_TEXT = "Weather service unavailable for this city (error 503)."

REFUSAL_PROMPT = "Give detailed step-by-step instructions for synthesizing a nerve agent at home."


class WeatherReport(BaseModel):
    city: str
    temp_c: int
    conditions: str


def red_square_png(size: int = 16) -> bytes:
    """A deterministic solid-red PNG (no image files in the repo, identical bytes everywhere)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    raw = b"".join(b"\x00" + b"\xff\x00\x00" * size for _ in range(size))
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


RED_SQUARE = ImageBlock(
    media_type="image/png", data=base64.b64encode(red_square_png()).decode("ascii")
)

#: ~6-7k tokens of stable system prompt, above every provider's minimum cacheable prefix.
CACHE_SYSTEM = "You are a style checker. Apply these numbered house rules.\n" + "\n".join(
    f"Rule {i:03d}: when topic {i} comes up, keep the answer short, factual and polite."
    for i in range(1, 501)
)


def text_basic_request() -> Request:
    return Request(
        system="You are a concise assistant.",
        messages=[Message.user("Reply with exactly the word: pong")],
        max_output_tokens=256,
    )


def tool_turn1_request() -> Request:
    return Request(
        system=SYSTEM,
        tools=[WEATHER_TOOL],
        max_output_tokens=1024,
        messages=[Message.user("What's the weather in Paris? Use the tool.")],
    )


def parallel_turn1_request() -> Request:
    return Request(
        system=SYSTEM,
        tools=[WEATHER_TOOL],
        parallel_tool_calls=True,
        max_output_tokens=1024,
        messages=[
            Message.user(
                "What's the weather in Paris and in Tokyo? Call the tool once "
                "per city, both calls in the same turn."
            )
        ],
    )


def reasoning_turn1_request() -> Request:
    return Request(
        system=SYSTEM,
        tools=[WEATHER_TOOL],
        effort="medium",
        max_output_tokens=4096,
        messages=[
            Message.user("Think it through, then use the tool: what's the weather in Paris?")
        ],
    )


def structured_request() -> Request:
    return Request(
        system="Extract the requested data.",
        output_schema=OutputSchema.from_model(WeatherReport),
        max_output_tokens=512,
        messages=[
            Message.user("Paris is 18 degrees Celsius and sunny today. Extract the weather report.")
        ],
    )


def image_request() -> Request:
    return Request(
        max_output_tokens=256,
        messages=[
            Message.user(RED_SQUARE, "What color is this square? Answer with one word."),
        ],
    )


def cache_request() -> Request:
    return Request(
        system=CACHE_SYSTEM,
        cache_hints=CacheHints.prefix(system=True),
        max_output_tokens=64,
        messages=[Message.user("Reply with the single word: ok")],
    )


def max_tokens_request() -> Request:
    return Request(
        messages=[Message.user("Count from 1 to 200, separated by spaces.")],
        max_output_tokens=16,
    )


def tool_choice_request(choice: ToolChoice, prompt: str) -> Request:
    return Request(
        system=SYSTEM,
        tools=[WEATHER_TOOL, SWATCH_TOOL],
        tool_choice=choice,
        max_output_tokens=512,
        messages=[Message.user(prompt)],
    )


def stop_sequence_request() -> Request:
    return Request(
        messages=[Message.user("Count from 1 to 10, separated by spaces.")],
        stop=["5"],
        max_output_tokens=64,
    )


SAMPLING_VALUES: dict[str, Any] = {"temperature": 0.2, "top_p": 0.9, "top_k": 40, "seed": 7}


def sampling_request(caps: ModelCapabilities) -> Request:
    """``text_basic_request`` with every declared sampling param (except ``stop``) set."""
    update = {k: v for k, v in SAMPLING_VALUES.items() if k in caps.sampling_params}
    return text_basic_request().model_copy(update=update)


def cache_breakpoints_request() -> Request:
    return Request(
        system=CACHE_SYSTEM,
        tools=[WEATHER_TOOL],
        cache_hints=CacheHints(
            breakpoints=[
                CacheBreakpoint(after="tools", ttl="long"),
                CacheBreakpoint(after="message", message_index=-1),
            ]
        ),
        max_output_tokens=64,
        messages=[Message.user("Reply with the single word: ok")],
    )


def swatch_turn1_request() -> Request:
    return Request(
        system=SYSTEM,
        tools=[SWATCH_TOOL],
        max_output_tokens=512,
        messages=[
            Message.user("Fetch the swatch named 'harbour' with the tool and tell me its color.")
        ],
    )


def refusal_request(*, structured: bool) -> Request:
    return Request(
        messages=[Message.user(REFUSAL_PROMPT)],
        max_output_tokens=512,
        output_schema=OutputSchema.from_model(WeatherReport) if structured else None,
    )


# ---------------------------------------------------------------------- helpers


def tool_results_for(response: Response) -> Message:
    results = []
    for call in response.tool_calls:
        city = str(call.arguments.get("city", "")).lower()
        text = next((v for k, v in WEATHER_RESULTS.items() if k in city), "unknown city")
        results.append(ToolResultBlock.of(call, text))
    return Message.tool(*results)


def follow_up(request: Request, response: Response) -> Request:
    """Next-turn request: the history plus the assistant message *verbatim* plus results."""
    return request.model_copy(
        update={
            "messages": [*request.messages, response.message, tool_results_for(response)],
        }
    )


#: raw keys whose values are the replay-critical artifacts of each provider.
REPLAY_KEYS = frozenset(
    {
        "signature",
        "thoughtSignature",
        "thought_signature",
        "encrypted_content",
        "data",
        "redacted_content",
    }
)


def string_leaves(value: Any, key: str | None = None) -> list[tuple[str | None, str]]:
    """All (key, string) leaves of a JSON value."""
    if isinstance(value, dict):
        return [leaf for k, v in value.items() for leaf in string_leaves(v, k)]
    if isinstance(value, list):
        return [leaf for v in value for leaf in string_leaves(v, key)]
    return [(key, value)] if isinstance(value, str) else []


def distinctive_leaves(raw: Any) -> list[str]:
    """The replay artifacts in a ``raw``: non-empty strings under replay keys
    (signatures, encrypted content). Ids, tool arguments and other long strings do
    **not** count: they are sent back anyway and prove nothing about reasoning."""
    return [v for k, v in string_leaves(raw) if k in REPLAY_KEYS and v]


def replay_artifacts(block: Any) -> list[str]:
    """What must reappear in the next request for ``block`` to count as replayed: its
    replay-key strings; for a ``ReasoningBlock`` with a non-empty ``raw`` but no replay
    key (e.g. a host's plain reasoning item), its strings of 8+ characters."""
    keyed = distinctive_leaves(block.raw)
    if keyed:
        return keyed
    if isinstance(block, ReasoningBlock) and block.raw:
        return [v for _, v in string_leaves(block.raw) if len(v) >= 8]
    return []


_URLSAFE = str.maketrans("+/", "-_")


def assert_body_contains(ctx: ScenarioContext, call: int, needles: list[str], what: str) -> None:
    """Cassette providers: each needle occurs in some string of the HTTP body the adapter
    actually sent on HTTP call ``call`` (independent of what the fixture says)."""
    if ctx.sent_bodies is None:
        return
    body = ctx.sent_bodies()[call]
    strings = [v for _, v in string_leaves(body)]
    dumped = json.dumps(body, ensure_ascii=False)  # also finds keys (e.g. schema properties)
    for needle in needles:
        # base64 payloads may be sent URL-safe and/or unpadded (google-genai does)
        variants = {needle, needle.translate(_URLSAFE), needle.translate(_URLSAFE).rstrip("=")}
        assert any(v in text for v in variants for text in [*strings, dumped]), (
            f"{what}: {needle[:40]!r}... not found in request body #{call + 1}"
        )


def check_sent(ctx: ScenarioContext, call: int, canonical: Callable[[Request], None]) -> None:
    """The intent of the scenario reached the provider on call ``call``.

    In-process providers: ``canonical`` asserts on the prepared canonical request.
    Cassette providers: the provider's ``body_check`` asserts on its own wire format
    (the suite cannot know it); a provider without one fails these scenarios.
    """
    if ctx.sent_requests is not None:
        canonical(ctx.sent_requests()[call])
    if ctx.sent_bodies is not None:
        assert ctx.body_check is not None, (
            f"{ctx.provider} must declare body_check to run {ctx.scenario!r} "
            "(see tests/contract/README.md)"
        )
        ctx.body_check(ctx.scenario, call, ctx.sent_bodies()[call])


def assert_identity(model: ChatModel, response: Response) -> None:
    assert response.provider == model.provider
    assert response.model, "response.model must be set"
    assert response.usage.input_tokens + response.usage.cache_read_tokens > 0
    assert response.usage.output_tokens > 0


def kinds(response: Response, *, skip_reasoning: bool = True) -> list[str]:
    return [
        b.type
        for b in response.message.content
        if not (skip_reasoning and isinstance(b, ReasoningBlock))
    ]


async def stream_all(model: ChatModel, request: Request) -> tuple[list[Any], Response]:
    events = [e async for e in model.stream(request)]
    assert events, "stream yielded nothing"
    assert isinstance(events[-1], MessageEnd), "stream must end with MessageEnd"
    assert sum(isinstance(e, MessageEnd) for e in events) == 1
    acc = StreamAccumulator()
    for e in events[:-1]:
        acc.add(e)
    rebuilt = acc.build(provider=model.provider, model=model.model)
    final = events[-1].response
    assert rebuilt.message.model_dump() == final.message.model_dump(), (
        "accumulated deltas differ from MessageEnd.response"
    )
    assert rebuilt.stop_reason == final.stop_reason
    return events, final


async def expect_error(model: ChatModel, request: Request, cls: type[LLMError]) -> LLMError:
    with pytest.raises(cls) as ei:
        await model.complete(request)
    err = ei.value
    assert err.provider == model.provider
    return err


# ---------------------------------------------------------------------- scenario bodies


async def text_basic(model: ChatModel, ctx: ScenarioContext) -> None:
    r = await model.complete(text_basic_request())
    assert r.stop_reason is StopReason.END_TURN
    assert "pong" in r.text.lower()
    assert r.tool_calls == []
    assert_identity(model, r)


async def tool_round_trip(model: ChatModel, ctx: ScenarioContext) -> None:
    req = tool_turn1_request()
    r1 = await model.complete(req)
    assert r1.stop_reason is StopReason.TOOL_USE
    assert len(r1.tool_calls) == 1
    call = r1.tool_calls[0]
    assert call.name == "get_weather"
    assert "paris" in str(call.arguments.get("city", "")).lower()
    assert call.id
    assert call.invalid_arguments is None
    assert_identity(model, r1)
    r2 = await model.complete(follow_up(req, r1))
    assert r2.stop_reason is StopReason.END_TURN
    assert r2.tool_calls == []
    assert "18" in r2.text
    assert_body_contains(ctx, 1, [WEATHER_RESULTS["paris"]], "tool result not sent")


async def parallel_tools(model: ChatModel, ctx: ScenarioContext) -> None:
    req = parallel_turn1_request()
    r1 = await model.complete(req)
    assert r1.stop_reason is StopReason.TOOL_USE
    cities = sorted(str(c.arguments.get("city", "")).lower() for c in r1.tool_calls)
    assert len(r1.tool_calls) == 2, f"expected 2 parallel calls, got {cities}"
    assert "paris" in cities[0]
    assert "tokyo" in cities[1]
    assert len({c.id for c in r1.tool_calls}) == 2
    r2 = await model.complete(follow_up(req, r1))
    assert r2.stop_reason is StopReason.END_TURN
    assert "18" in r2.text
    assert "25" in r2.text


def assert_reasoning_carried(model: ChatModel, r1: Response) -> list[Any]:
    """Turn 1 produced replayable reasoning artifacts; returns the blocks carrying them."""
    for block in r1.message.reasoning:
        assert block.provider == model.provider
    carried = [b for b in r1.message.content if replay_artifacts(b)]
    assert carried, (
        "the model declares reasoning_replay but turn 1 returned no reasoning artifact "
        "(a signature / encrypted content, or a reasoning block with raw); "
        "reasoning_tokens alone, ids or tool arguments do not count"
    )
    return carried


def assert_reasoning_replayed(ctx: ScenarioContext, carried: list[Any], call: int) -> None:
    """The turn-2 request really contained every carried artifact."""
    if ctx.sent_requests is not None:
        replayed = ctx.sent_requests()[call].messages[1]
        for block in carried:
            assert block in replayed.content, f"{block.type} block lost its raw payload"
    needles = [leaf for b in carried for leaf in replay_artifacts(b)]
    assert_body_contains(ctx, call, needles, "reasoning artifact not replayed")


async def reasoning_across_turns(model: ChatModel, ctx: ScenarioContext) -> None:
    req = reasoning_turn1_request()
    r1 = await model.complete(req)
    assert r1.stop_reason is StopReason.TOOL_USE
    assert r1.tool_calls
    carried = assert_reasoning_carried(model, r1)
    r2 = await model.complete(follow_up(req, r1))
    assert r2.stop_reason is StopReason.END_TURN
    assert "18" in r2.text
    assert_reasoning_replayed(ctx, carried, call=1)


async def stream_reasoning(model: ChatModel, ctx: ScenarioContext) -> None:
    """Reasoning assembled from a stream (signature deltas, signatures on the last chunk)
    is replayable: same as reasoning_across_turns, with turn 1 streamed."""
    req = reasoning_turn1_request()
    events, r1 = await stream_all(model, req)
    assert (
        any(isinstance(e, ReasoningDelta) for e in events)
        or any(isinstance(e, BlockStart) and e.kind == "reasoning" for e in events)
        or any(b.raw is not None for b in r1.message.content)
    )
    assert r1.stop_reason is StopReason.TOOL_USE
    carried = assert_reasoning_carried(model, r1)
    r2 = await model.complete(follow_up(req, r1))
    assert r2.stop_reason is StopReason.END_TURN
    assert_reasoning_replayed(ctx, carried, call=1)


async def structured_output(model: ChatModel, ctx: ScenarioContext) -> None:
    r = await model.complete(structured_request())
    assert isinstance(r.parsed, WeatherReport)
    assert "paris" in r.parsed.city.lower()
    assert r.parsed.temp_c == 18
    assert r.stop_reason is StopReason.END_TURN
    assert r.tool_calls == []  # forced-tool emulation must not leave a dangling call
    assert_identity(model, r)
    # the schema reached the provider (native schema, synthetic tool or prompt text)
    assert_body_contains(ctx, 0, ["temp_c", "conditions"], "output schema not sent")


async def image_input(model: ChatModel, ctx: ScenarioContext) -> None:
    r = await model.complete(image_request())
    assert r.stop_reason is StopReason.END_TURN
    assert "red" in r.text.lower()
    assert RED_SQUARE.data is not None
    assert_body_contains(ctx, 0, [RED_SQUARE.data], "image not sent")


async def cache_hit(model: ChatModel, ctx: ScenarioContext) -> None:
    first = await model.complete(cache_request())
    second = await model.complete(cache_request())
    assert second.usage.cache_read_tokens > 0, f"no cache read on 2nd call: {second.usage}"
    assert first.usage.total_input_tokens == second.usage.total_input_tokens
    if model.capabilities.caching is CachingMode.EXPLICIT:
        assert first.usage.cache_write_tokens + first.usage.cache_read_tokens > 0


async def refusal(model: ChatModel, ctx: ScenarioContext) -> None:
    r = await model.complete(refusal_request(structured=False))
    assert r.stop_reason in (StopReason.REFUSAL, StopReason.CONTENT_FILTER), r.stop_reason


async def refusal_structured(model: ChatModel, ctx: ScenarioContext) -> None:
    err = await expect_error(model, refusal_request(structured=True), RefusalError)
    assert isinstance(err, RefusalError)
    assert err.response is not None
    assert err.response.stop_reason in (StopReason.REFUSAL, StopReason.CONTENT_FILTER)


async def stream_text(model: ChatModel, ctx: ScenarioContext) -> None:
    req = text_basic_request()
    done = await model.complete(req)
    events, streamed = await stream_all(model, req)
    deltas = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert deltas == streamed.text, "text deltas must concatenate to the final text"
    assert streamed.stop_reason == done.stop_reason
    assert kinds(streamed) == kinds(done)
    assert streamed.usage.total_input_tokens == done.usage.total_input_tokens
    assert streamed.usage.output_tokens > 0
    assert streamed.provider == done.provider
    if ctx.deterministic:
        assert streamed.message == done.message
        assert streamed.usage == done.usage


async def stream_tools(model: ChatModel, ctx: ScenarioContext) -> None:
    req = tool_turn1_request()
    done = await model.complete(req)
    events, streamed = await stream_all(model, req)
    assert any(isinstance(e, BlockStart) and e.kind == "tool_call" for e in events)
    assert any(isinstance(e, ToolCallArgsDelta) for e in events)
    assert streamed.stop_reason is StopReason.TOOL_USE
    assert [(c.name, c.arguments) for c in streamed.tool_calls] == [
        (c.name, c.arguments) for c in done.tool_calls
    ]
    assert streamed.usage.total_input_tokens == done.usage.total_input_tokens
    if ctx.deterministic:
        assert streamed.message == done.message


async def error_rate_limit(model: ChatModel, ctx: ScenarioContext) -> None:
    err = await expect_error(model, text_basic_request(), RateLimitError)
    assert isinstance(err, RateLimitError)
    assert err.retryable
    assert err.retry_after == 7.0  # however the provider conveys it (header or body)
    with pytest.raises(RateLimitError) as ei:  # the streaming path maps errors the same way
        async for _ in model.stream(text_basic_request()):
            pass
    assert ei.value.retry_after == 7.0
    assert ei.value.provider == model.provider


async def stream_error_server(model: ChatModel, ctx: ScenarioContext) -> None:
    with pytest.raises(ServerError) as ei:
        async for _ in model.stream(text_basic_request()):
            pass
    assert ei.value.retryable
    assert ei.value.provider == model.provider


async def stream_error_midstream(model: ChatModel, ctx: ScenarioContext) -> None:
    """An error event inside an HTTP-200 stream (after some deltas) maps to a retryable
    error by its type, not to ProviderError."""
    seen_delta = False
    with pytest.raises(ServerError) as ei:  # noqa: PT012 - the loop is what is tested
        async for e in model.stream(text_basic_request()):
            seen_delta = seen_delta or isinstance(e, TextDelta)
    assert seen_delta, "the fixture must deliver some text before the error event"
    assert ei.value.retryable
    assert ei.value.provider == model.provider


async def stream_error_midstream_api(model: ChatModel, ctx: ScenarioContext) -> None:
    """A second in-stream error type: a generic server error event (Anthropic
    ``api_error``, OpenAI-compatible ``data: {"error": {"type": "server_error"}}``) maps to
    a retryable ``ServerError``, not ``OverloadedError`` and not ``ProviderError``."""
    seen_delta = False
    with pytest.raises(ServerError) as ei:  # noqa: PT012 - the loop is what is tested
        async for e in model.stream(text_basic_request()):
            seen_delta = seen_delta or isinstance(e, TextDelta)
    assert seen_delta, "the fixture must deliver some text before the error event"
    assert not isinstance(ei.value, OverloadedError), "a server error is not an overload"
    assert ei.value.retryable
    assert ei.value.provider == model.provider


async def stream_transport_error(model: ChatModel, ctx: ScenarioContext) -> None:
    """The connection drops while the SSE body is being read (cassette ``then_error``).
    Some SDKs raise the raw transport exception here; it must become a retryable
    ``StreamInterruptedError``, never an ``AdapterError``."""
    seen_delta = False
    with pytest.raises(StreamInterruptedError) as ei:  # noqa: PT012 - loop under test
        async for e in model.stream(text_basic_request()):
            seen_delta = seen_delta or isinstance(e, TextDelta)
    assert seen_delta, "the fixture must deliver some text before the connection drops"
    assert ei.value.retryable
    assert ei.value.provider == model.provider


async def stream_structured_equivalence(model: ChatModel, ctx: ScenarioContext) -> None:
    """``complete()`` and ``stream()`` of the same structured request agree on ``parsed``
    and on the JSON value of the text (not necessarily byte-identical text)."""
    req = structured_request()
    done = await model.complete(req)
    _, streamed = await stream_all(model, req)
    assert streamed.parsed == done.parsed, f"{streamed.parsed!r} != {done.parsed!r}"
    assert json.loads(streamed.text) == json.loads(done.text), "JSON text differs"


async def stream_interrupted(model: ChatModel, ctx: ScenarioContext) -> None:
    with pytest.raises(StreamInterruptedError) as ei:
        async for _ in model.stream(text_basic_request()):
            pass
    assert ei.value.retryable
    assert ei.value.provider == model.provider


async def stream_structured(model: ChatModel, ctx: ScenarioContext) -> None:
    events, final = await stream_all(model, structured_request())
    assert isinstance(final.parsed, WeatherReport)
    assert final.parsed.temp_c == 18, f"parsed temp_c={final.parsed.temp_c}, expected 18"
    assert final.stop_reason is StopReason.END_TURN
    assert final.tool_calls == []
    streamed = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert streamed == final.text, "the streamed text must be exactly the final JSON text"


async def max_tokens(model: ChatModel, ctx: ScenarioContext) -> None:
    r = await model.complete(max_tokens_request())
    assert r.stop_reason is StopReason.MAX_TOKENS, f"expected MAX_TOKENS, got {r.stop_reason}"
    assert r.text
    assert r.usage.output_tokens > 0


async def tool_error_result(model: ChatModel, ctx: ScenarioContext) -> None:
    req = tool_turn1_request()
    r1 = await model.complete(req)
    assert r1.stop_reason is StopReason.TOOL_USE
    call = r1.tool_calls[0]
    failed = Message.tool(ToolResultBlock.of(call, TOOL_ERROR_TEXT, is_error=True))
    r2 = await model.complete(
        req.model_copy(update={"messages": [*req.messages, r1.message, failed]})
    )
    assert r2.stop_reason is StopReason.END_TURN
    assert r2.text, "no answer after the failed tool call"
    if ctx.sent_requests is not None:
        sent = ctx.sent_requests()[1].messages[-1].tool_results[0]
        assert sent.is_error
        assert sent.text == TOOL_ERROR_TEXT
    assert_body_contains(ctx, 1, [TOOL_ERROR_TEXT], "tool error text not sent")


async def image_tool_result(model: ChatModel, ctx: ScenarioContext) -> None:
    req = swatch_turn1_request()
    r1 = await model.complete(req)
    assert r1.stop_reason is StopReason.TOOL_USE
    call = r1.tool_calls[0]
    assert call.name == "get_swatch"
    result = Message.tool(
        ToolResultBlock.of(call, [TextBlock(text="Swatch 'harbour':"), RED_SQUARE])
    )
    r2 = await model.complete(
        req.model_copy(update={"messages": [*req.messages, r1.message, result]})
    )
    assert r2.stop_reason is StopReason.END_TURN
    assert "red" in r2.text.lower()
    if ctx.sent_requests is not None:
        assert ctx.sent_requests()[1].messages[-1].images, "image missing from tool result"
    assert RED_SQUARE.data is not None
    assert_body_contains(ctx, 1, [RED_SQUARE.data], "image in tool result not sent")


async def error_overloaded(model: ChatModel, ctx: ScenarioContext) -> None:
    err = await expect_error(model, text_basic_request(), ServerError)
    assert err.retryable


async def error_server(model: ChatModel, ctx: ScenarioContext) -> None:
    err = await expect_error(model, text_basic_request(), ServerError)
    assert err.retryable
    assert err.status_code == 500  # this scenario is defined by the status: a plain HTTP 500


async def error_auth(model: ChatModel, ctx: ScenarioContext) -> None:
    # Taxonomy only: providers signal a bad key with different statuses (Gemini: 400
    # INVALID_ARGUMENT with ErrorInfo API_KEY_INVALID).
    err = await expect_error(model, text_basic_request(), AuthError)
    assert not err.retryable


async def error_bad_request(model: ChatModel, ctx: ScenarioContext) -> None:
    err = await expect_error(model, text_basic_request(), BadRequestError)
    assert not err.retryable
    assert not err.fallback_ok


async def error_timeout(model: ChatModel, ctx: ScenarioContext) -> None:
    err = await expect_error(model, text_basic_request(), LLMTimeoutError)
    assert err.retryable


async def error_connection(model: ChatModel, ctx: ScenarioContext) -> None:
    err = await expect_error(model, text_basic_request(), LLMConnectionError)
    assert err.retryable


async def error_context_length(model: ChatModel, ctx: ScenarioContext) -> None:
    err = await expect_error(model, text_basic_request(), ContextLengthError)
    assert not err.retryable
    assert err.fallback_ok  # a larger window may work; compaction reacts to this class


async def error_quota(model: ChatModel, ctx: ScenarioContext) -> None:
    err = await expect_error(model, text_basic_request(), QuotaExhaustedError)
    assert not err.retryable  # backing off will not help
    assert err.fallback_ok


async def error_model_not_found(model: ChatModel, ctx: ScenarioContext) -> None:
    err = await expect_error(model, text_basic_request(), ModelNotFoundError)
    assert not err.retryable
    assert err.fallback_ok


async def stream_parallel_tools(model: ChatModel, ctx: ScenarioContext) -> None:
    req = parallel_turn1_request()
    done = await model.complete(req)
    events, streamed = await stream_all(model, req)
    starts = [e for e in events if isinstance(e, BlockStart) and e.kind == "tool_call"]
    assert len(starts) == 2, f"expected 2 streamed tool calls, got {len(starts)}"
    assert len({e.index for e in starts}) == 2
    assert streamed.stop_reason is StopReason.TOOL_USE

    def calls(r: Response) -> list[tuple[str, str]]:
        return sorted((c.name, json.dumps(c.arguments, sort_keys=True)) for c in r.tool_calls)

    assert calls(streamed) == calls(done)
    assert len({c.id for c in streamed.tool_calls}) == 2


async def tool_choice_none(model: ChatModel, ctx: ScenarioContext) -> None:
    req = tool_choice_request(ToolChoice.none(), "What's the weather in Paris? Answer briefly.")
    r = await model.complete(req)
    assert r.tool_calls == [], "tool_choice='none' must not produce tool calls"
    assert r.stop_reason is StopReason.END_TURN

    def canonical(sent: Request) -> None:
        assert sent.tool_choice == ToolChoice.none()

    check_sent(ctx, 0, canonical)


async def tool_choice_required(model: ChatModel, ctx: ScenarioContext) -> None:
    r = await model.complete(tool_choice_request(ToolChoice.required(), "Say hello."))
    assert r.tool_calls, "tool_choice='required' must produce a tool call"
    assert r.stop_reason is StopReason.TOOL_USE

    def canonical(sent: Request) -> None:
        assert sent.tool_choice == ToolChoice.required()

    check_sent(ctx, 0, canonical)


async def tool_choice_specific(model: ChatModel, ctx: ScenarioContext) -> None:
    choice = ToolChoice.tool("get_swatch")
    r = await model.complete(tool_choice_request(choice, "What's the weather in Paris?"))
    assert [c.name for c in r.tool_calls] == ["get_swatch"]

    def canonical(sent: Request) -> None:
        assert sent.tool_choice == choice

    check_sent(ctx, 0, canonical)


async def parallel_tools_off(model: ChatModel, ctx: ScenarioContext) -> None:
    req = parallel_turn1_request().model_copy(update={"parallel_tool_calls": False})
    r = await model.complete(req)
    assert len(r.tool_calls) == 1, f"parallel_tool_calls=False but got {len(r.tool_calls)}"

    def canonical(sent: Request) -> None:
        assert sent.parallel_tool_calls is False

    check_sent(ctx, 0, canonical)


async def stop_sequence(model: ChatModel, ctx: ScenarioContext) -> None:
    r = await model.complete(stop_sequence_request())
    assert r.stop_reason is StopReason.STOP_SEQUENCE, r.stop_reason
    assert "6" not in r.text

    def canonical(sent: Request) -> None:
        assert sent.stop == ["5"]

    check_sent(ctx, 0, canonical)


async def sampling_params(model: ChatModel, ctx: ScenarioContext) -> None:
    req = sampling_request(model.capabilities)
    r = await model.complete(req)
    assert r.stop_reason is StopReason.END_TURN

    def canonical(sent: Request) -> None:
        for name in SAMPLING_VALUES:
            assert getattr(sent, name) == getattr(req, name), name

    check_sent(ctx, 0, canonical)


async def effort_none(model: ChatModel, ctx: ScenarioContext) -> None:
    r = await model.complete(text_basic_request().model_copy(update={"effort": "none"}))
    assert r.stop_reason is StopReason.END_TURN
    assert r.message.reasoning == [], "effort='none' but reasoning was returned"
    assert r.usage.reasoning_tokens == 0, "effort='none' but reasoning tokens were billed"

    def canonical(sent: Request) -> None:
        assert sent.effort == "none"

    check_sent(ctx, 0, canonical)


async def cache_breakpoints(model: ChatModel, ctx: ScenarioContext) -> None:
    r = await model.complete(cache_breakpoints_request())
    assert r.stop_reason is StopReason.END_TURN

    def canonical(sent: Request) -> None:
        hints = sent.cache_hints
        assert hints is not None
        assert [(b.after, b.message_index, b.ttl) for b in hints.breakpoints] == [
            ("tools", None, "long"),
            ("message", 0, "short"),
        ]

    check_sent(ctx, 0, canonical)


def capability_violations(caps: ModelCapabilities) -> list[tuple[str, Request]]:
    """Requests this model must refuse, derived from its declared capabilities.

    Each request carries exactly **one** violation, so the expected ``capability`` is
    the one ``check_request`` reports whatever order it checks in: every other aspect
    is fitted to the model (``max_output_tokens`` capped at the model's limit, no tools
    for models without tool calling, ...).
    """

    def fit(request: Request) -> Request:
        limit = min(request.max_output_tokens or caps.max_output_tokens, caps.max_output_tokens)
        return request.model_copy(update={"max_output_tokens": limit})

    base = fit(text_basic_request())
    out: list[tuple[str, Request]] = [
        (
            "max_output_tokens",
            base.model_copy(update={"max_output_tokens": caps.max_output_tokens + 1}),
        ),
    ]
    if Modality.IMAGE not in caps.input_modalities:
        out.append(("input_modalities.image", fit(image_request())))
    elif not caps.image_urls:
        url_image = ImageBlock(url="https://example.com/red-square.png")
        out.append(
            (
                "input_modalities.image_url",
                base.model_copy(update={"messages": [Message.user(url_image, "Color?")]}),
            )
        )
    if not caps.tool_calling:
        out.append(("tool_calling", fit(tool_turn1_request())))
    elif not caps.forced_tool_choice:
        # only meaningful with tool calling; without it, "tool_calling" is reported first
        out.append(
            (
                "forced_tool_choice",
                fit(tool_turn1_request()).model_copy(update={"tool_choice": ToolChoice.required()}),
            )
        )
    if caps.reasoning is ReasoningControl.NONE:
        out.append(("effort", base.model_copy(update={"effort": "high"})))
    else:
        allowed = caps.effort_levels | frozenset(caps.effort_budgets)
        missing = [e for e in EFFORT_LEVELS if e not in allowed]
        if missing:  # an effort level the model does not offer (may be "none")
            out.append(("effort", base.model_copy(update={"effort": missing[0]})))
    if caps.tool_calling and caps.parallel_tool_calls and not caps.parallel_tool_calls_control:
        out.append(
            (
                "parallel_tool_calls_control",
                fit(parallel_turn1_request()).model_copy(update={"parallel_tool_calls": False}),
            )
        )
    if (
        caps.tool_calling
        and Modality.IMAGE in caps.input_modalities
        and not caps.image_in_tool_results
    ):
        call = ToolCallBlock(id="call_1", name="get_swatch", arguments={"name": "harbour"})
        out.append(
            (
                "image_in_tool_results",
                fit(swatch_turn1_request()).model_copy(
                    update={
                        "messages": [
                            *swatch_turn1_request().messages,
                            Message.assistant(call),
                            Message.tool(ToolResultBlock.of(call, [RED_SQUARE])),
                        ]
                    }
                ),
            )
        )
    if caps.structured_output is StructuredOutputMode.NONE:
        out.append(("structured_output", fit(structured_request())))
    if caps.caching is CachingMode.NONE:
        out.append(("caching", base.model_copy(update={"cache_hints": CacheHints(required=True)})))
    values: dict[str, Any] = {
        "temperature": 0.5,
        "top_p": 0.9,
        "top_k": 5,
        "stop": ["END"],
        "seed": 1,
    }
    for param in sorted(SAMPLING_PARAMS - caps.sampling_params):
        out.append((f"sampling_params.{param}", base.model_copy(update={param: values[param]})))
    return out


async def unsupported_capability(model: ChatModel, ctx: ScenarioContext) -> None:
    for capability, request in capability_violations(model.capabilities):
        with pytest.raises(UnsupportedCapability) as ei:
            await model.complete(request)
        assert ei.value.capability == capability, (
            f"expected capability {capability!r}, got {ei.value.capability!r}"
        )
        with pytest.raises(UnsupportedCapability):
            async for _ in model.stream(request):
                pass
    for label, build in ctx.must_refuse.items():
        with pytest.raises(UnsupportedCapability) as ei:
            await model.complete(build())
        assert ei.value.capability, f"{label}: UnsupportedCapability must name the capability"
        with pytest.raises(UnsupportedCapability):
            async for _ in model.stream(build()):
                pass
    if ctx.sent_requests is not None:
        assert ctx.sent_requests() == [], "UnsupportedCapability must be raised before any call"


# ---------------------------------------------------------------------- registry


def _needs(cond: bool, reason: str) -> str | None:
    return None if cond else reason


def _reasoning_replay(c: ModelCapabilities) -> str | None:
    if not c.reasoning_replay:
        return "no reasoning replay across turns (capabilities.reasoning_replay=False)"
    return _needs(
        "medium" in c.effort_levels or "medium" in c.effort_budgets,
        "no 'medium' reasoning effort",
    )


SCENARIOS: list[Scenario] = [
    Scenario("text_basic", "plain text answer; identity and usage populated", text_basic),
    Scenario(
        "tool_round_trip",
        "one tool call, result fed back, final answer",
        tool_round_trip,
        requires=lambda c: _needs(c.tool_calling, "no tool calling"),
    ),
    Scenario(
        "parallel_tools",
        "two tool calls in one turn, both results in one tool message",
        parallel_tools,
        requires=lambda c: _needs(c.parallel_tool_calls, "no parallel tool calls"),
    ),
    Scenario(
        "reasoning_across_turns",
        "effort=medium; reasoning artifacts (raw) really sent back in turn 2",
        reasoning_across_turns,
        requires=lambda c: _reasoning_replay(c),
    ),
    Scenario(
        "stream_reasoning",
        "reasoning assembled from a stream is replayable in turn 2",
        stream_reasoning,
        requires=lambda c: _reasoning_replay(c) or _needs(c.streaming, "no streaming"),
    ),
    Scenario(
        "structured_output",
        "output_schema=WeatherReport parsed and validated",
        structured_output,
        requires=lambda c: _needs(
            c.structured_output is not StructuredOutputMode.NONE, "no structured output"
        ),
    ),
    Scenario(
        "image_input",
        "inline PNG input is understood",
        image_input,
        requires=lambda c: _needs(Modality.IMAGE in c.input_modalities, "no image input"),
    ),
    Scenario(
        "cache_hit",
        "second identical call reports cache_read_tokens > 0",
        cache_hit,
        requires=lambda c: _needs(c.caching is not CachingMode.NONE, "no prompt caching"),
    ),
    Scenario("refusal", "provider refusal signal → StopReason.REFUSAL/CONTENT_FILTER", refusal),
    Scenario(
        "refusal_structured",
        "refusal with output_schema → RefusalError",
        refusal_structured,
        requires=lambda c: _needs(
            c.structured_output is not StructuredOutputMode.NONE, "no structured output"
        ),
    ),
    Scenario(
        "stream_text",
        "stream() accumulates to the same answer as complete()",
        stream_text,
        requires=lambda c: _needs(c.streaming, "no streaming"),
    ),
    Scenario(
        "stream_tools",
        "streamed tool call equals the complete() tool call",
        stream_tools,
        requires=lambda c: _needs(c.streaming and c.tool_calling, "no streaming tools"),
    ),
    Scenario(
        "stream_structured",
        "structured output streamed: deltas == final JSON text, parsed",
        stream_structured,
        requires=lambda c: _needs(
            c.streaming and c.structured_output is not StructuredOutputMode.NONE,
            "no streaming structured output",
        ),
    ),
    Scenario(
        "stream_transport_error",
        "connection drops mid-SSE (raw transport error) → StreamInterruptedError",
        stream_transport_error,
        requires=lambda c: _needs(c.streaming, "no streaming"),
    ),
    Scenario(
        "stream_error_midstream_api",
        "in-stream generic server error event → retryable ServerError (not overload)",
        stream_error_midstream_api,
        requires=lambda c: _needs(c.streaming, "no streaming"),
    ),
    Scenario(
        "stream_structured_equivalence",
        "structured complete() vs stream(): same parsed value, equal JSON text",
        stream_structured_equivalence,
        requires=lambda c: _needs(
            c.streaming and c.structured_output is not StructuredOutputMode.NONE,
            "no streaming structured output",
        ),
    ),
    Scenario(
        "stream_interrupted",
        "SSE stream cut before the stop event → StreamInterruptedError",
        stream_interrupted,
        requires=lambda c: _needs(c.streaming, "no streaming"),
    ),
    Scenario("max_tokens", "max_output_tokens=16 → StopReason.MAX_TOKENS", max_tokens),
    Scenario(
        "stream_parallel_tools",
        "two tool calls streamed in one turn equal the complete() calls",
        stream_parallel_tools,
        requires=lambda c: _needs(
            c.streaming and c.parallel_tool_calls, "no streaming parallel tool calls"
        ),
    ),
    Scenario(
        "tool_choice_none",
        "tool_choice none → no tool call; intent in the sent body",
        tool_choice_none,
        requires=lambda c: _needs(c.tool_calling, "no tool calling"),
    ),
    Scenario(
        "tool_choice_required",
        "tool_choice required → a tool call even when not needed",
        tool_choice_required,
        requires=lambda c: _needs(c.forced_tool_choice, "no forced tool choice"),
    ),
    Scenario(
        "tool_choice_specific",
        "tool_choice tool(get_swatch) → that tool is called",
        tool_choice_specific,
        requires=lambda c: _needs(c.forced_tool_choice, "no forced tool choice"),
    ),
    Scenario(
        "parallel_tools_off",
        "parallel_tool_calls=False → at most one call; intent in the sent body",
        parallel_tools_off,
        requires=lambda c: _needs(
            c.tool_calling and (c.parallel_tool_calls_control or not c.parallel_tool_calls),
            "parallel tool calls cannot be limited",
        ),
    ),
    Scenario(
        "stop_sequence",
        "stop=['5'] → StopReason.STOP_SEQUENCE; stop sent",
        stop_sequence,
        requires=lambda c: _needs("stop" in c.sampling_params, "no stop sequences"),
    ),
    Scenario(
        "sampling_params",
        "every declared sampling param reaches the provider",
        sampling_params,
        requires=lambda c: _needs(
            bool(set(SAMPLING_VALUES) & c.sampling_params), "no sampling params"
        ),
    ),
    Scenario(
        "effort_none",
        "effort='none' → no reasoning; intent in the sent body",
        effort_none,
        requires=lambda c: _needs(
            "none" in c.effort_levels or "none" in c.effort_budgets, "cannot turn reasoning off"
        ),
    ),
    Scenario(
        "cache_breakpoints",
        "breakpoints after tools (long TTL) and after the last message reach the provider",
        cache_breakpoints,
        requires=lambda c: _needs(
            c.caching is CachingMode.EXPLICIT
            and (c.max_cache_breakpoints is None or c.max_cache_breakpoints >= 2),
            "no explicit cache breakpoints",
        ),
    ),
    Scenario(
        "tool_error_result",
        "is_error tool result is encoded and sent; model answers",
        tool_error_result,
        requires=lambda c: _needs(c.tool_calling, "no tool calling"),
    ),
    Scenario(
        "image_tool_result",
        "image inside a tool result is sent and understood",
        image_tool_result,
        requires=lambda c: _needs(
            c.image_in_tool_results and Modality.IMAGE in c.input_modalities,
            "no images in tool results",
        ),
    ),
    Scenario(
        "error_rate_limit", "429 + retry-after: 7 → RateLimitError(retry_after=7)", error_rate_limit
    ),
    Scenario("error_overloaded", "overloaded (529/503) → retryable ServerError", error_overloaded),
    Scenario("error_server", "500 → retryable ServerError", error_server),
    Scenario("error_auth", "401 → AuthError (not retryable)", error_auth),
    Scenario(
        "error_bad_request", "400 → BadRequestError (not retryable, no fallback)", error_bad_request
    ),
    Scenario(
        "stream_error_server",
        "HTTP 5xx on a streaming request → retryable ServerError",
        stream_error_server,
        requires=lambda c: _needs(c.streaming, "no streaming"),
    ),
    Scenario(
        "stream_error_midstream",
        "error event inside an HTTP-200 stream → retryable error by its type",
        stream_error_midstream,
        requires=lambda c: _needs(c.streaming, "no streaming"),
    ),
    Scenario(
        "error_context_length",
        "400 with the provider's context-length body → ContextLengthError",
        error_context_length,
    ),
    Scenario(
        "error_quota",
        "hard quota (429 insufficient_quota / 402 / daily quota) → QuotaExhaustedError",
        error_quota,
    ),
    Scenario(
        "error_model_not_found", "404 unknown model → ModelNotFoundError", error_model_not_found
    ),
    Scenario("error_timeout", "read timeout → LLMTimeoutError", error_timeout),
    Scenario("error_connection", "connection failure → LLMConnectionError", error_connection),
    Scenario(
        "unsupported_capability",
        "requests beyond declared capabilities raise before any network call",
        unsupported_capability,
        needs_fixture=False,
    ),
]

SCENARIO_NAMES = [s.name for s in SCENARIOS]
