"""Unit tests of the OpenAI-compatible adapter: what the contract suite does not pin down.

Everything runs against an ``httpx2.MockTransport`` (no network): host profiles, compile
edge cases, parsing quirks of real hosts, tool-call assembly by index, usage math, error
mapping and the capability catalogue.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
import yaml
from pydantic import BaseModel, RootModel

from kit.llm.adapters.openai_compat import (
    HOST_PROFILES,
    MODEL_CONSTRAINTS,
    ModelConstraints,
    OpenAICompatAdapter,
    UnknownModelError,
    _Payload,
    _Reply,
    capabilities_for,
    local_model_capabilities,
    map_finish_reason,
    map_service_tier,
    prompt_tokens_floor,
)
from kit.llm.capabilities import ModelCapabilities, StructuredOutputMode
from kit.llm.errors import (
    AdapterError,
    AuthError,
    BadRequestError,
    ContextLengthError,
    LLMConnectionError,
    LLMTimeoutError,
    ModelNotFoundError,
    OverloadedError,
    ProviderError,
    QuotaExhaustedError,
    RateLimitError,
    RefusalError,
    ServerError,
    StreamInterruptedError,
    UnsupportedCapability,
    UnusableAnswerError,
)
from kit.llm.streaming import (
    BlockStart,
    MessageEnd,
    ReasoningDelta,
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
    StopReason,
    TextBlock,
    ToolCallBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    Usage,
)

PNG = "iVBORw0KGgo="
WEATHER = ToolSpec(
    name="get_weather",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)
OTHER = ToolSpec(name="other", parameters={"type": "object", "properties": {}})

Handler = Callable[[httpx2.Request], httpx2.Response]


class Recorder:
    """A mock transport handler that records request bodies and replays canned responses."""

    def __init__(self, *responses: httpx2.Response | Exception) -> None:
        self.responses = list(responses)
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make(
    provider: str = "ollama",
    model: str = "qwen3:8b",
    handler: Handler | None = None,
    **kw: Any,
) -> OpenAICompatAdapter:
    transport = httpx2.MockTransport(handler or Recorder())
    client = openai.AsyncOpenAI(
        api_key="k",
        base_url="http://host.test/v1",
        http_client=httpx2.AsyncClient(transport=transport),
        max_retries=0,
    )
    if "capabilities" not in kw and (provider, model) not in {
        ("ollama", "qwen3:8b"),
        ("openai", "gpt-6.2-sol"),
        ("openai", "gpt-6-sol"),
        ("openai", "gpt-6-luna"),
    }:
        kw["capabilities"] = FULL
    return OpenAICompatAdapter(client=client, model=model, provider=provider, **kw)


FULL = ModelCapabilities(
    structured_output=StructuredOutputMode.NATIVE_JSON_SCHEMA,
    forced_tool_choice=True,
    parallel_tool_calls=True,
    parallel_tool_calls_control=True,
    image_in_tool_results=True,
    reasoning="effort_levels",  # type: ignore[arg-type]
    effort_levels=frozenset({"none", "low", "medium", "high"}),
    reasoning_replay=True,
    caching="automatic",  # type: ignore[arg-type]
    sampling_params=frozenset({"temperature", "top_p", "top_k", "stop", "seed"}),
    input_modalities=frozenset({"text", "image"}),  # type: ignore[arg-type]
    context_window=100_000,
    max_output_tokens=8192,
)


def completion(
    message: dict[str, Any],
    *,
    finish: str | None = "stop",
    usage: dict[str, Any] | None = None,
    **extra: Any,
) -> httpx2.Response:
    body = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "m-reported",
        "choices": [
            {"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}
        ],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        **extra,
    }
    return httpx2.Response(200, json=body, headers={"x-request-id": "req_1"})


def sse(*chunks: dict[str, Any], done: bool = True) -> httpx2.Response:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    if done:
        lines.append("data: [DONE]\n\n")
    return httpx2.Response(
        200, content="".join(lines).encode(), headers={"content-type": "text/event-stream"}
    )


def chunk(delta: dict[str, Any] | None = None, finish: str | None = None, **extra: Any) -> dict:
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return {
        "id": "chatcmpl-s",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": choices,
        **extra,
    }


USAGE_CHUNK = chunk(usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


def req(*messages: Message, **kw: Any) -> Request:
    return Request(messages=list(messages) or [Message.user("hi")], **kw)


def body_of(adapter: OpenAICompatAdapter, request: Request) -> dict[str, Any]:
    return adapter._compile(adapter.prepare(request)).body


# ====================================================================== capabilities


def test_unknown_model_needs_explicit_capabilities() -> None:
    with pytest.raises(UnknownModelError, match="local_model_capabilities"):
        capabilities_for("ollama", "llama9:70b")
    client = openai.AsyncOpenAI(api_key="k", max_retries=0)
    with pytest.raises(UnknownModelError):
        OpenAICompatAdapter(client=client, model="llama9:70b", provider="ollama")


def test_local_model_capabilities_per_host() -> None:
    ollama = local_model_capabilities(context_window=8192, thinking=True)
    assert not ollama.forced_tool_choice
    assert not ollama.parallel_tool_calls_control
    assert ollama.effort_levels == {"medium"}  # turning thinking off is not assumed
    switchable = local_model_capabilities(
        context_window=8192, thinking=True, can_disable_thinking=True
    )
    assert switchable.effort_levels == {"none", "medium"}
    assert ollama.default_max_output_tokens == 4096  # thinking: half the window
    assert ollama.max_output_tokens == 6144  # below the window: the guard can admit it
    assert local_model_capabilities(context_window=4096).default_max_output_tokens == 1024
    assert not ollama.image_urls
    assert ollama.reasoning_replay
    assert "top_k" not in ollama.sampling_params
    vllm = local_model_capabilities(context_window=8192, host="vllm", vision=True)
    assert vllm.forced_tool_choice
    assert vllm.parallel_tool_calls_control
    assert "top_k" in vllm.sampling_params
    client = openai.AsyncOpenAI(api_key="k", max_retries=0)
    adapter = OpenAICompatAdapter(client=client, model="x", provider="ollama", capabilities=ollama)
    assert adapter.capabilities.context_window == 8192


def test_client_with_sdk_retries_is_refused() -> None:
    client = openai.AsyncOpenAI(api_key="k")  # max_retries defaults to 2
    with pytest.raises(ValueError, match="max_retries=0"):
        OpenAICompatAdapter(client=client, model="qwen3:8b", provider="ollama")


def test_custom_provider_needs_a_profile() -> None:
    client = openai.AsyncOpenAI(api_key="k", max_retries=0)
    with pytest.raises(ValueError, match="profile="):
        OpenAICompatAdapter(client=client, model="m", provider="acme", capabilities=FULL)
    adapter = OpenAICompatAdapter(
        client=client, model="m", provider="acme", capabilities=FULL, profile=HOST_PROFILES["vllm"]
    )
    assert adapter.provider == "acme"


def test_catalogued_sol_has_no_tools_and_no_sampling() -> None:
    caps = capabilities_for("openai", "gpt-6.2-sol")
    assert not caps.tool_calling
    assert caps.sampling_params == frozenset()
    assert "none" not in caps.effort_levels


# ====================================================================== OpenAI model rules


@pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna"])
def test_tools_force_effort_none_on_chat_completions(model: str) -> None:
    adapter = make("openai", model)
    body = body_of(adapter, req(tools=[WEATHER]))
    assert body["reasoning_effort"] == "none"  # the provider's only valid effort with tools
    assert body_of(adapter, req(tools=[WEATHER], effort="none"))["reasoning_effort"] == "none"
    assert "reasoning_effort" not in body_of(adapter, req())  # no tools: provider default
    assert body_of(adapter, req(effort="high"))["reasoning_effort"] == "high"
    with pytest.raises(UnsupportedCapability) as ei:
        adapter.check(req(tools=[WEATHER], effort="medium"))
    assert ei.value.capability == "effort+tools"


def test_sampling_needs_effective_effort_none() -> None:
    adapter = make("openai", "gpt-6-sol")
    with pytest.raises(UnsupportedCapability) as ei:
        adapter.check(req(temperature=0.2))  # no tools, no effort → default medium
    assert ei.value.capability == "effort+sampling_params"
    with pytest.raises(UnsupportedCapability):
        adapter.check(req(top_p=0.5, effort="low"))
    body = body_of(adapter, req(temperature=0.2, effort="none"))
    assert body["temperature"] == 0.2
    body = body_of(adapter, req(tools=[WEATHER], temperature=0.2))  # tools imply none
    assert body["temperature"] == 0.2
    assert body["reasoning_effort"] == "none"
    with pytest.raises(UnsupportedCapability) as ei:
        adapter.check(req(seed=1))
    assert ei.value.capability == "sampling_params.seed"


def test_gpt_6_2_sol_has_no_tools_sampling_or_effort_none() -> None:
    adapter = make("openai", "gpt-6.2-sol")
    for request, capability in (
        (req(tools=[WEATHER]), "tool_calling"),
        (req(temperature=0.2), "sampling_params.temperature"),
        (req(effort="none"), "effort"),
    ):
        with pytest.raises(UnsupportedCapability) as ei:
            adapter.check(request)
        assert ei.value.capability == capability
    assert body_of(adapter, req(effort="low"))["reasoning_effort"] == "low"


def test_constraints_are_data() -> None:
    assert MODEL_CONSTRAINTS[("openai", "gpt-6-sol")].tools_require_effort_none
    assert not MODEL_CONSTRAINTS[("openai", "gpt-6.2-sol")].tools_require_effort_none
    # Any model can be declared the same way, e.g. a GPT-5.6 model with explicit caps.
    rules = ModelConstraints(tools_require_effort_none=True, default_effort="medium")
    adapter = make("openai", "gpt-5.6-luna", capabilities=FULL, constraints=rules)
    assert body_of(adapter, req(tools=[WEATHER]))["reasoning_effort"] == "none"
    # Without constraints nothing is injected.
    assert "reasoning_effort" not in body_of(
        make("openai", "x", capabilities=FULL), req(tools=[WEATHER])
    )


def test_service_tier_of_raw_response() -> None:
    adapter = make("openai", "gpt-6-sol")

    class Raw:
        service_tier = "fast"

    payload = _Payload(body={}, timeout=1)
    assert adapter._service_tier_of(_Reply(completion=Raw(), payload=payload)) == "priority"
    assert adapter._service_tier_of(_Reply(completion=object(), payload=payload)) == "standard"


# ====================================================================== compile: hosts


def test_host_specific_body_fields() -> None:
    request = req(
        tools=[WEATHER],
        tool_choice=ToolChoice.auto(),
        effort="medium",
        max_output_tokens=100,
        top_k=5,
        parallel_tool_calls=True,
    )
    vllm = body_of(make("vllm", "m"), request)
    assert vllm["max_completion_tokens"] == 100
    assert vllm["reasoning_effort"] == "medium"
    assert vllm["top_k"] == 5
    assert vllm["tool_choice"] == "auto"
    assert vllm["parallel_tool_calls"] is True
    router = body_of(make("openrouter", "m"), request)
    assert router["reasoning"] == {"effort": "medium"}
    assert "reasoning_effort" not in router


def test_ollama_uses_max_tokens_and_omits_tool_choice() -> None:
    body = body_of(make(), req(tools=[WEATHER], tool_choice="auto", max_output_tokens=50))
    assert body["max_tokens"] == 50
    assert "max_completion_tokens" not in body
    assert "tool_choice" not in body
    assert body["tools"][0]["function"]["name"] == "get_weather"


def test_tool_choice_none_on_a_host_that_ignores_it_omits_the_tools() -> None:
    body = body_of(make(), req(tools=[WEATHER], tool_choice=ToolChoice.none()))
    assert "tools" not in body
    assert "tool_choice" not in body
    body = body_of(make("vllm", "m"), req(tools=[WEATHER], tool_choice=ToolChoice.none()))
    assert body["tool_choice"] == "none"
    assert body["tools"]


def test_specific_tool_choice_and_parallel_off() -> None:
    body = body_of(
        make("vllm", "m"),
        req(
            tools=[WEATHER, OTHER], tool_choice=ToolChoice.tool("other"), parallel_tool_calls=False
        ),
    )
    assert body["tool_choice"] == {"type": "function", "function": {"name": "other"}}
    assert body["parallel_tool_calls"] is False


def test_ollama_refuses_what_it_would_silently_ignore() -> None:
    caps = FULL  # a caller over-declaring: the host still cannot enforce these
    adapter = make("ollama", "x", capabilities=caps)
    with pytest.raises(UnsupportedCapability) as ei:
        adapter.check(req(tools=[WEATHER], tool_choice=ToolChoice.required()))
    assert ei.value.capability == "forced_tool_choice"
    with pytest.raises(UnsupportedCapability) as ei:
        adapter.check(req(tools=[WEATHER], parallel_tool_calls=False))
    assert ei.value.capability == "parallel_tool_calls_control"
    vision = make(
        "ollama", "x", capabilities=local_model_capabilities(context_window=8, vision=True)
    )
    vision.check(req(Message.user(ImageBlock(data=PNG, media_type="image/png"), "what?")))
    with pytest.raises(UnsupportedCapability) as ei:
        vision.check(req(Message.user(ImageBlock(url="https://x/y.png"), "what?")))
    assert ei.value.capability == "input_modalities.image_url"


async def test_openai_tool_messages_cannot_carry_images() -> None:
    adapter = make("openai", "m", capabilities=FULL)
    call = ToolCallBlock(id="c1", name="get_weather", arguments={})
    history = [
        Message.user("hi"),
        Message.assistant(call),
        Message.tool(ToolResultBlock.of(call, [ImageBlock(data=PNG, media_type="image/png")])),
    ]
    with pytest.raises(UnsupportedCapability) as ei:  # compile refuses: no network call
        await adapter.complete(req(*history, tools=[WEATHER]))
    assert ei.value.capability == "image_in_tool_results"


def test_required_long_ttl_is_refused_but_a_hint_is_sent_as_default_ttl() -> None:
    adapter = make("openai", "m", capabilities=FULL)
    long_bp = CacheBreakpoint(after="system", ttl="long")
    with pytest.raises(UnsupportedCapability):
        adapter.check(req(system="s", cache_hints=CacheHints(breakpoints=[long_bp], required=True)))
    body = body_of(
        adapter, req(system="s", cache_hints=CacheHints(breakpoints=[long_bp], key="k1"))
    )
    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "s", "prompt_cache_breakpoint": {"mode": "explicit"}}
    ]
    assert body["prompt_cache_key"] == "k1"


def test_message_breakpoint_and_no_markers_on_other_hosts() -> None:
    hints = CacheHints.prefix(system=False, through_message=-1)
    body = body_of(
        make("openai", "m", capabilities=FULL), req(Message.user("a"), cache_hints=hints)
    )
    assert body["messages"][0]["content"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    body = body_of(make(), req(Message.user("a"), cache_hints=hints))
    assert body["messages"][0]["content"] == "a"
    assert "prompt_cache_key" not in body


# ====================================================================== compile: messages


def test_message_mapping() -> None:
    adapter = make("vllm", "m")
    c1 = ToolCallBlock(id="c1", name="get_weather", arguments={"city": "Paris"})
    c2 = ToolCallBlock(id="c2", name="get_weather", arguments={"city": "Tokyo"})
    request = req(
        Message.user("look", ImageBlock(data=PNG, media_type="image/png")),
        Message.assistant(c1, c2),
        Message.tool(
            ToolResultBlock.of(c1, "18C"),
            ToolResultBlock.of(c2, "failed", is_error=True),
        ),
        system="sys",
        tools=[WEATHER],
    )
    msgs = body_of(adapter, request)["messages"]
    assert msgs[0] == {"role": "system", "content": "sys"}
    assert msgs[1]["content"] == [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
    ]
    assert msgs[2]["content"] is None  # tool calls only
    assert [c["function"]["arguments"] for c in msgs[2]["tool_calls"]] == [
        '{"city": "Paris"}',
        '{"city": "Tokyo"}',
    ]
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "18C"}
    assert msgs[4] == {"role": "tool", "tool_call_id": "c2", "content": "ERROR: failed"}


def test_own_raw_arguments_replayed_verbatim_foreign_from_canonical() -> None:
    adapter = make()
    raw = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{ "a" : 1 }'}}
    own = ToolCallBlock(id="c1", name="f", arguments={"a": 1}, provider="ollama", raw=raw)
    foreign = ToolCallBlock(id="c2", name="f", arguments={"a": 1}, provider="openai", raw=raw)
    tools = [ToolSpec(name="f")]
    results = Message.tool(ToolResultBlock.of(own, "x"))
    body = body_of(adapter, req(Message.user("q"), Message.assistant(own), results, tools=tools))
    assert body["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{ "a" : 1 }'
    results2 = Message.tool(ToolResultBlock.of(foreign, "x"))
    body = body_of(
        adapter, req(Message.user("q"), Message.assistant(foreign), results2, tools=tools)
    )
    assert body["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    assert "index" not in body["messages"][1]["tool_calls"][0]


def test_invalid_arguments_are_sent_as_the_canonical_object() -> None:
    call = ToolCallBlock(
        id="c1",
        name="f",
        invalid_arguments="{oops",
        provider="ollama",
        raw={"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{oops"}},
    )
    body = body_of(
        make(),
        req(
            Message.user("q"),
            Message.assistant(call),
            Message.tool(ToolResultBlock.of(call, "bad args", is_error=True)),
            tools=[ToolSpec(name="f")],
        ),
    )
    assert body["messages"][1]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_reasoning_replay_per_host() -> None:
    own = ReasoningBlock(text="think", provider="ollama", raw={"reasoning": "think"})
    body = body_of(make(), req(Message.user("q"), Message.assistant(own, "a"), Message.user("b")))
    assert body["messages"][1] == {"role": "assistant", "content": "a", "reasoning": "think"}
    # OpenRouter: the full reasoning_details array wins over the plain text.
    details = [{"type": "reasoning.encrypted", "data": "enc", "index": 0}]
    block = ReasoningBlock(
        text="t", provider="openrouter", raw={"reasoning": "t", "reasoning_details": details}
    )
    body = body_of(
        make("openrouter", "m"),
        req(Message.user("q"), Message.assistant(block, "a"), Message.user("b")),
    )
    assert body["messages"][1]["reasoning_details"] == details
    assert "reasoning" not in body["messages"][1]
    # OpenAI: no replay field; reasoning from another provider is dropped by the base.
    body = body_of(
        make("openai", "m", capabilities=FULL),
        req(Message.user("q"), Message.assistant(own, "a"), Message.user("b")),
    )
    assert body["messages"][1] == {"role": "assistant", "content": "a"}


def test_reasoning_only_assistant_message_gets_empty_content() -> None:
    own = ReasoningBlock(text="t", provider="ollama", raw={"reasoning": "t"})
    body = body_of(make(), req(Message.user("q"), Message.assistant(own), Message.user("b")))
    assert body["messages"][1] == {"role": "assistant", "content": "", "reasoning": "t"}


def test_refusal_block_replayed_as_refusal() -> None:
    block = TextBlock(text="no", provider="openai", raw={"refusal": "no"})
    body = body_of(
        make("openai", "m", capabilities=FULL),
        req(Message.user("q"), Message.assistant(block), Message.user("b")),
    )
    assert body["messages"][1] == {"role": "assistant", "content": "", "refusal": "no"}


def test_response_format_strict_and_fallbacks() -> None:
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    body = body_of(make("openai", "m", capabilities=FULL), req(output_schema=schema))
    spec = body["response_format"]["json_schema"]
    assert spec["strict"] is True
    assert spec["schema"]["additionalProperties"] is False
    assert spec["schema"]["required"] == ["a"]
    a_map = {"type": "object", "additionalProperties": {"type": "integer"}}
    body = body_of(make("openai", "m", capabilities=FULL), req(output_schema=a_map))
    assert body["response_format"]["json_schema"]["strict"] is False
    assert body["response_format"]["json_schema"]["schema"] == a_map
    body = body_of(
        make(), req(output_schema=OutputSchema.from_json_schema(schema, name="my schema!"))
    )
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "my_schema_", "schema": schema},
    }


def test_effort_none_and_no_effort() -> None:
    assert body_of(make(), req(effort="none"))["reasoning_effort"] == "none"
    assert "reasoning_effort" not in body_of(make(), req())


def test_explicit_timeout_always_passed() -> None:
    adapter = make()
    assert adapter._compile(adapter.prepare(req())).timeout == 600.0
    assert adapter._compile(adapter.prepare(req(timeout_s=5))).timeout == 5


# ====================================================================== parse


async def test_parse_ollama_reasoning_text_and_usage() -> None:
    rec = Recorder(
        completion(
            {"content": "pong", "reasoning": "hmm"},
            usage={
                "prompt_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 60},
                "completion_tokens": 30,
                "total_tokens": 130,
            },
        )
    )
    r = await make(handler=rec).complete(req())
    assert [b.type for b in r.message.content] == ["reasoning", "text"]
    assert r.message.reasoning[0].raw == {"reasoning": "hmm"}
    assert r.message.reasoning[0].provider == "ollama"
    assert r.usage == Usage(input_tokens=40, cache_read_tokens=60, output_tokens=30)
    assert r.request_id == "req_1"
    assert r.model == "m-reported"


async def test_parse_vllm_legacy_reasoning_content() -> None:
    rec = Recorder(completion({"content": "x", "reasoning_content": "old field"}))
    r = await make("vllm", "m", handler=rec).complete(req())
    assert r.message.reasoning[0].text == "old field"
    assert r.message.reasoning[0].raw == {"reasoning_content": "old field"}


async def test_openai_usage_with_cache_writes_reasoning_and_tier() -> None:
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 300,
        "total_tokens": 1300,
        "prompt_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 700},
        "completion_tokens_details": {"reasoning_tokens": 250},
    }
    rec = Recorder(completion({"content": "x"}, usage=usage, service_tier="priority"))
    r = await make("openai", "m", handler=rec, capabilities=FULL).complete(req())
    assert r.usage == Usage(
        input_tokens=100,
        cache_read_tokens=200,
        cache_write_tokens=700,
        output_tokens=300,
        reasoning_tokens=250,
    )
    assert r.service_tier == "priority"


async def test_malformed_tool_arguments_and_empty_content() -> None:
    rec = Recorder(
        completion(
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{bad"},
                    },
                    {"type": "function", "function": {"name": "g", "arguments": "[1]"}},
                ],
            },
            finish="tool_calls",
        )
    )
    r = await make("vllm", "m", handler=rec).complete(
        req(tools=[ToolSpec(name="f"), ToolSpec(name="g")])
    )
    assert r.stop_reason is StopReason.TOOL_USE
    assert [b.type for b in r.message.content] == ["tool_call", "tool_call"]
    bad, arr = r.tool_calls
    assert bad.arguments == {}
    assert bad.invalid_arguments == "{bad"
    assert arr.invalid_arguments == "[1]"
    assert arr.id == "call_chatcmpl-1_1"  # synthesised: the host omitted it


async def test_tool_calls_with_finish_stop_are_tool_use() -> None:
    call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    rec = Recorder(completion({"content": None, "tool_calls": [call]}, finish="stop"))
    r = await make("vllm", "m", handler=rec).complete(req(tools=[ToolSpec(name="f")]))
    assert r.stop_reason is StopReason.TOOL_USE


async def test_refusal_field() -> None:
    rec = Recorder(completion({"content": None, "refusal": "I can't."}))
    r = await make("openai", "m", handler=rec, capabilities=FULL).complete(req())
    assert r.stop_reason is StopReason.REFUSAL
    assert r.text == "I can't."
    assert r.message.content[0].raw == {"refusal": "I can't."}
    rec = Recorder(completion({"content": None, "refusal": "No."}))
    with pytest.raises(RefusalError):
        await make("openai", "m", handler=rec, capabilities=FULL).complete(
            req(output_schema={"type": "object", "properties": {}})
        )


@pytest.mark.parametrize(
    ("finish", "tools", "refused", "expected"),
    [
        ("stop", False, False, StopReason.END_TURN),
        ("stop", True, False, StopReason.TOOL_USE),
        ("length", False, False, StopReason.MAX_TOKENS),
        ("tool_calls", True, False, StopReason.TOOL_USE),
        ("function_call", True, False, StopReason.TOOL_USE),
        ("content_filter", False, False, StopReason.CONTENT_FILTER),
        ("stop", False, True, StopReason.REFUSAL),
        ("load", False, False, StopReason.OTHER),
        (None, False, False, StopReason.OTHER),
    ],
)
def test_finish_reason_map(
    finish: str | None, tools: bool, refused: bool, expected: StopReason
) -> None:
    assert map_finish_reason(finish, has_tool_calls=tools, refused=refused) is expected


@pytest.mark.parametrize(
    ("value", "tier"),
    [
        ("default", "standard"),
        ("auto", "unknown"),
        (None, "standard"),
        ("scale", "unknown"),
        ("ultrafast", "unknown"),
        ("priority", "priority"),
        ("fast", "priority"),
        ("flex", "flex"),
    ],
)
def test_service_tier_map(value: str | None, tier: str) -> None:
    assert map_service_tier(value) == tier


async def test_openrouter_200_error_bodies() -> None:
    no_choices = httpx2.Response(
        200, json={"error": {"code": 502, "message": "upstream down", "metadata": {}}}
    )
    adapter = make("openrouter", "m", handler=Recorder(no_choices))
    with pytest.raises(ServerError) as ei:
        await adapter.complete(req())
    assert ei.value.status_code == 502
    choice_error = completion(
        {"content": "par"},
        finish="error",
    )
    data = json.loads(choice_error.content)
    data["choices"][0]["error"] = {
        "code": 429,
        "message": "slow",
        "metadata": {"error_type": "rate_limit_exceeded"},
    }
    adapter = make("openrouter", "m", handler=Recorder(httpx2.Response(200, json=data)))
    with pytest.raises(RateLimitError):
        await adapter.complete(req())


# ====================================================================== stream


async def test_stream_assembles_interleaved_tool_calls_by_index() -> None:
    def tc(index: int, **fn: Any) -> dict[str, Any]:
        return {"index": index, **fn}

    chunks = [
        chunk({"role": "assistant", "content": None}),
        chunk(
            {
                "tool_calls": [
                    tc(0, id="a", type="function", function={"name": "f", "arguments": ""})
                ]
            }
        ),
        chunk(
            {"tool_calls": [tc(1, type="function", function={"name": "g", "arguments": '{"y"'})]}
        ),
        chunk({"tool_calls": [tc(0, function={"arguments": '{"x":'})]}),
        chunk({"tool_calls": [tc(1, function={"arguments": ":2}"})]}),
        chunk({"tool_calls": [tc(0, id="a", function={"arguments": "1}"})]}),  # id repeated
        chunk({}, finish="tool_calls"),
        USAGE_CHUNK,
    ]
    adapter = make("vllm", "m", handler=Recorder(sse(*chunks)))
    request = req(tools=[ToolSpec(name="f"), ToolSpec(name="g")])
    events = [e async for e in adapter.stream(request)]
    starts = [e for e in events if isinstance(e, BlockStart)]
    assert [(s.tool_call_id, s.tool_name) for s in starts] == [
        ("a", "f"),
        ("call_chatcmpl-s_1", "g"),
    ]
    final = events[-1]
    assert isinstance(final, MessageEnd)
    calls = final.response.tool_calls
    assert [(c.name, c.arguments) for c in calls] == [("f", {"x": 1}), ("g", {"y": 2})]
    assert calls[0].raw == {
        "id": "a",
        "type": "function",
        "function": {"name": "f", "arguments": '{"x":1}'},
    }
    assert final.response.stop_reason is StopReason.TOOL_USE


async def test_stream_waits_for_the_name_before_starting_a_call() -> None:
    chunks = [
        chunk({"tool_calls": [{"index": 0, "id": "a", "function": {"arguments": '{"x"'}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": ":1}"}}]}),
        chunk({}, finish="tool_calls"),
        USAGE_CHUNK,
    ]
    adapter = make("vllm", "m", handler=Recorder(sse(*chunks)))
    events = [e async for e in adapter.stream(req(tools=[ToolSpec(name="f")]))]
    deltas = [e.delta for e in events if isinstance(e, ToolCallArgsDelta)]
    assert deltas == ['{"x"', ":1}"]
    final = events[-1]
    assert isinstance(final, MessageEnd)
    assert final.response.tool_calls[0].arguments == {"x": 1}


async def test_stream_equals_complete_for_the_same_exchange() -> None:
    message = {
        "content": "pong",
        "reasoning": "think",
        "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "f", "arguments": '{"a":1}'}}
        ],
    }
    usage = {
        "prompt_tokens": 50,
        "prompt_tokens_details": {"cached_tokens": 10},
        "completion_tokens": 20,
        "total_tokens": 70,
    }
    chunks = [
        chunk({"role": "assistant", "content": "", "reasoning": "thi"}),
        chunk({"content": "", "reasoning": "nk"}),
        chunk({"content": "po"}),
        chunk({"content": "ng", "tool_calls": [{"index": 0, **message["tool_calls"][0]}]}),
        chunk({}, finish="tool_calls"),
        chunk(usage=usage),
    ]
    rec = Recorder(completion(message, finish="tool_calls", usage=usage), sse(*chunks))
    adapter = make(handler=rec)
    request = req(tools=[ToolSpec(name="f")])
    done = await adapter.complete(request)
    events = [e async for e in adapter.stream(request)]
    assert any(isinstance(e, ReasoningDelta) for e in events)
    streamed = events[-1]
    assert isinstance(streamed, MessageEnd)
    assert streamed.response.message == done.message
    assert streamed.response.usage == done.usage
    assert streamed.response.stop_reason == done.stop_reason
    assert rec.bodies[1]["stream_options"] == {"include_usage": True}


async def test_stream_usage_in_every_chunk_latest_wins() -> None:
    def u(n: int) -> dict[str, int]:
        return {"prompt_tokens": 10, "completion_tokens": n, "total_tokens": 10 + n}

    chunks = [
        chunk({"content": "a"}, usage=u(1)),
        chunk({"content": "b"}, usage=u(2)),
        chunk({}, finish="stop", usage=u(2)),
    ]
    events = [e async for e in make("vllm", "m", handler=Recorder(sse(*chunks))).stream(req())]
    final = events[-1]
    assert isinstance(final, MessageEnd)
    assert final.response.usage.output_tokens == 2
    assert final.response.text == "ab"


async def test_stream_missing_usage_after_finish_is_reported_partial() -> None:
    chunks = [chunk({"content": "a"}), chunk({}, finish="stop")]
    adapter = make("vllm", "m", handler=Recorder(sse(*chunks)))
    records: list[Any] = []
    adapter.add_usage_hook(records.append)
    events = [e async for e in adapter.stream(req())]
    final = events[-1]
    assert isinstance(final, MessageEnd)
    assert final.response.text == "a"
    assert [r.partial for r in records] == [True]


async def test_usage_of_a_billed_response_that_fails_to_parse() -> None:
    bad = completion(
        {
            "content": "x",
            "tool_calls": [{"id": "c", "type": "custom", "custom": {"name": "t", "input": "x"}}],
        }
    )
    adapter = make("openai", "m", handler=Recorder(bad), capabilities=FULL)
    records: list[Any] = []
    adapter.add_usage_hook(records.append)
    with pytest.raises(AdapterError, match="unsupported tool call type"):
        await adapter.complete(req())
    assert [(r.usage.output_tokens, r.partial) for r in records] == [(5, True)]


async def test_stream_refusal_deltas() -> None:
    chunks = [
        chunk({"refusal": "I "}),
        chunk({"refusal": "can't."}),
        chunk({}, finish="stop"),
        USAGE_CHUNK,
    ]
    adapter = make("openai", "m", capabilities=FULL, handler=Recorder(sse(*chunks)))
    events = [e async for e in adapter.stream(req())]
    final = events[-1]
    assert isinstance(final, MessageEnd)
    assert final.response.stop_reason is StopReason.REFUSAL
    assert final.response.message.content[0].raw == {"refusal": "I can't."}


async def test_stream_openrouter_reasoning_details_merged() -> None:
    chunks = [
        chunk(
            {
                "reasoning": "a",
                "reasoning_details": [{"type": "reasoning.text", "text": "a", "index": 0}],
            }
        ),
        chunk(
            {
                "reasoning": "b",
                "reasoning_details": [{"type": "reasoning.text", "text": "b", "index": 0}],
            }
        ),
        chunk({"content": "x"}),
        chunk({}, finish="stop"),
        USAGE_CHUNK,
    ]
    events = [
        e async for e in make("openrouter", "m", handler=Recorder(sse(*chunks))).stream(req())
    ]
    final = events[-1]
    assert isinstance(final, MessageEnd)
    block = final.response.message.reasoning[0]
    assert block.text == "ab"
    assert block.raw == {
        "reasoning": "ab",
        "reasoning_details": [{"type": "reasoning.text", "text": "ab", "index": 0}],
    }


@pytest.mark.parametrize(
    ("error", "cls"),
    [
        ({"type": "server_error", "message": "boom"}, ServerError),
        ({"type": "service_unavailable_error", "code": "server_is_overloaded"}, OverloadedError),
        (
            {"code": 429, "message": "x", "metadata": {"error_type": "rate_limit_exceeded"}},
            RateLimitError,
        ),
        (
            {"code": 503, "message": "x", "metadata": {"error_type": "provider_overloaded"}},
            OverloadedError,
        ),
        ({"message": "weird"}, ProviderError),
    ],
)
async def test_in_stream_error_classified_by_type(error: dict[str, Any], cls: type) -> None:
    provider = "openrouter" if "metadata" in error else "openai"
    caps = {"capabilities": FULL}
    response = sse(chunk({"content": "hi"}), {"error": error}, done=False)
    adapter = make(provider, "m", handler=Recorder(response), **caps)
    with pytest.raises(cls) as ei:
        async for _ in adapter.stream(req()):
            pass
    assert type(ei.value) is cls
    assert ei.value.provider == provider


# ====================================================================== errors


def status(code: int, error: dict[str, Any] | None, **headers: str) -> httpx2.Response:
    body = {"error": error} if error is not None else {"detail": "x"}
    return httpx2.Response(code, json=body, headers=headers)


@pytest.mark.parametrize(
    ("provider", "response", "cls"),
    [
        (
            "openai",
            status(401, {"type": "invalid_request_error", "code": "invalid_api_key"}),
            AuthError,
        ),
        (
            "openai",
            status(429, {"type": "insufficient_quota", "code": "credit_balance_exhausted"}),
            QuotaExhaustedError,
        ),
        ("openai", status(429, {"type": "rate_limit_error", "code": "slow_down"}), RateLimitError),
        (
            "openai",
            status(400, {"type": "invalid_request_error", "code": "context_length_exceeded"}),
            ContextLengthError,
        ),
        (
            "openai",
            status(404, {"type": "invalid_request_error", "code": "model_not_found"}),
            ModelNotFoundError,
        ),
        ("openai", status(400, {"type": "invalid_request_error", "code": None}), BadRequestError),
        (
            "openai",
            status(503, {"type": "service_unavailable_error", "code": "server_is_overloaded"}),
            OverloadedError,
        ),
        ("openai", status(500, {"type": "server_error"}), ServerError),
        (
            "ollama",
            status(404, {"type": "not_found_error", "message": "model 'x' not found"}),
            ModelNotFoundError,
        ),
        ("ollama", status(503, {"type": "api_error", "message": "server busy"}), OverloadedError),
        ("ollama", status(500, {"type": "api_error"}), ServerError),
        ("ollama", status(400, {"type": "invalid_request_error"}), BadRequestError),
        (
            "vllm",
            status(
                400,
                {
                    "type": "BadRequestError",
                    "message": "This model's maximum context length is 4096 tokens.",
                    "code": 400,
                },
            ),
            ContextLengthError,
        ),
        ("vllm", status(404, {"type": "NotFoundError", "code": 404}), ModelNotFoundError),
        (
            "openrouter",
            status(402, {"code": 402, "message": "Insufficient credits"}),
            QuotaExhaustedError,
        ),
        ("openrouter", status(408, {"code": 408, "message": "timeout"}), LLMTimeoutError),
        ("openrouter", status(403, {"code": 403, "message": "flagged"}), AuthError),
        ("openai", status(422, None), BadRequestError),
    ],
)
async def test_status_errors(provider: str, response: httpx2.Response, cls: type) -> None:
    adapter = make(provider, "m", handler=Recorder(response), capabilities=FULL)
    with pytest.raises(cls) as ei:
        await adapter.complete(req())
    assert type(ei.value) is cls
    assert ei.value.provider == provider
    assert ei.value.status_code == response.status_code


async def test_rate_limit_retry_after_headers() -> None:
    for headers, expected in (({"retry-after": "7"}, 7.0), ({"retry-after-ms": "1500"}, 1.5)):
        response = status(429, {"type": "rate_limit_error"}, **headers)
        adapter = make("openai", "m", handler=Recorder(response), capabilities=FULL)
        with pytest.raises(RateLimitError) as ei:
            await adapter.complete(req())
        assert ei.value.retry_after == expected


async def test_x_should_retry_header_overrides() -> None:
    response = status(500, {"type": "server_error"}, **{"x-should-retry": "false"})
    adapter = make("openai", "m", handler=Recorder(response), capabilities=FULL)
    with pytest.raises(ServerError) as ei:
        await adapter.complete(req())
    assert not ei.value.retryable


async def test_transport_errors() -> None:
    for exc, cls in (
        (httpx2.ConnectError("refused"), LLMConnectionError),
        (httpx2.ReadTimeout("slow"), LLMTimeoutError),
    ):
        adapter = make(handler=Recorder(exc))
        with pytest.raises(cls):
            await adapter.complete(req())
        adapter = make(handler=Recorder(exc))
        with pytest.raises(cls):
            async for _ in adapter.stream(req()):
                pass


async def test_connection_lost_mid_stream_is_interrupted() -> None:
    class Broken(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"id":"x","object":"chat.completion.chunk","created":1,"model":"m",'
            yield b'"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}\n\n'
            raise httpx2.ReadError("dropped")

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=Broken())

    with pytest.raises(StreamInterruptedError) as ei:
        async for _ in make(handler=handler).stream(req()):
            pass
    assert ei.value.retryable


def test_map_error_ignores_foreign_exceptions() -> None:
    assert make()._map_error(KeyError("x")) is None
    assert isinstance(make()._map_error(openai.OpenAIError("x")), ProviderError)


# ====================================================================== review 1: majors


FIXTURES = Path(__file__).resolve().parents[1] / "contract" / "fixtures"


def _recorded_prompt_counts() -> list[tuple[str, dict[str, Any], int]]:
    """(label, request body, reported prompt_tokens) of every recorded Ollama exchange."""
    out = []
    for path in sorted((FIXTURES / "ollama").glob("*.yaml")):
        data = yaml.safe_load(path.read_text())
        if data["source"] != "recorded":
            continue
        for n, it in enumerate(data["interactions"]):
            resp = it.get("response") or {}
            usage = (resp.get("body") or {}).get("usage")
            for ev in resp.get("sse") or []:
                if isinstance(ev.get("data"), dict) and ev["data"].get("usage"):
                    usage = ev["data"]["usage"]
            if usage:
                out.append((f"{path.stem}#{n + 1}", it["request"]["body"], usage["prompt_tokens"]))
    return out


def test_prompt_floor_never_exceeds_a_real_ollama_count() -> None:
    cases = _recorded_prompt_counts()
    assert len(cases) >= 20
    for label, body, prompt_tokens in cases:
        floor = prompt_tokens_floor(body, tokenizer="qwen", reasoning="after_last_user")
        assert 0 < floor <= prompt_tokens, (label, floor, prompt_tokens)


def test_prompt_floor_counts_rendered_text_only() -> None:
    image = base64.b64encode(bytes(range(256)) * 200).decode()  # a real-looking payload
    body = {
        "messages": [
            {"role": "system", "content": "a" * 80},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
                    {"type": "text", "text": "x1y2z3w4"},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "reasoning": "think " * 400,
                "tool_calls": [
                    {
                        "id": "call_" + "z" * 50,
                        "type": "function",
                        "function": {"name": "abcdefgh", "arguments": "12345678"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_" + "z" * 50, "content": "b c d e f g h i "},
        ],
        "response_format": {"type": "json_schema", "json_schema": {"schema": {"x": "y" * 800}}},
    }
    # Per text: "a"*80 collapses to 1 char; the image is 1 token, its 68k base64 chars are
    # not text; ids / the schema are not prompt text; the assistant message has no text,
    # so its tool call counts; reasoning only where the template renders it.
    assert prompt_tokens_floor(body) == 1 + 1  # only the 16-char tool result reaches 16
    # qwen: one per letter run and digit: a | x,1,y,2,z,3,w,4 | abcdefgh, 8 digits | 8
    qwen = 1 + 8 + (1 + 8) + 8 + 1
    assert prompt_tokens_floor(body, tokenizer="qwen") == qwen
    assert prompt_tokens_floor(body, tokenizer="qwen", reasoning="after_last_user") == qwen + 400
    assert prompt_tokens_floor(body, reasoning="after_last_user") == 2 + 2400 // 16
    body["messages"].append({"role": "user", "content": "next question"})  # 2 runs
    assert prompt_tokens_floor(body, tokenizer="qwen", reasoning="after_last_user") == qwen + 2


def test_prompt_floor_on_vision_host_ignores_image_data() -> None:
    caps = local_model_capabilities(context_window=4096, vision=True)
    adapter = make("ollama", "llava", capabilities=caps)
    photo = ImageBlock.from_bytes(bytes(range(256)) * 400, "image/png")  # 136k base64 chars
    adapter.check(req(Message.user(photo, "What is this?"), max_output_tokens=512))


@pytest.mark.parametrize(
    ("text", "real"),
    [  # prompt_tokens measured on Ollama + qwen3:8b (review 2 probes; template overhead
        # included, so real counts are a few tokens above the text's own)
        ("-=" * 3000, 395),  # the densest text measured: ~15 chars per token
        (" responsibility" * 600, 616),
        ("the " * 1500, 1517),
        ("ab" * 3000, 3016),
        ("0123456789" * 300, 3016),  # 3,000 digits (measured with random digits): 1 each
        ("\n\t\n\t" * 1000, 517),
    ],
)
def test_prompt_floor_is_below_measured_real_counts(text: str, real: int) -> None:
    body = {"messages": [{"role": "user", "content": text}]}
    assert prompt_tokens_floor(body) <= real
    assert prompt_tokens_floor(body, tokenizer="qwen") <= real


def test_prior_turn_reasoning_is_not_counted_measured_live() -> None:
    """Measured on Ollama + qwen3:8b: 2,100 chars of reasoning on a turn before the last
    user message add 0 prompt tokens (40 → 40); after it (the current tool loop) they are
    rendered (168 → 592)."""
    thought = "Let me think about this carefully. " * 60
    own = ReasoningBlock(text=thought, provider="ollama", raw={"reasoning": thought})
    adapter = make()
    prior = req(
        Message.user("Hi"),
        Message.assistant(own, "Hello!"),
        Message.user("And now?"),
        system="Be brief.",
    )
    floor = prompt_tokens_floor(
        adapter._compile(adapter.prepare(prior)).body, reasoning="after_last_user"
    )
    assert floor <= 40
    call = ToolCallBlock(id="call_1", name="get_weather", arguments={"city": "Paris"})
    loop = req(
        Message.user("Weather in Paris?"),
        Message.assistant(own, call),
        Message.tool(ToolResultBlock.of(call, "18C")),
        tools=[WEATHER],
    )
    loop_floor = prompt_tokens_floor(
        adapter._compile(adapter.prepare(loop)).body, reasoning="after_last_user"
    )
    assert floor < loop_floor <= 592


async def test_multi_turn_chat_with_thinking_is_not_flagged() -> None:
    """Regression (review 2, BLOCKER 1): turn 2 of a chat whose turn 1 carried reasoning
    reported prompt_tokens far below a floor that counted the dropped reasoning."""
    thought = "Okay, the user greets me. I should answer briefly and kindly. " * 70
    own = ReasoningBlock(text=thought, provider="ollama", raw={"reasoning": thought})
    reply = completion(
        {"content": "Sure."},
        usage={"prompt_tokens": 36, "completion_tokens": 9, "total_tokens": 45},
    )
    adapter = make(handler=Recorder(reply))
    r = await adapter.complete(
        req(
            Message.user("Hi"),
            Message.assistant(own, "Hello! How can I help?"),
            Message.user("Tell me a fact."),
            system="You are a concise assistant.",
        )
    )
    assert r.text == "Sure."


def test_accumulated_prior_reasoning_does_not_cause_precall_refusals() -> None:
    thought = "Considering the request in detail before answering it properly. " * 80
    history: list[Message] = []
    for turn in range(40):  # 40 turns x 5k chars of (unrendered) reasoning = 200k chars
        own = ReasoningBlock(text=thought, provider="ollama", raw={"reasoning": thought})
        history += [Message.user(f"Question {turn}?"), Message.assistant(own, f"Answer {turn}.")]
    make().check(req(*history, Message.user("Last question?"), max_output_tokens=1024))


def test_silent_truncation_preflight_refuses_what_cannot_fit() -> None:
    adapter = make()  # ollama/qwen3:8b: window 4096
    long = " ".join(f"word{i}" for i in range(8000))  # ~73k chars → floor ~4.5k tokens
    with pytest.raises(ContextLengthError, match="lower bound"):
        adapter.check(req(Message.user(long), max_output_tokens=1024))
    adapter.check(req(Message.user("a short question here"), max_output_tokens=1024))
    medium = "lorem ipsum dolor " * 500  # qwen3 floor 1500 letter runs; + 3072 > 4096
    with pytest.raises(ContextLengthError):
        adapter.check(req(Message.user(medium), max_output_tokens=3072))
    adapter.check(req(Message.user(medium), max_output_tokens=2048))
    # Hosts without silent truncation are not pre-checked (they return a real error).
    make("vllm", "m", capabilities=FULL).check(req(Message.user(long * 30)))


async def test_silent_truncation_detected_after_the_call() -> None:
    text = "x y " * 300  # qwen3 floor: 600 letter runs
    truncated = completion(
        {"content": "ok"},
        usage={"prompt_tokens": 120, "completion_tokens": 2, "total_tokens": 122},
    )
    adapter = make(handler=Recorder(truncated))
    records: list[Any] = []
    adapter.add_usage_hook(records.append)
    with pytest.raises(ContextLengthError, match="truncated silently"):
        await adapter.complete(req(Message.user(text), max_output_tokens=256))
    assert [(r.partial, r.usage.input_tokens) for r in records] == [(True, 120)]
    # Streams too: the usage chunk reveals the truncation.
    chunks = [
        chunk({"content": "ok"}),
        chunk({}, finish="stop"),
        chunk(usage={"prompt_tokens": 120, "completion_tokens": 2, "total_tokens": 122}),
    ]
    adapter = make(handler=Recorder(sse(*chunks)))
    with pytest.raises(ContextLengthError):
        async for _ in adapter.stream(req(Message.user(text), max_output_tokens=256)):
            pass
    # A plausible count passes.
    fine = completion(
        {"content": "ok"},
        usage={"prompt_tokens": 700, "completion_tokens": 2, "total_tokens": 702},
    )
    r = await make(handler=Recorder(fine)).complete(req(Message.user(text), max_output_tokens=256))
    assert r.text == "ok"


def test_tool_choice_none_with_tool_history_is_refused_where_emulated() -> None:
    call = ToolCallBlock(id="c1", name="get_weather", arguments={"city": "Paris"})
    history = [
        Message.user("Paris?"),
        Message.assistant(call),
        Message.tool(ToolResultBlock.of(call, "18C")),
        Message.user("Now Tokyo, but answer without tools."),
    ]
    request = req(*history, tools=[WEATHER], tool_choice=ToolChoice.none())
    with pytest.raises(UnsupportedCapability) as ei:
        make().check(request)
    assert ei.value.capability == "tool_choice.none+tool_history"
    # Without tool history the emulation (omit the tools) is kept.
    body = body_of(make(), req(tools=[WEATHER], tool_choice=ToolChoice.none()))
    assert "tools" not in body
    # Hosts that honour tool_choice send it as is.
    body = body_of(make("vllm", "m"), request)
    assert body["tool_choice"] == "none"


class Item(BaseModel):
    name: str


class Node(BaseModel):
    label: str
    children: list[Node] = []


def test_openai_strict_schema_is_object_rooted() -> None:
    adapter = make("openai", "gpt-6-sol")
    adapter.check(req(output_schema=OutputSchema.from_model(RootModel[list[Item]])))
    body = body_of(adapter, req(output_schema=OutputSchema.from_model(RootModel[list[Item]])))
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "RootModel_list_Item__",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/Item"},
                        "title": "RootModel[list[Item]]",
                    }
                },
                "required": ["value"],
                "additionalProperties": False,
                "$defs": {
                    "Item": {
                        "type": "object",
                        "title": "Item",
                        "properties": {"name": {"title": "Name", "type": "string"}},
                        "required": ["name"],
                        "additionalProperties": False,
                    }
                },
            },
        },
    }
    body = body_of(adapter, req(output_schema=OutputSchema.from_model(Node)))
    schema = body["response_format"]["json_schema"]["schema"]
    assert schema["type"] == "object"  # the root $ref is inlined
    assert "$ref" not in schema
    assert schema["properties"]["children"]["items"] == {"$ref": "#/$defs/Node"}
    assert schema["$defs"]["Node"]["additionalProperties"] is False
    assert schema["required"] == ["label", "children"]


def test_strict_host_without_object_root_capability_refuses_array_roots() -> None:
    adapter = make("openai", "m", capabilities=FULL)  # FULL: structured_output_object_root=False
    with pytest.raises(UnsupportedCapability) as ei:
        adapter.check(req(output_schema=OutputSchema.from_model(RootModel[list[Item]])))
    assert ei.value.capability == "structured_output.object_root"
    adapter.check(req(output_schema=OutputSchema.from_model(Node)))  # $ref root: inlined


def test_ollama_keeps_array_root_schemas() -> None:
    body = body_of(make(), req(output_schema=OutputSchema.from_model(RootModel[list[Item]])))
    assert body["response_format"]["json_schema"]["schema"]["type"] == "array"


# ====================================================================== review 1: minors


def test_developer_role_on_openai_system_elsewhere() -> None:
    assert body_of(make("openai", "gpt-6-sol"), req(system="s"))["messages"][0]["role"] == (
        "developer"
    )
    assert body_of(make(), req(system="s"))["messages"][0]["role"] == "system"


async def test_no_request_id_without_the_header() -> None:
    response = completion({"content": "x"})
    response.headers.pop("x-request-id")
    r = await make(handler=Recorder(response)).complete(req())
    assert r.request_id is None


@pytest.mark.parametrize("error_type", ["refusal", "content_policy_violation"])
async def test_openrouter_refusal_errors(error_type: str) -> None:
    error = {"code": 403, "message": "declined", "metadata": {"error_type": error_type}}
    adapter = make("openrouter", "m", handler=Recorder(status(403, error)))
    with pytest.raises(RefusalError) as ei:
        await adapter.complete(req())
    assert ei.value.status_code == 403
    stream = sse(chunk({"content": "x"}), {"error": error}, done=False)
    adapter = make("openrouter", "m", handler=Recorder(stream))
    with pytest.raises(RefusalError):
        async for _ in adapter.stream(req()):
            pass
    timeout = {"code": 504, "message": "slow", "metadata": {"error_type": "timeout"}}
    adapter = make("openrouter", "m", handler=Recorder(status(504, timeout)))
    with pytest.raises(LLMTimeoutError):
        await adapter.complete(req())


async def test_stream_real_id_after_the_name_is_used() -> None:
    chunks = [
        chunk({"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": ""}}]}),
        chunk({"tool_calls": [{"index": 0, "id": "real", "function": {"arguments": "{}"}}]}),
        chunk({}, finish="tool_calls"),
        USAGE_CHUNK,
    ]
    events = [
        e
        async for e in make("vllm", "m", handler=Recorder(sse(*chunks))).stream(
            req(tools=[ToolSpec(name="f")])
        )
    ]
    starts = [e for e in events if isinstance(e, BlockStart)]
    assert [s.tool_call_id for s in starts] == ["real"]


async def test_stream_index_less_fragments() -> None:
    chunks = [
        chunk({"tool_calls": [{"id": "a", "function": {"name": "f", "arguments": '{"x"'}}]}),
        chunk({"tool_calls": [{"function": {"arguments": ":1}"}}]}),
        chunk({}, finish="tool_calls"),
        USAGE_CHUNK,
    ]
    events = [
        e
        async for e in make("vllm", "m", handler=Recorder(sse(*chunks))).stream(
            req(tools=[ToolSpec(name="f")])
        )
    ]
    final = events[-1]
    assert isinstance(final, MessageEnd)
    assert [(c.id, c.arguments) for c in final.response.tool_calls] == [("a", {"x": 1})]
    ambiguous = [
        chunk(
            {"tool_calls": [{"index": 0, "id": "a", "function": {"name": "f", "arguments": ""}}]}
        ),
        chunk(
            {"tool_calls": [{"index": 1, "id": "b", "function": {"name": "f", "arguments": ""}}]}
        ),
        chunk({"tool_calls": [{"function": {"arguments": "{}"}}]}),
    ]
    adapter = make("vllm", "m", handler=Recorder(sse(*ambiguous)))
    with pytest.raises(AdapterError, match="without index"):
        async for _ in adapter.stream(req(tools=[ToolSpec(name="f")])):
            pass


def test_ollama_profile_data() -> None:
    ollama = HOST_PROFILES["ollama"]
    assert ollama.silent_truncation
    assert ollama.rendered_reasoning == "after_last_user"
    assert ollama.server_side_tool_parsing
    caps = capabilities_for("ollama", "qwen3:8b")
    assert caps.default_max_output_tokens == 2048
    assert caps.max_output_tokens < caps.context_window


def test_prompt_floor_brackets_the_measured_truncation() -> None:
    """The canonical cache request is 11,932 tokens on qwen3:8b (Ollama /api/chat with
    truncate=false); /v1 silently answered with prompt_tokens=2050. The floor must lie in
    between: below the true count, above the truncated report."""
    from tests.contract.scenarios import cache_request

    adapter = make()
    floor = prompt_tokens_floor(adapter._compile(adapter.prepare(cache_request())).body)
    assert 2050 < floor <= 11_932


# ====================================================================== review 2


@pytest.mark.parametrize(
    ("prompt", "completion", "rejected"),
    [
        # Reports measured live on Ollama + qwen3:8b (window 4096) after a silent
        # multi-message drop (scratchpad r2/droplevel.out, trunc_multi_r3.out). These
        # sizes happened to land in the top 6%; others land lower and are missed (see the
        # module docstring: 20 of 42 overflowing loops in a live sweep):
        (3880, 16, True),  # ~930-token tool results: lands at 94.7%
        (3978, 16, True),  # ~300-token results: 97.1%
        (4025, 16, True),  # ~120-token results: 98.3%
        (3918, 16, True),  # 4 rounds, NOT cut (fits): rejected anyway (conservative)
        (2984, 256, False),  # 3 rounds: fits, passes
        (3840, 200, False),  # just below 94% with room for the output
        (2364, 300, False),  # agent-demo turn 2 that the old reserve rule rejected
        (3100, 1200, True),  # generation overflow: prompt + completion > window
        (3116, 300, False),  # blind spot: a drop of ~1,480-token messages lands at 76%
    ],
)
async def test_post_call_drop_and_overflow_rules(
    prompt: int, completion: int, rejected: bool
) -> None:
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    request = req(Message.user("task"), max_output_tokens=2048)
    adapter = make(handler=Recorder(completion_response(usage)))
    if rejected:
        with pytest.raises(ContextLengthError):
            await adapter.complete(request)
    else:
        assert (await adapter.complete(request)).text == "ok"
    chunks = [chunk({"content": "ok"}), chunk({}, finish="stop"), chunk(usage=usage)]
    adapter = make(handler=Recorder(sse(*chunks)))
    if rejected:
        with pytest.raises(ContextLengthError):
            async for _ in adapter.stream(request):
                pass
    else:
        events = [e async for e in adapter.stream(request)]
        assert isinstance(events[-1], MessageEnd)
    # Hosts that report overflow themselves are not second-guessed.
    vllm = make("vllm", "m", handler=Recorder(completion_response(usage)))
    assert (await vllm.complete(request)).text == "ok"


def completion_response(usage: dict[str, int]) -> httpx2.Response:
    return completion({"content": "ok"}, usage=usage)


class FakeStream:
    """Stands in for the SDK's AsyncStream: records close(), can block or fail."""

    def __init__(self, chunks: list[dict[str, Any]], *, fail: bool = False, block: bool = False):
        from openai.types.chat import ChatCompletionChunk

        self.chunks = [ChatCompletionChunk.model_validate(c) for c in chunks]
        self.fail, self.block = fail, block
        self.closed = 0
        self.response = None

    def __aiter__(self) -> FakeStream:
        return self

    async def __anext__(self) -> Any:
        if self.chunks:
            return self.chunks.pop(0)
        if self.block:
            await asyncio.Event().wait()
        if self.fail:
            raise openai.APIError("boom", httpx2.Request("POST", "http://x"), body=None)
        raise StopAsyncIteration

    async def close(self) -> None:
        self.closed += 1


def stream_adapter(fake: FakeStream) -> OpenAICompatAdapter:
    adapter = make()

    async def create(**kw: Any) -> FakeStream:
        return fake

    adapter._client.chat.completions.create = create  # type: ignore[method-assign]
    return adapter


async def test_stream_is_closed_when_the_consumer_stops_early() -> None:
    fake = FakeStream([chunk({"content": "a"}), chunk({"content": "b"})], block=True)
    gen = stream_adapter(fake).stream(req())
    async for event in gen:
        if isinstance(event, TextDelta):
            break
    await gen.aclose()
    assert fake.closed == 1


async def test_stream_is_closed_on_error() -> None:
    fake = FakeStream([chunk({"content": "a"})], fail=True)
    with pytest.raises(ProviderError):
        async for _ in stream_adapter(fake).stream(req()):
            pass
    assert fake.closed == 1


async def test_stream_is_closed_on_cancellation() -> None:
    fake = FakeStream([chunk({"content": "a"})], block=True)
    seen = asyncio.Event()

    async def consume() -> None:
        async for event in stream_adapter(fake).stream(req()):
            if isinstance(event, TextDelta):
                seen.set()

    task = asyncio.create_task(consume())
    await seen.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert fake.closed == 1


async def test_stream_is_closed_after_a_normal_end() -> None:
    fake = FakeStream([chunk({"content": "a"}), chunk({}, finish="stop"), USAGE_CHUNK])
    events = [e async for e in stream_adapter(fake).stream(req())]
    assert isinstance(events[-1], MessageEnd)
    assert fake.closed == 1


SWALLOWED = {  # captured from Ollama /v1 (review 2, probes/empty_raw.out): 52 tokens, nothing
    "prompt_tokens": 180,
    "completion_tokens": 52,
    "total_tokens": 232,
}


async def test_swallowed_malformed_tool_call_is_unusable_and_retryable() -> None:
    tools = [ToolSpec(name="write_file")]
    adapter = make(handler=Recorder(completion({"content": ""}, usage=SWALLOWED)))
    with pytest.raises(UnusableAnswerError, match="malformed tool call") as ei:
        await adapter.complete(req(tools=tools))
    assert ei.value.retryable
    chunks = [chunk({"content": ""}), chunk({}, finish="stop"), chunk(usage=SWALLOWED)]
    adapter = make(handler=Recorder(sse(*chunks)))
    with pytest.raises(UnusableAnswerError):
        async for _ in adapter.stream(req(tools=tools)):
            pass
    # Not without tools, not with text, not on hosts that forward raw calls.
    for adapter, request, message in (
        (make(handler=Recorder(completion({"content": ""}, usage=SWALLOWED))), req(), {}),
        (
            make(handler=Recorder(completion({"content": "Done."}, usage=SWALLOWED))),
            req(tools=tools),
            {},
        ),
        (
            make("vllm", "m", handler=Recorder(completion({"content": ""}, usage=SWALLOWED))),
            req(tools=tools),
            {},
        ),
    ):
        r = await adapter.complete(request)
        assert r.stop_reason is StopReason.END_TURN, message


def test_vllm_schema_is_sent_non_strict_with_array_root() -> None:
    body = body_of(
        make("vllm", "m"), req(output_schema=OutputSchema.from_model(RootModel[list[Item]]))
    )
    spec = body["response_format"]["json_schema"]
    assert "strict" not in spec
    assert spec["schema"]["type"] == "array"


async def test_stream_tool_name_fragments_are_concatenated() -> None:
    chunks = [
        chunk({"tool_calls": [{"index": 0, "function": {"name": "get_", "arguments": ""}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"name": "weather"}}]}),
        chunk({"tool_calls": [{"index": 0, "id": "c1", "function": {"arguments": "{}"}}]}),
        chunk({}, finish="tool_calls"),
        USAGE_CHUNK,
    ]
    events = [
        e
        async for e in make("vllm", "m", handler=Recorder(sse(*chunks))).stream(
            req(tools=[WEATHER])
        )
    ]
    final = events[-1]
    assert isinstance(final, MessageEnd)
    assert [c.name for c in final.response.tool_calls] == ["get_weather"]


async def test_index_less_second_call_with_the_same_name_is_a_new_call() -> None:
    chunks = [
        chunk({"tool_calls": [{"function": {"name": "f", "arguments": '{"city":"Paris"}'}}]}),
        chunk({"tool_calls": [{"function": {"name": "f", "arguments": '{"city":"Tokyo"}'}}]}),
        chunk({}, finish="tool_calls"),
        USAGE_CHUNK,
    ]
    events = [
        e
        async for e in make("vllm", "m", handler=Recorder(sse(*chunks))).stream(
            req(tools=[ToolSpec(name="f")])
        )
    ]
    final = events[-1]
    assert isinstance(final, MessageEnd)
    assert [c.arguments for c in final.response.tool_calls] == [
        {"city": "Paris"},
        {"city": "Tokyo"},
    ]
