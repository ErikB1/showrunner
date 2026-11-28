"""The template-method behaviour of LLMAdapter, exercised through ScriptedModel and a
minimal hand-written subclass."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import httpx2
import jsonschema
import pytest
from pydantic import BaseModel, RootModel

from kit.llm.adapters.base import (
    LLMAdapter,
    UsageRecord,
    classify_transport_error,
    extract_json_text,
)
from kit.llm.capabilities import ModelCapabilities, StructuredOutputMode
from kit.llm.errors import (
    AdapterError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    OverloadedError,
    ProviderError,
    RateLimitError,
    RefusalError,
    SchemaValidationError,
    StreamInterruptedError,
    TruncatedError,
    UnsupportedCapability,
    UnusableAnswerError,
)
from kit.llm.streaming import (
    BlockStart,
    MessageEnd,
    MessageStart,
    MessageStop,
    StreamAccumulator,
    StreamEvent,
    StreamRestart,
    TextDelta,
    ToolCallArgsDelta,
    accumulate,
)
from kit.llm.types import (
    STRUCTURED_OUTPUT_TOOL_NAME,
    CacheBreakpoint,
    CacheHints,
    Message,
    OutputSchema,
    ReasoningBlock,
    Request,
    Response,
    Role,
    StopReason,
    TextBlock,
    ToolCallBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    Usage,
)
from kit.testing import (
    SCRIPTED_CAPABILITIES,
    ScriptedModel,
    ScriptExhausted,
    http_error,
    json_reply,
    refusal,
    reply,
    tool_call,
)


class Weather(BaseModel):
    city: str
    temp_c: int


def ask(**kw: Any) -> Request:
    kw.setdefault("messages", [Message.user("Weather in Paris as JSON")])
    return Request(**kw)


def with_mode(mode: StructuredOutputMode) -> ModelCapabilities:
    return SCRIPTED_CAPABILITIES.model_copy(update={"structured_output": mode})


async def collect(model: Any, request: Request) -> list[Any]:
    return [e async for e in model.stream(request)]


# ---------------------------------------------------------------------- structured output


class TestStructuredOutput:
    async def test_valid_first_time(self) -> None:
        model = ScriptedModel([json_reply({"city": "Paris", "temp_c": 18})])
        resp = await model.complete(ask(output_schema=Weather))
        assert resp.parsed == Weather(city="Paris", temp_c=18)
        assert resp.repair_attempts == 0
        assert model.calls == 1

    async def test_code_fences_tolerated(self) -> None:
        model = ScriptedModel([reply('```json\n{"city": "Paris", "temp_c": 18}\n```')])
        resp = await model.complete(ask(output_schema=Weather))
        assert resp.parsed == Weather(city="Paris", temp_c=18)

    async def test_repair_retry_succeeds(self) -> None:
        records: list[UsageRecord] = []
        model = ScriptedModel(
            [
                reply('{"city": "Paris"}', usage=Usage(input_tokens=10, output_tokens=5)),
                json_reply(
                    {"city": "Paris", "temp_c": 18}, usage=Usage(input_tokens=20, output_tokens=6)
                ),
            ],
            usage_hooks=[records.append],
        )
        resp = await model.complete(ask(output_schema=Weather, metadata={"run": "r1"}))
        assert resp.parsed == Weather(city="Paris", temp_c=18)
        assert resp.repair_attempts == 1
        assert resp.usage == Usage(input_tokens=30, output_tokens=11)
        assert [r.purpose for r in records] == ["primary", "repair"]
        assert all(r.metadata == {"run": "r1"} for r in records)
        repair_req = model.requests[1]
        # history = original + failed answer + feedback naming the missing field
        assert [m.role for m in repair_req.messages] == [Role.USER, Role.ASSISTANT, Role.USER]
        assert repair_req.messages[1].text == '{"city": "Paris"}'
        assert "temp_c" in repair_req.messages[2].text
        assert repair_req.output_schema is not None

    async def test_repair_retry_fails_raises_schema_error(self) -> None:
        model = ScriptedModel([reply("not json at all"), reply('{"city": 3}')])
        with pytest.raises(SchemaValidationError) as ei:
            await model.complete(ask(output_schema=Weather))
        err = ei.value
        assert err.raw_output == '{"city": 3}'
        assert any("city" in e for e in err.errors)
        assert err.response is not None
        assert err.provider == "scripted"
        assert model.calls == 2  # exactly one repair

    async def test_dict_schema_validated_with_jsonschema(self) -> None:
        schema = {
            "type": "object",
            "properties": {"n": {"type": "integer", "minimum": 0}},
            "required": ["n"],
        }
        model = ScriptedModel([json_reply({"n": -1}), json_reply({"n": 4})])
        resp = await model.complete(ask(output_schema=schema))
        assert resp.parsed == {"n": 4}
        assert "minimum" in model.requests[1].messages[-1].text

    async def test_refusal_raises(self) -> None:
        model = ScriptedModel([refusal()])
        with pytest.raises(RefusalError) as ei:
            await model.complete(ask(output_schema=Weather))
        assert ei.value.response.stop_reason is StopReason.REFUSAL
        assert model.calls == 1  # no repair for refusals

    async def test_content_filter_raises_refusal(self) -> None:
        model = ScriptedModel([refusal("", stop=StopReason.CONTENT_FILTER)])
        with pytest.raises(RefusalError):
            await model.complete(ask(output_schema=Weather))

    async def test_truncated_raises(self) -> None:
        model = ScriptedModel([reply('{"city": "Pa', stop="max_tokens")])
        with pytest.raises(TruncatedError):
            await model.complete(ask(output_schema=Weather))

    async def test_without_schema_refusal_is_returned(self) -> None:
        model = ScriptedModel([refusal()])
        resp = await model.complete(ask())
        assert resp.stop_reason is StopReason.REFUSAL

    async def test_tool_use_is_not_validated(self) -> None:
        model = ScriptedModel([reply(tool_calls=[tool_call("lookup", {"q": "x"})])])
        resp = await model.complete(ask(output_schema=Weather, tools=[ToolSpec(name="lookup")]))
        assert resp.stop_reason is StopReason.TOOL_USE
        assert resp.parsed is None

    async def test_forced_tool_mode(self) -> None:
        model = ScriptedModel(
            [json_reply({"city": "Paris"}), json_reply({"city": "Paris", "temp_c": 18})],
            capabilities=with_mode(StructuredOutputMode.FORCED_TOOL),
        )
        resp = await model.complete(ask(output_schema=Weather))
        sent = model.requests[0]
        assert [t.name for t in sent.tools] == [STRUCTURED_OUTPUT_TOOL_NAME]
        assert sent.tool_choice is not None
        assert sent.tool_choice.name == STRUCTURED_OUTPUT_TOOL_NAME
        assert sent.output_schema is None  # emulated: subclass never sees it
        # synthetic call converted to a text block; no dangling tool call
        assert resp.stop_reason is StopReason.END_TURN
        assert resp.tool_calls == []
        assert json.loads(resp.text) == {"city": "Paris", "temp_c": 18}
        assert resp.parsed == Weather(city="Paris", temp_c=18)
        # repair answered the synthetic call with an error tool result
        repair = model.requests[1].messages
        assert repair[1].tool_calls[0].name == STRUCTURED_OUTPUT_TOOL_NAME
        result = repair[2].tool_results[0]
        assert result.is_error
        assert result.tool_call_id == repair[1].tool_calls[0].id
        assert "temp_c" in result.text

    async def test_forced_tool_mode_with_caller_tools_uses_required(self) -> None:
        model = ScriptedModel(
            [json_reply({"city": "Paris", "temp_c": 1})],
            capabilities=with_mode(StructuredOutputMode.FORCED_TOOL),
        )
        await model.complete(ask(output_schema=Weather, tools=[ToolSpec(name="lookup")]))
        sent = model.requests[0]
        assert [t.name for t in sent.tools] == ["lookup", STRUCTURED_OUTPUT_TOOL_NAME]
        assert sent.tool_choice is not None
        assert sent.tool_choice.mode == "required"

    async def test_prompt_only_mode(self) -> None:
        model = ScriptedModel(
            [json_reply({"city": "Paris", "temp_c": 18})],
            capabilities=with_mode(StructuredOutputMode.PROMPT_ONLY),
        )
        resp = await model.complete(ask(output_schema=Weather, system="Be terse."))
        sent = model.requests[0]
        assert sent.output_schema is None
        assert sent.system is not None
        assert sent.system.startswith("Be terse.")
        assert '"temp_c"' in sent.system
        assert resp.parsed == Weather(city="Paris", temp_c=18)

    async def test_stream_repair_emits_restart_and_single_end(self) -> None:
        model = ScriptedModel(
            [reply('{"city": "Paris"}'), json_reply({"city": "Paris", "temp_c": 18})]
        )
        events = await collect(model, ask(output_schema=Weather))
        restarts = [e for e in events if isinstance(e, StreamRestart)]
        ends = [e for e in events if isinstance(e, MessageEnd)]
        assert len(restarts) == 1
        assert "temp_c" in restarts[0].reason
        assert len(ends) == 1
        assert events[-1] is ends[0]
        assert ends[0].response.parsed == Weather(city="Paris", temp_c=18)
        assert ends[0].response.repair_attempts == 1
        # the accumulator honours the restart
        assert (await accumulate(model_stream(events))).parsed is not None

    async def test_stream_forced_tool_shows_json_as_text(self) -> None:
        model = ScriptedModel(
            [json_reply({"city": "Paris", "temp_c": 18})],
            capabilities=with_mode(StructuredOutputMode.FORCED_TOOL),
        )
        events = await collect(model, ask(output_schema=Weather))
        streamed = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert json.loads(streamed) == {"city": "Paris", "temp_c": 18}
        assert events[-1].response.parsed == Weather(city="Paris", temp_c=18)

    async def test_stream_repair_failure_raises(self) -> None:
        model = ScriptedModel([reply("nope"), reply("still nope")])
        with pytest.raises(SchemaValidationError):
            await collect(model, ask(output_schema=Weather))


async def model_stream(events: list[Any]) -> AsyncIterator[Any]:
    for e in events:
        yield e


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1}', '{"a": 1}'),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ("```\n[1, 2]\n```", "[1, 2]"),
        ('Here you go: {"a": 1} hope it helps', '{"a": 1}'),
        ("no json", "no json"),
    ],
)
def test_extract_json_text(text: str, expected: str) -> None:
    assert extract_json_text(text) == expected


# ---------------------------------------------------------------------- template behaviour


class TestTemplate:
    async def test_capabilities_checked_before_any_call(self) -> None:
        caps = SCRIPTED_CAPABILITIES.model_copy(update={"tool_calling": False})
        model = ScriptedModel([reply("unused")], capabilities=caps)
        with pytest.raises(UnsupportedCapability):
            await model.complete(ask(tools=[ToolSpec(name="t")]))
        with pytest.raises(UnsupportedCapability):
            await collect(model, ask(tools=[ToolSpec(name="t")]))
        assert model.calls == 0
        assert model.remaining == 1

    async def test_foreign_raw_stripped_before_compile(self) -> None:
        history = [
            Message.user("hi"),
            Message.assistant(
                ReasoningBlock(text="theirs", provider="anthropic", raw={"signature": "x"}),
                ReasoningBlock(text="ours", provider="scripted", raw={"signature": "y"}),
                ToolCallBlock(id="1", name="t", provider="gemini", raw={"thoughtSignature": "z"}),
            ),
            Message.tool(ToolResultBlock(tool_call_id="1", name="t", content=[])),
        ]
        model = ScriptedModel([reply("ok")])
        await model.complete(Request(messages=history, tools=[ToolSpec(name="t")]))
        sent = model.requests[0].messages[1]
        assert [b.text for b in sent.reasoning] == ["ours"]
        assert sent.reasoning[0].raw == {"signature": "y"}
        assert sent.tool_calls[0].raw is None
        assert sent.tool_calls[0].provider is None

    async def test_max_output_tokens_defaulted(self) -> None:
        model = ScriptedModel([reply("ok")])
        await model.complete(ask())
        # the declared default, not the ceiling (round-2 MINOR 4)
        caps = SCRIPTED_CAPABILITIES
        assert model.requests[0].max_output_tokens == caps.default_max_output_tokens
        assert caps.default_max_output_tokens < caps.max_output_tokens

    async def test_identity_and_latency(self) -> None:
        model = ScriptedModel([reply("ok")], model="scripted-xl")
        resp = await model.complete(ask())
        assert resp.provider == "scripted"
        assert resp.model == "scripted-xl"
        assert resp.latency_ms is not None
        assert resp.latency_ms >= 0

    async def test_http_errors_mapped_and_annotated(self) -> None:
        model = ScriptedModel([http_error(429, "slow down", headers={"retry-after": "2"})])
        with pytest.raises(RateLimitError) as ei:
            await model.complete(ask())
        assert ei.value.retry_after == 2.0
        assert ei.value.provider == "scripted"
        assert ei.value.model == "scripted-model"

    async def test_timeout_enforced(self) -> None:
        model = ScriptedModel([reply("late")], delay_s=0.5)
        with pytest.raises(LLMTimeoutError):
            await model.complete(ask(timeout_s=0.01))

    async def test_stream_timeout_enforced(self) -> None:
        model = ScriptedModel([reply("late")], delay_s=0.5)
        with pytest.raises(LLMTimeoutError):
            await collect(model, ask(timeout_s=0.01))

    async def test_script_exhaustion_is_not_disguised(self) -> None:
        model = ScriptedModel([])
        with pytest.raises(ScriptExhausted):
            await model.complete(ask())

    async def test_usage_hooks_sync_async_and_removal(self) -> None:
        seen: list[str] = []

        async def async_hook(rec: UsageRecord) -> None:
            await asyncio.sleep(0)
            seen.append(f"async:{rec.usage.output_tokens}")

        model = ScriptedModel(
            [reply("a", usage=Usage(output_tokens=1)), reply("b", usage=Usage(output_tokens=2))]
        )
        remove = model.add_usage_hook(lambda r: seen.append(f"sync:{r.streamed}"))
        model.add_usage_hook(async_hook)
        await model.complete(ask())
        remove()
        await collect(model, ask())
        assert seen == ["sync:False", "async:1", "async:2"]

    async def test_hook_exception_propagates(self) -> None:
        class Budget(Exception):
            pass

        def hook(_: UsageRecord) -> None:
            raise Budget

        model = ScriptedModel([reply("a")], usage_hooks=[hook])
        with pytest.raises(Budget):
            await model.complete(ask())

    async def test_stream_ends_with_message_end_matching_complete(self) -> None:
        script = [reply("hello there", reasoning="think", tool_calls=[tool_call("t", {"a": 1})])]
        a = ScriptedModel(list(script))
        b = ScriptedModel(list(script))
        req = ask(tools=[ToolSpec(name="t")])
        done = await a.complete(req)
        events = await collect(b, req)
        assert isinstance(events[-1], MessageEnd)
        streamed = events[-1].response
        assert streamed.message == done.message
        assert streamed.usage == done.usage
        assert streamed.stop_reason == done.stop_reason

    async def test_interrupted_stream_raises(self) -> None:
        model = ScriptedModel([reply("a long answer", interrupt_after=3)])
        with pytest.raises(StreamInterruptedError):
            await collect(model, ask())


# ---------------------------------------------------------------------- a minimal subclass


class _Boom(Exception):
    pass


class MiniAdapter(LLMAdapter[dict[str, Any], dict[str, Any]]):
    """Smallest possible adapter: shows exactly which hooks a provider implements."""

    default_provider = "mini"

    def __init__(self, behaviour: str, provider: str | None = None) -> None:
        super().__init__(
            model="mini-1",
            provider=provider,
            capabilities=ModelCapabilities(context_window=1000, max_output_tokens=100),
        )
        self.behaviour = behaviour
        self.payloads: list[dict[str, Any]] = []

    def _compile(self, request: Request) -> dict[str, Any]:
        return {"prompt": request.messages[-1].text, "max": request.max_output_tokens}

    async def _send(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(payload)
        if self.behaviour == "unknown-error":
            raise RuntimeError("socket on fire")
        if self.behaviour == "mapped-error":
            raise _Boom
        if self.behaviour == "mapper-crashes":
            raise KeyError("x")
        return {"out": payload["prompt"].upper(), "tok": 3}

    def _parse(self, raw: dict[str, Any]) -> Response:
        return Response(
            message=Message.assistant(raw["out"]),
            stop_reason=StopReason.END_TURN,
            usage=Usage(input_tokens=1, output_tokens=raw["tok"]),
        )

    async def _stream_events(self, payload: dict[str, Any]) -> AsyncIterator[StreamEvent]:
        raise NotImplementedError
        yield  # pragma: no cover

    def _map_error(self, exc: Exception) -> LLMError | None:
        if isinstance(exc, _Boom):
            return RateLimitError("mapped", retry_after=1)
        if isinstance(exc, KeyError):
            raise ValueError("mapper bug")
        return None


class TestMiniAdapter:
    async def test_happy_path(self) -> None:
        a = MiniAdapter("ok")
        resp = await a.complete(ask(messages=[Message.user("hi")]))
        assert resp.text == "HI"
        assert resp.provider == "mini"
        assert resp.model == "mini-1"  # filled from the adapter
        assert a.payloads == [{"prompt": "hi", "max": 100}]

    async def test_unknown_exception_becomes_provider_error(self) -> None:
        with pytest.raises(ProviderError, match="socket on fire") as ei:
            await MiniAdapter("unknown-error").complete(ask())
        assert isinstance(ei.value.__cause__, RuntimeError)

    async def test_mapped_exception(self) -> None:
        with pytest.raises(RateLimitError) as ei:
            await MiniAdapter("mapped-error").complete(ask())
        assert ei.value.provider == "mini"
        assert ei.value.model == "mini-1"

    async def test_crashing_mapper_does_not_hide_error(self) -> None:
        with pytest.raises(ProviderError, match="KeyError"):
            await MiniAdapter("mapper-crashes").complete(ask())


# ---------------------------------------------------------------------- review fixes


class TestProviderPerInstance:  # MAJOR 1
    async def test_constructor_sets_provider_and_blocks_carry_it(self) -> None:
        model = ScriptedModel([reply("hi", reasoning="r")], provider="ollama")
        resp = await model.complete(ask())
        assert model.provider == "ollama"
        assert resp.provider == "ollama"
        assert {b.provider for b in resp.message.content} == {"ollama"}

    async def test_same_class_two_providers_strip_each_other(self) -> None:
        first = ScriptedModel(
            [reply(reasoning="mine", tool_calls=[tool_call("t")])], provider="openrouter"
        )
        r1 = await first.complete(ask(tools=[ToolSpec(name="t")]))
        second = ScriptedModel([reply("done")], provider="vllm")
        history = [
            Message.user("go"),
            r1.message,
            Message.tool(ToolResultBlock.of(r1.tool_calls[0], "ok")),
        ]
        await second.complete(Request(messages=history, tools=[ToolSpec(name="t")]))
        assert second.requests[0].messages[1].reasoning == []  # foreign reasoning dropped

    def test_default_provider_from_class(self) -> None:
        assert MiniAdapter("ok").provider == "mini"
        assert MiniAdapter("ok", provider="vllm").provider == "vllm"


class TestForcedToolConsistency:  # MAJOR 3
    caps = with_mode(StructuredOutputMode.FORCED_TOOL)
    pretty = '{"city": "Paris", "temp_c": 18}'

    def script(self) -> list[Any]:
        return [
            reply(
                "Sure, here it is.",
                reasoning="thinking",
                tool_calls=[
                    tool_call(
                        STRUCTURED_OUTPUT_TOOL_NAME,
                        {"city": "Paris", "temp_c": 18},
                        arguments_text=self.pretty,
                        raw={"sig": "keep-me"},
                    )
                ],
            )
        ]

    async def test_complete_keeps_provider_string_and_suppresses_preamble(self) -> None:
        resp = await ScriptedModel(self.script(), capabilities=self.caps).complete(
            ask(output_schema=Weather)
        )
        assert resp.text == self.pretty  # provider's own string, not re-dumped
        assert [b.type for b in resp.message.content] == ["reasoning", "text"]
        assert resp.stop_reason is StopReason.END_TURN
        assert resp.original_message is not None  # the synthetic call's raw is reachable
        synth = resp.original_message.tool_calls[0]
        assert synth.raw == {"sig": "keep-me"}
        assert resp.original_message.text == "Sure, here it is."

    async def test_stream_matches_complete_exactly(self) -> None:
        done = await ScriptedModel(self.script(), capabilities=self.caps).complete(
            ask(output_schema=Weather)
        )
        events = await collect(
            ScriptedModel(self.script(), capabilities=self.caps), ask(output_schema=Weather)
        )
        streamed = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert streamed == self.pretty  # no preamble, provider formatting kept
        acc = StreamAccumulator()
        for e in events[:-1]:
            acc.add(e)
        rebuilt = acc.build()
        final = events[-1].response
        assert rebuilt.message == final.message
        assert rebuilt.stop_reason == final.stop_reason == StopReason.END_TURN
        assert final.message == done.message
        assert final.parsed == done.parsed == Weather(city="Paris", temp_c=18)


class TestRequestCheckHook:  # MAJOR 4
    @staticmethod
    def no_thinking_with_forced_tools(req: Request) -> None:
        if (
            req.effort not in (None, "none")
            and req.tool_choice
            and req.tool_choice.mode
            in (
                "required",
                "tool",
            )
        ):
            raise UnsupportedCapability("thinking + forced tool", capability="effort+tool_choice")

    async def test_combination_refused_before_any_call_on_both_paths(self) -> None:
        model = ScriptedModel([reply("unused")], request_check=self.no_thinking_with_forced_tools)
        bad = ask(tools=[ToolSpec(name="t")], tool_choice="required", effort="medium")
        with pytest.raises(UnsupportedCapability) as ei:
            await model.complete(bad)
        assert ei.value.capability == "effort+tool_choice"
        with pytest.raises(UnsupportedCapability):
            await collect(model, bad)
        assert model.calls == 0

    async def test_each_flag_alone_is_fine(self) -> None:
        model = ScriptedModel(
            [reply(tool_calls=[tool_call("t")]), reply("ok")],
            request_check=self.no_thinking_with_forced_tools,
        )
        await model.complete(ask(tools=[ToolSpec(name="t")], tool_choice="required"))
        await model.complete(ask(effort="medium"))


class TestCacheHintRemap:  # MINOR 12
    async def test_indices_follow_dropped_messages(self) -> None:
        history = [
            Message.user("a"),
            Message.assistant(ReasoningBlock(text="x", provider="anthropic", raw={"s": 1})),
            Message.user("b"),
            Message.assistant("c"),
            Message.user("d"),
        ]
        hints = CacheHints(
            breakpoints=[
                CacheBreakpoint(after="message", message_index=1),  # dropped -> previous kept (0)
                CacheBreakpoint(after="message", message_index=3),  # -> 2
                CacheBreakpoint(after="message", message_index=-1),  # last (4) -> 3
                CacheBreakpoint(after="system"),
            ]
        )
        model = ScriptedModel([reply("ok")], validate_conversation=False)
        await model.complete(Request(messages=history, cache_hints=hints))
        sent = model.requests[0]
        assert len(sent.messages) == 4
        assert sent.cache_hints is not None
        assert [b.message_index for b in sent.cache_hints.breakpoints] == [0, 2, 3, None]


class TestPartialUsageAndProtocol:  # MINOR 13
    async def test_abandoned_stream_reports_partial_usage(self) -> None:
        records: list[UsageRecord] = []
        model = ScriptedModel(
            [reply("a long answer " * 5, usage=Usage(input_tokens=40, output_tokens=9))],
            usage_hooks=[records.append],
        )
        async with contextlib.aclosing(model.stream(ask())) as events:
            async for e in events:
                if isinstance(e, TextDelta):
                    break
        assert len(records) == 1
        assert records[0].partial is True
        assert records[0].usage.input_tokens == 40  # what was reported before the break

    async def test_interrupted_stream_reports_partial_usage(self) -> None:
        records: list[UsageRecord] = []
        model = ScriptedModel([reply("abc", interrupt_after=4)], usage_hooks=[records.append])
        with pytest.raises(StreamInterruptedError):
            await collect(model, ask())
        assert [r.partial for r in records] == [True]
        assert records[0].request_id == "scripted-1"

    async def test_error_before_any_event_reports_nothing(self) -> None:
        records: list[UsageRecord] = []
        model = ScriptedModel([http_error(429)], usage_hooks=[records.append])
        with pytest.raises(RateLimitError):
            await collect(model, ask())
        assert records == []

    async def test_protocol_violation_is_adapter_error(self) -> None:
        class Broken(MiniAdapter):
            async def _stream_events(self, payload: dict[str, Any]) -> AsyncIterator[StreamEvent]:
                yield ToolCallArgsDelta(index=0, delta="{}")

        with pytest.raises(AdapterError) as ei:
            await collect(Broken("ok"), ask())
        assert ei.value.fallback_ok is False
        assert ei.value.trips_breaker is False

    async def test_invalid_canonical_object_is_adapter_error(self) -> None:
        class Broken(MiniAdapter):
            def _parse(self, raw: dict[str, Any]) -> Response:
                return Response(
                    message=Message.assistant(ToolCallBlock(id="", name="t")),
                    stop_reason=StopReason.TOOL_USE,
                )

        with pytest.raises(AdapterError):
            await Broken("ok").complete(ask())

    async def test_tool_call_block_start_without_id_rejected(self) -> None:
        class Broken(MiniAdapter):
            async def _stream_events(self, payload: dict[str, Any]) -> AsyncIterator[StreamEvent]:
                yield BlockStart(index=0, kind="tool_call", tool_name="t")

        with pytest.raises(AdapterError):
            await collect(Broken("ok"), ask())


class TestNotFinal:  # MINOR 14
    @pytest.mark.parametrize(
        ("stop", "exc"),
        [
            ("pause", UnusableAnswerError),
            ("other", UnusableAnswerError),
            ("context_length", TruncatedError),
        ],
    )
    async def test_structured_output_refuses_non_final_stops(
        self, stop: str, exc: type[Exception]
    ) -> None:
        model = ScriptedModel([json_reply({"city": "Paris", "temp_c": 18}, stop=stop)])
        with pytest.raises(exc):
            await model.complete(ask(output_schema=Weather))
        assert model.calls == 1


class TestForcedToolKeepsCallerTools:  # MINOR 15
    async def test_tool_choice_none_keeps_tools_and_forces_synthetic(self) -> None:
        history = [
            Message.user("find it"),
            Message.assistant(ToolCallBlock(id="c1", name="search")),
            Message.tool(ToolResultBlock(tool_call_id="c1", name="search", content=[])),
        ]
        model = ScriptedModel(
            [json_reply({"city": "Paris", "temp_c": 1})],
            capabilities=with_mode(StructuredOutputMode.FORCED_TOOL),
        )
        await model.complete(
            Request(
                messages=history,
                tools=[ToolSpec(name="search")],
                tool_choice=ToolChoice.none(),
                output_schema=OutputSchema.from_model(Weather),
            )
        )
        sent = model.requests[0]
        assert [t.name for t in sent.tools] == ["search", STRUCTURED_OUTPUT_TOOL_NAME]
        assert sent.tool_choice == ToolChoice.tool(STRUCTURED_OUTPUT_TOOL_NAME)


class TestUsageRecordIdentity:  # MINOR 10
    async def test_configured_and_reported_model_and_tier(self) -> None:
        records: list[UsageRecord] = []
        model = ScriptedModel(
            [
                reply(
                    "x",
                    model="scripted-model-2026-11-01",
                    service_tier="batch",
                    usage=Usage(input_tokens=1, cache_write_long_tokens=50, output_tokens=1),
                )
            ],
            model="scripted-model",
            usage_hooks=[records.append],
        )
        resp = await model.complete(ask())
        rec = records[0]
        assert rec.model == "scripted-model"
        assert rec.provider_model == "scripted-model-2026-11-01"
        assert rec.service_tier == "batch"
        assert rec.usage.cache_write_long_tokens == 50
        assert resp.service_tier == "batch"


class TestMidStreamErrors:  # MAJOR 2b through the base class
    async def test_in_stream_overload_maps_to_retryable(self) -> None:
        model = ScriptedModel(
            [
                reply(
                    "partial answer",
                    interrupt_after=3,
                    interrupt_with=http_error(200, "overloaded", overloaded=True),
                )
            ]
        )
        with pytest.raises(OverloadedError) as ei:
            await collect(model, ask())
        assert ei.value.retryable
        assert ei.value.status_code == 200


# ---------------------------------------------------------------------- review round 2


class TestServiceTierStreamed:  # R2 MAJOR 2
    async def test_stream_and_complete_agree_on_tier(self) -> None:
        records: list[UsageRecord] = []
        script = [reply("hi", service_tier="priority"), reply("hi", service_tier="priority")]
        model = ScriptedModel(script, usage_hooks=[records.append])
        done = await model.complete(ask())
        events = await collect(model, ask())
        assert done.service_tier == events[-1].response.service_tier == "priority"
        assert [r.service_tier for r in records] == ["priority", "priority"]


class TestCheckSeesPreparedRequest:  # R2 MAJOR 3
    @staticmethod
    def refuse_thinking_with_forced_tools(req: Request) -> None:
        forced = req.tool_choice is not None and req.tool_choice.mode in ("required", "tool")
        if forced and req.effort not in (None, "none"):
            raise UnsupportedCapability("no", capability="effort+tool_choice")

    async def test_forced_tool_schema_with_effort_refused_on_both_paths(self) -> None:
        model = ScriptedModel(
            [json_reply({"city": "Paris", "temp_c": 1})],
            capabilities=with_mode(StructuredOutputMode.FORCED_TOOL),
            request_check=self.refuse_thinking_with_forced_tools,
        )
        bad = ask(output_schema=Weather, effort="medium")
        with pytest.raises(UnsupportedCapability):
            await model.complete(bad)
        with pytest.raises(UnsupportedCapability):
            await collect(model, bad)
        assert model.calls == 0
        model.check(ask(output_schema=Weather))  # fine without effort
        with pytest.raises(UnsupportedCapability):
            model.check(bad)


class _Bug(MiniAdapter):
    """MiniAdapter whose own code (not the provider) fails in a chosen place."""

    def __init__(self, where: str) -> None:
        super().__init__("ok")
        self.where = where

    def _compile(self, request: Request) -> dict[str, Any]:
        if self.where == "compile":
            raise KeyError("missing")
        return super()._compile(request)

    def _parse(self, raw: dict[str, Any]) -> Response:
        if self.where == "parse":
            raise AttributeError("no such field")
        return super()._parse(raw)

    async def _stream_events(self, payload: dict[str, Any]) -> AsyncIterator[StreamEvent]:
        yield MessageStart(provider="mini")
        if self.where == "translate":
            raise AttributeError("bad translation")
        if self.where == "sdk":
            raise _Boom  # recognised by _map_error
        if self.where == "message_end":
            yield MessageEnd(
                response=Response(message=Message.assistant("x"), stop_reason=StopReason.END_TURN)
            )
        if self.where == "restart":
            yield StreamRestart(reason="x")
        yield TextDelta(index=0, text="ok")
        yield MessageStop(stop_reason=StopReason.END_TURN)

    def _check_request(self, request: Request) -> None:
        if self.where == "check":
            raise TypeError("buggy check")


class TestAdapterBugsAreAdapterErrors:  # R2 MAJOR 4, MINOR 11
    @pytest.mark.parametrize("where", ["compile", "parse", "check"])
    async def test_complete_path(self, where: str) -> None:
        with pytest.raises(AdapterError) as ei:
            await _Bug(where).complete(ask())
        assert (ei.value.fallback_ok, ei.value.trips_breaker) == (False, False)
        assert ei.value.provider == "mini"

    @pytest.mark.parametrize("where", ["compile", "translate", "message_end", "restart"])
    async def test_stream_path(self, where: str) -> None:
        with pytest.raises(AdapterError):
            await collect(_Bug(where), ask())

    async def test_recognised_provider_errors_still_mapped_in_streams(self) -> None:
        with pytest.raises(RateLimitError):
            await collect(_Bug("sdk"), ask())

    async def test_unknown_error_from_the_provider_call_stays_provider_error(self) -> None:
        with pytest.raises(ProviderError):
            await MiniAdapter("unknown-error").complete(ask())

    async def test_clean_stream_works(self) -> None:
        events = await collect(_Bug("none"), ask())
        assert events[-1].response.text == "ok"


class TestStreamTimeoutIsProviderWait:  # R2 MAJOR 5
    async def test_slow_consumer_does_not_time_out(self) -> None:
        model = ScriptedModel([reply("x" * 64)], chunk_size=8)  # >8 events
        count = 0
        async for _ in model.stream(ask(timeout_s=0.2)):
            count += 1
            await asyncio.sleep(0.05)  # 0.05s x ~14 events >> 0.2s
        assert count > 8

    async def test_slow_provider_still_times_out(self) -> None:
        model = ScriptedModel([reply("late")], delay_s=0.5)
        with pytest.raises(LLMTimeoutError):
            await collect(model, ask(timeout_s=0.05))


class TestEmptyAnswers:  # R2 MAJOR 6
    async def test_empty_answer_goes_through_repair(self) -> None:
        model = ScriptedModel([reply(None), json_reply({"city": "Paris", "temp_c": 18})])
        resp = await model.complete(ask(output_schema=Weather))
        assert resp.parsed == Weather(city="Paris", temp_c=18)
        repair = model.requests[1]
        assert [m.role for m in repair.messages] == [Role.USER, Role.USER]  # no empty assistant
        assert repair.conversation_problems() == []

    async def test_empty_answer_twice_is_schema_error(self) -> None:
        model = ScriptedModel([reply(None), reply("")])
        with pytest.raises(SchemaValidationError):
            await model.complete(ask(output_schema=Weather))

    async def test_empty_text_blocks_never_reach_the_caller_or_provider(self) -> None:
        model = ScriptedModel(
            [
                reply("", tool_calls=[tool_call("t")]),
                reply("", tool_calls=[tool_call("t", id="call_1")]),
            ]
        )
        done = await model.complete(ask(tools=[ToolSpec(name="t")]))
        assert [b.type for b in done.message.content] == ["tool_call"]
        events = await collect(model, ask(tools=[ToolSpec(name="t")]))
        acc = StreamAccumulator()
        for e in events[:-1]:
            acc.add(e)
        assert acc.build().message == events[-1].response.message == done.message
        history = [Message.user("a"), Message.assistant(""), Message.user("b", "")]
        follow = ScriptedModel([reply("ok")], validate_conversation=False)
        await follow.complete(Request(messages=history))
        sent = follow.requests[0].messages
        assert [m.role for m in sent] == [Role.USER, Role.USER]
        assert [b.type for m in sent for b in m.content] == ["text", "text"]


class Node(BaseModel):
    name: str
    children: list[Node] = []


class Item(BaseModel):
    sku: str


class Items(RootModel[list[Item]]):
    pass


class TestForcedToolSchemaShapes:  # R2 MAJOR 7
    @pytest.mark.parametrize(
        ("model_cls", "value"),
        [
            (Node, {"name": "root", "children": [{"name": "leaf", "children": []}]}),
            (Items, [{"sku": "a"}, {"sku": "b"}]),
        ],
    )
    async def test_defs_resolve_and_answer_validates(
        self, model_cls: type[BaseModel], value: Any
    ) -> None:
        model = ScriptedModel(
            [json_reply(value)], capabilities=with_mode(StructuredOutputMode.FORCED_TOOL)
        )
        resp = await model.complete(ask(output_schema=OutputSchema.from_model(model_cls)))
        params = model.requests[0].tools[-1].parameters
        jsonschema.Draft202012Validator.check_schema(params)
        original = resp.original_message
        assert original is not None
        args = original.tool_calls[0].arguments
        jsonschema.validate(args, params)  # resolves #/$defs/... (PointerToNowhere before)
        assert params["type"] == "object"
        assert resp.parsed == model_cls.model_validate(value)


class TestPartialUsageHookFailure:  # R2 MINOR 9
    async def test_provider_error_wins_over_failing_hook(self) -> None:
        def budget(_: UsageRecord) -> None:
            raise RuntimeError("budget exceeded")

        model = ScriptedModel(
            [
                reply(
                    "partial",
                    interrupt_after=3,
                    interrupt_with=http_error(200, "overloaded", overloaded=True),
                )
            ],
            usage_hooks=[budget],
        )
        with pytest.raises(OverloadedError) as ei:
            await collect(model, ask())
        assert any("budget exceeded" in n for n in getattr(ei.value, "__notes__", []))


# ---------------------------------------------------------------------- review round 3


class TestTransportErrors:  # R3 MAJOR A
    async def test_mid_stream_drop_is_stream_interrupted(self) -> None:
        model = ScriptedModel(
            [
                reply(
                    "a long answer",
                    interrupt_after=4,
                    interrupt_with=httpx2.ReadError("connection reset"),
                )
            ]
        )
        with pytest.raises(StreamInterruptedError) as ei:
            await collect(model, ask())
        assert (ei.value.retryable, ei.value.fallback_ok) == (True, True)
        assert ei.value.provider == "scripted"

    @pytest.mark.parametrize(
        ("exc", "cls"),
        [
            (httpx2.ReadTimeout("slow"), LLMTimeoutError),
            (httpx2.RemoteProtocolError("bad framing"), StreamInterruptedError),
            (httpx.ReadError("httpx too"), StreamInterruptedError),
        ],
    )
    async def test_mid_stream_variants(self, exc: Exception, cls: type[Exception]) -> None:
        model = ScriptedModel([reply("abc def", interrupt_after=3, interrupt_with=exc)])
        with pytest.raises(cls):
            await collect(model, ask())

    async def test_before_any_event_is_connection_error(self) -> None:
        model = ScriptedModel(
            [reply("x", interrupt_after=0, interrupt_with=httpx2.ConnectError("refused"))]
        )
        with pytest.raises(LLMConnectionError) as ei:
            await collect(model, ask())
        assert not isinstance(ei.value, StreamInterruptedError)

    @pytest.mark.parametrize(
        ("exc", "cls"),
        [
            (httpx2.ConnectError("refused"), LLMConnectionError),
            (httpx2.ReadTimeout("slow"), LLMTimeoutError),
            (httpx.ConnectError("refused"), LLMConnectionError),
        ],
    )
    async def test_complete_path_unwrapped_sdk(self, exc: Exception, cls: type[LLMError]) -> None:
        with pytest.raises(cls) as ei:
            await ScriptedModel([exc]).complete(ask())
        assert ei.value.retryable

    async def test_adapter_mapping_still_wins(self) -> None:
        with pytest.raises(RateLimitError):
            await collect(_Bug("sdk"), ask())

    def test_classifier_ignores_non_transport(self) -> None:
        assert classify_transport_error(ValueError("x")) is None


class TestAppendOnlyOwnTurns:  # R3 MAJOR B
    async def test_own_turn_replayed_unchanged_including_empty_text_with_raw(self) -> None:
        own = Message.assistant(
            ReasoningBlock(text="t", provider="anthropic", raw={"signature": "s1"}),
            TextBlock(text="", provider="anthropic", raw={"type": "text", "text": ""}),
            ToolCallBlock(id="toolu_1", name="t", provider="anthropic", raw={"id": "toolu_1"}),
        )
        history = [
            Message.user("q"),
            own,
            Message.tool(ToolResultBlock(tool_call_id="toolu_1", name="t", content=[])),
        ]
        model = ScriptedModel([reply("ok")], provider="anthropic")
        await model.complete(Request(messages=history, tools=[ToolSpec(name="t")]))
        assert model.requests[0].messages[1] == own


class TestParseFailureUsage:  # R3 MINOR 1
    async def test_billed_call_with_broken_parse_is_reported_partial(self) -> None:
        class BrokenParse(ScriptedModel):
            def _parse(self, raw: Any) -> Response:
                raise KeyError("unexpected block type")

        records: list[UsageRecord] = []
        model = BrokenParse(
            [reply("x", usage=Usage(input_tokens=21, output_tokens=4))],
            usage_hooks=[records.append],
        )
        with pytest.raises(AdapterError):
            await model.complete(ask())
        assert [(r.partial, r.usage.input_tokens, r.streamed) for r in records] == [
            (True, 21, False)
        ]


class TestStreamTimeoutTotal:  # R3 MINOR 2
    async def test_total_provider_wait_is_bounded_not_per_event(self) -> None:
        # every event arrives well within timeout_s, but the total wait exceeds it
        model = ScriptedModel([reply("x" * 64)], chunk_size=8, event_delay_s=0.03)
        with pytest.raises(LLMTimeoutError):
            await collect(model, ask(timeout_s=0.15))


class TestNonObjectSchemaText:  # R3 MINOR 3
    @pytest.mark.parametrize(
        "mode",
        [StructuredOutputMode.FORCED_TOOL, StructuredOutputMode.NATIVE_JSON_SCHEMA],
    )
    async def test_text_is_the_bare_value_in_every_mode(self, mode: StructuredOutputMode) -> None:
        value = [{"sku": "a"}]
        caps = with_mode(mode)
        schema = OutputSchema.from_model(Items)
        done = await ScriptedModel([json_reply(value)], capabilities=caps).complete(
            ask(output_schema=schema)
        )
        events = await collect(
            ScriptedModel([json_reply(value)], capabilities=caps), ask(output_schema=schema)
        )
        streamed = events[-1].response
        assert json.loads(done.text) == json.loads(streamed.text) == value
        assert done.parsed == streamed.parsed == Items.model_validate(value)
        assert "".join(e.text for e in events if isinstance(e, TextDelta)) == streamed.text
        acc = StreamAccumulator()
        for e in events[:-1]:
            acc.add(e)
        assert acc.build().message == streamed.message


class TestUsageAfterStop:  # R3 MINOR 4
    async def test_cut_before_announced_usage_is_partial(self) -> None:
        records: list[UsageRecord] = []
        u = Usage(input_tokens=5, output_tokens=7)
        events_total = len(
            list(
                ScriptedModel()._events_for(
                    Response(
                        message=Message.assistant("hi"), stop_reason=StopReason.END_TURN, usage=u
                    ),
                    usage_after_stop=True,
                )
            )
        )
        model = ScriptedModel(
            [
                reply("hi", usage=u, usage_after_stop=True, interrupt_after=events_total - 1),
                reply("hi", usage=u, usage_after_stop=True),
            ],
            usage_hooks=[records.append],
        )
        await collect(model, ask())
        await collect(model, ask())
        assert [r.partial for r in records] == [True, False]
        assert records[1].usage == u


class TestToolSettingsWithoutTools:  # R3 round-2 partial
    async def test_normalised_away_before_the_provider(self) -> None:
        model = ScriptedModel([reply("ok")])
        await model.complete(ask(tool_choice=ToolChoice.none(), parallel_tool_calls=False))
        sent = model.requests[0]
        assert (sent.tool_choice, sent.parallel_tool_calls) == (None, None)

    async def test_kept_when_tools_exist(self) -> None:
        model = ScriptedModel([reply("ok")])
        await model.complete(
            ask(
                tools=[ToolSpec(name="t")], tool_choice=ToolChoice.none(), parallel_tool_calls=False
            )
        )
        sent = model.requests[0]
        assert (sent.tool_choice, sent.parallel_tool_calls) == (ToolChoice.none(), False)


def test_check_does_not_record_a_call() -> None:  # R3 nit
    model = ScriptedModel([reply("x")])
    model.check(ask())
    assert model.original_requests == []
    assert model.requests == []


# ---------------------------------------------------------------------- adapter-author items


class TestPartialRecordsKeepTier:  # Anthropic author item 2
    async def test_broken_stream_reports_the_tier_seen_so_far(self) -> None:
        records: list[UsageRecord] = []
        model = ScriptedModel(
            [reply("a long answer", service_tier="priority", interrupt_after=4)],
            usage_hooks=[records.append],
        )
        with pytest.raises(StreamInterruptedError):
            await collect(model, ask())
        assert [(r.partial, r.service_tier) for r in records] == [(True, "priority")]

    async def test_parse_failure_reports_the_raw_tier(self) -> None:
        class BrokenParse(ScriptedModel):
            def _parse(self, raw: Any) -> Response:
                raise KeyError("unexpected")

        records: list[UsageRecord] = []
        model = BrokenParse(
            [reply("x", usage=Usage(input_tokens=3), service_tier="batch")],
            usage_hooks=[records.append],
        )
        with pytest.raises(AdapterError):
            await model.complete(ask())
        assert [(r.partial, r.service_tier) for r in records] == [(True, "batch")]


class TestNativeWrappedSchemaText:  # Anthropic author item 3, R4 minor 1
    async def test_object_root_mode_is_wrapped_and_unwrapped_by_the_base(self) -> None:
        value = [{"sku": "a"}, {"sku": "b"}]
        schema = OutputSchema.from_model(Items)
        caps = SCRIPTED_CAPABILITIES.model_copy(update={"structured_output_object_root": True})
        model = ScriptedModel([json_reply(value)], capabilities=caps)
        done = await model.complete(ask(output_schema=schema))
        sent = model.requests[0]
        assert sent.output_wrapped
        assert sent.output_schema is not None
        assert sent.output_schema.json_schema["type"] == "object"  # the adapter gets a root
        assert json.loads(done.text) == value  # bare, unwrapped once
        assert done.parsed == Items.model_validate(value)
        events = await collect(
            ScriptedModel([json_reply(value)], capabilities=caps, chunk_size=5),
            ask(output_schema=schema),
        )
        streamed = events[-1].response
        assert json.loads(streamed.text) == value
        assert "".join(e.text for e in events if isinstance(e, TextDelta)) == streamed.text
        acc = StreamAccumulator()
        for e in events[:-1]:
            acc.add(e)
        assert acc.build().message == streamed.message

    async def test_object_schemas_are_never_wrapped(self) -> None:
        caps = SCRIPTED_CAPABILITIES.model_copy(update={"structured_output_object_root": True})
        model = ScriptedModel([reply('{"value": 1}')], capabilities=caps)
        resp = await model.complete(
            ask(
                output_schema=OutputSchema.from_json_schema(
                    {
                        "type": "object",
                        "properties": {"value": {"type": "integer"}},
                        "required": ["value"],
                    }
                )
            )
        )
        assert not model.requests[0].output_wrapped
        assert resp.text == '{"value": 1}'


def test_public_schema_helpers_and_old_names() -> None:  # Anthropic author item 4
    from kit.llm.adapters import base

    schema = OutputSchema.from_model(Items).json_schema
    params, wrapped = base.wrap_output_schema(schema)
    assert wrapped is True
    assert params["type"] == "object"
    assert base.object_schema(schema) == params
    assert not hasattr(base, "_object_schema")  # R4: unused aliases removed
    assert {"object_schema", "wrap_output_schema"} <= set(base.__all__)


class TestWrappedConnectionErrorMidStream:  # R3 MAJOR A, openai-style wrapping
    async def test_connection_error_after_events_is_interrupted(self) -> None:
        model = ScriptedModel(
            [reply("abc def", interrupt_after=4, interrupt_with=LLMConnectionError("reset"))]
        )
        with pytest.raises(StreamInterruptedError):
            await collect(model, ask())

    async def test_connection_error_before_events_stays_connection_error(self) -> None:
        model = ScriptedModel(
            [reply("abc", interrupt_after=0, interrupt_with=LLMConnectionError("refused"))]
        )
        with pytest.raises(LLMConnectionError) as ei:
            await collect(model, ask())
        assert type(ei.value) is LLMConnectionError


# ---------------------------------------------------------------------- review round 4


class ValueA(BaseModel):
    value: int


class ValueB(BaseModel):
    name: str


class AOrB(RootModel[ValueA | ValueB]):
    pass


MODES: list[tuple[str, ModelCapabilities]] = [
    ("native", SCRIPTED_CAPABILITIES),
    (
        "native-object-root",
        SCRIPTED_CAPABILITIES.model_copy(update={"structured_output_object_root": True}),
    ),
    ("forced-tool", with_mode(StructuredOutputMode.FORCED_TOOL)),
    ("prompt-only", with_mode(StructuredOutputMode.PROMPT_ONLY)),
    (
        "prompt-only-object-root",
        with_mode(StructuredOutputMode.PROMPT_ONLY).model_copy(
            update={"structured_output_object_root": True}
        ),
    ),
]


class TestWrapUnwrapExactlyOnce:  # R4 minor 1
    @pytest.mark.parametrize(("mode", "caps"), MODES, ids=[m for m, _ in MODES])
    async def test_root_union_whose_member_has_a_value_field(
        self, mode: str, caps: ModelCapabilities
    ) -> None:
        """A case found in review: the correct answer {"value": 5} (an A) must not be unwrapped
        to 5 by a second unwrap or by an adapter that never wrapped."""
        schema = OutputSchema.from_model(AOrB)
        for path in ("complete", "stream"):
            model = ScriptedModel([json_reply({"value": 5})], capabilities=caps)
            if path == "complete":
                resp = await model.complete(ask(output_schema=schema))
            else:
                resp = (await collect(model, ask(output_schema=schema)))[-1].response
            assert resp.parsed == AOrB(ValueA(value=5)), (mode, path)
            assert json.loads(resp.text) == {"value": 5}, (mode, path)
            assert model.calls == 1, f"{mode}/{path}: needed a repair"

    async def test_non_wrapping_adapter_streams_incrementally(self) -> None:
        value = [{"sku": str(i)} for i in range(5)]
        model = ScriptedModel([json_reply(value)], chunk_size=6)  # native, no object root
        events = await collect(model, ask(output_schema=OutputSchema.from_model(Items)))
        deltas = [e.text for e in events if isinstance(e, TextDelta)]
        assert len(deltas) > 3, "a schema that was not wrapped must not be buffered"
        assert json.loads("".join(deltas)) == value
        assert not model.requests[0].output_wrapped
        assert events[-1].response.parsed == Items.model_validate(value)


class TestForcedToolSecondSyntheticCall:  # R4 nit
    async def test_second_synthetic_call_hidden_in_stream_and_message(self) -> None:
        caps = with_mode(StructuredOutputMode.FORCED_TOOL)
        first = {"city": "Paris", "temp_c": 18}
        script = [
            reply(
                tool_calls=[
                    tool_call(STRUCTURED_OUTPUT_TOOL_NAME, first),
                    tool_call(STRUCTURED_OUTPUT_TOOL_NAME, {"city": "Rome", "temp_c": 30}),
                ],
                unchecked=True,
            )
        ]
        done = await ScriptedModel(list(script), capabilities=caps).complete(
            ask(output_schema=Weather)
        )
        events = await collect(
            ScriptedModel(list(script), capabilities=caps), ask(output_schema=Weather)
        )
        streamed = events[-1].response
        assert json.loads(streamed.text) == json.loads(done.text) == first
        assert [b.type for b in streamed.message.content] == ["text"]
        assert "Rome" not in "".join(e.text for e in events if isinstance(e, TextDelta))
        assert not any(isinstance(e, ToolCallArgsDelta) for e in events)
        assert streamed.stop_reason is StopReason.END_TURN


def _all_exception_classes(module: Any) -> list[type[BaseException]]:
    return sorted(
        {o for o in vars(module).values() if isinstance(o, type) and issubclass(o, BaseException)},
        key=lambda c: c.__name__,
    )


#: Every httpx2 / httpx exception class → (expected class or None, retryable, trips breaker).
TRANSPORT_TABLE: dict[str, tuple[type[LLMError] | None, bool, bool]] = {
    "CloseError": (LLMConnectionError, True, True),
    "ConnectError": (LLMConnectionError, True, True),
    "ConnectTimeout": (LLMTimeoutError, True, True),
    "CookieConflict": (None, False, False),
    "DecodingError": (LLMConnectionError, True, True),
    "HTTPError": (None, False, False),
    "HTTPStatusError": (None, False, False),
    "InvalidURL": (None, False, False),
    "LocalProtocolError": (AdapterError, False, False),
    "NetworkError": (LLMConnectionError, True, True),
    "PoolTimeout": (LLMTimeoutError, True, False),
    "ProtocolError": (LLMConnectionError, True, True),
    "ProxyError": (LLMConnectionError, True, True),
    "ReadError": (LLMConnectionError, True, True),
    "ReadTimeout": (LLMTimeoutError, True, True),
    "RemoteProtocolError": (LLMConnectionError, True, True),
    "RequestError": (None, False, False),
    "RequestNotRead": (None, False, False),
    "ResponseNotRead": (None, False, False),
    "SSEError": (LLMConnectionError, True, True),
    "StreamClosed": (None, False, False),
    "StreamConsumed": (None, False, False),
    "StreamError": (None, False, False),
    "TimeoutException": (LLMTimeoutError, True, True),
    "TooManyRedirects": (AdapterError, False, False),
    "TransportError": (LLMConnectionError, True, True),
    "UnsupportedProtocol": (AdapterError, False, False),
    "WriteError": (LLMConnectionError, True, True),
    "WriteTimeout": (LLMTimeoutError, True, True),
}


def _instance(cls: type[BaseException]) -> BaseException:
    if cls.__name__ == "HTTPStatusError":
        request = httpx2.Request("GET", "https://x")
        return cls("x", request=request, response=httpx2.Response(500, request=request))  # type: ignore[call-arg]
    try:
        return cls("x")
    except TypeError:
        return cls()


@pytest.mark.parametrize("module", [httpx2, httpx], ids=["httpx2", "httpx"])
def test_transport_table_covers_every_exception_class(module: Any) -> None:  # R4 minor 4
    """A new exception class in either library fails here until it is classified."""
    for cls in _all_exception_classes(module):
        assert cls.__name__ in TRANSPORT_TABLE, f"unclassified {module.__name__}.{cls.__name__}"
        expected, retryable, trips = TRANSPORT_TABLE[cls.__name__]
        got = classify_transport_error(_instance(cls))
        if expected is None:
            assert got is None, cls
            continue
        assert type(got) is expected, (cls, got)
        assert got is not None
        assert (got.retryable, got.trips_breaker) == (retryable, trips), cls
        if expected is AdapterError:
            assert got.fallback_ok is False


async def test_decoding_error_mid_stream_is_interrupted() -> None:  # R4 minor 4
    model = ScriptedModel(
        [reply("abc def", interrupt_after=4, interrupt_with=httpx2.DecodingError("bad gzip"))]
    )
    with pytest.raises(StreamInterruptedError):
        await collect(model, ask())


async def test_upgrade_keeps_instance_flag_overrides() -> None:  # R4 nit
    model = ScriptedModel(
        [
            reply(
                "abc def",
                interrupt_after=4,
                interrupt_with=LLMConnectionError("x", retryable=False),
            )
        ]
    )
    with pytest.raises(StreamInterruptedError) as ei:
        await collect(model, ask())
    assert ei.value.retryable is False


async def test_tool_only_settings_without_tools_are_not_refused() -> None:  # R4 minor 2
    caps = SCRIPTED_CAPABILITIES.model_copy(update={"parallel_tool_calls_control": False})
    model = ScriptedModel([reply("ok")], capabilities=caps)
    await model.complete(ask(parallel_tool_calls=False))  # no tools: dropped, not refused
    with pytest.raises(UnsupportedCapability):
        await model.complete(ask(tools=[ToolSpec(name="t")], parallel_tool_calls=False))


async def test_unknown_service_tier_is_carried_everywhere() -> None:
    """An unrecognised tier stays "unknown" (never silently "standard") on complete and
    stream responses, stream events, the accumulator and every usage record."""
    records: list[UsageRecord] = []
    model = ScriptedModel(
        [
            reply("hi", service_tier="unknown"),
            reply("hi", service_tier="unknown"),
            reply("a long answer", service_tier="unknown", interrupt_after=4),
        ],
        usage_hooks=[records.append],
    )
    done = await model.complete(ask())
    events = await collect(model, ask())
    starts = [e for e in events if isinstance(e, MessageStart)]
    assert starts[0].service_tier == "unknown"
    acc = StreamAccumulator()
    for e in events[:-1]:
        acc.add(e)
    assert acc.service_tier == acc.build().service_tier == "unknown"
    assert done.service_tier == events[-1].response.service_tier == "unknown"
    with pytest.raises(StreamInterruptedError):
        await collect(model, ask())
    assert [(r.service_tier, r.partial) for r in records] == [
        ("unknown", False),
        ("unknown", False),
        ("unknown", True),
    ]
