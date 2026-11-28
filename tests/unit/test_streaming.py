from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from typing import Any

import pytest

from kit.llm.errors import StreamInterruptedError
from kit.llm.streaming import (
    BlockEnd,
    BlockStart,
    MessageEnd,
    MessageStart,
    MessageStop,
    ReasoningDelta,
    StreamAccumulator,
    StreamProtocolError,
    StreamRestart,
    TextDelta,
    ToolCallArgsDelta,
    UsageTracker,
    UsageUpdate,
    accumulate,
    parse_tool_arguments,
)
from kit.llm.types import (
    Message,
    ReasoningBlock,
    Response,
    StopReason,
    TextBlock,
    ToolCallBlock,
    Usage,
)


def _acc(events: Iterable[Any]) -> StreamAccumulator:
    acc = StreamAccumulator()
    for e in events:
        acc.add(e)
    return acc


def test_anthropic_shaped_stream_with_reasoning_signature_and_parallel_tools() -> None:
    sig = {"type": "thinking", "thinking": "plan it", "signature": "sig=="}
    events = [
        MessageStart(provider="anthropic", model="claude-x", request_id="req_9"),
        UsageUpdate(usage=Usage(input_tokens=100, cache_read_tokens=40)),
        BlockStart(index=0, kind="reasoning"),
        ReasoningDelta(index=0, text="plan "),
        ReasoningDelta(index=0, text="it"),
        BlockEnd(index=0, provider="anthropic", raw=sig),
        BlockStart(index=1, kind="text"),
        TextDelta(index=1, text="Checking"),
        TextDelta(index=1, text=" both."),
        BlockEnd(index=1, provider="anthropic"),
        BlockStart(index=2, kind="tool_call", tool_call_id="t1", tool_name="get_weather"),
        ToolCallArgsDelta(index=2, delta='{"city":'),
        ToolCallArgsDelta(index=2, delta=' "Paris"}'),
        BlockEnd(index=2),
        BlockStart(index=3, kind="tool_call", tool_call_id="t2", tool_name="get_weather"),
        ToolCallArgsDelta(index=3, delta='{"city": "Tokyo"}'),
        UsageUpdate(  # complete cumulative snapshot (latest wins)
            usage=Usage(
                input_tokens=100, cache_read_tokens=40, output_tokens=55, reasoning_tokens=20
            )
        ),
        MessageStop(stop_reason=StopReason.TOOL_USE, raw_stop_reason="tool_use"),
    ]
    resp = _acc(events).build()
    assert resp.provider == "anthropic"
    assert resp.model == "claude-x"
    assert resp.request_id == "req_9"
    assert resp.stop_reason is StopReason.TOOL_USE
    assert resp.raw_stop_reason == "tool_use"
    assert resp.usage == Usage(
        input_tokens=100, cache_read_tokens=40, output_tokens=55, reasoning_tokens=20
    )
    r, t, c1, c2 = resp.message.content
    assert r == ReasoningBlock(text="plan it", provider="anthropic", raw=sig)
    assert t == TextBlock(text="Checking both.", provider="anthropic")
    assert c1 == ToolCallBlock(
        id="t1",
        name="get_weather",
        arguments={"city": "Paris"},
        arguments_text='{"city": "Paris"}',  # exactly what the provider streamed
    )
    assert isinstance(c2, ToolCallBlock)
    assert c2.arguments == {"city": "Tokyo"}  # closed implicitly at message end


def test_implicit_text_block_and_index_order() -> None:
    events = [
        TextDelta(index=5, text="world"),
        TextDelta(index=2, text="hello "),
        MessageStop(stop_reason=StopReason.END_TURN),
    ]
    resp = _acc(events).build(provider="openai", model="gpt")
    assert resp.text == "hello world"
    assert resp.provider == "openai"
    assert resp.model == "gpt"


def test_redacted_reasoning_from_block_start_raw() -> None:
    raw = {"type": "redacted_thinking", "data": "xyz"}
    events = [
        BlockStart(index=0, kind="reasoning", redacted=True, provider="anthropic", raw=raw),
        BlockEnd(index=0),
        MessageStop(stop_reason=StopReason.END_TURN),
    ]
    block = _acc(events).build().message.content[0]
    assert block == ReasoningBlock(text="", redacted=True, provider="anthropic", raw=raw)


def test_usage_latest_snapshot_wins() -> None:
    events = [
        UsageUpdate(usage=Usage(input_tokens=100, output_tokens=1)),
        UsageUpdate(usage=Usage(input_tokens=20, cache_read_tokens=80, output_tokens=7)),
        MessageStop(stop_reason=StopReason.END_TURN),
    ]
    assert _acc(events).build().usage == Usage(
        input_tokens=20, cache_read_tokens=80, output_tokens=7
    )


def test_usage_tracker_late_cached_count_does_not_overcount() -> None:
    """Gemini-style: cachedContentTokenCount only arrives in a later chunk."""
    t = UsageTracker(input_includes_cache=True, output_includes_reasoning=False)
    first = t.update(input=100, output=3)
    assert first.input_tokens == 100
    last = t.update(input=100, cache_read=80, output=10, reasoning=5)
    assert last == Usage(
        input_tokens=20, cache_read_tokens=80, output_tokens=15, reasoning_tokens=5
    )
    # replaying the snapshots through the accumulator ends at the derived value
    events = [
        UsageUpdate(usage=first),
        UsageUpdate(usage=last),
        MessageStop(stop_reason=StopReason.END_TURN),
    ]
    assert _acc(events).build().usage.input_tokens == 20


def test_usage_tracker_anthropic_style() -> None:
    t = UsageTracker(input_includes_cache=False, output_includes_reasoning=True)
    t.update(input=12, cache_read=500, cache_write=40, cache_write_long=60)
    u = t.update(output=30)
    assert u == Usage(
        input_tokens=12,
        cache_read_tokens=500,
        cache_write_tokens=40,
        cache_write_long_tokens=60,
        output_tokens=30,
    )
    assert u.total_input_tokens == 612


def test_invalid_tool_arguments_are_preserved() -> None:
    events = [
        BlockStart(index=0, kind="tool_call", tool_call_id="c", tool_name="f"),
        ToolCallArgsDelta(index=0, delta='{"a": '),
        MessageStop(stop_reason=StopReason.MAX_TOKENS),
    ]
    call = _acc(events).build().message.tool_calls[0]
    assert call.arguments == {}
    assert call.invalid_arguments == '{"a": '


def test_missing_stop_raises_interrupted() -> None:
    acc = _acc([TextDelta(index=0, text="partial")])
    with pytest.raises(StreamInterruptedError) as ei:
        acc.build(provider="p", model="m")
    assert ei.value.retryable is True


def test_restart_discards_previous_attempt() -> None:
    events = [
        TextDelta(index=0, text="bad json"),
        UsageUpdate(usage=Usage(output_tokens=99)),
        MessageStop(stop_reason=StopReason.END_TURN),
        StreamRestart(reason="repair"),
        TextDelta(index=0, text='{"ok": true}'),
        UsageUpdate(usage=Usage(output_tokens=3)),
        MessageStop(stop_reason=StopReason.END_TURN),
    ]
    resp = _acc(events).build()
    assert resp.text == '{"ok": true}'
    assert resp.usage.output_tokens == 3


def test_message_end_is_authoritative() -> None:
    final = Response(message=Message.assistant("final"), stop_reason=StopReason.END_TURN)
    acc = _acc([TextDelta(index=0, text="ignored"), MessageEnd(response=final)])
    assert acc.build() is final


@pytest.mark.parametrize(
    "events",
    [
        [ToolCallArgsDelta(index=0, delta="{}")],
        [BlockEnd(index=3)],
        [
            BlockStart(index=0, kind="tool_call", tool_call_id="x", tool_name="f"),
            TextDelta(index=0, text="x"),
        ],
    ],
)
def test_malformed_sequences_raise(events: list[Any]) -> None:
    with pytest.raises(ValueError, match=r"index|block"):
        _acc(events)


def test_non_event_rejected() -> None:
    with pytest.raises(StreamProtocolError):
        StreamAccumulator().add("nope")


def test_tool_call_identity_required() -> None:
    with pytest.raises(ValueError, match="tool_call_id"):
        BlockStart(index=0, kind="tool_call", tool_name="t")
    with pytest.raises(ValueError, match="tool_call_id"):
        BlockStart(index=0, kind="tool_call", tool_call_id="c")


async def test_accumulate_async_helper() -> None:
    async def gen() -> AsyncIterator[Any]:
        yield TextDelta(index=0, text="a")
        yield MessageStop(stop_reason=StopReason.END_TURN)

    assert (await accumulate(gen())).text == "a"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", ({}, None)),
        ('{"a": 1}', ({"a": 1}, None)),
        ("[1]", ({}, "[1]")),
        ("{bad", ({}, "{bad")),
    ],
)
def test_parse_tool_arguments(text: str, expected: tuple[dict[str, Any], str | None]) -> None:
    assert parse_tool_arguments(text) == expected


def test_service_tier_latest_wins() -> None:  # R2 MAJOR 2
    events = [
        MessageStart(service_tier="priority"),
        TextDelta(index=0, text="x"),
        MessageStop(stop_reason=StopReason.END_TURN),
    ]
    assert _acc(events).build().service_tier == "priority"
    events[-1] = MessageStop(stop_reason=StopReason.END_TURN, service_tier="batch")
    assert _acc(events).build().service_tier == "batch"
    assert _acc([MessageStop(stop_reason=StopReason.END_TURN)]).build().service_tier == "standard"


def test_empty_text_block_dropped_unless_it_has_raw() -> None:  # R2 MAJOR 6
    events = [
        BlockStart(index=0, kind="text"),
        BlockEnd(index=0),
        BlockStart(index=1, kind="text", provider="gemini", raw={"thoughtSignature": "s"}),
        BlockEnd(index=1),
        MessageStop(stop_reason=StopReason.END_TURN),
    ]
    content = _acc(events).build().message.content
    assert len(content) == 1
    assert content[0].raw == {"thoughtSignature": "s"}


def test_usage_may_follow_message_stop() -> None:  # R2 MINOR 8 (OpenAI ordering)
    events = [
        TextDelta(index=0, text="x"),
        MessageStop(stop_reason=StopReason.END_TURN),
        UsageUpdate(usage=Usage(input_tokens=3, output_tokens=1)),
    ]
    assert _acc(events).build().usage.input_tokens == 3


def test_usage_incomplete_when_announced_usage_never_arrives() -> None:  # R3 MINOR 4
    stop = MessageStop(stop_reason=StopReason.END_TURN, usage_follows=True)
    acc = _acc([TextDelta(index=0, text="x"), stop])
    assert acc.usage_incomplete
    acc.add(UsageUpdate(usage=Usage(input_tokens=1, output_tokens=1)))
    assert not acc.usage_incomplete
    assert not _acc([MessageStop(stop_reason=StopReason.END_TURN)]).usage_incomplete
