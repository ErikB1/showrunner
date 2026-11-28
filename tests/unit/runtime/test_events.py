"""Event envelope, emitter numbering and delivery, sinks, JSONL round trip, run context."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from kit.llm.types import Usage
from kit.runtime import (
    EventEmitter,
    JsonlEventSink,
    MemoryEventSink,
    ModelCallFinished,
    ModelDelta,
    RunContext,
    RunInfo,
    RunStarted,
    StopInfo,
    parse_event,
    read_events_jsonl,
)
from kit.runtime.events import Event, RunFinished

NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)


def info() -> RunInfo:
    return RunInfo.create(agent="a", context=RunContext(run_id="r", stage="s"), parent=None)


def emitter(**kw: object) -> EventEmitter:
    return EventEmitter(envelope=info().envelope(), seq=5, now=lambda: NOW, **kw)  # type: ignore[arg-type]


def test_emitter_numbers_events_and_deltas_do_not_consume_seq() -> None:
    mem = MemoryEventSink()
    em = emitter(sinks=[mem])
    started = em.emit(RunStarted, span_id="x", parent_span_id=None, provider="p", model="m")
    em.delta(
        seq=started.seq,
        span_id="x/1/model",
        parent_span_id="x",
        turn=1,
        kind="text",
        index=0,
        text="hi",
        delta_index=0,
    )
    fin = em.emit(
        ModelCallFinished, span_id="x/1/model", parent_span_id="x", turn=1, provider="p", model="m"
    )
    assert (started.seq, fin.seq, em.next_seq) == (5, 6, 7)
    assert mem.types() == ["run_started", "model_delta", "model_call_finished"]
    assert started.key.endswith(":5")
    assert started.at == NOW
    assert started.run_id == "r"
    assert started.stage == "s"


def test_a_failing_sink_never_fails_delivery() -> None:
    class Broken:
        def write(self, event: Event) -> None:
            raise RuntimeError("disk full")

    mem = MemoryEventSink()
    seen: list[Event] = []
    em = emitter(sinks=[Broken(), mem], writer=seen.append, forward=seen.append)
    em.emit(RunStarted, span_id="x", parent_span_id=None, provider="p", model="m")
    assert len(mem.events) == 1
    assert len(seen) == 2  # LangGraph writer + parent forward


def test_jsonl_sink_round_trips_typed_events_and_skips_deltas(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    jsonl = JsonlEventSink(path)
    em = emitter(sinks=[jsonl])
    em.emit(RunStarted, span_id="x", parent_span_id=None, provider="p", model="m")
    em.delta(
        seq=5,
        span_id="x",
        parent_span_id=None,
        turn=1,
        kind="text",
        index=0,
        text="t",
        delta_index=0,
    )
    em.emit(
        RunFinished,
        span_id="x",
        parent_span_id=None,
        stop=StopInfo(reason="completed"),
        turns=1,
        usage=Usage(input_tokens=3),
        elapsed_s=0.5,
    )
    jsonl.close()
    events = read_events_jsonl(path)
    assert [type(e) for e in events] == [RunStarted, RunFinished]
    assert isinstance(events[1], RunFinished)
    assert events[1].usage.input_tokens == 3
    assert parse_event(events[0].model_dump(mode="json")) == events[0]


def test_memory_sink_can_drop_deltas() -> None:
    mem = MemoryEventSink(include_deltas=False)
    em = emitter(sinks=[mem])
    em.delta(
        seq=0,
        span_id="x",
        parent_span_id=None,
        turn=1,
        kind="text",
        index=0,
        text="t",
        delta_index=0,
    )
    assert mem.events == []
    assert isinstance(
        ModelDelta(
            **info().envelope(),
            seq=0,
            span_id="x",
            at=NOW,
            turn=1,
            kind="text",
            index=0,
            delta_index=0,
        ),
        Event,
    )


def test_events_are_frozen_and_need_aware_timestamps() -> None:
    ev = emitter().emit(RunStarted, span_id="x", parent_span_id=None, provider="p", model="m")
    with pytest.raises(ValueError, match="frozen"):
        ev.seq = 3
    with pytest.raises(ValueError, match="timezone"):
        RunStarted(
            **info().envelope(),
            seq=0,
            span_id="x",
            at=datetime(2026, 1, 1),
            provider="p",
            model="m",
        )


def test_run_info_metadata_carries_the_ledger_labels() -> None:
    i = RunInfo.create(
        agent="writer",
        context=RunContext(run_id="run-1", stage="script", labels={"tier": "cheap"}),
        parent=None,
    )
    assert i.metadata() == {
        "tier": "cheap",
        "run_id": "run-1",
        "agent": "writer",
        "stage": "script",
        "invocation_id": i.invocation_id,
        "root_invocation_id": i.invocation_id,
    }
    assert i.root_invocation_id == i.invocation_id
    assert i.parent_invocation_id is None
