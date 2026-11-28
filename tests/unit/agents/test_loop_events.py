"""The typed event stream from a real loop: order, numbering, exactly-once delivery across
pause / resume, streaming deltas, LangGraph custom-stream delivery, the JSONL log."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kit.agents import StopReason
from kit.llm.errors import ServerError
from kit.runtime import (
    Event,
    JsonlEventSink,
    ModelCallFinished,
    ModelCallStarted,
    ModelDelta,
    ModelStreamRestarted,
    read_events_jsonl,
)
from kit.testing import ScriptedModel, http_error, json_reply, reply, tool_call
from tests.unit.agents.helpers import RAN, make_agent, sink


def assert_numbered(events: list[Event]) -> None:
    """Non-delta events of one invocation are numbered 0, 1, 2, ... with no gap or repeat."""
    by_inv: dict[str, list[int]] = {}
    for e in events:
        if e.numbered:
            by_inv.setdefault(e.invocation_id, []).append(e.seq)
    for seqs in by_inv.values():
        assert seqs == list(range(len(seqs)))


async def test_streamed_run_yields_deltas_between_start_and_finish() -> None:
    model = ScriptedModel(
        [
            reply("Looking it up now.", tool_calls=[tool_call("lookup", {"query": "x"})]),
            reply("The final answer is forty-two."),
        ],
        chunk_size=5,
    )
    mem = sink()
    app = make_agent(model, streaming=True, sinks=[mem]).compile()
    stream = app.stream("question")
    events = [e async for e in stream]
    result = stream.result
    assert result is not None
    assert result.completed
    assert [e.type for e in events if not isinstance(e, ModelDelta)] == [
        e.type for e in mem.events if not isinstance(e, ModelDelta)
    ]
    assert_numbered(events)
    # Deltas of turn 2 sit between its started/finished events and rebuild its text.
    started = [e for e in events if isinstance(e, ModelCallStarted)][1]
    finished = [e for e in events if isinstance(e, ModelCallFinished)][1]
    i0, i1 = events.index(started), events.index(finished)
    deltas = [e for e in events[i0:i1] if isinstance(e, ModelDelta)]
    assert deltas
    assert all(d.seq == started.seq for d in deltas)
    assert [d.delta_index for d in deltas] == list(range(len(deltas)))
    assert "".join(d.text for d in deltas if d.kind == "text") == result.text
    tool_starts = [e for e in events if isinstance(e, ModelDelta) and e.kind == "tool_call_start"]
    assert [d.tool_name for d in tool_starts] == ["lookup"]
    # The checkpointed state only holds complete messages.
    assert result.transcript[-1].text == "The final answer is forty-two."


async def test_events_exactly_once_across_an_approval_pause() -> None:
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("lookup", {"query": "x"}),
                    tool_call("publish", {"title": "T"}),
                ]
            ),
            reply("done"),
        ]
    )
    mem = sink()
    app = make_agent(model, sinks=[mem]).compile()
    first = app.stream("go")
    events = [e async for e in first]
    assert first.result is not None
    assert first.result.interrupted
    second = app.resume_stream(first.result.thread_id, first.result.approve_all())
    events += [e async for e in second]
    assert second.result is not None
    assert second.result.completed
    assert_numbered(events)
    assert len({e.key for e in events}) == len(events)
    assert [e.key for e in events] == [e.key for e in mem.events]
    assert [e.type for e in events] == [
        "run_started",
        "model_call_started",
        "model_call_finished",
        "approval_requested",
        "run_paused",
        "approval_decided",
        "tool_batch_started",
        "tool_call_started",
        "tool_call_finished",
        "tool_call_started",
        "tool_call_finished",
        "model_call_started",
        "model_call_finished",
        "run_finished",
    ]
    assert RAN["publish"] == 1


async def test_graph_astream_custom_mode_gets_the_same_events() -> None:
    model = ScriptedModel([reply(tool_calls=[tool_call("lookup", {"query": "x"})]), reply("ok")])
    mem = sink()
    app = make_agent(model, sinks=[mem]).compile()
    chunks: list[Any] = [
        c
        async for c in app.graph.astream(
            app.graph_input("go"),
            {"configurable": {"thread_id": "raw"}},
            stream_mode="custom",
        )
    ]
    assert all(isinstance(c, Event) for c in chunks)
    assert [c.key for c in chunks] == [e.key for e in mem.events]
    assert chunks[-1].type == "run_finished"


class Answer(BaseModel):
    value: int


async def test_structured_output_repair_restarts_the_stream() -> None:
    model = ScriptedModel([reply("oops"), json_reply({"value": 3})])
    mem = sink()
    app = make_agent(model, streaming=True, output_schema=Answer, sinks=[mem]).compile()
    result = await app.run("go")
    assert result.output == Answer(value=3)
    assert len(mem.of_type(ModelStreamRestarted)) == 1


async def test_mid_stream_provider_error_ends_the_run_typed() -> None:
    model = ScriptedModel(
        [reply("partial answer that breaks", interrupt_after=4, interrupt_with=http_error(500))]
    )
    mem = sink()
    app = make_agent(model, streaming=True, sinks=[mem]).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.MODEL_ERROR
    assert isinstance(result.error, ServerError)
    assert mem.of_type(ModelDelta)  # the UI saw tokens...
    finished = mem.of_type(ModelCallFinished)[-1]
    assert finished.error is not None  # ...and is told they are void
    assert [m.role for m in result.transcript] == ["user"]  # nothing partial was stored


async def test_jsonl_event_log_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    jsonl = JsonlEventSink(path)
    model = ScriptedModel([reply(tool_calls=[tool_call("save_note", {"text": "a"})]), reply("ok")])
    app = make_agent(model, streaming=True, sinks=[jsonl]).compile()
    result = await app.run("go")
    jsonl.close()
    logged = read_events_jsonl(path)
    assert logged[0].type == "run_started"
    assert logged[-1].type == "run_finished"
    assert not any(isinstance(e, ModelDelta) for e in logged)
    assert {e.invocation_id for e in logged} == {result.invocation_id}
    finished = [e for e in logged if e.type == "tool_call_finished"]
    assert finished[0].model_dump()["items"] == [{"note": "a"}]


async def test_tool_call_started_only_for_calls_that_start_and_before_their_finish() -> None:
    from kit.runtime import ToolCallFinished, ToolCallStarted

    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("lookup", {"query": "q"}, id="a"),
                    tool_call("lookup", {"query": "q"}, id="dup"),  # deduplicated
                    tool_call("save_note", {"wrong": 1}, id="bad"),  # invalid arguments
                    tool_call("nope", {}, id="unknown"),  # unknown tool
                    tool_call("publish", {"title": "t"}, id="denied"),
                    tool_call("save_note", {"text": "ok"}, id="s"),
                ],
                unchecked=True,
            ),
            reply("done"),
        ]
    )
    mem = sink()
    app = make_agent(model, sinks=[mem]).compile()
    paused = await app.run("go")
    result = await app.resume(paused.thread_id, paused.deny_all("no"))
    assert result.completed
    started = [e.call_id for e in mem.of_type(ToolCallStarted)]
    assert started == ["a", "s"]
    order = [(type(e).__name__, getattr(e, "call_id", None)) for e in mem.events]
    for cid in started:
        assert order.index(("ToolCallStarted", cid)) < order.index(("ToolCallFinished", cid))
    assert len(mem.of_type(ToolCallFinished)) == 6
