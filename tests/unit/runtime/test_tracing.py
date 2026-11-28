"""OpenTelemetry spans built from real agent-loop runs on ScriptedModel (offline, in-memory
exporter): tree shape and parenting, GenAI attribute names, cost and tokens against the
ledger, content off by default, one trace across pause / resume with a rebuilt graph, no
duplicates on re-delivery, failures and budget stops, the text view, the JSON-lines file
and the OTLP exporter configured from the environment."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from kit.agents import Agent, AgentApp, StopReason
from kit.llm.errors import BadRequestError
from kit.llm.ledger import Ledger
from kit.llm.pricing import PriceTable, parse_price_data
from kit.llm.types import Usage
from kit.runtime import (
    Budget,
    JsonlSpanExporter,
    MemoryEventSink,
    RunContext,
    SpanRecord,
    TracingSink,
    read_spans_jsonl,
    render_trace,
    span_exporter_from_env,
    tracer_provider,
)
from kit.runtime.tracing import (
    EventIdGenerator,
    GenAI,
    Kit,
    Langfuse,
    span_id_for,
    trace_id_for,
)
from kit.testing import ScriptedModel, http_error, reply, tool_call
from kit.tools import Toolset, tool
from tests.unit.agents.helpers import lookup, publish, save_note

PRICES = {
    "schema_version": 1,
    "models": [
        {
            "provider": "scripted",
            "model": "scripted-model",
            "prices": [
                {
                    "effective_from": "2020-01-01",
                    "source": "https://example.com/scripted",
                    "checked": "2026-11-25",
                    "tokens": {"input": "1000", "cache_read": "100", "output": "2000"},
                }
            ],
        }
    ],
}


def price_table() -> PriceTable:
    return PriceTable.from_files([parse_price_data(PRICES)])


CONTENT_KEYS = {
    GenAI.OUTPUT_MESSAGES,
    GenAI.TOOL_CALL_ARGUMENTS,
    Kit.TOOL_ITEMS,
    Kit.INTERRUPTS,
    Kit.ARGUMENTS,
    Kit.REASONS,
}


def traced(**kw: Any) -> tuple[TracingSink, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    return TracingSink(tracer_provider(exporter=exporter), **kw), exporter


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def named(spans: Sequence[ReadableSpan], name: str) -> list[ReadableSpan]:
    return [s for s in spans if s.name == name]


def one(spans: Sequence[ReadableSpan], name: str) -> ReadableSpan:
    found = named(spans, name)
    assert len(found) == 1, [s.name for s in spans]
    return found[0]


def sid(span: ReadableSpan) -> int:
    assert span.context is not None
    return span.context.span_id


def parent_id(span: ReadableSpan) -> int | None:
    return span.parent.span_id if span.parent is not None else None


def assert_one_coherent_trace(spans: Sequence[ReadableSpan], run_id: str) -> None:
    """One trace for the run, unique span ids, every parent exported."""
    assert {s.context.trace_id for s in spans if s.context} == {trace_id_for(run_id)}
    ids = [sid(s) for s in spans]
    assert len(ids) == len(set(ids))
    assert all(parent_id(s) in set(ids) for s in spans if s.parent is not None)
    assert sum(1 for s in spans if s.parent is None) >= 1


def event_names(span: ReadableSpan) -> list[str]:
    return [e.name for e in span.events]


# --------------------------------------------------------------------------- the tree


def tool_script() -> list[Any]:
    return [
        reply(
            "Let me look.",
            tool_calls=[
                tool_call("lookup", {"query": "secret-query"}, id="c1"),
                tool_call("save_note", {"text": "secret-note"}, id="c2"),
            ],
            usage=Usage(input_tokens=100, cache_read_tokens=40, output_tokens=20),
        ),
        reply(
            tool_calls=[tool_call("lookup", {"query": "second"}, id="c3")],
            usage=Usage(input_tokens=150, output_tokens=10, reasoning_tokens=4),
        ),
        reply("All done: secret-answer.", usage=Usage(input_tokens=200, output_tokens=30)),
    ]


async def run_tool_agent(**sink_kw: Any) -> tuple[Any, list[ReadableSpan], Ledger]:
    model = ScriptedModel(tool_script())
    ledger = Ledger(table=price_table())
    ledger.attach(model)
    sink, exporter = traced(ledger=ledger, **sink_kw)
    agent = Agent(
        name="tester",
        model=model,
        system="s",
        tools=Toolset([lookup, save_note]),
        sinks=[sink],
        streaming=sink_kw.get("capture_content", False),
    )
    result = await agent.run("question", context=RunContext(run_id="r1", stage="plot"))
    assert result.completed
    return result, list(exporter.get_finished_spans()), ledger


async def test_multi_turn_tool_run_builds_the_span_tree_with_genai_attributes() -> None:
    result, spans, ledger = await run_tool_agent()
    assert sorted(s.name for s in spans) == sorted(
        [
            "invoke_agent tester",
            "chat scripted-model",
            "chat scripted-model",
            "chat scripted-model",
            "tool_batch",
            "tool_batch",
            "execute_tool lookup",
            "execute_tool lookup",
            "execute_tool save_note",
        ]
    )
    assert_one_coherent_trace(spans, "r1")
    run = one(spans, "invoke_agent tester")
    assert run.parent is None
    assert sid(run) == span_id_for(result.invocation_id)
    chats = sorted(named(spans, "chat scripted-model"), key=lambda s: attrs(s)[Kit.TURN])
    batches = sorted(named(spans, "tool_batch"), key=lambda s: attrs(s)[Kit.TURN])
    assert all(parent_id(s) == sid(run) for s in [*chats, *batches])
    for tool_span in [s for s in spans if s.name.startswith("execute_tool")]:
        batch = next(b for b in batches if sid(b) == parent_id(tool_span))
        assert attrs(batch)[Kit.TURN] == attrs(tool_span)[Kit.TURN]
    # Start / end from the events, children inside their parent.
    for s in spans:
        assert s.start_time is not None
        assert s.end_time is not None
        assert s.start_time <= s.end_time
    assert run.start_time is not None
    assert run.end_time is not None
    assert all(run.start_time <= (s.start_time or 0) <= run.end_time for s in spans)

    a = attrs(run)
    assert a[GenAI.OPERATION] == "invoke_agent"
    assert a[GenAI.AGENT_NAME] == "tester"
    assert a[GenAI.REQUEST_MODEL] == "scripted-model"
    assert a[Kit.RUN_ID] == "r1"
    assert a[Kit.STAGE] == "plot"
    assert a[Kit.STOP_REASON] == "completed"
    assert a[Kit.TURNS] == 3
    assert a[GenAI.INPUT_TOKENS] == result.usage.total_input_tokens
    assert a[GenAI.OUTPUT_TOKENS] == result.usage.output_tokens
    assert a[Langfuse.TYPE] == "agent"
    assert run.status.status_code.name == "UNSET"

    first = attrs(chats[0])
    assert first[GenAI.OPERATION] == "chat"
    assert first[GenAI.PROVIDER] == "scripted"
    assert first[GenAI.RESPONSE_MODEL] == "scripted-model"
    assert first[GenAI.REQUEST_STREAM] is False
    assert first[GenAI.FINISH_REASONS] == ("tool_use",)
    assert first[GenAI.INPUT_TOKENS] == 140  # cached input included, per the conventions
    assert first[GenAI.CACHE_READ_TOKENS] == 40
    assert GenAI.REASONING_TOKENS not in first  # breakdowns only when non-zero
    assert attrs(chats[1])[GenAI.REASONING_TOKENS] == 4
    assert attrs(chats[2])[GenAI.FINISH_REASONS] == ("end_turn",)
    assert chats[0].kind.name == "CLIENT"

    # Cost and tokens per model call are the ledger's.
    entries = ledger.entries
    assert len(entries) == 3
    for chat, entry in zip(chats, entries, strict=True):
        c = attrs(chat)
        assert entry.cost_total is not None
        assert c[Kit.COST_USD] == pytest.approx(float(entry.cost_total))
        assert json.loads(c[Langfuse.COST_DETAILS]) == {"total": pytest.approx(c[Kit.COST_USD])}
        assert c[Kit.BILLED_CALLS] == 1
        usage = entry.tokens.as_usage()
        assert c[GenAI.INPUT_TOKENS] == usage.total_input_tokens
        assert c[GenAI.OUTPUT_TOKENS] == usage.output_tokens
    assert sum(attrs(c)[Kit.COST_USD] for c in chats) == pytest.approx(float(ledger.cost()))

    note = attrs(one(spans, "execute_tool save_note"))
    assert note[GenAI.OPERATION] == "execute_tool"
    assert note[GenAI.TOOL_NAME] == "save_note"
    assert note[GenAI.TOOL_CALL_ID] == "c2"
    assert note[GenAI.TOOL_TYPE] == "function"
    assert note[GenAI.AGENT_NAME] == "tester"
    assert note[Kit.TOOL_OUTCOME] == "ok"
    assert note[Kit.TOOL_SIDE_EFFECT] == "write"


async def test_message_content_is_not_recorded_unless_opted_in() -> None:
    _, spans, _ = await run_tool_agent()
    dumped = "\n".join(s.to_json() for s in spans)
    for secret in ("secret-query", "secret-note", "secret-answer", "question", "Let me look"):
        assert secret not in dumped
    for s in spans:
        assert not CONTENT_KEYS & set(attrs(s))
        assert not any(CONTENT_KEYS & set(e.attributes or {}) for e in s.events)

    _, spans, _ = await run_tool_agent(capture_content=True)  # streamed, content on
    chat = next(s for s in spans if s.name.startswith("chat") and attrs(s)[Kit.TURN] == 1)
    out = attrs(chat)[GenAI.OUTPUT_MESSAGES]
    assert out[0]["role"] == "assistant"
    parts = out[0]["parts"]
    assert parts[0] == {"type": "text", "content": "Let me look."}
    assert parts[1]["type"] == "tool_call"
    assert parts[1]["name"] == "lookup"
    assert parts[1]["arguments"] == {"query": "secret-query"}
    note = attrs(one(spans, "execute_tool save_note"))
    assert note[GenAI.TOOL_CALL_ARGUMENTS] == {"text": "secret-note"}
    assert json.loads(note[Kit.TOOL_ITEMS]) == [{"note": "secret-note"}]


# --------------------------------------------------------------------------- nesting


async def test_nested_agent_is_a_child_of_the_parents_tool_batch_in_the_same_trace() -> None:
    child_model = ScriptedModel(
        [reply(tool_calls=[tool_call("lookup", {"query": "deep"})]), reply("child summary")]
    )
    child = Agent(name="child", model=child_model, system="c", tools=Toolset([lookup]))

    @tool
    async def research(topic: str) -> str:
        """Delegate research to a sub-agent."""
        return (await child.run(f"research {topic}")).text

    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("research", {"topic": "noir"})]), reply("parent done")]
    )
    sink, exporter = traced()
    parent = Agent(
        name="parent", model=parent_model, system="p", tools=Toolset([research]), sinks=[sink]
    )
    result = await parent.run("make a film", context=RunContext(run_id="r2", stage="plot"))
    assert result.completed
    spans = list(exporter.get_finished_spans())
    assert_one_coherent_trace(spans, "r2")
    p_run = one(spans, "invoke_agent parent")
    c_run = one(spans, "invoke_agent child")
    p_batch = next(
        s for s in named(spans, "tool_batch") if attrs(s)[Kit.INVOCATION_ID] == result.invocation_id
    )
    assert p_run.parent is None
    assert parent_id(p_batch) == sid(p_run)
    assert parent_id(c_run) == sid(p_batch)  # the envelope's parent span
    assert parent_id(one(spans, "execute_tool research")) == sid(p_batch)
    c_inv = attrs(c_run)[Kit.INVOCATION_ID]
    assert sid(c_run) == span_id_for(c_inv)
    child_chats = [s for s in named(spans, "chat scripted-model") if parent_id(s) == sid(c_run)]
    assert len(child_chats) == 2
    assert attrs(c_run)[Kit.STAGE] == "plot"  # inherited labels

    text = render_trace(spans)
    lines = text.splitlines()
    depth: dict[str, int] = {}
    for ln in lines[1:]:  # the first line of each name: the parent's batch comes first
        depth.setdefault(ln.strip().split("  ")[0], len(ln) - len(ln.lstrip()))
    assert depth["invoke_agent parent"] < depth["tool_batch"] < depth["invoke_agent child"]


# --------------------------------------------------------------------------- pause / resume


@tool(interrupts=True)
async def ask_user(question: str) -> str:
    """Ask the user a question."""
    return f"user says: {interrupt({'question': question})}"


def build_process(
    model: ScriptedModel, saver: InMemorySaver
) -> tuple[AgentApp, InMemorySpanExporter]:
    """What a fresh process builds: agent, graph, tracer provider and sink."""
    sink, exporter = traced()
    agent = Agent(
        name="durable",
        model=model,
        system="s",
        tools=Toolset([save_note, ask_user, publish, lookup]),
        sinks=[sink],
    )
    return agent.compile(saver), exporter


async def test_pause_and_resume_in_new_processes_form_one_trace() -> None:
    saver = InMemorySaver()
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("save_note", {"text": "before"}, id="n"),
                    tool_call("ask_user", {"question": "Tone?"}, id="a"),
                    tool_call("publish", {"title": "T"}, id="p"),
                ]
            ),
            reply("done"),
        ]
    )
    ctx = RunContext(run_id="r3", stage="interview")
    app1, exp1 = build_process(model, saver)
    first = await app1.run("go", context=ctx)
    assert first.approval_requests  # paused for approval
    app2, exp2 = build_process(model, saver)  # process 2 answers the approval
    paused = await app2.resume(first.thread_id, first.approve_all(), context=ctx)
    assert paused.interrupts == [{"question": "Tone?"}]  # the tool itself paused
    app3, exp3 = build_process(model, saver)  # process 3 answers the question
    result = await app3.resume(paused.thread_id, "playful", context=ctx)
    assert result.completed

    p1, p2, p3 = (list(e.get_finished_spans()) for e in (exp1, exp2, exp3))
    spans = [*p1, *p2, *p3]
    assert_one_coherent_trace(spans, "r3")
    inv = result.invocation_id

    # Process 1: the run span, ended at the pause.
    original = one(p1, "invoke_agent durable")
    assert sid(original) == span_id_for(inv)
    assert original.parent is None
    assert attrs(original)[Kit.PAUSED] is True
    assert event_names(original) == ["kit.approval_requested", "kit.run_paused"]
    assert Kit.STOP_REASON not in attrs(original)

    # Process 2: a resumed segment under it; the batch and the asking call end paused.
    seg2 = one(p2, "invoke_agent durable")
    assert parent_id(seg2) == sid(original)
    assert attrs(seg2)[Kit.RESUMED] is True
    assert attrs(seg2)[Kit.PAUSED] is True
    assert event_names(seg2) == ["kit.approval_decided", "kit.run_paused"]
    batch = one(p2, "tool_batch")
    assert parent_id(batch) == sid(seg2)
    assert sid(batch) == span_id_for(f"{inv}/1/tools")
    asking = one(p2, "execute_tool ask_user")
    assert attrs(asking)[Kit.PAUSED] is True
    assert parent_id(one(p2, "execute_tool save_note")) == sid(batch)

    # Process 3: a second segment ends the run; the batch's remaining calls hang under the
    # batch span process 2 exported, the next model call under the new segment.
    seg3 = one(p3, "invoke_agent durable")
    assert parent_id(seg3) == sid(original)
    assert attrs(seg3)[Kit.STOP_REASON] == "completed"
    assert seg3.status.status_code.name == "UNSET"
    assert parent_id(one(p3, "execute_tool ask_user")) == sid(batch)
    assert attrs(one(p3, "execute_tool ask_user"))[Kit.TOOL_OUTCOME] == "ok"
    # The call that paused itself finishes in a second span, marked as its resumption.
    assert attrs(one(p3, "execute_tool ask_user"))[Kit.RESUMED] is True
    assert Kit.RESUMED not in attrs(asking)
    assert Kit.RESUMED not in attrs(one(p3, "execute_tool publish"))
    assert parent_id(one(p3, "execute_tool publish")) == sid(batch)
    assert attrs(one(p3, "execute_tool publish"))[Kit.TOOL_APPROVED] is True
    assert parent_id(one(p3, "chat scripted-model")) == sid(seg3)
    assert len({sid(original), sid(seg2), sid(seg3)}) == 3

    text = render_trace(spans)
    assert text.count("invoke_agent durable") == 3
    assert "paused" in text
    assert "resumed" in text


async def test_redelivered_events_do_not_duplicate_spans() -> None:
    saver = InMemorySaver()
    model = ScriptedModel([reply(tool_calls=[tool_call("publish", {"title": "A"})]), reply("ok")])
    events = MemoryEventSink(include_deltas=False)
    sink, exporter = traced()
    agent = Agent(name="d", model=model, system="s", tools=Toolset([publish]), sinks=[sink, events])
    app = agent.compile(saver)
    paused = await app.run("go")
    after_pause = len(exporter.get_finished_spans())
    again = await app.resume(paused.thread_id)  # re-run without an answer: re-delivered
    assert again.interrupted
    assert [e.type for e in events.events].count("approval_requested") == 2
    assert len(exporter.get_finished_spans()) == after_pause  # nothing new
    result = await app.resume(paused.thread_id, again.approve_all())
    assert result.completed
    spans = list(exporter.get_finished_spans())
    assert_one_coherent_trace(spans, paused.run_id)
    assert len(named(spans, "invoke_agent d")) == 2  # the paused run and one segment
    run = next(s for s in named(spans, "invoke_agent d") if s.parent is None)
    assert event_names(run).count("kit.approval_requested") == 1

    # Replaying the whole recorded stream into one sink twice gives the spans once.
    replay, replayed = traced()
    for _ in range(2):
        for e in events.events:
            replay.write(e)
    once, once_exp = traced()
    for e in events.events:
        once.write(e)
    assert sorted(s.name for s in replayed.get_finished_spans()) == sorted(
        s.name for s in once_exp.get_finished_spans()
    )


# --------------------------------------------------------------------------- failures


async def test_failed_model_call_marks_the_model_and_run_spans_as_errors() -> None:
    sink, exporter = traced()
    model = ScriptedModel([http_error(500, "upstream exploded")])
    result = await Agent(name="a", model=model, sinks=[sink]).run("go")
    assert result.stop_reason is StopReason.MODEL_ERROR
    spans = list(exporter.get_finished_spans())
    chat = one(spans, "chat scripted-model")
    assert chat.status.status_code.name == "ERROR"
    assert attrs(chat)[GenAI.ERROR_TYPE] == "ServerError"
    run = one(spans, "invoke_agent a")
    assert run.status.status_code.name == "ERROR"
    assert attrs(run)[GenAI.ERROR_TYPE] == "ServerError"
    assert attrs(run)[Kit.STOP_REASON] == "model_error"


async def test_resume_after_a_failure_in_the_same_process_records_the_rerun_step() -> None:
    """A resume after ``RunFailed`` re-runs the failed step with the same seq numbers: its
    spans are recorded, so the trace's cost and tokens still match the ledger."""
    usage = Usage(input_tokens=100, output_tokens=10)
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup", {"query": "x"})], usage=usage),
            http_error(400, "transient bug"),
            reply("ok", usage=usage),
        ]
    )
    ledger = Ledger(table=price_table())
    ledger.attach(model)
    sink, exporter = traced(ledger=ledger)
    agent = Agent(name="f", model=model, tools=Toolset([lookup]), sinks=[sink])
    app = agent.compile(InMemorySaver())
    ctx = RunContext(run_id="r6")
    with pytest.raises(BadRequestError):
        await app.run("go", context=ctx, thread_id="t1")
    result = await app.resume("t1", context=ctx)
    assert result.completed
    spans = list(exporter.get_finished_spans())
    assert_one_coherent_trace(spans, "r6")
    chats = named(spans, "chat scripted-model")
    assert len(chats) == 3  # turn 1, the failed call, the re-run call
    assert sum(attrs(c).get(Kit.COST_USD, 0.0) for c in chats) == pytest.approx(
        float(ledger.cost())
    )
    assert sum(attrs(c)[GenAI.INPUT_TOKENS] for c in chats) == sum(
        e.tokens.as_usage().total_input_tokens for e in ledger.entries
    )
    runs = named(spans, "invoke_agent f")
    original = next(s for s in runs if s.parent is None)
    segment = next(s for s in runs if s.parent is not None)
    assert original.status.status_code.name == "ERROR"
    assert attrs(segment)[Kit.STOP_REASON] == "completed"
    rerun = next(c for c in chats if parent_id(c) == sid(segment))
    assert rerun.status.status_code.name == "UNSET"
    assert attrs(rerun)[GenAI.OUTPUT_TOKENS] == 10


async def test_spans_are_flushed_at_a_pause_through_a_batch_processor() -> None:
    """A process killed while it waits at a pause must already have exported its spans:
    the sink flushes, so a batch processor's delay loses nothing."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider(id_generator=EventIdGenerator())
    provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=600_000))
    model = ScriptedModel([reply(tool_calls=[tool_call("publish", {"title": "A"})]), reply("ok")])
    agent = Agent(name="k", model=model, tools=Toolset([publish]), sinks=[TracingSink(provider)])
    app = agent.compile(InMemorySaver())
    paused = await app.run("go")
    assert paused.interrupted
    names = [s.name for s in exporter.get_finished_spans()]
    assert sorted(names) == ["chat scripted-model", "invoke_agent k"]
    result = await app.resume(paused.thread_id, paused.approve_all())
    assert result.completed  # the root run's end flushes too
    assert len(exporter.get_finished_spans()) == 6
    provider.shutdown()


async def test_error_that_propagates_ends_the_run_span_failed() -> None:
    sink, exporter = traced()
    model = ScriptedModel([http_error(400, "malformed")])
    with pytest.raises(BadRequestError):
        await Agent(name="a", model=model, sinks=[sink]).run("go")
    spans = list(exporter.get_finished_spans())
    run = one(spans, "invoke_agent a")
    assert run.status.status_code.name == "ERROR"
    assert attrs(run)[GenAI.ERROR_TYPE] == "BadRequestError"
    assert event_names(run) == ["kit.run_failed"]
    assert one(spans, "chat scripted-model").status.status_code.name == "ERROR"


async def test_budget_stop_is_a_span_event_and_an_error_status() -> None:
    sink, exporter = traced()
    model = ScriptedModel([reply(tool_calls=[tool_call("lookup", {"query": "x"})]), reply("ok")])
    agent = Agent(
        name="a", model=model, tools=Toolset([lookup]), budget=Budget(max_turns=1), sinks=[sink]
    )
    result = await agent.run("go")
    assert result.stop_reason is StopReason.MAX_TURNS
    spans = list(exporter.get_finished_spans())
    run = one(spans, "invoke_agent a")
    assert run.status.status_code.name == "ERROR"
    assert attrs(run)[Kit.STOP_REASON] == "max_turns"
    tripped = next(e for e in run.events if e.name == "kit.budget_tripped")
    assert dict(tripped.attributes or {})["kit.budget.kind"] == "turns"
    assert dict(tripped.attributes or {})["kit.budget.where"] == "before_tools"
    call = one(spans, "execute_tool lookup")
    assert attrs(call)[Kit.TOOL_OUTCOME] == "not_executed"
    assert parent_id(call) == sid(one(spans, "tool_batch"))


# --------------------------------------------------------------------------- local view and export


async def test_text_view_and_jsonl_file_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    path = tmp_path / "traces.jsonl"
    provider = tracer_provider(path=path)  # no endpoint configured: the local file
    memory = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    model = ScriptedModel(tool_script())
    ledger = Ledger(table=price_table())
    ledger.attach(model)
    agent = Agent(
        name="tester",
        model=model,
        tools=Toolset([lookup, save_note]),
        sinks=[TracingSink(provider, ledger=ledger)],
    )
    result = await agent.run("q", context=RunContext(run_id="r5"))
    assert result.completed

    from_file = read_spans_jsonl(path)
    from_memory = [SpanRecord.of(s) for s in memory.get_finished_spans()]
    assert from_file == from_memory
    assert render_trace(from_file) == render_trace(memory.get_finished_spans())

    text = render_trace(from_file, run_id="r5")
    lines = text.splitlines()
    assert lines[0].startswith(f"trace 0x{trace_id_for('r5'):032x}  run r5  $")
    assert lines[1].startswith("  invoke_agent tester  ")
    assert "completed" in lines[1]
    chat_lines = [ln for ln in lines if ln.strip().startswith("chat scripted-model")]
    assert len(chat_lines) == 3
    assert all(
        ln.startswith("    chat") and "tokens 140 in / 20 out" in ln for ln in chat_lines[:1]
    )
    assert all("$" in ln for ln in chat_lines)
    assert any(ln.startswith("      execute_tool save_note") for ln in lines)
    total = f"${float(ledger.cost()):.6f}"
    assert total in lines[0]
    assert total in lines[1]
    assert render_trace(from_file, run_id="other") == ""


def test_otlp_exporter_is_configured_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert isinstance(span_exporter_from_env(tmp_path / "t.jsonl"), JsonlSpanExporter)

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "https://cloud.langfuse.com/api/public/otel")
    monkeypatch.setenv(
        "OTEL_EXPORTER_OTLP_HEADERS",
        "Authorization=Basic cGstbGYtMTpzay1sZi0x,x-langfuse-ingestion-version=4",
    )
    exporter = span_exporter_from_env()
    assert isinstance(exporter, OTLPSpanExporter)
    assert exporter._endpoint == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    headers = exporter._client._headers
    assert headers["authorization"] == "Basic cGstbGYtMTpzay1sZi0x"
    assert headers["x-langfuse-ingestion-version"] == "4"
    exporter.shutdown()

    provider = tracer_provider()  # batch processor around the OTLP exporter; nothing sent
    provider.shutdown()


def test_sink_needs_the_event_id_generator() -> None:
    with pytest.raises(ValueError, match="EventIdGenerator"):
        TracingSink(TracerProvider())
