"""The happy paths: multi-step parallel tool use, structured output, cache-stable prefix,
labels, items, the history seam and checkpoint serialisation."""

from __future__ import annotations

import asyncio
import json

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel

from kit.agents import Agent, StopReason
from kit.llm.ledger import Ledger
from kit.llm.pricing import PriceTable, parse_price_data
from kit.llm.types import Message, Request, Role, dumps_json
from kit.runtime import AGENT_LEDGER_LABELS, RunContext
from kit.testing import ScriptedModel, expect, json_reply, reply, tool_call
from kit.tools import Toolset, tool
from tests.unit.agents.helpers import (
    RAN,
    assert_continues,
    assert_valid,
    lookup,
    make_agent,
    publish,
    save_note,
    sink,
)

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
                    "tokens": {"input": "1000", "output": "2000"},
                }
            ],
        }
    ],
}


def price_table() -> PriceTable:
    return PriceTable.from_files([parse_price_data(PRICES)])


async def test_multi_step_parallel_tools_run_concurrently_and_answer_every_call() -> None:
    started: list[str] = []
    both = asyncio.Event()

    @tool
    async def slow_lookup(query: str) -> str:
        """A read that only finishes once both calls have started (proves concurrency)."""
        started.append(query)
        if len(started) == 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=5)
        return f"slow {query}"

    tools = Toolset([lookup, slow_lookup])
    model = ScriptedModel(
        [
            reply(
                "Two lookups.",
                tool_calls=[
                    tool_call("slow_lookup", {"query": "a"}, id="c1"),
                    tool_call("slow_lookup", {"query": "b"}, id="c2"),
                ],
            ),
            reply(tool_calls=[tool_call("lookup", {"query": "c"}, id="c3")]),
            reply("All done."),
        ]
    )
    events = sink()
    app = make_agent(model, tools=tools, sinks=[events]).compile()
    result = await app.run("research a, b, c")

    assert result.stop_reason is StopReason.COMPLETED
    assert result.text == "All done."
    assert result.turns == 3
    assert sorted(started) == ["a", "b"]
    roles = [m.role for m in result.transcript]
    assert roles == [
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.ASSISTANT,
        Role.TOOL,
        Role.ASSISTANT,
    ]
    first_tool = result.transcript[2]
    assert [r.tool_call_id for r in first_tool.tool_results] == ["c1", "c2"]
    assert_valid(result)
    assert result.usage.total_tokens > 0
    assert events.types() == [
        "run_started",
        "model_call_started",
        "model_call_finished",
        "tool_batch_started",
        "tool_call_started",
        "tool_call_started",
        "tool_call_finished",
        "tool_call_finished",
        "model_call_started",
        "model_call_finished",
        "tool_batch_started",
        "tool_call_started",
        "tool_call_finished",
        "model_call_started",
        "model_call_finished",
        "run_finished",
    ]
    model.assert_exhausted()
    await assert_continues(app, result, model)


class Forecast(BaseModel):
    city: str
    celsius: int


async def test_structured_final_answer_after_tool_use() -> None:
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup", {"query": "Paris weather"})]),
            json_reply({"city": "Paris", "celsius": 18}),
        ]
    )
    app = make_agent(model, output_schema=Forecast).compile()
    result = await app.run("forecast for Paris")
    assert result.stop_reason is StopReason.COMPLETED
    assert result.output == Forecast(city="Paris", celsius=18)
    # The schema is sent on every request (one stable request shape).
    assert all(r.output_schema is not None for r in model.original_requests)
    assert_valid(result)
    # The stored output is JSON: it survives the checkpoint and re-validates.
    again = await app.result(result.thread_id)
    assert again.output == Forecast(city="Paris", celsius=18)


async def test_cache_stable_prefix_is_byte_identical_across_turns() -> None:
    # Tools given in a scrambled order still reach the model sorted by name.
    tools = Toolset([save_note, publish, lookup])
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup", {"query": "x"})]),
            reply(tool_calls=[tool_call("save_note", {"text": "y"})]),
            reply("done"),
        ]
    )
    app = make_agent(model, tools=tools, system="Frozen prompt.").compile()
    result = await app.run("go")
    assert result.completed
    systems = {r.system for r in model.requests}
    tool_bytes = {dumps_json([t.model_dump(mode="json") for t in r.tools]) for r in model.requests}
    assert systems == {"Frozen prompt."}
    assert len(tool_bytes) == 1
    assert [t.name for t in model.requests[0].tools] == ["lookup", "publish", "save_note"]
    # And each request's history is the previous request's history plus the new turns.
    for prev, cur in zip(model.requests, model.requests[1:], strict=False):
        assert cur.messages[: len(prev.messages)] == prev.messages


async def test_labels_reach_request_metadata_and_the_ledger() -> None:
    model = ScriptedModel([reply(tool_calls=[tool_call("lookup", {"query": "q"})]), reply("ok")])
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    ledger.attach(model)
    app = make_agent(model, name="researcher").compile()
    result = await app.run("q", context=RunContext(run_id="run-7", stage="research"))
    md = model.original_requests[0].metadata
    assert md["run_id"] == "run-7"
    assert md["stage"] == "research"
    assert md["agent"] == "researcher"
    assert md["invocation_id"] == result.invocation_id
    assert ledger.totals(run_id="run-7", stage="research").calls == 2
    assert {e.agent for e in ledger.entries} == {"researcher"}


async def test_items_are_collected_but_never_enter_model_context() -> None:
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("save_note", {"text": "secret-item"})]), reply("ok")]
    )
    events = sink()
    app = make_agent(model, sinks=[events]).compile()
    result = await app.run("note it")
    assert result.items == [{"note": "secret-item"}]
    finished = [e for e in events.events if e.type == "tool_call_finished"]
    assert finished[0].items == [{"note": "secret-item"}]  # type: ignore[attr-defined]
    sent = json.dumps([m.model_dump(mode="json") for m in model.requests[-1].messages])
    assert '"note"' not in sent  # the item dict is not in the model view
    assert RAN["save_note"] == 1


async def test_history_transform_seam_changes_the_request_not_the_state() -> None:
    seen: list[int] = []

    async def transform(history: list[Message]) -> list[Message]:
        seen.append(len(history))
        first = history[0]
        tagged = Message.user(f"[compacted] {first.text}")
        return [tagged, *history[1:]]

    model = ScriptedModel(
        [
            expect(
                lambda r: r.messages[0].text.startswith("[compacted]"),
                reply(tool_calls=[tool_call("lookup", {"query": "q"})]),
            ),
            reply("ok"),
        ]
    )
    app = make_agent(model, history_transform=transform).compile()
    result = await app.run("original")
    assert seen == [1, 3]
    assert result.transcript[0].text == "original"


async def test_state_survives_the_checkpoint_serializer_in_strict_mode() -> None:
    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=None))
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("save_note", {"text": "n"}),
                    tool_call("lookup", {"query": "q"}),
                ]
            ),
            reply("done"),
        ]
    )
    app = make_agent(model).compile(saver)
    result = await app.run("go")
    assert result.completed
    snapshot = await app.graph.aget_state({"configurable": {"thread_id": result.thread_id}})
    values = dict(snapshot.values)
    json.dumps(values)  # plain JSON only
    serde = JsonPlusSerializer(allowed_msgpack_modules=None)
    assert serde.loads_typed(serde.dumps_typed(values)) == values
    # Every intermediate checkpoint round-trips too.
    async for ckpt in app.graph.aget_state_history(
        {"configurable": {"thread_id": result.thread_id}}
    ):
        vals = dict(ckpt.values)
        assert serde.loads_typed(serde.dumps_typed(vals)) == vals


async def test_agent_without_tools_answers_in_one_turn() -> None:
    model = ScriptedModel([reply("hello")])
    agent = Agent(name="plain", model=model, system="s")
    result = await agent.run("hi")
    assert result.completed
    assert result.text == "hello"
    assert model.requests[0].tools == []
    assert_valid(result)


async def test_requests_never_contain_unanswered_calls() -> None:
    """Real loop layout: the model node never runs while calls are unanswered (the
    ScriptedModel would raise BadRequestError), including across a segmented batch."""
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("lookup", {"query": "1"}),
                    tool_call("save_note", {"text": "2"}),
                    tool_call("lookup", {"query": "3"}),
                    tool_call("save_note", {"text": "4"}),
                ]
            ),
            reply("done"),
        ]
    )
    app = make_agent(model).compile()
    result = await app.run("go")
    assert result.completed
    for req in model.requests:
        Request(messages=req.messages).validate_conversation()
    assert model.calls == 2
    assert RAN["save_note"] == 2
