"""Regression tests for findings of the loop review (each fails without its fix)."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command, interrupt

from kit.agents import Agent, AgentState, StopReason
from kit.llm.errors import BadRequestError
from kit.llm.ledger import Ledger
from kit.llm.types import Message, Response, ToolCallBlock, Usage
from kit.messages import to_stored
from kit.runtime import (
    AGENT_LEDGER_LABELS,
    ModelCallFinished,
    RepairApplied,
    RunFailed,
    RunFinished,
    RunPaused,
    ToolCallFinished,
)
from kit.testing import ScriptedModel, http_error, reply, tool_call
from kit.tools import Toolset, tool
from tests.unit.agents.helpers import RAN, assert_valid, lookup, make_agent, publish, sink
from tests.unit.agents.test_loop_basic import price_table


def test_async_durability_is_refused_for_side_effecting_agents() -> None:
    """m1: the in-flight marker must be stored before a side-effecting call runs."""
    with pytest.raises(ValueError, match="durability"):
        make_agent(ScriptedModel()).compile(durability="async")
    read_only = Agent(name="r", model=ScriptedModel(), tools=Toolset([lookup]))
    read_only.compile(durability="exit")  # fine: nothing to protect


class _Fallback:
    """A router-like ChatModel whose answer came from a fallback provider."""

    def __init__(self, inner: ScriptedModel) -> None:
        self.inner = inner
        self.provider = "primary"
        self.model = "primary-model"
        self.capabilities = inner.capabilities

    async def complete(self, request: Any) -> Response:
        resp = await self.inner.complete(request)
        return resp.model_copy(update={"provider": "fallback", "model": "fallback-model"})

    def stream(self, request: Any) -> Any:
        return self.inner.stream(request)


async def test_model_call_finished_names_the_model_that_answered() -> None:
    """m3."""
    events = sink()
    agent = Agent(name="a", model=_Fallback(ScriptedModel([reply("hi")])), sinks=[events])
    await agent.run("go")
    finished = events.of_type(ModelCallFinished)[0]
    assert (finished.provider, finished.model) == ("fallback", "fallback-model")


@tool(side_effect="spend", needs_approval=True)
async def render(prompt: str) -> str:
    """Paid render, needs approval."""
    RAN["render"] += 1
    return "image"


async def test_new_run_on_a_paused_thread_says_not_executed_for_unstarted_calls() -> None:
    """m5: nothing ran before the approval pause, and the model is told exactly that."""
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("render", {"prompt": "p"}),
                    tool_call("publish", {"title": "t"}),
                ]
            ),
            reply("starting over"),
        ]
    )
    app = make_agent(model, tools=Toolset([render, publish, lookup])).compile()
    paused = await app.run("go", thread_id="t")
    assert paused.interrupted
    result = await app.run("never mind", thread_id="t")
    assert result.completed
    closed = result.transcript[2].tool_results
    assert all(r.text.startswith("Not executed") for r in closed), [r.text for r in closed]
    assert RAN["render"] == 0
    assert RAN["publish"] == 0


async def test_loop_nudge_answers_only_the_looping_call() -> None:
    """m6: a new call in the same turn as the repeated one runs normally."""
    same = tool_call("lookup", {"query": "same"})
    model = ScriptedModel(
        [
            reply(tool_calls=[same]),
            reply(tool_calls=[same]),
            reply(tool_calls=[same, tool_call("save_note", {"text": "new"})]),
            reply("done"),
        ]
    )
    app = make_agent(model).compile()
    result = await app.run("go")
    assert result.completed
    third = result.transcript[6].tool_results
    assert "Loop detected" in third[0].text
    assert third[1].text == "saved 'new'"
    assert RAN["lookup"] == 2
    assert RAN["save_note"] == 1


@tool(interrupts=True)
async def ask(question: str) -> str:
    """Ask the user."""
    return f"answer: {interrupt({'question': question})}"


async def test_tool_pause_reaches_the_event_stream() -> None:
    """m7: the question of an interrupting tool is on the stream."""
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("ask", {"question": "Tone?"})]), reply("ok")]
    )
    app = make_agent(model, tools=Toolset([ask, lookup])).compile()
    stream = app.stream("interview me")
    events = [e async for e in stream]
    paused = [e for e in events if isinstance(e, RunPaused)]
    assert [p.interrupts for p in paused] == [[{"question": "Tone?"}]]
    assert stream.result is not None
    result = await app.resume(stream.result.thread_id, "playful")
    assert result.completed


async def test_a_propagating_error_emits_run_failed() -> None:
    """m7: the run span is closed even when an exception propagates."""
    events = sink()
    model = ScriptedModel([http_error(400, "bad request")])
    with pytest.raises(BadRequestError):
        await make_agent(model, sinks=[events]).run("go")
    failed = events.of_type(RunFailed)
    assert len(failed) == 1
    assert failed[0].error.type == "BadRequestError"


async def test_run_finished_carries_the_budget_with_dollars() -> None:
    """m7."""
    events = sink()
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    model = ScriptedModel([reply("hi", usage=Usage(input_tokens=1000))])
    ledger.attach(model)
    await make_agent(model, ledger=ledger, sinks=[events]).run("go")
    budget = events.of_type(RunFinished)[0].budget
    assert budget is not None
    assert str(budget.dollars) == "1"
    assert budget.turns == 1


async def test_resume_values_are_stored_as_plain_json(caplog: pytest.LogCaptureFixture) -> None:
    """m10: ApprovalDecision objects never reach the checkpointer."""
    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=None))
    model = ScriptedModel([reply(tool_calls=[tool_call("publish", {"title": "A"})]), reply("ok")])
    app = make_agent(model).compile(saver)
    paused = await app.run("go")
    with caplog.at_level(logging.WARNING):
        result = await app.resume(paused.thread_id, paused.approve_all())
    assert result.completed
    assert RAN["publish"] == 1
    assert not [r for r in caplog.records if "deserializ" in r.getMessage().lower()]


async def test_side_effecting_tool_that_pauses_survives_a_kill_while_paused() -> None:
    """The "paused" marker: a kill while waiting for the answer must not turn the call
    into "lost"; after the restart the question is asked again and the call runs."""

    @tool(side_effect="spend", interrupts=True)
    async def render_styled(prompt: str) -> str:
        """Ask for a style, then render (spend)."""
        style = interrupt({"question": f"style for {prompt}?"})
        RAN["render_styled"] += 1
        return f"rendered {prompt} in {style}"

    saver = InMemorySaver()
    tools = Toolset([render_styled, lookup])
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("render_styled", {"prompt": "p"})]), reply("done")]
    )
    app1 = Agent(name="a", model=model, tools=tools).compile(saver)
    paused = await app1.run("go", thread_id="t")
    assert paused.interrupts == [{"question": "style for p?"}]
    app2 = Agent(name="a", model=model, tools=tools).compile(saver)  # new process
    result = await app2.resume("t", "noir")
    assert result.completed
    assert result.transcript[2].tool_results[0].text == "rendered p in noir"
    assert RAN["render_styled"] == 1


async def test_finalize_repairs_a_history_that_does_not_validate() -> None:
    """The safety net: a stop reached with unanswered calls (here injected) is repaired."""
    events = sink()
    model = ScriptedModel([reply("first")])
    app = make_agent(model, sinks=[events]).compile()
    first = await app.run("go", thread_id="t")
    dangling = to_stored(
        Message.assistant(ToolCallBlock(id="x1", name="save_note", arguments={"text": "?"})),
        id="injected",
    )
    await app.graph.ainvoke(
        Command(
            goto="finalize",
            update={
                "agent_messages": [dangling.model_dump(mode="json")],
                "agent_stop": {"reason": "completed"},
            },
        ),
        app._config("t"),
    )
    result = await app.result("t")
    assert_valid(result)
    repairs = events.of_type(RepairApplied)
    assert repairs[-1].actions[0]["kind"] == "synthesized_result"
    assert len(result.messages) == len(first.messages) + 2


def test_state_channels_are_namespaced_for_subgraph_embedding() -> None:
    keys = AgentState.__annotations__
    assert all(k.startswith("agent_") for k in keys)


async def test_tool_finished_events_use_the_executor_outcomes() -> None:
    events = sink()
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("save_note", {"text": "a"})], stop="max_tokens")]
    )
    await make_agent(model, on_max_tokens="stop", sinks=[events]).run("go")
    assert [e.outcome for e in events.of_type(ToolCallFinished)] == ["not_executed"]
    assert StopReason.MAX_TOKENS


async def test_callback_approver_is_asked_once_up_front_with_events() -> None:
    """Major 1: before anything runs, once for the whole batch; events in this mode too."""
    from kit.runtime import ApprovalDecided, ApprovalRequested
    from kit.tools import ToolExecutor

    log: list[str] = []

    @tool(side_effect="spend")
    async def spend(item: str) -> str:
        """Paid."""
        log.append(f"spend {item}")
        return "spent"

    async def approver(requests: list[Any]) -> dict[str, Any]:
        log.append(f"asked {[r.call_id for r in requests]}")
        return {r.call_id: True for r in requests}  # a callback's True is bound for it

    tools = Toolset([spend, publish])
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("spend", {"item": "a"}, id="s"),
                    tool_call("publish", {"title": "1"}, id="p1"),
                    tool_call("publish", {"title": "2"}, id="p2"),
                ]
            ),
            reply("done"),
        ]
    )
    events = sink()

    agent = Agent(
        name="a", model=model, executor=ToolExecutor(tools, approver=approver), sinks=[events]
    )
    result = await agent.run("go")
    assert result.completed
    assert log == ["asked ['p1', 'p2']", "spend a"]
    assert RAN["publish"] == 2
    assert len(events.of_type(ApprovalRequested)) == 1
    decided = events.of_type(ApprovalDecided)
    assert [d["approved"] for d in decided[0].decisions] == [True, True]


async def test_a_second_runner_on_a_busy_thread_is_refused() -> None:
    """Major 2: one runner per thread in-process (a second one could re-run a call)."""
    import asyncio

    from kit.agents import ThreadBusyError

    gate = asyncio.Event()
    entered = asyncio.Event()

    @tool(side_effect="spend")
    async def slow_spend(x: str) -> str:
        """Spends slowly."""
        RAN["slow_spend"] += 1
        entered.set()
        await gate.wait()
        return "ok"

    model = ScriptedModel([reply(tool_calls=[tool_call("slow_spend", {"x": "1"})]), reply("ok")])
    app = make_agent(model, tools=Toolset([slow_spend, lookup])).compile()
    first = asyncio.create_task(app.run("go", thread_id="t"))
    await entered.wait()
    with pytest.raises(ThreadBusyError):
        await app.resume("t")
    gate.set()
    result = await first
    assert result.completed
    assert RAN["slow_spend"] == 1
