"""Regression tests for the second loop review (m-B, m-E, m-F, m-G, m-H, m-I)."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from kit.agents import Agent, StopReason
from kit.llm.ledger import Ledger
from kit.llm.types import Usage
from kit.runtime import (
    AGENT_LEDGER_LABELS,
    Budget,
    RunPaused,
    ToolBatchStarted,
    ToolCallFinished,
)
from kit.testing import ScriptedModel, reply, tool_call
from kit.testing.clock import ManualClock
from kit.tools import ToolExecutor, Toolset, tool
from tests.unit.agents.helpers import RAN, assert_valid, lookup, make_agent, publish, sink
from tests.unit.agents.test_loop_basic import price_table


class Kill(BaseException):
    """Simulated process death."""


# --------------------------------------------------------------------------- m-B


async def test_callback_approver_wait_is_not_running_time() -> None:
    clock = ManualClock()

    async def slow_human(requests: list[Any]) -> dict[str, Any]:
        await clock.sleep(7200)  # two hours to decide
        return {r.call_id: r.approve() for r in requests}

    model = ScriptedModel([reply(tool_calls=[tool_call("publish", {"title": "A"})]), reply("ok")])
    agent = Agent(
        name="a",
        model=model,
        executor=ToolExecutor(Toolset([publish]), approver=slow_human),
        clock=clock,
    )  # the default budget: one hour of running time
    result = await agent.run("go")
    assert result.completed
    assert RAN["publish"] == 1
    assert result.elapsed_s < 1


async def test_approval_timeout_denies_a_callback_that_never_answers() -> None:
    clock = ManualClock()

    async def absent_human(requests: list[Any]) -> dict[str, Any]:
        await clock.sleep(10**9)
        raise AssertionError("never answers")

    model = ScriptedModel([reply(tool_calls=[tool_call("publish", {"title": "A"})]), reply("ok")])
    agent = Agent(
        name="a",
        model=model,
        executor=ToolExecutor(Toolset([publish]), approver=absent_human),
        clock=clock,
        approval_timeout_s=60,
    )
    result = await agent.run("go")
    assert result.completed
    assert RAN["publish"] == 0
    text = result.transcript[2].tool_results[0].text
    assert "no decision within the approval timeout" in text


async def test_a_stuck_history_transform_is_cut_by_the_deadline() -> None:
    clock = ManualClock()

    async def stuck(history: Any) -> Any:
        await clock.sleep(10**9)  # e.g. a compaction call waiting forever
        return history

    model = ScriptedModel([])
    app = make_agent(model, clock=clock, history_transform=stuck).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.BUDGET_TIME
    assert model.calls == 0
    assert_valid(result)


# --------------------------------------------------------------------------- m-E


async def test_one_tool_asking_twice_gives_two_distinct_pause_keys() -> None:
    @tool(interrupts=True)
    async def interview(topic: str) -> str:
        """Asks two questions."""
        audience = interrupt({"q": "audience?"})
        tone = interrupt({"q": "tone?"})
        return f"{audience}/{tone}"

    events = sink()
    model = ScriptedModel([reply(tool_calls=[tool_call("interview", {"topic": "t"})]), reply("ok")])
    app = make_agent(model, tools=Toolset([interview, lookup]), sinks=[events]).compile()
    r = await app.run("go")
    for answer in ("kids", "warm"):
        r = await app.resume(r.thread_id, answer)
    assert r.completed
    pauses = events.of_type(RunPaused)
    assert [p.interrupts for p in pauses] == [[{"q": "audience?"}], [{"q": "tone?"}]]
    assert len({p.key for p in pauses}) == 2
    assert all(p.interrupt_ids for p in pauses)


# --------------------------------------------------------------------------- m-F


async def test_sub_agent_spend_survives_a_crash_of_the_parents_tools_step() -> None:
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    child_model = ScriptedModel([reply("child", usage=Usage(input_tokens=2000))])  # $2
    ledger.attach(child_model)
    child = Agent(name="child", model=child_model, ledger=ledger)
    kill = {"on": True}

    @tool(side_effect="spend")
    async def delegate(q: str) -> str:
        """Runs the child, then the process dies."""
        text = (await child.run(q)).text
        if kill["on"]:
            kill["on"] = False
            raise Kill
        return text

    parent_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("delegate", {"q": "x"})], usage=Usage(input_tokens=100)),
            reply("done", usage=Usage(input_tokens=100)),
        ]
    )
    ledger.attach(parent_model)
    saver = InMemorySaver()

    def app() -> Any:
        return Agent(
            name="parent",
            model=parent_model,
            executor=ToolExecutor(Toolset([delegate]), passthrough=(Kill,)),
            ledger=ledger,
            budget=Budget(max_dollars=Decimal(100)),
        ).compile(saver)

    with pytest.raises(Kill):
        await app().run("go", thread_id="t")
    result = await app().resume("t")
    assert result.completed
    assert result.budget is not None
    # $0.1 + $0.1 of its own, and the child's $2 although the step that ran it crashed.
    assert result.budget.usage.dollars == Decimal("2.2")


async def test_nested_spend_is_counted_once_in_the_root_and_the_run_scope() -> None:
    from kit.runtime import BudgetScope, RunContext

    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    child_model = ScriptedModel([reply("c", usage=Usage(input_tokens=1000))])
    ledger.attach(child_model)
    child = Agent(name="child", model=child_model, ledger=ledger)

    @tool
    async def delegate(q: str) -> str:
        """Ask the child."""
        return (await child.run(q)).text

    parent_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("delegate", {"q": "x"})], usage=Usage(input_tokens=1000)),
            reply("done", usage=Usage()),
        ]
    )
    ledger.attach(parent_model)
    run_scope = BudgetScope(Budget(max_tokens=10**6), name="run")
    parent = Agent(name="parent", model=parent_model, tools=Toolset([delegate]), ledger=ledger)
    result = await parent.run("go", context=RunContext(budget_parent=run_scope))
    assert result.budget is not None
    assert result.budget.usage.dollars == Decimal(2)  # $1 own + $1 child, once
    assert result.budget.usage.tokens == run_scope.used().tokens  # not double-counted
    assert run_scope.used().turns == 3  # 2 parent + 1 child turns


# --------------------------------------------------------------------------- m-G


async def test_breaking_out_of_a_stream_releases_the_thread_at_once() -> None:
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("lookup", {"query": "x"})]), reply("one"), reply("two")]
    )
    app = make_agent(model).compile()
    async with app.stream("go", thread_id="t") as events:
        async for _ in events:
            break  # the stream is closed on leaving the block
    result = await app.run("again", thread_id="t")  # no ThreadBusyError
    assert result.completed


# --------------------------------------------------------------------------- m-H


async def test_a_partial_callback_answer_is_completed_with_denials_and_asked_once() -> None:
    asked: list[list[str]] = []

    async def approver(requests: list[Any]) -> dict[str, Any]:
        asked.append([r.call_id for r in requests])
        return {requests[0].call_id: requests[0].approve()}  # answers only the first

    tools = Toolset([publish, lookup])
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("publish", {"title": "1"}, id="p1"),
                    tool_call("publish", {"title": "2"}, id="p2"),
                ]
            ),
            reply("ok"),
        ]
    )
    agent = Agent(name="a", model=model, executor=ToolExecutor(tools, approver=approver))
    result = await agent.run("go")
    assert result.completed
    assert asked == [["p1", "p2"]]  # once, not again for p2 inside the executor
    assert RAN["publish"] == 1
    assert "no decision was given" in result.transcript[2].tool_results[1].text


async def test_an_empty_approval_answer_denies_instead_of_asking_again() -> None:
    model = ScriptedModel([reply(tool_calls=[tool_call("publish", {"title": "A"})]), reply("ok")])
    app = make_agent(model).compile()
    paused = await app.run("go")
    result = await app.resume(paused.thread_id, {})
    assert result.completed
    assert not result.interrupted
    assert RAN["publish"] == 0


async def test_reads_cut_by_the_deadline_are_safe_to_call_again() -> None:
    clock = ManualClock()

    @tool
    async def slow_read(q: str) -> str:
        """A read that takes too long."""
        await clock.sleep(100)
        return q

    model = ScriptedModel([reply(tool_calls=[tool_call("slow_read", {"q": "x"})])])
    app = make_agent(
        model, tools=Toolset([slow_read]), budget=Budget(max_seconds=5), clock=clock
    ).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.BUDGET_TIME
    assert "safe to call it again" in result.transcript[-1].tool_results[0].text


# --------------------------------------------------------------------------- m-I


async def test_stop_paths_answer_calls_inside_their_batch() -> None:
    """A trip right after the approval commit: the batch is opened before its calls are
    answered."""
    clock = ManualClock()

    async def slow(requests: list[Any]) -> dict[str, Any]:
        return {r.call_id: r.approve() for r in requests}

    @tool(side_effect="spend")
    async def render(p: str) -> str:
        """Spend."""
        return p

    events = sink()
    model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("publish", {"title": "A"}), tool_call("render", {"p": "x"})],
                usage=Usage(input_tokens=500),
            )
        ]
    )
    agent = Agent(
        name="a",
        model=model,
        executor=ToolExecutor(Toolset([publish, render]), approver=slow),
        budget=Budget(max_tokens=400),
        clock=clock,
        sinks=[events],
    )
    result = await agent.run("go")
    assert result.stop_reason is StopReason.BUDGET_TOKENS
    types = [e.type for e in events.events]
    assert types.index("tool_batch_started") < types.index("tool_call_finished")
    assert len(events.of_type(ToolBatchStarted)) == 1
    assert len(events.of_type(ToolCallFinished)) == 2


async def test_cancelled_stream_iteration_is_closed_by_aclosing() -> None:
    from contextlib import aclosing

    model = ScriptedModel([reply("x"), reply("y")])
    app = make_agent(model).compile()
    stream = app.stream("go", thread_id="t2")
    async with aclosing(stream):
        async for _ in stream:
            break
    await asyncio.wait_for(app.run("again", thread_id="t2"), timeout=5)


# --------------------------------------------------------------------------- second review


async def test_child_spend_between_two_pauses_counts_without_a_ledger() -> None:
    """A delegation that pauses twice: the tokens it spent between the pauses are saved
    before the second pause goes through (LangGraph drops the step's writes)."""
    from kit.agents import SubagentPause, subagent

    child_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("publish", {"title": "A"})], usage=Usage(input_tokens=100)),
            reply(tool_calls=[tool_call("publish", {"title": "B"})], usage=Usage(input_tokens=200)),
            reply("Published A and B.", usage=Usage(input_tokens=400)),
        ]
    )
    parent_model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("publisher", {"task": "A then B"})],
                usage=Usage(input_tokens=10),
            ),
            reply("ok", usage=Usage(input_tokens=20)),
        ]
    )
    child = Agent(name="publisher", model=child_model, tools=Toolset([publish]))
    parent = Agent(
        name="director",
        model=parent_model,
        tools=Toolset([subagent(child, description="Publish.")]),
        budget=Budget(max_tokens=10_000),
    )
    app = parent.compile()
    r = await app.run("go")
    for _ in range(2):
        pause = SubagentPause.model_validate(r.interrupts[0])
        r = await app.resume(r.thread_id, pause.approve_all())
    assert r.completed
    assert r.budget is not None
    assert r.budget.usage.tokens == 730  # 10 + 20 own, 100 + 200 + 400 by the child
    assert RAN["publish"] == 2


async def test_an_invalid_answer_to_a_tools_question_is_rejected_and_asked_again() -> None:
    """The tool's interrupt(response_schema=...) rejects the answer: the resume fails and
    nothing is recorded (it never becomes an internal-error tool result)."""
    from pydantic import BaseModel, ValidationError

    class Tone(BaseModel):
        tone: str

    @tool(interrupts=True)
    async def ask_tone(topic: str) -> str:
        """Ask the human for a tone."""
        answer = interrupt({"question": topic}, response_schema=Tone)
        return f"tone={answer.tone}"

    model = ScriptedModel([reply(tool_calls=[tool_call("ask_tone", {"topic": "x"})]), reply("ok")])
    app = make_agent(model, tools=Toolset([ask_tone, lookup])).compile()
    paused = await app.run("go")
    with pytest.raises(ValidationError):
        await app.resume(paused.thread_id, {"wrong": 1})
    still = await app.result(paused.thread_id)
    assert still.interrupts == [{"question": "x"}]  # the question is still pending
    result = await app.resume(paused.thread_id, {"tone": "warm"})
    assert result.completed
    assert result.transcript[2].tool_results[0].text == "tone=warm"


@pytest.mark.parametrize("method", ["approve_all", "deny_all"])
async def test_approve_or_deny_all_refuses_a_pending_subagent_pause(method: str) -> None:
    """A sub-agent's pause must be answered through SubagentPause, not with ``{}``."""
    from kit.agents import SubagentPause, subagent

    child = Agent(
        name="publisher",
        model=ScriptedModel([reply(tool_calls=[tool_call("publish", {"title": "A"})])]),
        tools=Toolset([publish]),
    )
    parent = Agent(
        name="director",
        model=ScriptedModel([reply(tool_calls=[tool_call("publisher", {"task": "A"})])]),
        tools=Toolset([subagent(child, description="Publish.")]),
    )
    result = await parent.run("go")
    SubagentPause.model_validate(result.interrupts[0])  # it is a sub-agent pause
    assert result.approval_requests == []  # the property itself does not raise
    with pytest.raises(ValueError, match="a sub-agent is waiting"):
        getattr(result, method)()
