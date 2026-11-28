"""An agent used inside another agent's tool: isolation, no deadlock, one event tree,
shared labels and nested budgets."""

from __future__ import annotations

import asyncio

from kit.agents import Agent, StopReason
from kit.llm.ledger import Ledger
from kit.runtime import AGENT_LEDGER_LABELS, Budget, RunContext, RunStarted
from kit.testing import ScriptedModel, reply, tool_call
from kit.tools import ToolExecutor, Toolset, tool
from tests.unit.agents.helpers import RAN, assert_valid, lookup, publish, sink
from tests.unit.agents.test_loop_basic import price_table


def child_agent(model: ScriptedModel, **kw: object) -> Agent:
    return Agent(
        name="child",
        model=model,
        system="You research.",
        tools=Toolset([lookup, publish]),
        **kw,  # type: ignore[arg-type]
    )


async def test_nested_agent_runs_isolated_and_events_form_one_tree() -> None:
    child_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup", {"query": "deep"})]),
            reply("child summary"),
        ]
    )
    child = child_agent(child_model)

    @tool
    async def research(topic: str) -> str:
        """Delegate research to a sub-agent."""
        result = await child.run(f"research {topic}")
        assert result.completed
        return result.text

    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("research", {"topic": "noir"})]), reply("parent done")]
    )
    mem = sink()
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    ledger.attach(parent_model)
    ledger.attach(child_model)
    parent = Agent(
        name="parent",
        model=parent_model,
        system="You direct.",
        tools=Toolset([research]),
        sinks=[mem],
    )
    result = await asyncio.wait_for(
        parent.compile().run("make a film", context=RunContext(run_id="r1", stage="plot")),
        timeout=10,
    )
    assert result.completed
    assert_valid(result)
    # Isolation: the parent's model only ever saw the condensed answer.
    parent_view = str([m.model_dump() for m in parent_model.requests[-1].messages])
    assert "child summary" in parent_view
    assert "research noir" not in parent_view
    assert "deep" not in parent_view
    assert child_model.requests[0].messages[0].text == "research noir"

    # One event tree, every event delivered once to the root's sink.
    starts = mem.of_type(RunStarted)
    assert [s.agent for s in starts] == ["parent", "child"]
    p, c = starts
    assert c.parent_invocation_id == p.invocation_id
    assert c.root_invocation_id == p.invocation_id
    assert c.parent_span_id == f"{p.invocation_id}/1/tools"
    assert len({e.key for e in mem.events}) == len(mem.events)
    child_events = [e for e in mem.events if e.invocation_id == c.invocation_id]
    assert child_events[-1].type == "run_finished"
    # Child events arrive while the parent's tool batch is open.
    types = [(e.agent, e.type) for e in mem.events]
    assert types.index(("child", "run_finished")) < types.index(("parent", "tool_call_finished"))

    # Shared ledger labels: same run and stage, own agent label.
    assert {(e.run_id, e.stage, e.agent) for e in ledger.entries} == {
        ("r1", "plot", "parent"),
        ("r1", "plot", "child"),
    }


async def test_nested_agents_do_not_deadlock_on_a_capped_parent_executor() -> None:
    child_model = ScriptedModel([reply(f"answer {i}") for i in range(3)])
    child = child_agent(child_model)

    @tool
    async def ask_child(q: str) -> str:
        """Ask the sub-agent."""
        return (await child.run(q)).text

    tools = Toolset([ask_child])
    parent_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("ask_child", {"q": f"q{i}"}) for i in range(3)]),
            reply("all answered"),
        ]
    )
    parent = Agent(
        name="parent", model=parent_model, executor=ToolExecutor(tools, max_concurrency=1)
    )
    result = await asyncio.wait_for(parent.run("go"), timeout=10)
    assert result.completed
    assert len(result.transcript[2].tool_results) == 3


async def test_nested_agent_may_share_the_waiting_executor_without_deadlock() -> None:
    holder: dict[str, Agent] = {}

    @tool
    async def recurse(q: str) -> str:
        """Runs a nested agent whose tools run on the parent's own (capped) executor."""
        return (await holder["nested"].run(q)).text

    tools = Toolset([recurse, lookup])
    executor = ToolExecutor(tools, max_concurrency=1)
    holder["nested"] = Agent(
        name="nested",
        model=ScriptedModel(
            [reply(tool_calls=[tool_call("lookup", {"query": "inner"})]), reply("nested ok")]
        ),
        executor=executor,
    )
    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("recurse", {"q": "q"})]), reply("parent ok")]
    )
    parent = Agent(name="parent", model=parent_model, executor=executor)
    result = await asyncio.wait_for(parent.run("go"), timeout=10)
    assert result.completed
    assert result.transcript[2].tool_results[0].text == "nested ok"
    assert RAN["lookup"] == 1


async def test_nested_interrupt_comes_back_as_a_result_not_a_parent_pause() -> None:
    child_model = ScriptedModel([reply(tool_calls=[tool_call("publish", {"title": "t"})])])
    child = child_agent(child_model)

    @tool
    async def delegate(q: str) -> str:
        """Delegate; report whether the child needs a human."""
        r = await child.run(q)
        return "child is waiting for approval" if r.interrupted else r.text

    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("delegate", {"q": "go"})]), reply("noted")]
    )
    parent = Agent(name="parent", model=parent_model, tools=Toolset([delegate]))
    result = await parent.run("go")
    assert result.completed
    assert result.transcript[2].tool_results[0].text == "child is waiting for approval"
    assert RAN["publish"] == 0


async def test_child_tokens_count_against_the_parent_budget() -> None:
    from kit.llm.types import Usage

    big = Usage(input_tokens=500, output_tokens=100)
    child_model = ScriptedModel([reply("child answer", usage=big)])
    child = child_agent(child_model, budget=Budget(max_tokens=10_000))

    @tool
    async def ask_child(q: str) -> str:
        """Ask the sub-agent."""
        return (await child.run(q)).text

    small = Usage(input_tokens=50, output_tokens=10)
    parent_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("ask_child", {"q": "1"})], usage=small),
            reply(tool_calls=[tool_call("ask_child", {"q": "2"})], usage=small),
        ]
    )
    parent = Agent(
        name="parent",
        model=parent_model,
        tools=Toolset([ask_child]),
        budget=Budget(max_tokens=700),
    )
    result = await parent.run("go")
    # Parent's own calls: 60 + 60 tokens; the child's 600 tokens were charged to the
    # parent's scope too, so the parent trips before its second tool batch.
    assert result.stop_reason is StopReason.BUDGET_TOKENS
    assert result.usage.total_tokens == 120
    assert child_model.calls == 1
    trip = result.stop.budget_trip if result.stop else None
    assert trip is not None
    assert trip.used == 720
