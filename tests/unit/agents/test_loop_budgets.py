"""Budget semantics of the loop: per-invocation metering from the ledger (partial and
repair calls included, siblings excluded), local turns, a ledger that was not restored,
the output clamp, and a trip before the model call."""

from __future__ import annotations

from decimal import Decimal

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from kit.agents import Agent, StopReason
from kit.llm.ledger import Ledger
from kit.llm.types import Usage
from kit.runtime import (
    AGENT_LEDGER_LABELS,
    Budget,
    BudgetMeterError,
    BudgetScope,
    BudgetTripped,
    RunContext,
    RunFailed,
    ledger_usage_meter,
)
from kit.testing import ScriptedModel, http_error, reply, tool_call
from kit.tools import Toolset, tool
from tests.unit.agents.helpers import lookup, make_agent, sink
from tests.unit.agents.test_loop_basic import price_table

USD1 = Usage(input_tokens=1000)  # $1.00 at the test price (1000 $/Mtok input)


async def test_unrestored_ledger_after_a_restart_fails_fast() -> None:
    """Major 3: a fresh ledger reads $0, which would hand out a whole new budget."""
    saver = InMemorySaver()
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup", {"query": "x"})], usage=USD1),
            reply("ok", usage=USD1),
        ]
    )
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    ledger.attach(model)
    budget = Budget(max_dollars=Decimal("5"))
    app1 = make_agent(model, budget=budget, ledger=ledger).compile(saver, interrupt_after=["model"])
    paused = await app1.run("go", thread_id="t")
    assert paused.stop is None  # stopped at the breakpoint ("killed")

    fresh = Ledger(
        table=price_table(), index_labels=AGENT_LEDGER_LABELS
    )  # the new process forgot to restore it
    fresh.attach(model)
    events = sink()
    app2 = make_agent(model, budget=budget, ledger=fresh, sinks=[events]).compile(saver)
    with pytest.raises(BudgetMeterError, match="restore"):
        await app2.resume("t")
    assert events.of_type(RunFailed)[0].error.type == "BudgetMeterError"

    # With the ledger restored (here: the same entries), the resume continues.
    restored = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS, entries=ledger.entries)
    restored.attach(model)
    app3 = make_agent(model, budget=budget, ledger=restored).compile(saver)
    result = await app3.resume("t")
    assert result.completed
    assert result.budget is not None
    assert result.budget.usage.dollars == Decimal(2)


def test_measuring_meter_that_went_backwards_raises() -> None:
    spent = [Decimal(3)]
    scope = BudgetScope(Budget(max_dollars=Decimal(10)), name="run", dollars=lambda: spent[0])
    spent[0] = Decimal(5)
    snap = scope.snapshot()
    assert snap.usage.dollars == Decimal(2)
    spent[0] = Decimal(0)  # an unrestored ledger
    with pytest.raises(BudgetMeterError, match="restore"):
        BudgetScope.restore(
            Budget(max_dollars=Decimal(10)), snap, name="run", dollars=lambda: spent[0]
        )


async def test_sub_agent_turns_do_not_use_up_the_parent_max_turns() -> None:
    """Major 4: turns are local to an agent; a run-level scope can still count them all."""
    child_model = ScriptedModel(
        [reply(tool_calls=[tool_call("lookup", {"query": f"c{i}"})]) for i in range(4)]
        + [reply("child done")]
    )
    child = Agent(name="child", model=child_model, tools=Toolset([lookup]))

    @tool
    async def delegate(q: str) -> str:
        """Ask the sub-agent."""
        return (await child.run(q)).text

    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("delegate", {"q": "go"})]), reply("parent done")]
    )
    parent = Agent(
        name="parent", model=parent_model, tools=Toolset([delegate]), budget=Budget(max_turns=3)
    )
    run_scope = BudgetScope(Budget(max_turns=100), name="run")
    result = await parent.run("go", context=RunContext(budget_parent=run_scope))
    assert result.completed
    assert result.text == "parent done"
    assert result.turns == 2
    assert result.budget is not None
    assert result.budget.usage.turns == 2  # the parent's own turns only
    assert child_model.calls == 5  # the child was not cut off
    assert run_scope.used().turns == 7  # the run counts everybody's turns


async def test_token_budget_counts_partial_stream_usage_without_a_ledger() -> None:
    """Minor 4: a broken stream was billed for its input."""
    model = ScriptedModel(
        [reply("never finishes", interrupt_after=3, interrupt_with=http_error(500))]
    )
    app = make_agent(model, streaming=True).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.MODEL_ERROR
    assert result.usage.total_tokens == 0  # no accepted response
    assert result.budget is not None
    assert result.budget.usage.tokens > 0  # but the partial input was counted


async def test_with_a_ledger_tokens_are_everything_the_ledger_saw() -> None:
    model = ScriptedModel(
        [
            reply("broken", interrupt_after=3, interrupt_with=http_error(500)),
        ]
    )
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    ledger.attach(model)
    app = make_agent(model, streaming=True, ledger=ledger).compile()
    result = await app.run("go")
    assert result.budget is not None
    per_inv = ledger.group_by("label:invocation_id")[(result.invocation_id,)]
    assert per_inv.partial_calls == 1
    assert result.budget.usage.tokens == per_inv.tokens.total > 0


async def test_sibling_agents_do_not_spend_each_others_dollars() -> None:
    """Minor 8: same (run, stage) labels, separate per-invocation budgets."""
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    big = ScriptedModel([reply("expensive", usage=Usage(input_tokens=3000))])  # $3
    small = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup", {"query": "x"})], usage=USD1),
            reply("cheap", usage=Usage()),
        ]
    )
    ledger.attach(big)
    ledger.attach(small)
    ctx = RunContext(run_id="r", stage="shots")
    first = await make_agent(big, ledger=ledger).run("shot 1", context=ctx)
    assert first.completed
    budget = Budget(max_dollars=Decimal("2"))
    second = await make_agent(small, ledger=ledger, budget=budget).run("shot 2", context=ctx)
    assert second.completed  # $1 of its own, not $4 of the stage
    assert second.budget is not None
    assert second.budget.usage.dollars == Decimal(1)
    assert ledger.cost(run_id="r", stage="shots") == Decimal(4)


async def test_max_output_tokens_is_clamped_to_the_tokens_left() -> None:
    model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("lookup", {"query": "x"})],
                usage=Usage(input_tokens=500, output_tokens=200),
            ),
            reply("ok", usage=Usage(input_tokens=10, output_tokens=10)),
        ]
    )
    app = make_agent(model, budget=Budget(max_tokens=1000), max_output_tokens=4000).compile()
    result = await app.run("go")
    assert result.completed
    assert model.original_requests[0].max_output_tokens == 1000
    assert model.original_requests[1].max_output_tokens == 300


async def test_budget_trip_before_the_model_call() -> None:
    """A sub-agent's tokens push the parent over its ceiling during the tool batch; the
    parent's next model call is refused."""
    child = Agent(name="child", model=ScriptedModel([reply("x", usage=Usage(input_tokens=900))]))

    @tool
    async def delegate(q: str) -> str:
        """Ask the sub-agent."""
        return (await child.run(q)).text

    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("delegate", {"q": "q"})], usage=Usage(input_tokens=50))]
    )
    events = sink()
    parent = Agent(
        name="parent",
        model=parent_model,
        tools=Toolset([delegate]),
        budget=Budget(max_tokens=500),
        sinks=[events],
    )
    result = await parent.run("go")
    assert result.stop_reason is StopReason.BUDGET_TOKENS
    assert [e.where for e in events.of_type(BudgetTripped)] == ["before_model"]
    assert parent_model.calls == 1
    assert result.transcript[-1].role == "tool"  # the real result of the delegate call


def test_a_ledger_without_the_invocation_index_is_refused_at_construction() -> None:
    """Budgets read O(1) per-invocation totals; never a silent linear scan."""
    plain = Ledger(table=price_table())
    with pytest.raises(ValueError, match="index_labels"):
        make_agent(ScriptedModel(), ledger=plain)
    with pytest.raises(ValueError, match="index_labels"):
        ledger_usage_meter(plain, invocation_id="inv-1")
    indexed = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    make_agent(ScriptedModel(), ledger=indexed)  # fine


async def test_default_budget_cancels_a_model_call_stuck_in_a_wait() -> None:
    """A call waiting forever (e.g. rate-limit pauses with no deadline) is cancelled at
    the default one-hour ceiling: typed stop, valid conversation, the thread continues."""
    from typing import Any

    from kit.agents import DEFAULT_BUDGET
    from kit.llm.types import Response
    from kit.runtime import ModelCallFinished
    from kit.testing.clock import ManualClock

    clock = ManualClock()
    cancelled: list[bool] = []

    class Stuck(ScriptedModel):
        stuck = False

        async def complete(self, request: Any) -> Response:
            if self.stuck:
                try:
                    await clock.sleep(10**9)  # waiting for capacity that never comes
                except BaseException:
                    cancelled.append(True)
                    raise
            return await super().complete(request)

    model = Stuck([reply(tool_calls=[tool_call("lookup", {"query": "x"})])])

    async def get_stuck(history: Any) -> Any:
        model.stuck = model.calls >= 1
        return history

    events = sink()
    app = make_agent(model, clock=clock, history_transform=get_stuck, sinks=[events]).compile()
    assert app.agent.budget == DEFAULT_BUDGET
    assert DEFAULT_BUDGET.max_seconds == 3600
    result = await app.run("go")
    assert result.stop_reason is StopReason.BUDGET_TIME
    assert result.elapsed_s == pytest.approx(3600)
    assert cancelled == [True]
    assert events.of_type(ModelCallFinished)[-1].error is not None
    assert [m.role for m in result.transcript] == ["user", "assistant", "tool"]
    model.stuck = False
    app.agent.history_transform = None
    model.add(reply("back"))
    nxt = await app.run("again", thread_id=result.thread_id)
    assert nxt.completed
