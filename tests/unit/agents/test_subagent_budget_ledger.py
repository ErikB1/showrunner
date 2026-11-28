"""A parent's ceiling stops a running sub-agent when the parent meters from a ledger.

The root agent reads its whole tree from the ledger (``root_invocation_id``), so a
sub-agent's charges stop at the root scope; the root must be brought up to date
before each check, or the child would only be noticed after it finished.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from kit.agents import Agent, StopReason, subagent
from kit.agents.subagent import SubagentReport
from kit.llm.ledger import Ledger
from kit.llm.types import Usage
from kit.runtime import AGENT_LEDGER_LABELS, Budget
from kit.testing import ScriptedModel, reply, tool_call
from kit.tools import Toolset
from tests.unit.agents.helpers import lookup
from tests.unit.agents.test_loop_basic import price_table

CALL = Usage(input_tokens=200)  # $0.20 at the test price (1000 $/Mtok input)


@pytest.mark.parametrize("child_has_ledger", [False, True])
@pytest.mark.parametrize(
    ("budget", "reason"),
    [
        (Budget(max_dollars=Decimal("0.5")), StopReason.BUDGET_DOLLARS),
        (Budget(max_tokens=500), StopReason.BUDGET_TOKENS),
    ],
)
async def test_parent_ceiling_stops_the_child_mid_run(
    budget: Budget, reason: StopReason, child_has_ledger: bool
) -> None:
    child_model = ScriptedModel(
        [reply(tool_calls=[tool_call("lookup", {"query": str(i)})], usage=CALL) for i in range(5)]
        + [reply("done", usage=CALL)]
    )
    parent_model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("researcher", {"task": "t"})], usage=Usage(input_tokens=10)
            ),
            reply("after", usage=Usage(input_tokens=10)),
        ]
    )
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    ledger.attach(child_model)
    ledger.attach(parent_model)
    child = Agent(
        name="researcher",
        model=child_model,
        tools=Toolset([lookup]),
        ledger=ledger if child_has_ledger else None,
    )
    parent = Agent(
        name="director",
        model=parent_model,
        tools=Toolset([subagent(child, description="Research.")]),
        ledger=ledger,
        budget=budget,
    )
    result = await parent.run("go")
    report = SubagentReport.model_validate(result.items[0])
    assert report.stop is not None
    assert report.stop.reason == reason  # the child stopped itself, mid-run
    assert child_model.calls == 3  # $0.60 / 610 tokens reached, not all six calls
    assert result.stop_reason is reason
    assert result.budget is not None
    assert result.budget.usage.dollars == Decimal("0.61")
