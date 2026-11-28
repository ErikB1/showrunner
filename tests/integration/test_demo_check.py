"""``check_result``: the demo's own correctness check. It gates ``--record`` (only a run
that passes is saved as the bundled cassette), the live tests and exit code 6, so its
negative cases matter as much as the positive one. Runs on ScriptedModel transcripts."""

from __future__ import annotations

from typing import Any

import pytest

from examples.agent_demo import check_result, run_demo_agent
from kit.llm.factory import build_model
from kit.testing import ScriptedModel, reply, tool_call

A = tool_call("lookup_item", {"sku": "A-100"})
B = tool_call("lookup_item", {"sku": "B-200"})
TO_LB = tool_call("convert_units", {"value": 4.0, "from_unit": "kg", "to_unit": "lb"})
TO_KG = tool_call("convert_units", {"value": 8.82, "from_unit": "lb", "to_unit": "kg"})
TYPO = tool_call("lookup_item", {"sku": "B-2OO"})  # unknown SKU: the tool returns an error


def script(final: str, *turns: list[Any], stop: str | None = None) -> list[Any]:
    return [*(reply(tool_calls=t) for t in turns), reply(final, stop=stop)]


CASES = {
    "correct": (script("They weigh 8.82 lb.", [A, B], [TO_LB]), True, []),
    "bold number": (script("Total: **8.82** lb", [A, B], [TO_LB]), True, []),
    "missing lookup": (script("8.82 lb", [A], [TO_LB]), False, ["looked up"]),
    "no conversion": (script("8.82 lb", [A, B]), False, ["conversion"]),
    "wrong direction": (script("8.82 lb", [A, B], [TO_KG]), False, ["conversion"]),
    "lookup error": (script("8.82 lb", [A, TYPO], [TO_LB]), False, ["looked up"]),
    "8.81": (script("It is 8.81 lb.", [A, B], [TO_LB]), False, ["8.82"]),
    "18.82": (script("It is 18.82 lb.", [A, B], [TO_LB]), False, ["8.82"]),
    "8.820": (script("It is 8.820 lb.", [A, B], [TO_LB]), False, ["8.82"]),
    "not completed": (
        script("8.82", [A, B], [TO_LB], stop="max_tokens"),
        False,
        ["did not complete"],
    ),
}


@pytest.mark.parametrize("case", list(CASES))
async def test_check_result(case: str) -> None:
    steps, ok, problems = CASES[case]
    model = ScriptedModel(steps, provider="ollama", model="qwen3:8b")
    async with build_model(model) as setup:
        result = await run_demo_agent(setup.model, ledger=setup.ledger)
    check = check_result(result)
    assert check.ok is ok, check.problems()
    for needle in problems:
        assert any(needle in p for p in check.problems()), check.problems()
    assert (check.problems() == []) is ok
