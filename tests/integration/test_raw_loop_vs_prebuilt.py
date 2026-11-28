"""The comparison of docs/raw-loop-vs-prebuilt.md: every outcome the note states, checked
on the same scripted scenarios (offline, a few seconds)."""

from __future__ import annotations

import warnings

import pytest
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from examples.raw_loop_vs_prebuilt import (
    ENDLESS_TURNS,
    SCENARIOS,
    Outcome,
    Scenario,
    ScriptedChatModel,
    comparison_table,
    render,
    run_kit,
    run_prebuilt,
    versions,
)

ANSWER = "The two items weigh 8.82 lb together."


def scenario(name: str) -> Scenario:
    return next(s for s in SCENARIOS if s.name == name)


async def three(name: str) -> tuple[Outcome, Outcome, Outcome]:
    s = scenario(name)
    return (
        await run_kit(s),
        await run_prebuilt(s, configured=False),
        await run_prebuilt(s, configured=True),
    )


async def test_happy_path_is_the_same_on_both() -> None:
    kit, default, configured = await three("happy path")
    for o in (kit, default, configured):
        assert o.answer == ANSWER
        assert o.model_calls == 3
        assert o.tool_results == ["lookup_item: ok", "lookup_item: ok", "convert_units: ok"]
        assert o.tokens == (900, 90)
    assert kit.stop == "completed"
    assert kit.dollars.startswith("$0.001350")
    assert default.dollars.startswith("not tracked")


async def test_malformed_tool_call_ends_the_prebuilt_run_without_an_answer() -> None:
    kit, default, configured = await three("malformed tool call")
    assert kit.stop == "completed"
    assert kit.answer == ANSWER
    assert "convert_units: error" in kit.tool_results  # the broken call was answered
    for o in (default, configured):
        assert o.stop == "returned"
        assert o.answer == ""  # the invalid call was dropped and the run ended there
        assert o.model_calls == 2
        assert all(not r.startswith("convert_units") for r in o.tool_results)


async def test_schema_errors_go_back_to_the_model_on_both() -> None:
    kit, default, configured = await three("arguments fail the schema")
    for o in (kit, default, configured):
        assert o.answer == ANSWER
        assert o.tool_results.count("convert_units: error") == 1
        assert o.model_calls == 4


async def test_a_raising_tool_needs_handle_tool_error_on_the_prebuilt_side() -> None:
    kit, default, configured = await three("tool error")
    assert kit.answer == ANSWER
    assert kit.tool_results[0] == "lookup_item: error"
    assert default.stop == "raised ToolException"
    assert default.model_calls == 1
    assert configured.answer == ANSWER
    assert configured.tool_results[0] == "lookup_item: error"


async def test_a_429_needs_a_retry_wrapper_on_the_prebuilt_side() -> None:
    kit, default, configured = await three("provider error 429")
    assert kit.answer == ANSWER
    assert kit.model_calls == 4  # the failed attempt and the three answered turns
    assert default.stop == "raised RuntimeError"
    assert configured.answer == ANSWER
    assert configured.model_calls == 4


@tool
def echo(text: str) -> str:
    """Echo the text."""
    return text


def test_a_static_model_with_retry_is_rejected() -> None:
    """``model.with_retry()`` passed as the model fails: the prebuilt agent wants to call
    ``bind_tools`` on it. Hence the configured set-up's model callable."""
    model = ScriptedChatModel(scenario=scenario("provider error 429"))
    retrying = model.with_retry(stop_after_attempt=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # create_react_agent's deprecation warning
        with pytest.raises(AttributeError, match="bind_tools"):
            create_react_agent(retrying, [echo])


async def test_loop_and_step_limit() -> None:
    kit, default, configured = await three("loop")
    assert kit.stop == "loop_detected"
    assert kit.model_calls == 4
    assert default.model_calls == ENDLESS_TURNS + 1  # no limit was reached
    assert default.answer == "I give up."
    assert configured.answer == "Sorry, need more steps to process this request."
    assert configured.stop == "returned"  # a plain message, not a typed stop
    assert configured.model_calls == 8

    kit, default, configured = await three("step limit")
    assert kit.stop == "max_turns"
    assert kit.model_calls == 8
    assert default.model_calls == ENDLESS_TURNS + 1
    assert configured.answer == "Sorry, need more steps to process this request."
    # the 8th model turn's tool call is replaced by the message: 7 tool results
    assert len(configured.tool_results) == 7
    assert configured.tokens == (2400, 240)  # the callback counted all 8 calls


async def test_an_odd_recursion_limit_raises_instead() -> None:
    """With an odd ``recursion_limit`` the same endless run raises GraphRecursionError
    instead of ending on the "need more steps" message (measured on the installed
    version)."""
    s = scenario("step limit")
    odd = await run_prebuilt(s, configured=True, recursion_limit=17)
    even = await run_prebuilt(s, configured=True, recursion_limit=18)
    assert odd.stop == "raised GraphRecursionError"
    assert even.answer == "Sorry, need more steps to process this request."


async def test_approval_pauses_and_resumes_on_both() -> None:
    kit, default, configured = await three("approval")
    for o in (kit, default, configured):
        assert o.paused
        assert o.answer == "Ordered A-100."
        assert o.tool_results == ["order_item: ok"]


async def test_the_whole_table_renders_with_the_versions() -> None:
    rows = await comparison_table()
    text = render(rows)
    assert len(rows) == len(SCENARIOS)
    for package, version in versions().items():
        assert f"{package} {version}" in text


@pytest.mark.parametrize("s", SCENARIOS, ids=lambda s: s.name)
def test_every_scenario_has_a_description(s: Scenario) -> None:
    assert s.what
