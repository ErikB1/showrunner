"""Repeated-call loop detection: the pure detector and the loop's nudge / stop behaviour."""

from __future__ import annotations

import itertools

import pytest

from kit.agents import LoopDetection, StopReason
from kit.agents.loop_detection import detect, result_hash
from kit.llm.types import ToolCallBlock, ToolResultBlock
from kit.runtime import LoopDetected
from kit.testing import ScriptedModel, reply, tool_call
from kit.tools import ToolExecutor, Toolset, tool
from tests.unit.agents.helpers import (
    RAN,
    assert_continues,
    lookup,
    make_agent,
    publish,
    save_note,
    sink,
)

S = LoopDetection()


def obs(key: str, res: str = "r", tool: str = "t") -> tuple[str, str, str]:
    return (key, tool, res)


def test_same_call_three_turns_in_a_row_is_a_repeat() -> None:
    history = [[obs("A")], [obs("A")]]
    finding = detect(history, [("A", "t")], S)
    assert finding is not None
    assert (finding.kind, finding.repeats) == ("repeat", 3)
    assert detect(history[:1], [("A", "t")], S) is None


def test_different_arguments_are_not_a_loop() -> None:
    history = [[obs("A1")], [obs("A2")], [obs("A3")], [obs("A4")]]
    assert detect(history, [("A5", "t")], S) is None


def test_polling_with_a_changing_result_is_not_a_loop() -> None:
    history = [[obs("POLL", "pending-1")], [obs("POLL", "pending-2")]]
    assert detect(history, [("POLL", "t")], S) is None
    # ...but the same answer each time is.
    stuck = [[obs("POLL", "pending")], [obs("POLL", "pending")]]
    assert detect(stuck, [("POLL", "t")], S) is not None
    # Unless the result is ignored, or the tool opted out.
    assert detect(history, [("POLL", "t")], LoopDetection(require_same_result=False)) is not None
    assert detect(stuck, [("POLL", "t")], LoopDetection(ignore_tools=frozenset({"t"}))) is None


def test_an_interruption_breaks_the_streak() -> None:
    history = [[obs("A")], [obs("B")], [obs("A")]]
    assert detect(history, [("A", "t")], S) is None


def test_abab_cycle() -> None:
    history = [[obs("A")], [obs("B")], [obs("A")]]
    finding = detect(history, [("B", "t")], S)
    assert finding is not None
    assert (finding.kind, finding.period, finding.repeats) == ("cycle", 2, 2)


def test_cycle_with_changing_results_is_not_a_loop() -> None:
    history = [[obs("A", "1")], [obs("B")], [obs("A", "2")]]
    assert detect(history, [("B", "t")], S) is None


def test_abc_abc_cycle_and_its_absence() -> None:
    history = [[obs("A")], [obs("B")], [obs("C")], [obs("A")], [obs("B")]]
    finding = detect(history, [("C", "t")], S)
    assert finding is not None
    assert finding.period == 3
    assert detect(history, [("D", "t")], S) is None


def test_disabled_detection() -> None:
    assert detect([[obs("A")], [obs("A")]], [("A", "t")], LoopDetection(enabled=False)) is None


def test_settings_validation() -> None:
    with pytest.raises(ValueError, match="max_repeats"):
        LoopDetection(max_repeats=1)


def test_call_key_uses_canonical_arguments() -> None:
    @tool
    async def search(q: str, limit: int = 10) -> str:
        """Search."""
        return q

    ts = Toolset([search])
    a = ToolCallBlock(id="1", name="search", arguments={"q": "x"})
    b = ToolCallBlock(id="2", name="search", arguments={"q": "x", "limit": 10})
    c = ToolCallBlock(id="3", name="search", arguments={"q": "y"})
    bad = ToolCallBlock(id="4", name="search", arguments={}, invalid_arguments="{")
    key = ToolExecutor(ts).call_key  # the executor's key is what the loop observes
    assert key(a) == key(b) != key(c)
    assert key(bad).startswith("raw:")
    r1 = ToolResultBlock.of(a, "x")
    r2 = ToolResultBlock.of(b, "x")
    assert result_hash(r1) == result_hash(r2)  # the call id does not matter


# --------------------------------------------------------------------------- in the loop


async def test_repeated_call_is_nudged_then_stopped() -> None:
    same = tool_call("lookup", {"query": "same"})
    model = ScriptedModel([reply(tool_calls=[same]) for _ in range(4)])
    events = sink()
    app = make_agent(model, sinks=[events]).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.LOOP_DETECTED
    assert result.stop is not None
    assert result.stop.loop is not None
    assert result.stop.loop["kind"] == "repeat"
    assert RAN["lookup"] == 2  # the 3rd (nudged) and 4th (stopped) calls never ran
    actions = [e.action for e in events.of_type(LoopDetected)]
    assert actions == ["nudge", "stop"]
    nudge_msg = result.transcript[6]
    assert "Loop detected" in nudge_msg.tool_results[0].text
    await assert_continues(app, result, model)


async def test_model_that_changes_course_after_a_nudge_completes() -> None:
    same = tool_call("lookup", {"query": "same"})
    model = ScriptedModel(
        [
            reply(tool_calls=[same]),
            reply(tool_calls=[same]),
            reply(tool_calls=[same]),
            reply(tool_calls=[tool_call("lookup", {"query": "different"})]),
            reply("done"),
        ]
    )
    app = make_agent(model).compile()
    result = await app.run("go")
    assert result.completed
    assert RAN["lookup"] == 3


async def test_stop_policy_stops_at_first_detection() -> None:
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup", {"query": "a"})]),
            reply(tool_calls=[tool_call("lookup", {"query": "b"})]),
            reply(tool_calls=[tool_call("lookup", {"query": "a"})]),
            reply(tool_calls=[tool_call("lookup", {"query": "b"})]),
        ]
    )
    app = make_agent(model, loop_detection=LoopDetection(on_detect="stop")).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.LOOP_DETECTED
    assert result.stop is not None
    assert result.stop.loop is not None
    assert result.stop.loop["kind"] == "cycle"
    assert RAN["lookup"] == 3


async def test_many_reads_with_different_arguments_are_fine() -> None:
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("lookup", {"query": f"page {i}"})]) for i in range(6)]
        + [reply("read them all")]
    )
    app = make_agent(model).compile()
    result = await app.run("go")
    assert result.completed
    assert RAN["lookup"] == 6


async def test_polling_tool_until_the_status_changes() -> None:
    statuses = itertools.chain(
        ["pending", "running", "running-2", "done"], itertools.repeat("done")
    )

    @tool
    async def job_status(job: str) -> str:
        """Poll a job."""
        return next(statuses)

    model = ScriptedModel(
        [reply(tool_calls=[tool_call("job_status", {"job": "j"})]) for _ in range(4)]
        + [reply("finished")]
    )
    app = make_agent(model, tools=Toolset([job_status, save_note, publish, lookup])).compile()
    result = await app.run("wait for job")
    assert result.completed


async def test_ignored_polling_tool_may_repeat_identical_results() -> None:
    @tool
    async def heartbeat(job: str) -> str:
        """Always the same."""
        return "alive"

    model = ScriptedModel(
        [reply(tool_calls=[tool_call("heartbeat", {"job": "j"})]) for _ in range(5)] + [reply("ok")]
    )
    app = make_agent(
        model,
        tools=Toolset([heartbeat, lookup]),
        loop_detection=LoopDetection(ignore_tools=frozenset({"heartbeat"})),
    ).compile()
    result = await app.run("go")
    assert result.completed


async def test_repeatable_policy_flag_exempts_a_polling_tool() -> None:
    @tool(repeatable=True)
    async def heartbeat(job: str) -> str:
        """Always the same answer, by design."""
        return "alive"

    model = ScriptedModel(
        [reply(tool_calls=[tool_call("heartbeat", {"job": "j"})]) for _ in range(5)] + [reply("ok")]
    )
    app = make_agent(model, tools=Toolset([heartbeat, lookup])).compile()
    result = await app.run("go")
    assert result.completed
    assert (
        detect(
            [[("K", "heartbeat", "r")], [("K", "heartbeat", "r")]],
            [("K", "heartbeat")],
            LoopDetection(),
            repeatable=lambda name: name == "heartbeat",
        )
        is None
    )
