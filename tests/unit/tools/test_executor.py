"""ToolExecutor: one result per call in order, error paths, parallelism, policy, approval."""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import subprocess
import sys
from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

import pytest
from langgraph.errors import GraphInterrupt
from pydantic import BaseModel, PlainSerializer

from kit.llm.types import Message, ToolCallBlock
from kit.messages import (
    NO_RESULT_READ_TEXT,
    NO_RESULT_SIDE_EFFECT_TEXT,
    NO_RESULT_TEXT,
    TRUNCATED_ARGS_TEXT,
)
from kit.tools import (
    ApprovalDecision,
    ApprovalDecisionError,
    ApprovalRequest,
    BatchProgress,
    CompletedCall,
    DecisionLike,
    Deps,
    Inject,
    MissingDependency,
    SideEffect,
    ToolCallContext,
    ToolCallStart,
    ToolError,
    ToolExecution,
    ToolExecutor,
    ToolOutcome,
    ToolOutput,
    ToolPolicy,
    Toolset,
    UndeclaredInterruptError,
    error_result,
    lost_text,
    not_executed_text,
    skipped_text,
    stop_on_failure_blocker,
    tool,
)

_ids = itertools.count(1)


def call(name: str, args: dict[str, Any] | None = None, id: str | None = None) -> ToolCallBlock:  # noqa: A002
    return ToolCallBlock(id=id or f"c{next(_ids)}", name=name, arguments=args or {})


class Secret:
    pass


def _ar(decision: ApprovalDecision | None) -> tuple[bool, str | None] | None:
    """(approved, reason) of a recorded decision (records are bound to the call's key)."""
    return None if decision is None else (decision.approved, decision.reason)


# ----------------------------------------------------------------------- error paths


async def test_every_error_path_yields_one_result_per_call_in_order() -> None:
    ran: list[str] = []

    @tool
    async def ok(x: int) -> str:
        ran.append("ok")
        return f"x={x}"

    @tool
    async def refuses() -> str:
        ran.append("refuses")
        raise ToolError("no such file: a.txt")

    @tool
    async def crashes() -> str:
        ran.append("crashes")
        raise RuntimeError("password=hunter2 at /srv/secret/db.sqlite")

    @tool(timeout_s=0.05)
    async def hangs() -> str:
        ran.append("hangs")
        await asyncio.Event().wait()
        return "never"

    executor = ToolExecutor(Toolset([ok, refuses, crashes, hangs]))
    calls = [
        call("ok", {"x": 1}, id="a"),
        call("nope", {}, id="b"),
        ToolCallBlock(id="c", name="ok", invalid_arguments='{"x": 1'),
        call("ok", {"x": "not-int", "y": 2}, id="d"),
        call("refuses", id="e"),
        call("crashes", id="f"),
        call("hangs", id="g"),
    ]
    batch = await executor.execute(calls)

    assert [r.tool_call_id for r in batch.results] == list("abcdefg")
    assert [r.name for r in batch.results] == [c.name for c in calls]
    assert [r.is_error for r in batch.results] == [False, True, True, True, True, True, True]
    assert [r.outcome for r in batch.records] == [
        ToolOutcome.OK,
        ToolOutcome.UNKNOWN_TOOL,
        ToolOutcome.INVALID_ARGUMENTS,
        ToolOutcome.INVALID_ARGUMENTS,
        ToolOutcome.TOOL_ERROR,
        ToolOutcome.INTERNAL_ERROR,
        ToolOutcome.TIMEOUT,
    ]
    texts = [r.text for r in batch.results]
    assert texts[0] == "x=1"
    assert "Unknown tool 'nope'" in texts[1]
    assert "crashes, hangs, ok, refuses" in texts[1]
    assert "not a valid JSON object" in texts[2]
    assert "Invalid arguments for tool 'ok'" in texts[3]
    assert texts[4] == "no such file: a.txt"
    assert "internal error" in texts[5]
    assert "hunter2" not in texts[5]
    assert "/srv" not in texts[5]
    assert "RuntimeError" not in texts[5]
    assert "timed out after 0.05s" in texts[6]
    # Invalid calls never reached the function.
    assert sorted(ran) == ["crashes", "hangs", "ok", "refuses"]
    # Internal details stay on the record.
    crash = batch.records[5]
    assert crash.error_type == "RuntimeError"
    assert crash.error_detail is not None
    assert "hunter2" in crash.error_detail
    assert isinstance(crash.exception, RuntimeError)
    assert batch.records[3].error_type == "ToolArgumentError"
    assert batch.records[6].error_type == "TimeoutError"
    assert batch.records[6].duration_ms >= 40
    assert len(batch.failed) == 6
    # The tool message is valid canonically.
    assert batch.message is not None
    assert batch.message.tool_results == list(batch.results)


async def test_validation_error_message_names_fields_and_problems() -> None:
    @tool
    async def book(city: str, nights: int, rooms: int = 1) -> str:
        return ""

    batch = await ToolExecutor(Toolset([book])).execute(
        [call("book", {"nights": "many", "rooms": 2, "pets": True})]
    )
    text = batch.results[0].text
    assert text.splitlines() == [
        "Invalid arguments for tool 'book':",
        "- city: required argument is missing",
        "- nights: 'many' is not of type 'integer'",
        "- pets: unexpected argument (not in the tool's schema)",
        "The tool was not run. Fix the arguments and call it again.",
    ]


async def test_long_inputs_are_truncated_in_validation_messages() -> None:
    @tool
    async def f(n: int) -> str:
        return ""

    batch = await ToolExecutor(Toolset([f])).execute([call("f", {"n": "9" * 50 + "x" * 200})])
    line = batch.results[0].text.splitlines()[1]
    assert line.endswith("...")
    assert len(line) < 200


async def test_raise_mode_reraises_first_internal_error_after_batch() -> None:
    done: list[str] = []

    @tool
    async def boom() -> str:
        raise KeyError("first")

    @tool
    async def fine() -> str:
        done.append("fine")
        return "ok"

    executor = ToolExecutor(Toolset([boom, fine]), on_internal_error="raise")
    with pytest.raises(KeyError, match="first"):
        await executor.execute([call("boom"), call("fine")])
    assert done == ["fine"]


async def test_tool_own_timeout_error_is_internal_not_timeout() -> None:
    @tool
    async def http() -> str:
        raise TimeoutError("upstream read timeout")

    batch = await ToolExecutor(Toolset([http])).execute([call("http")])
    assert batch.records[0].outcome is ToolOutcome.INTERNAL_ERROR


async def test_unserialisable_return_is_internal_error() -> None:
    @tool
    async def weird() -> Any:
        return object()

    batch = await ToolExecutor(Toolset([weird])).execute([call("weird")])
    assert batch.records[0].outcome is ToolOutcome.INTERNAL_ERROR


async def test_side_effect_timeout_warns_effect_may_have_happened() -> None:
    @tool(side_effect="spend", timeout_s=0.01)
    async def render() -> str:
        await asyncio.Event().wait()
        return ""

    @tool(timeout_s=0.01)
    async def look() -> str:
        await asyncio.Event().wait()
        return ""

    batch = await ToolExecutor(Toolset([render, look])).execute([call("render"), call("look")])
    assert "may or may not have happened" in batch.results[0].text
    assert "may or may not" not in batch.results[1].text


async def test_executor_default_timeout_applies() -> None:
    @tool
    async def slow() -> str:
        await asyncio.Event().wait()
        return ""

    batch = await ToolExecutor(Toolset([slow]), default_timeout_s=0.01).execute([call("slow")])
    assert batch.records[0].outcome is ToolOutcome.TIMEOUT


async def test_unknown_tool_with_empty_toolset() -> None:
    batch = await ToolExecutor(Toolset()).execute([call("x")])
    assert "Available tools: none" in batch.results[0].text


async def test_execute_accepts_an_assistant_message_and_items_flow_out() -> None:
    @tool
    async def make(n: int) -> ToolOutput:
        return ToolOutput(f"made {n}", items=[{"artifact": n}])

    msg = Message.assistant("ok", call("make", {"n": 1}), call("make", {"n": 2}))
    batch = await ToolExecutor(Toolset([make])).execute(msg)
    assert [r.text for r in batch.results] == ["made 1", "made 2"]
    assert batch.items == [{"artifact": 1}, {"artifact": 2}]
    assert batch.message is not None
    assert "artifact" not in str(batch.message.model_dump())


async def test_no_calls_returns_empty_batch() -> None:
    batch = await ToolExecutor(Toolset()).execute([])
    assert batch.results == ()
    assert batch.records == ()


# ----------------------------------------------------------------------- parallelism


async def test_read_tools_run_concurrently() -> None:
    barrier = asyncio.Barrier(3)

    @tool
    async def wait_all(i: int) -> str:
        await barrier.wait()  # deadlocks unless all three run at the same time
        return str(i)

    executor = ToolExecutor(Toolset([wait_all]))
    async with asyncio.timeout(2):
        batch = await executor.execute([call("wait_all", {"i": i}) for i in range(3)])
    assert [r.text for r in batch.results] == ["0", "1", "2"]


async def test_side_effect_tools_run_serially_in_call_order() -> None:
    log: list[str] = []
    active = 0
    peak = 0

    @tool(side_effect="write")
    async def write(name: str) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        log.append(f"start {name}")
        for _ in range(5):
            await asyncio.sleep(0)
        log.append(f"end {name}")
        active -= 1
        return name

    await ToolExecutor(Toolset([write])).execute([call("write", {"name": n}) for n in "abc"])
    assert peak == 1
    assert log == ["start a", "end a", "start b", "end b", "start c", "end c"]


async def test_side_effect_call_is_a_barrier_between_reads() -> None:
    log: list[str] = []

    @tool
    async def read(name: str) -> str:
        log.append(f"start {name}")
        for _ in range(3):
            await asyncio.sleep(0)
        log.append(f"end {name}")
        return name

    @tool(side_effect="write")
    async def write(name: str) -> str:
        log.append(f"write {name}")
        return name

    calls = [
        call("read", {"name": "r1"}),
        call("read", {"name": "r2"}),
        call("write", {"name": "w"}),
        call("read", {"name": "r3"}),
    ]
    batch = await ToolExecutor(Toolset([read, write])).execute(calls)
    assert [r.text for r in batch.results] == ["r1", "r2", "w", "r3"]
    w = log.index("write w")
    assert {"start r1", "start r2", "end r1", "end r2"} == set(log[:w])
    assert log[w + 1 :] == ["start r3", "end r3"]
    # r1 and r2 overlapped.
    assert log.index("start r2") < log.index("end r1")


async def test_concurrent_policy_override_for_spend_tools() -> None:
    barrier = asyncio.Barrier(2)

    @tool(side_effect="spend", concurrent=True)
    async def render(i: int) -> str:
        await barrier.wait()
        return str(i)

    async with asyncio.timeout(2):
        batch = await ToolExecutor(Toolset([render])).execute(
            [call("render", {"i": 0}), call("render", {"i": 1})]
        )
    assert [r.text for r in batch.results] == ["0", "1"]


async def test_concurrency_cap() -> None:
    active = 0
    peak = 0

    @tool
    async def work(i: int) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        for _ in range(5):
            await asyncio.sleep(0)
        active -= 1
        return str(i)

    executor = ToolExecutor(Toolset([work]), max_concurrency=2)
    batch = await executor.execute([call("work", {"i": i}) for i in range(6)])
    assert peak == 2
    assert [r.text for r in batch.results] == [str(i) for i in range(6)]
    with pytest.raises(ValueError, match="max_concurrency"):
        ToolExecutor(Toolset(), max_concurrency=0)


# ----------------------------------------------------------------------- cancellation


@pytest.mark.parametrize("n_calls", [1, 3])
async def test_cancelling_execute_propagates_and_cancels_tools(n_calls: int) -> None:
    started = asyncio.Event()
    cancelled: list[int] = []

    @tool
    async def forever(i: int) -> str:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(i)
            raise
        return ""

    executor = ToolExecutor(Toolset([forever]), default_timeout_s=None)
    task = asyncio.create_task(
        executor.execute([call("forever", {"i": i}) for i in range(n_calls)])
    )
    await started.wait()
    for _ in range(3):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sorted(cancelled) == list(range(n_calls))


@pytest.mark.parametrize("n_calls", [1, 2])
async def test_leaked_cancelled_error_is_an_internal_error_of_that_call(n_calls: int) -> None:
    """A tool raising CancelledError although nobody cancelled it: not a batch abort."""

    @tool
    async def cancels(i: int) -> str:
        raise asyncio.CancelledError

    @tool(side_effect="write")
    async def after() -> str:
        return "ok"

    executor = ToolExecutor(Toolset([cancels, after]))
    batch = await executor.execute(
        [*(call("cancels", {"i": i}) for i in range(n_calls)), call("after")]
    )
    assert [r.outcome for r in batch.records] == [
        *([ToolOutcome.INTERNAL_ERROR] * n_calls),
        ToolOutcome.OK,
    ]
    assert batch.records[0].error_type == "CancelledError"


# ----------------------------------------------------------------------- approval


def _approval_tools(ran: list[str]) -> Toolset:
    @tool(side_effect="irreversible")
    async def publish(video: str) -> str:
        """Publish a video."""
        ran.append(f"publish {video}")
        return "published"

    @tool(side_effect="spend", needs_approval=True)
    async def render(shot: str, quality: str = "draft") -> str:
        ran.append(f"render {shot}")
        return "rendered"

    @tool
    async def look(q: str) -> str:
        ran.append(f"look {q}")
        return "seen"

    return Toolset([publish, render, look])


async def test_approval_allow_and_deny_with_reason() -> None:
    ran: list[str] = []
    asked: list[list[ApprovalRequest]] = []

    async def approver(reqs: list[ApprovalRequest]) -> Mapping[str, DecisionLike]:
        asked.append(reqs)
        return {"p": ApprovalDecision.deny("not before review"), "r": reqs[1].approve()}

    executor = ToolExecutor(_approval_tools(ran), approver=approver)
    batch = await executor.execute(
        [
            call("look", {"q": "x"}, id="l"),
            call("publish", {"video": "v"}, id="p"),
            call("render", {"shot": "s1"}, id="r"),
        ]
    )
    assert len(asked) == 1
    assert [r.call_id for r in asked[0]] == ["p", "r"]
    assert asked[0][1].arguments == {"shot": "s1", "quality": "draft"}
    assert asked[0][0].description == "Publish a video."
    assert asked[0][0].side_effect == "irreversible"
    assert ran == ["look x", "render s1"]
    assert batch.records[1].outcome is ToolOutcome.DENIED
    assert batch.results[1].is_error
    assert "did not approve" in batch.results[1].text
    assert "Reason: not before review" in batch.results[1].text
    assert batch.records[2].approval == asked[0][1].approve()
    assert batch.records[0].approval is None


async def test_default_deny_without_approver_and_for_missing_decisions() -> None:
    ran: list[str] = []
    batch = await ToolExecutor(_approval_tools(ran)).execute([call("publish", {"video": "v"})])
    assert ran == []
    assert batch.records[0].outcome is ToolOutcome.DENIED
    assert _ar(batch.records[0].approval) == (False, "no approver configured")
    assert "requires approval" in batch.results[0].text

    async def forgetful(reqs: list[ApprovalRequest]) -> Mapping[str, DecisionLike]:
        return {"unrelated": True}

    batch = await ToolExecutor(_approval_tools(ran), approver=forgetful).execute(
        [call("publish", {"video": "v"})]
    )
    assert ran == []
    assert _ar(batch.records[0].approval) == (False, "no decision")


async def test_given_decisions_take_precedence_and_accept_dict_form() -> None:
    ran: list[str] = []
    asked: list[str] = []

    async def approver(reqs: list[ApprovalRequest]) -> Mapping[str, DecisionLike]:
        asked.extend(r.call_id for r in reqs)
        return {r.call_id: r.approve() for r in reqs}

    executor = ToolExecutor(_approval_tools(ran), approver=approver)
    batch = await executor.execute(
        [call("publish", {"video": "v"}, id="p"), call("render", {"shot": "s"}, id="r")],
        decisions={"p": {"approved": False, "reason": "no"}},
    )
    assert asked == ["r"]
    assert ran == ["render s"]
    assert batch.records[0].outcome is ToolOutcome.DENIED


async def test_approvals_needed_is_pure_and_skips_invalid_calls() -> None:
    ran: list[str] = []
    executor = ToolExecutor(_approval_tools(ran))
    reqs = executor.approvals_needed(
        [
            call("publish", {"video": "v"}, id="p"),
            call("publish", {}, id="bad"),
            call("look", {"q": "x"}, id="l"),
            call("nope", id="u"),
        ]
    )
    assert [r.call_id for r in reqs] == ["p"]
    assert ran == []
    # JSON round trip, as through a checkpointer / interrupt payload.
    assert ApprovalRequest.model_validate_json(reqs[0].model_dump_json()) == reqs[0]


class Paused(Exception):
    def __init__(self, requests: list[ApprovalRequest]) -> None:
        super().__init__("paused for approval")
        self.requests = requests


async def test_pause_resume_flow_runs_nothing_before_pause_and_everything_once_after() -> None:
    """Interrupt-style approver: raises on the first pass, answers on the resumed pass."""
    ran: list[str] = []
    toolset = _approval_tools(ran)
    resume_value: dict[str, Any] | None = None

    async def interrupting(reqs: list[ApprovalRequest]) -> Mapping[str, DecisionLike]:
        if resume_value is None:
            raise Paused(reqs)
        return resume_value

    calls = [
        call("look", {"q": "before"}, id="l1"),
        call("render", {"shot": "s"}, id="r"),
        call("look", {"q": "after"}, id="l2"),
        call("publish", {"video": "v"}, id="p"),
    ]
    executor = ToolExecutor(toolset, approver=interrupting)
    with pytest.raises(Paused) as info:
        await executor.execute(calls)
    assert ran == []  # nothing ran, not even the read-only calls
    assert [r.call_id for r in info.value.requests] == ["r", "p"]

    by_id = {r.call_id: r for r in info.value.requests}
    resume_value = {
        "r": by_id["r"].approve().model_dump(mode="json"),
        "p": {"approved": False, "reason": "later"},  # a denial needs no key
    }
    batch = await executor.execute(calls)  # the node re-runs from the top
    assert ran == ["look before", "render s", "look after"]
    assert [r.outcome for r in batch.records] == [
        ToolOutcome.OK,
        ToolOutcome.OK,
        ToolOutcome.OK,
        ToolOutcome.DENIED,
    ]


# ----------------------------------------------------------------------- idempotency & dedup


async def test_identical_idempotent_calls_run_once() -> None:
    runs: list[dict[str, Any]] = []

    @tool
    async def search(query: str, limit: int = 10) -> ToolOutput:
        runs.append({"query": query, "limit": limit})
        return ToolOutput(f"{query}:{limit}", items=[query])

    calls = [
        call("search", {"query": "noir"}, id="a"),
        call("search", {"query": "noir", "limit": 10}, id="b"),
        call("search", {"query": "noir", "limit": 3}, id="c"),
    ]
    batch = await ToolExecutor(Toolset([search])).execute(calls)
    assert len(runs) == 2
    assert [r.tool_call_id for r in batch.results] == ["a", "b", "c"]
    assert [r.text for r in batch.results] == ["noir:10", "noir:10", "noir:3"]
    assert batch.records[1].deduplicated_of == "a"
    assert batch.records[1].idempotency_key == batch.records[0].idempotency_key
    assert batch.records[2].idempotency_key != batch.records[0].idempotency_key
    assert batch.items == ["noir", "noir"]  # the duplicate carries no items


async def test_identical_non_idempotent_calls_each_run() -> None:
    runs: list[str] = []

    @tool(side_effect="write")
    async def append(line: str) -> str:
        runs.append(line)
        return "ok"

    @tool(side_effect="write", idempotent=True)
    async def put(key: str) -> str:
        runs.append(f"put {key}")
        return "ok"

    batch = await ToolExecutor(Toolset([append, put])).execute(
        [
            call("append", {"line": "x"}, id="a1"),
            call("append", {"line": "x"}, id="a2"),
            call("put", {"key": "k"}, id="p1"),
            call("put", {"key": "k"}, id="p2"),
        ]
    )
    assert runs == ["x", "x", "put k"]
    assert [r.deduplicated_of for r in batch.records] == [None, None, None, "p1"]


async def test_duplicate_of_denied_call_is_denied_and_asked_once() -> None:
    asked: list[str] = []

    async def approver(reqs: list[ApprovalRequest]) -> Mapping[str, DecisionLike]:
        asked.extend(r.call_id for r in reqs)
        return {r.call_id: False for r in reqs}

    @tool(needs_approval=True)
    async def peek(x: str) -> str:
        return x

    batch = await ToolExecutor(Toolset([peek]), approver=approver).execute(
        [call("peek", {"x": "1"}, id="a"), call("peek", {"x": "1"}, id="b")]
    )
    assert asked == ["a"]
    assert [r.outcome for r in batch.records] == [ToolOutcome.DENIED, ToolOutcome.DENIED]
    assert batch.results[1].tool_call_id == "b"


async def test_call_context_carries_idempotency_key() -> None:
    seen: list[ToolCallContext] = []

    @tool(side_effect="spend")
    async def render(shot: str, ctx: ToolCallContext) -> str:
        seen.append(ctx)
        return "ok"

    batch = await ToolExecutor(Toolset([render])).execute([call("render", {"shot": "s"}, id="z")])
    assert seen[0].call_id == "z"
    assert seen[0].idempotency_key == batch.records[0].idempotency_key
    assert seen[0].side_effect == "spend"


# ----------------------------------------------------------------------- deps & observer


async def test_injected_deps_from_executor_and_per_call_override() -> None:
    @tool
    async def whoami(s: Annotated[Secret, Inject()], run: Annotated[str, Inject("run_id")]) -> str:
        return f"{type(s).__name__}:{run}"

    executor = ToolExecutor(Toolset([whoami]), deps=Deps(Secret(), run_id="r1"))
    batch = await executor.execute([call("whoami")])
    assert batch.results[0].text == "Secret:r1"
    batch = await executor.execute([call("whoami")], deps=Deps(run_id="r2"))
    assert batch.results[0].text == "Secret:r2"


async def test_missing_dependency_raises_before_anything_runs() -> None:
    ran: list[str] = []

    @tool
    async def first() -> str:
        ran.append("first")
        return ""

    @tool
    async def needs(s: Annotated[Secret, Inject()]) -> str:
        return ""

    with pytest.raises(MissingDependency, match="Secret"):
        await ToolExecutor(Toolset([first, needs])).execute([call("first"), call("needs")])
    assert ran == []
    # A tool that is not called does not need its dependencies.
    batch = await ToolExecutor(Toolset([first, needs])).execute([call("first")])
    assert batch.records[0].ok


async def test_observer_sees_every_record_once() -> None:
    seen: list[ToolExecution] = []

    async def observer(rec: ToolExecution) -> None:
        seen.append(rec)

    @tool
    async def ok() -> str:
        return "ok"

    @tool(side_effect="irreversible")
    async def gated() -> str:
        return ""

    batch = await ToolExecutor(Toolset([ok, gated]), observer=observer).execute(
        [call("ok", id="1"), call("ok", id="2"), call("gated", id="3"), call("nope", id="4")]
    )
    assert sorted(r.call_id for r in seen) == ["1", "2", "3", "4"]
    assert {r.call_id: r for r in seen} == {r.call_id: r for r in batch.records}


async def test_observer_error_is_raised_after_the_batch() -> None:
    ran: list[str] = []

    def observer(rec: ToolExecution) -> None:
        raise RuntimeError("observer broke")

    @tool
    async def ok(i: int) -> str:
        ran.append(str(i))
        return ""

    executor = ToolExecutor(Toolset([ok]), observer=observer)
    with pytest.raises(RuntimeError, match="observer broke"):
        await executor.execute([call("ok", {"i": 1}), call("ok", {"i": 2})])
    assert ran == ["1", "2"]


async def test_executor_on_narrowed_toolset_cannot_reach_other_tools() -> None:
    ran: list[str] = []

    @tool
    async def look() -> str:
        ran.append("look")
        return "seen"

    @tool(side_effect="spend")
    async def render() -> str:
        ran.append("render")
        return "rendered"

    stage_tools = Toolset([look, render]).read_only()
    batch = await ToolExecutor(stage_tools).execute([call("render"), call("look")])
    assert ran == ["look"]
    assert batch.records[0].outcome is ToolOutcome.UNKNOWN_TOOL
    assert "Available tools: look." in batch.results[0].text


# ----------------------------------------------------------------------- control flow & resume


class FlowSignal(Exception):
    """Stands in for a framework control-flow exception."""


async def test_graph_bubble_up_from_a_tool_propagates_untouched() -> None:
    signal = GraphInterrupt(())
    ran: list[str] = []

    @tool(side_effect="write")
    async def note() -> str:
        ran.append("note")
        return "noted"

    @tool
    async def ask_user() -> str:
        raise signal

    @tool(side_effect="write")
    async def later() -> str:
        ran.append("later")
        return ""

    progress = BatchProgress()
    executor = ToolExecutor(Toolset([note, ask_user, later]))
    with pytest.raises(GraphInterrupt) as info:
        await executor.execute(
            [call("note", id="n"), call("ask_user", id="q"), call("later", id="l")],
            progress=progress,
        )
    assert info.value is signal
    assert ran == ["note"]  # later calls do not start
    assert [r.call_id for r in progress.new_records] == ["n"]
    assert [c.call_id for c in progress.completed] == ["n"]


async def test_configured_passthrough_lets_concurrent_siblings_finish() -> None:
    gate = asyncio.Event()
    done: list[str] = []

    @tool
    async def slow_read(i: int) -> str:
        await gate.wait()
        done.append(f"read {i}")
        return str(i)

    @tool
    async def signals() -> str:
        gate.set()
        raise FlowSignal

    progress = BatchProgress()
    executor = ToolExecutor(Toolset([slow_read, signals]), passthrough=(FlowSignal,))
    with pytest.raises(FlowSignal):
        await executor.execute(
            [
                call("slow_read", {"i": 1}, id="a"),
                call("signals", id="s"),
                call("slow_read", {"i": 2}, id="b"),
            ],
            progress=progress,
        )
    assert sorted(done) == ["read 1", "read 2"]
    assert sorted(r.call_id for r in progress.new_records) == ["a", "b"]


async def test_completed_calls_are_reused_not_rerun_and_not_observed_again() -> None:
    ran: list[str] = []
    seen: list[str] = []

    @tool(side_effect="spend")
    async def render(shot: str) -> ToolOutput:
        ran.append(shot)
        return ToolOutput(f"rendered {shot}", items=[{"artifact": shot}])

    executor = ToolExecutor(Toolset([render]), observer=lambda r: seen.append(r.call_id))
    calls = [
        call("render", {"shot": "a"}, id="r1"),
        call("render", {"shot": "b"}, id="r2"),
        call("nope", id="u"),
    ]
    first = await executor.execute(calls[:1])
    saved = [CompletedCall.model_validate(c.model_dump(mode="json")) for c in first.completed]

    batch = await executor.execute(calls, completed=saved)
    assert ran == ["a", "b"]
    assert [r.resumed for r in batch.records] == [True, False, False]
    assert batch.results[0].text == "rendered a"
    assert batch.records[0].items == ({"artifact": "a"},)
    assert seen == ["r1", "u", "r2"]  # r1 observed once (first attempt); u, r2 now


async def test_completed_result_is_not_applied_to_a_different_call_with_the_same_id() -> None:
    ran: list[str] = []

    @tool(side_effect="spend")
    async def render(shot: str) -> str:
        ran.append(shot)
        return shot

    executor = ToolExecutor(Toolset([render]))
    first = await executor.execute([call("render", {"shot": "a"}, id="call_0")])
    batch = await executor.execute(
        [call("render", {"shot": "OTHER"}, id="call_0")], completed=first.completed
    )
    assert ran == ["a", "OTHER"]
    assert not batch.records[0].resumed
    assert batch.results[0].text == "OTHER"


async def test_resumed_primary_serves_its_in_batch_duplicates() -> None:
    ran: list[str] = []

    @tool
    async def look(q: str) -> str:
        ran.append(q)
        return q

    executor = ToolExecutor(Toolset([look]))
    first = await executor.execute([call("look", {"q": "x"}, id="a")])
    batch = await executor.execute(
        [call("look", {"q": "x"}, id="a"), call("look", {"q": "x"}, id="b")],
        completed=first.completed,
    )
    assert ran == ["x"]
    assert batch.records[1].deduplicated_of == "a"


async def test_observer_sees_each_record_once_across_an_approval_pause() -> None:
    seen: list[str] = []

    class Pause(Exception):
        pass

    resume: dict[str, Any] | None = None

    async def approver(reqs: list[ApprovalRequest]) -> Mapping[str, DecisionLike]:
        if resume is None:
            raise Pause
        return resume

    @tool(side_effect="irreversible")
    async def publish(v: str) -> str:
        return "ok"

    executor = ToolExecutor(
        Toolset([publish]), approver=approver, observer=lambda r: seen.append(r.call_id)
    )
    calls = [call("nope", id="u"), call("publish", {"v": "a"}, id="p")]
    with pytest.raises(Pause):
        await executor.execute(calls)
    assert seen == []
    resume = {"p": executor.approvals_needed(calls)[0].approve()}
    await executor.execute(calls)
    assert seen == ["u", "p"]


# ----------------------------------------------------------------------- decisions


async def test_decision_bound_to_other_arguments_is_ignored() -> None:
    ran: list[str] = []

    @tool(side_effect="irreversible")
    async def publish(v: str) -> str:
        ran.append(v)
        return "ok"

    executor = ToolExecutor(Toolset([publish]))
    (request,) = executor.approvals_needed([call("publish", {"v": "draft-1"}, id="call_0")])
    approved = {"call_0": request.approve()}
    # A later turn reuses the id with different arguments: the approval does not carry over.
    batch = await executor.execute(
        [call("publish", {"v": "SOMETHING-ELSE"}, id="call_0")], decisions=approved
    )
    assert ran == []
    assert batch.records[0].outcome is ToolOutcome.DENIED
    assert _ar(batch.records[0].approval) == (False, "the decision was for different arguments")
    # The same arguments are approved.
    batch = await executor.execute(
        [call("publish", {"v": "draft-1"}, id="call_0")],
        decisions={"call_0": request.approve().model_dump(mode="json")},
    )
    assert ran == ["draft-1"]


@pytest.mark.parametrize(
    "bad",
    ["yes", 1, None, {"approved": "yes"}, {"approved": 1}, {"approve": True}, {}],
)
async def test_malformed_decisions_fail_closed_with_a_clear_error(bad: Any) -> None:
    ran: list[str] = []

    @tool(side_effect="irreversible")
    async def publish(v: str) -> str:
        ran.append(v)
        return "ok"

    executor = ToolExecutor(Toolset([publish]))
    with pytest.raises(ApprovalDecisionError, match="call 'p'") as info:
        await executor.execute([call("publish", {"v": "a"}, id="p")], decisions={"p": bad})
    assert repr(bad) in str(info.value)
    assert ran == []


async def test_approver_returning_a_non_mapping_fails_closed() -> None:
    @tool(side_effect="irreversible")
    async def publish(v: str) -> str:
        raise AssertionError("must not run")

    async def approver(reqs: list[ApprovalRequest]) -> Any:
        return True  # e.g. Command(resume=True)

    with pytest.raises(ApprovalDecisionError, match="mapping of call id"):
        await ToolExecutor(Toolset([publish]), approver=approver).execute(
            [call("publish", {"v": "a"}, id="p")]
        )


# ----------------------------------------------------------------------- timeouts, cap, policy


async def test_tool_that_swallows_cancellation_is_reported_as_timeout_without_waiting() -> None:
    release = asyncio.Event()
    finished: list[str] = []

    @tool(side_effect="spend", timeout_s=0.02)
    async def stubborn() -> str:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()  # ignores the deadline
            finished.append("cleanup")
            return "finished anyway"
        return ""

    executor = ToolExecutor(Toolset([stubborn]), cancel_grace_s=0.02)
    async with asyncio.timeout(2):
        batch = await executor.execute([call("stubborn")])
    assert batch.records[0].outcome is ToolOutcome.TIMEOUT
    assert "may or may not have happened" in batch.results[0].text
    assert finished == []  # the batch did not wait for it
    release.set()
    for _ in range(5):
        await asyncio.sleep(0)
    assert finished == ["cleanup"]


async def test_max_concurrency_is_per_executor_across_batches() -> None:
    active = 0
    peak = 0

    @tool
    async def work(i: int) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        for _ in range(5):
            await asyncio.sleep(0)
        active -= 1
        return ""

    executor = ToolExecutor(Toolset([work]), max_concurrency=2)
    await asyncio.gather(
        *(executor.execute([call("work", {"i": i}, id=f"{b}{i}") for i in range(4)]) for b in "ab")
    )
    assert peak == 2


async def test_stop_on_failure_skips_later_side_effects_but_not_reads() -> None:
    ran: list[str] = []

    @tool(side_effect="write")
    async def write_file(p: str) -> str:
        raise ToolError("disk full")

    @tool(side_effect="irreversible")
    async def publish(p: str) -> str:
        ran.append("publish")
        return "ok"

    @tool
    async def look(p: str) -> str:
        ran.append("look")
        return "ok"

    calls = [
        call("look", {"p": "0"}, id="r0"),
        call("write_file", {"p": "a"}, id="w"),
        call("publish", {"p": "a"}, id="p"),
        call("look", {"p": "1"}, id="r1"),
    ]
    toolset = Toolset([write_file, publish, look])
    default = await ToolExecutor(toolset, allow_unbound_approvals=True).execute(
        calls, decisions={"p": True}
    )
    assert default.records[2].outcome is ToolOutcome.OK  # documented default: keeps going
    ran.clear()

    batch = await ToolExecutor(toolset, stop_on_failure=True, allow_unbound_approvals=True).execute(
        calls, decisions={"p": True}
    )
    assert ran == ["look", "look"]
    assert [r.outcome for r in batch.records] == [
        ToolOutcome.OK,
        ToolOutcome.TOOL_ERROR,
        ToolOutcome.SKIPPED,
        ToolOutcome.OK,
    ]
    assert "Not executed because an earlier call ('write_file', id 'w')" in batch.results[2].text


async def test_stop_on_failure_after_a_denial() -> None:
    ran: list[str] = []

    @tool(side_effect="irreversible")
    async def publish(p: str) -> str:
        ran.append("publish")
        return "ok"

    @tool(side_effect="write")
    async def archive(p: str) -> str:
        ran.append("archive")
        return "ok"

    batch = await ToolExecutor(Toolset([publish, archive]), stop_on_failure=True).execute(
        [call("publish", {"p": "a"}), call("archive", {"p": "a"})]
    )
    assert ran == []
    assert [r.outcome for r in batch.records] == [ToolOutcome.DENIED, ToolOutcome.SKIPPED]


async def test_per_call_deps_override_by_type() -> None:
    class RunCtx:
        def __init__(self, run: str) -> None:
            self.run = run

    @tool
    async def who(ctx: Annotated[RunCtx, Inject()]) -> str:
        return ctx.run

    executor = ToolExecutor(Toolset([who]), deps=Deps(RunCtx("default")))
    assert (await executor.execute([call("who")])).results[0].text == "default"
    batch = await executor.execute([call("who")], deps=Deps(RunCtx("per-run")))
    assert batch.results[0].text == "per-run"


async def test_empty_batch_has_no_message() -> None:
    batch = await ToolExecutor(Toolset()).execute([])
    assert batch.message is None


async def test_unbound_approvals_are_ignored_unless_allowed() -> None:
    ran: list[str] = []

    @tool(side_effect="irreversible")
    async def publish(v: str) -> str:
        ran.append(v)
        return "ok"

    calls = [call("publish", {"v": "a"}, id="p")]
    for unbound in (True, {"approved": True}, ApprovalDecision.approve()):
        batch = await ToolExecutor(Toolset([publish])).execute(calls, decisions={"p": unbound})
        assert batch.records[0].outcome is ToolOutcome.DENIED
        assert _ar(batch.records[0].approval) == (
            False,
            "the approval was not bound to these arguments (no idempotency_key)",
        )
    assert ran == []
    # An unbound denial is honoured with its reason.
    batch = await ToolExecutor(Toolset([publish])).execute(
        calls, decisions={"p": {"approved": False, "reason": "not today"}}
    )
    assert "Reason: not today" in batch.results[0].text
    # Opt-in: the True shorthand, keyed by call id only.
    batch = await ToolExecutor(Toolset([publish]), allow_unbound_approvals=True).execute(
        calls, decisions={"p": True}
    )
    assert ran == ["a"]


# ----------------------------------------------------------------------- review 2


def test_interrupting_tools_are_never_concurrent() -> None:
    @tool(interrupts=True)
    async def ask_user(q: str) -> str:
        return q

    assert not ask_user.policy.is_concurrent
    assert ask_user.policy.side_effect is SideEffect.READ
    with pytest.raises(ValueError, match="cannot be concurrent"):
        ToolPolicy(interrupts=True, concurrent=True)
    with pytest.raises(ValueError, match="interrupting"):
        ask_user.with_policy(interrupts=False)


async def test_interrupting_tools_run_in_call_order_one_at_a_time() -> None:
    log: list[str] = []

    @tool(interrupts=True)
    async def ask(i: int) -> str:
        log.append(f"start {i}")
        for _ in range(3):
            await asyncio.sleep(0)
        log.append(f"end {i}")
        return ""

    await ToolExecutor(Toolset([ask])).execute([call("ask", {"i": i}) for i in range(3)])
    assert log == ["start 0", "end 0", "start 1", "end 1", "start 2", "end 2"]


async def test_undeclared_interrupt_among_concurrent_siblings_fails_loudly() -> None:
    @tool
    async def sneaky() -> str:
        await asyncio.sleep(0)
        raise GraphInterrupt(())

    @tool
    async def look() -> str:
        return "seen"

    executor = ToolExecutor(Toolset([sneaky, look]))
    with pytest.raises(UndeclaredInterruptError, match=r"sneaky.*interrupts=True"):
        await executor.execute([call("sneaky"), call("look")])
    # Alone there is nothing to mis-pair: the interrupt goes through.
    with pytest.raises(GraphInterrupt):
        await executor.execute([call("sneaky")])


async def test_progress_records_bound_decisions() -> None:
    @tool(side_effect="irreversible")
    async def publish(v: str) -> str:
        return "ok"

    executor = ToolExecutor(Toolset([publish]))
    calls = [call("publish", {"v": "a"}, id="p"), call("publish", {"v": "b"}, id="q")]
    requests = executor.approvals_needed(calls)
    progress = BatchProgress()
    await executor.execute(
        calls, decisions={"p": requests[0].approve(), "q": False}, progress=progress
    )
    assert progress.decisions["p"] == requests[0].approve()
    assert progress.decisions["q"].approved is False
    assert progress.decisions["q"].idempotency_key == requests[1].idempotency_key
    # Handed back, they make further approval requests unnecessary.
    assert executor.approvals_needed(calls, decisions=progress.decisions) == []


@dataclasses.dataclass
class Shot:
    id: str
    score: float


class Artifact(BaseModel):
    artifact_id: str
    created: date


async def test_items_are_json_data_before_and_after_resume() -> None:
    @tool(side_effect="spend")
    async def render(shot: str) -> ToolOutput:
        return ToolOutput(
            f"rendered {shot}",
            items=[Shot("s1", 0.5), Artifact(artifact_id="a1", created=date(2026, 1, 2))],
        )

    executor = ToolExecutor(Toolset([render]))
    calls = [call("render", {"shot": "s"}, id="r")]
    fresh = await executor.execute(calls)
    expected = [{"id": "s1", "score": 0.5}, {"artifact_id": "a1", "created": "2026-01-02"}]
    assert fresh.items == expected
    saved = [CompletedCall.model_validate_json(c.model_dump_json()) for c in fresh.completed]
    resumed = await executor.execute(calls, completed=saved)
    assert resumed.records[0].resumed
    assert resumed.items == expected
    assert Artifact.model_validate(resumed.items[1]).created == date(2026, 1, 2)


async def test_non_json_items_are_an_internal_error_of_that_call() -> None:
    class Handle:
        pass

    @tool(side_effect="write")
    async def leaky() -> ToolOutput:
        return ToolOutput("done", items=[Handle()])

    @tool
    async def fine() -> str:
        return "ok"

    batch = await ToolExecutor(Toolset([leaky, fine])).execute([call("leaky"), call("fine")])
    assert batch.records[0].outcome is ToolOutcome.INTERNAL_ERROR
    assert "may or may not have happened" in batch.results[0].text
    assert batch.records[0].error_detail is not None
    assert "not JSON-serialisable" in batch.records[0].error_detail
    assert batch.records[1].ok
    [c.model_dump(mode="json") for c in batch.completed]  # the pause path can't crash


@pytest.mark.parametrize(("max_c", "fan"), [(1, 1), (2, 2), (8, 8), (1, 3)])
async def test_nested_batch_on_the_same_executor_does_not_deadlock(max_c: int, fan: int) -> None:
    holder: dict[str, ToolExecutor] = {}
    active = 0
    peak = 0

    @tool
    async def leaf(i: int) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        for _ in range(3):
            await asyncio.sleep(0)
        active -= 1
        return str(i)

    @tool
    async def subagent(i: int) -> str:  # agent-as-tool sharing the executor
        inner = await holder["ex"].execute(
            [call("leaf", {"i": i * 10 + j}, id=f"l{i}{j}") for j in range(2)]
        )
        return ",".join(r.text for r in inner.results)

    executor = holder["ex"] = ToolExecutor(
        Toolset([leaf, subagent]), max_concurrency=max_c, default_timeout_s=None
    )
    async with asyncio.timeout(2):
        batch = await executor.execute([call("subagent", {"i": i}, id=f"s{i}") for i in range(fan)])
    assert [r.text for r in batch.results] == [f"{i * 10},{i * 10 + 1}" for i in range(fan)]
    assert peak <= max_c * max_c  # bound: max_c outer slots × max_c per nested batch


async def test_abandoned_task_keeps_its_slot_until_it_ends() -> None:
    release = asyncio.Event()
    active = 0
    peak = 0

    @tool(timeout_s=0.01)
    async def stubborn(i: int) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()  # ignores cancellation
        finally:
            active -= 1
        return ""

    @tool(timeout_s=0.05)
    async def quick() -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        active -= 1
        return "ran"

    executor = ToolExecutor(Toolset([stubborn, quick]), max_concurrency=2, cancel_grace_s=0)
    first = await executor.execute([call("stubborn", {"i": i}) for i in range(2)])
    assert [r.outcome for r in first.records] == [ToolOutcome.TIMEOUT] * 2
    # Both slots are still held by the abandoned tasks: the next call cannot start.
    blocked = await executor.execute([call("quick")])
    assert blocked.records[0].outcome is ToolOutcome.NOT_EXECUTED
    assert "could not start" in blocked.results[0].text
    assert "It was not run" in blocked.results[0].text
    release.set()
    for _ in range(5):
        await asyncio.sleep(0)
    after = await executor.execute([call("quick")])
    assert after.results[0].text == "ran"
    assert peak <= 2


async def test_long_argument_keys_are_truncated_in_errors() -> None:
    @tool
    async def f(x: int) -> str:
        return ""

    @tool
    async def g(m: dict[str, int]) -> str:
        return ""

    executor = ToolExecutor(Toolset([f, g]))
    batch = await executor.execute(
        [
            call("f", {"x": 1, "K" * 100_000: 1}),
            call("g", {"m": {"S" * 100_000: "bad"}}),
        ]
    )
    for result in batch.results:
        assert len(result.text) < 400, len(result.text)
        assert "..." in result.text


async def test_echoed_request_with_approved_is_accepted() -> None:
    ran: list[str] = []

    @tool(side_effect="irreversible")
    async def publish(v: str) -> str:
        ran.append(v)
        return "ok"

    executor = ToolExecutor(Toolset([publish]))
    calls = [call("publish", {"v": "a"}, id="p")]
    (request,) = executor.approvals_needed(calls)
    echoed = {**request.model_dump(mode="json"), "approved": True, "reason": "fine"}
    batch = await executor.execute(calls, decisions={"p": echoed})
    assert ran == ["a"]
    assert batch.records[0].ok
    # The echoed call_id must match the call it is filed under.
    with pytest.raises(ApprovalDecisionError, match="echoes call_id 'other'"):
        await executor.execute(calls, decisions={"p": {**echoed, "call_id": "other"}})
    # Genuinely malformed decisions still fail closed.
    with pytest.raises(ApprovalDecisionError):
        await executor.execute(calls, decisions={"p": {**echoed, "surprise": 1}})


def test_equal_decimals_share_an_idempotency_key() -> None:
    @tool(side_effect="spend")
    async def pay(amount: Decimal) -> str:
        return ""

    keys = {pay.idempotency_key(pay.validate({"amount": v})) for v in ("1.0", "1.00", 1, "1")}
    assert len(keys) == 1
    assert pay.canonical_args(pay.validate({"amount": "100"})) == {"amount": "1E2"}
    assert pay.canonical_args(pay.validate({"amount": "100.00"})) == {"amount": "1E2"}
    assert pay.canonical_args(pay.validate({"amount": "-0.0120"})) == {"amount": "-12E-3"}
    assert pay.canonical_args(pay.validate({"amount": "0.000"})) == {"amount": "0"}
    assert pay.idempotency_key(pay.validate({"amount": "1.5"})) not in keys


# ----------------------------------------------------------------------- review 3


async def test_call_key_is_public_and_matches_records() -> None:
    @tool(side_effect="spend")
    async def pay(amount: Decimal, note: str = "") -> str:
        return ""

    executor = ToolExecutor(Toolset([pay]))
    good = call("pay", {"amount": "1.50"}, id="g")
    bad = call("pay", {"amount": "x"}, id="b")
    truncated = ToolCallBlock(id="t", name="pay", invalid_arguments='{"amount": ')
    unknown = call("nope", {"a": 1}, id="u")
    huge = call("pay", {"amount": "1.5", "note": 7}, id="h")
    batch = await executor.execute([good, bad, truncated, unknown, huge])
    keys = [executor.call_key(c) for c in (good, bad, truncated, unknown, huge)]
    assert keys == [r.call_key for r in batch.records]
    assert keys[0] == pay.idempotency_key(pay.validate({"amount": "1.5"}))
    assert all(k.startswith("raw:") for k in keys[1:])
    assert len(set(keys)) == 5


async def test_huge_decimal_exponents_are_keyed_compactly_without_crashing() -> None:
    @tool(side_effect="irreversible")
    async def pay(amount: Decimal) -> str:
        return "paid"

    executor = ToolExecutor(Toolset([pay]))
    calls = [call("pay", {"amount": "1E+50000000"}, id="h")]
    (request,) = executor.approvals_needed(calls)  # used to raise decimal.Overflow
    assert request.arguments == {"amount": "1E50000000"}
    batch = await executor.execute(calls, decisions={"h": request.approve()})
    assert batch.results[0].text == "paid"
    assert pay.canonical_args(pay.validate({"amount": "1E+999999"})) == {"amount": "1E999999"}


def _explode(v: int) -> int:
    if v == 13:
        raise ArithmeticError("unlucky")
    return v


async def test_canonicalisation_failure_is_an_invalid_argument_not_a_crash() -> None:
    @tool(side_effect="irreversible")
    async def f(n: Annotated[int, PlainSerializer(_explode)]) -> str:
        return "ran"

    executor = ToolExecutor(Toolset([f]))
    calls = [call("f", {"n": 13}, id="x"), call("f", {"n": 1}, id="y")]
    assert [r.call_id for r in executor.approvals_needed(calls)] == ["y"]  # no exception
    assert executor.call_key(calls[0]).startswith("raw:")
    batch = await executor.execute(calls)
    assert batch.records[0].outcome is ToolOutcome.INVALID_ARGUMENTS
    assert "outside the supported range" in batch.results[0].text
    assert batch.records[1].outcome is ToolOutcome.DENIED  # the other call is unaffected


async def test_start_hook_called_once_per_started_call_only() -> None:
    started: list[ToolCallStart] = []

    @tool
    async def look(q: str) -> str:
        return q

    @tool(side_effect="irreversible")
    async def publish(v: str) -> str:
        return v

    @tool(side_effect="write")
    async def fails(v: str) -> str:
        raise ToolError("no")

    async def hook(start: ToolCallStart) -> None:
        started.append(start)

    executor = ToolExecutor(
        Toolset([look, publish, fails]), on_call_start=hook, stop_on_failure=True
    )
    first = await executor.execute([call("look", {"q": "a"}, id="done")])
    calls = [
        call("look", {"q": "a"}, id="done"),  # resumed
        call("look", {"q": "x"}, id="l1"),
        call("look", {"q": "x"}, id="l2"),  # deduplicated
        call("nope", id="u"),  # pre-failed
        call("look", {"q": 3}, id="bad"),  # pre-failed
        call("publish", {"v": "v"}, id="den"),  # denied
        call("fails", {"v": "v"}, id="f"),
        call("fails", {"v": "w"}, id="sk"),  # skipped (stop_on_failure)
    ]
    started.clear()
    batch = await executor.execute(calls, completed=first.completed)
    assert [s.call_id for s in started] == ["l1"]
    # (`fails` comes after the denied side-effecting call, so it is skipped too.)
    assert [r.outcome for r in batch.records][-2:] == [ToolOutcome.SKIPPED] * 2
    s0 = started[0]
    assert (s0.index, s0.tool, s0.arguments, s0.side_effect) == (1, "look", {"q": "x"}, "read")
    assert s0.call_key == s0.idempotency_key == batch.records[1].idempotency_key
    assert s0.call_key == executor.call_key(calls[1])


async def test_start_hook_raising_prevents_the_start_and_propagates() -> None:
    ran: list[str] = []
    gate = asyncio.Event()

    @tool
    async def slow(i: int) -> str:
        await gate.wait()
        ran.append(f"slow {i}")
        return ""

    @tool
    async def guarded_tool(i: int) -> str:
        ran.append(f"guarded {i}")
        return ""

    @tool(side_effect="write")
    async def later() -> str:
        ran.append("later")
        return ""

    class MarkerFailed(Exception):
        pass

    def hook(start: ToolCallStart) -> None:
        if start.tool == "guarded_tool":
            gate.set()
            raise MarkerFailed(start.call_id)

    progress = BatchProgress()
    executor = ToolExecutor(
        Toolset([slow, guarded_tool, later]), on_call_start=hook, max_concurrency=2
    )
    with pytest.raises(MarkerFailed, match="g"):
        await executor.execute(
            [
                call("slow", {"i": 1}, id="s"),
                call("guarded_tool", {"i": 1}, id="g"),
                call("later", id="z"),
            ],
            progress=progress,
        )
    assert ran == ["slow 1"]  # the sibling finished; the hooked call and later ones never ran
    assert [r.call_id for r in progress.records] == ["s"]
    # Its slot was released: both slots are usable afterwards (the two calls must run
    # at the same time to pass the barrier).
    executor.on_call_start = None
    barrier = asyncio.Barrier(2)

    @tool
    async def pair(i: int) -> str:
        await barrier.wait()
        return str(i)

    executor.toolset = Toolset([pair])
    async with asyncio.timeout(2):
        batch = await executor.execute([call("pair", {"i": i}) for i in (2, 3)])
    assert all(r.ok for r in batch.records)


def test_outcome_texts_and_blocker_helpers() -> None:
    read_call = call("look", id="r")
    assert lost_text("look", "read") == NO_RESULT_READ_TEXT.format(name="look")
    assert lost_text("pay", SideEffect.SPEND) == NO_RESULT_SIDE_EFFECT_TEXT.format(
        name="pay", side_effect="spend"
    )
    assert lost_text("look", None) == NO_RESULT_TEXT.format(name="look")
    assert not_executed_text(read_call, "the deadline passed") == (
        "Not executed: the deadline passed. The call was not run."
    )
    cut = ToolCallBlock(id="t", name="look", invalid_arguments="{")
    assert not_executed_text(cut, "x") == TRUNCATED_ARGS_TEXT.format(name="look")
    assert skipped_text(call("w", id="w1")).startswith(
        "Not executed because an earlier call ('w', id 'w1') failed"
    )
    result = error_result(read_call, "boom")
    assert (result.tool_call_id, result.name, result.is_error, result.text) == (
        "r",
        "look",
        True,
        "boom",
    )

    @tool
    async def look() -> str:
        return ""

    @tool(side_effect="write")
    async def write() -> str:
        return ""

    ts = Toolset([look, write])
    calls = [
        call("look", id="a"),
        call("write", id="b"),
        call("look", id="c"),
        call("write", id="d"),
        call("nope", id="e"),
    ]
    assert stop_on_failure_blocker(calls, 3, {"a": "ok", "b": "ok"}, ts) is None
    assert stop_on_failure_blocker(calls, 3, {"b": ToolOutcome.TOOL_ERROR}, ts) is calls[1]
    assert stop_on_failure_blocker(calls, 2, {"b": "denied"}, ts) is None  # reads never blocked
    assert stop_on_failure_blocker(calls, 3, {"a": "tool_error"}, ts) is None  # read failure
    assert stop_on_failure_blocker(calls, 4, {"d": "timeout"}, ts) is calls[3]  # unknown tool
    assert ToolOutcome("lost") is ToolOutcome.LOST
    assert ToolOutcome("not_executed") is ToolOutcome.NOT_EXECUTED


def test_repeatable_flag() -> None:
    @tool(repeatable=True)
    async def job_status(job_id: str) -> str:
        return "running"

    @tool
    async def search(q: str) -> str:
        return ""

    assert job_status.policy.repeatable
    assert not search.policy.repeatable
    ts = Toolset([job_status, search])
    assert ts.is_repeatable("job_status")
    assert not ts.is_repeatable("search")
    assert not ts.is_repeatable("unknown")
    with pytest.raises(ValueError, match="repeatable"):
        search.with_policy(repeatable=True)
    assert search.with_policy(repeatable=True, allow_loosen=True).policy.repeatable


async def test_set_items_are_stable_and_non_finite_items_rejected() -> None:
    @tool
    async def tags() -> ToolOutput:
        return ToolOutput("ok", items=[{"t": {"zeta", "alpha", "mid"}}, frozenset({3, 1, 2})])

    @tool(side_effect="write")
    async def nan_item() -> ToolOutput:
        return ToolOutput("ok", items=[{"score": float("nan")}])

    batch = await ToolExecutor(Toolset([tags, nan_item])).execute([call("tags"), call("nan_item")])
    assert batch.records[0].items == ({"t": ["alpha", "mid", "zeta"]}, [1, 2, 3])
    assert batch.records[1].outcome is ToolOutcome.INTERNAL_ERROR
    assert batch.records[1].error_detail is not None
    assert "non-finite" in batch.records[1].error_detail


async def test_stop_on_failure_serialises_concurrent_side_effect_calls() -> None:
    ran: list[int] = []

    @tool(side_effect="spend", concurrent=True)
    async def render(i: int) -> str:
        for _ in range(i):
            await asyncio.sleep(0)
        ran.append(i)
        if i == 0:
            raise ToolError("quota")
        return "ok"

    calls = [call("render", {"i": i}, id=f"r{i}") for i in range(3)]
    batch = await ToolExecutor(Toolset([render]), stop_on_failure=True).execute(calls)
    assert ran == [0]
    assert [r.outcome for r in batch.records] == [
        ToolOutcome.TOOL_ERROR,
        ToolOutcome.SKIPPED,
        ToolOutcome.SKIPPED,
    ]
    # Without stop_on_failure they run concurrently and all of them run.
    ran.clear()
    await ToolExecutor(Toolset([render])).execute(calls)
    assert sorted(ran) == [0, 1, 2]


# ----------------------------------------------------------------------- follow-ups


class BaseSignal(BaseException):
    """A control-flow type deriving from BaseException (not Exception)."""


class OtherBase(BaseException):
    pass


@pytest.mark.parametrize("concurrent", [True, False])
async def test_base_exception_passthrough_propagates_as_itself(concurrent: bool) -> None:
    done: list[str] = []
    signal = BaseSignal("pause")

    @tool
    async def slow() -> str:
        for _ in range(5):
            await asyncio.sleep(0)
        done.append("slow")
        return ""

    @tool
    async def signals() -> str:
        raise signal

    executor = ToolExecutor(Toolset([slow, signals]), passthrough=(BaseSignal,))
    calls = [call("signals"), call("slow")] if concurrent else [call("signals")]
    with pytest.raises(BaseSignal) as info:
        await executor.execute(calls)
    assert info.value is signal  # itself, not a BaseExceptionGroup
    if concurrent:
        assert done == ["slow"]  # the sibling finished first


async def test_other_base_exception_in_a_group_is_an_internal_error() -> None:
    @tool
    async def odd() -> str:
        raise OtherBase("x")

    @tool
    async def fine() -> str:
        return "ok"

    batch = await ToolExecutor(Toolset([odd, fine])).execute([call("odd"), call("fine")])
    assert batch.records[0].outcome is ToolOutcome.INTERNAL_ERROR
    assert batch.records[0].error_type == "OtherBase"
    assert batch.records[1].ok


_EXIT_SCRIPT = """
import asyncio, sys
from kit.llm.types import ToolCallBlock
from kit.tools import ToolExecutor, Toolset, tool

@tool
async def boom() -> str:
    await asyncio.sleep(0)
    raise {"exit": SystemExit(3), "kbd": KeyboardInterrupt()}[sys.argv[1]]

@tool
async def sib() -> str:
    await asyncio.sleep(0.01)
    return "ok"

async def main():
    calls = [ToolCallBlock(id="a", name="boom"), ToolCallBlock(id="b", name="sib")]
    await ToolExecutor(Toolset([boom, sib])).execute(calls)
    print("RETURNED")

try:
    asyncio.run(main())
except BaseException as e:
    print("RAISED", type(e).__name__)
"""


@pytest.mark.parametrize(("kind", "name"), [("exit", "SystemExit"), ("kbd", "KeyboardInterrupt")])
def test_system_exit_and_keyboard_interrupt_in_a_group_are_not_swallowed(
    kind: str, name: str
) -> None:
    root = Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        [sys.executable, "-c", _EXIT_SCRIPT, kind],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert proc.stdout.strip() == f"RAISED {name}"


async def test_per_batch_start_hook_runs_after_the_executor_hook() -> None:
    events: list[str] = []

    @tool
    async def look(q: str) -> str:
        return q

    def executor_hook(start: ToolCallStart) -> None:
        events.append(f"executor {start.call_id}")

    async def batch_hook(start: ToolCallStart) -> None:
        events.append(f"batch {start.call_id}")

    executor = ToolExecutor(Toolset([look]), on_call_start=executor_hook)
    await executor.execute([call("look", {"q": "a"}, id="x")], on_call_start=batch_hook)
    assert events == ["executor x", "batch x"]
    events.clear()
    await executor.execute([call("look", {"q": "b"}, id="y")])  # this batch: executor hook only
    assert events == ["executor y"]


async def test_per_batch_hooks_on_a_shared_executor_do_not_mix() -> None:
    @tool
    async def look(q: str) -> str:
        for _ in range(3):
            await asyncio.sleep(0)
        return q

    executor = ToolExecutor(Toolset([look]))
    seen: dict[str, list[str]] = {"a": [], "b": []}

    async def run(name: str) -> None:
        await executor.execute(
            [call("look", {"q": f"{name}{i}"}, id=f"{name}{i}") for i in range(3)],
            on_call_start=lambda s: seen[name].append(s.call_id),
        )

    await asyncio.gather(run("a"), run("b"))
    assert seen == {"a": ["a0", "a1", "a2"], "b": ["b0", "b1", "b2"]}


@pytest.mark.parametrize("which", ["executor", "batch"])
async def test_raising_start_hook_prevents_the_start(which: str) -> None:
    ran: list[str] = []
    calls_seen: list[str] = []

    @tool(side_effect="write")
    async def write() -> str:
        ran.append("write")
        return ""

    class MarkerFailed(Exception):
        pass

    def executor_hook(start: ToolCallStart) -> None:
        calls_seen.append("executor")
        if which == "executor":
            raise MarkerFailed

    def batch_hook(start: ToolCallStart) -> None:
        calls_seen.append("batch")
        if which == "batch":
            raise MarkerFailed

    executor = ToolExecutor(Toolset([write]), on_call_start=executor_hook, max_concurrency=1)
    with pytest.raises(MarkerFailed):
        await executor.execute([call("write")], on_call_start=batch_hook)
    assert ran == []
    # The executor's hook failing means the batch's is never called.
    assert calls_seen == (["executor"] if which == "executor" else ["executor", "batch"])
    # The slot was released (max_concurrency=1).
    executor.on_call_start = None
    async with asyncio.timeout(2):
        batch = await executor.execute([call("write")])
    assert batch.records[0].ok
