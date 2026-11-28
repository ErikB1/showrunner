"""Human in the loop and durability, with a real checkpointer: approval pauses, tools that
pause, re-delivered pauses, and simulated process kills (a fresh Agent + graph resuming
from the same checkpointer) at every node boundary and in the middle of a tool batch."""

from __future__ import annotations

import asyncio
import random
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from kit.agents import Agent, AgentApp, StopReason
from kit.llm.types import Request
from kit.runtime import ApprovalRequested, MemoryEventSink, RepairApplied, ToolCallFinished
from kit.testing import ScriptedModel, expect, reply, tool_call
from kit.tools import ApprovalDecision, ToolExecutor, Toolset, tool
from tests.unit.agents.helpers import RAN, assert_valid, lookup, publish, save_note, sink


def build(
    model: ScriptedModel,
    saver: InMemorySaver,
    *,
    tools: Toolset | None = None,
    executor: ToolExecutor | None = None,
    events: MemoryEventSink | None = None,
    **compile_kw: Any,
) -> AgentApp:
    """A fresh agent + compiled graph: what a restarted process would build."""
    agent = Agent(
        name="durable",
        model=model,
        system="s",
        tools=None if executor is not None else (tools or Toolset([lookup, save_note, publish])),
        executor=executor,
        sinks=[events] if events is not None else [],
    )
    return agent.compile(saver, **compile_kw)


# --------------------------------------------------------------------------- approval


async def test_approval_pause_then_approve_runs_the_call_exactly_once() -> None:
    saver = InMemorySaver()
    events = sink()
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("save_note", {"text": "draft"}, id="n"),
                    tool_call("publish", {"title": "Launch"}, id="p"),
                ]
            ),
            expect(
                lambda r: "published Launch" in r.messages[-1].tool_results[1].text,
                reply("Published."),
            ),
        ]
    )
    app = build(model, saver, events=events)
    paused = await app.run("ship it")
    assert paused.interrupted
    assert paused.stop is None
    assert [r.tool for r in paused.approval_requests] == ["publish"]
    assert RAN == {}  # nothing ran before the pause, not even the unapproved note
    # Restart the process before answering: a brand-new agent object resumes the thread.
    app2 = build(model, saver, events=events)
    result = await app2.resume(paused.thread_id, paused.approve_all("ok"))
    assert result.completed
    assert RAN == {"save_note": 1, "publish": 1}
    assert_valid(result)
    finished = {e.call_id: e for e in events.of_type(ToolCallFinished)}
    assert finished["p"].approved is True
    assert finished["p"].outcome == "ok"
    assert len(events.of_type(ApprovalRequested)) == 1


async def test_approval_denied_is_reported_to_the_model() -> None:
    saver = InMemorySaver()
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("publish", {"title": "X"}, id="p")]),
            expect(
                lambda r: "did not approve" in r.messages[-1].tool_results[0].text,
                reply("Understood, not publishing."),
            ),
        ]
    )
    app = build(model, saver)
    paused = await app.run("publish X")
    result = await app.resume(paused.thread_id, paused.deny_all("not today"))
    assert result.completed
    assert RAN["publish"] == 0


async def test_bare_or_unbound_approvals_are_rejected_and_echoed_requests_accepted() -> None:
    from pydantic import ValidationError

    saver = InMemorySaver()
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("publish", {"title": "A"}, id="p")]), reply("ok")]
    )
    app = build(model, saver)
    paused = await app.run("publish A")
    # A bare True, or an approval without the request's key, would only be denied as
    # unbound: rejected with a clear error instead, and not recorded.
    with pytest.raises(ValidationError, match="bare boolean"):
        await app.resume(paused.thread_id, {"p": True})
    with pytest.raises(ValidationError, match="idempotency_key"):
        await app.resume(paused.thread_id, {"p": {"approved": True}})
    assert RAN["publish"] == 0
    # A UI echoing the request with approved=true added is accepted (bound by its key).
    req = paused.interrupts[0]["requests"][0]
    result = await app.resume(paused.thread_id, {"p": {**req, "approved": True}})
    assert result.completed
    assert RAN["publish"] == 1


async def test_unbound_approvals_when_the_executor_allows_them() -> None:
    tools = Toolset([publish, lookup])
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("publish", {"title": "A"}, id="p")]), reply("ok")]
    )
    agent = Agent(name="a", model=model, executor=ToolExecutor(tools, allow_unbound_approvals=True))
    app = agent.compile()
    paused = await app.run("go")
    result = await app.resume(paused.thread_id, {"p": {"approved": True}})
    assert result.completed
    assert RAN["publish"] == 1


async def test_rerunning_a_paused_thread_without_an_answer_asks_again_identically() -> None:
    saver = InMemorySaver()
    events = sink()
    model = ScriptedModel([reply(tool_calls=[tool_call("publish", {"title": "A"})]), reply("ok")])
    app = build(model, saver, events=events)
    paused = await app.run("go")
    again = await app.resume(paused.thread_id)  # no value: the pause is raised again
    assert again.interrupted
    asked = events.of_type(ApprovalRequested)
    assert len(asked) == 2  # same seq, same content (only the timestamp differs)
    assert asked[0].model_dump(exclude={"at"}) == asked[1].model_dump(exclude={"at"})
    result = await app.resume(paused.thread_id, again.approve_all())
    assert result.completed
    assert RAN["publish"] == 1


async def test_invalid_approval_answer_fails_without_running_anything() -> None:
    from pydantic import ValidationError

    saver = InMemorySaver()
    model = ScriptedModel([reply(tool_calls=[tool_call("publish", {"title": "A"})]), reply("ok")])
    app = build(model, saver)
    paused = await app.run("go")
    with pytest.raises(ValidationError):
        await app.resume(paused.thread_id, {"call_1": "yes please"})
    assert RAN["publish"] == 0
    state = await app.result(paused.thread_id)
    assert state.interrupted  # still paused: it can be answered again
    result = await app.resume(paused.thread_id, state.approve_all())
    assert result.completed
    assert RAN["publish"] == 1


# --------------------------------------------------------------------------- tools that pause


@tool(interrupts=True)
async def ask_user(question: str) -> str:
    """Ask the user a question."""
    for _ in range(random.randint(0, 5)):  # varying latency before the pause, no real time
        await asyncio.sleep(0)
    RAN[f"ask:{question}"] += 1
    answer = interrupt({"question": question})
    return f"user says: {answer}"


async def test_tool_pause_mid_batch_keeps_finished_calls_and_never_reruns_them() -> None:
    saver = InMemorySaver()
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("save_note", {"text": "before"}, id="n"),
                    tool_call("ask_user", {"question": "Tone?"}, id="a"),
                    tool_call("publish", {"title": "T"}, id="p"),
                ]
            ),
            reply("done"),
        ]
    )
    app = build(model, saver, tools=Toolset([save_note, ask_user, publish, lookup]))
    first = await app.run("go")
    assert first.approval_requests  # the publish approval comes first, before anything ran
    assert RAN == {}
    paused = await app.resume(first.thread_id, first.approve_all())
    assert paused.interrupts == [{"question": "Tone?"}]
    assert RAN["save_note"] == 1
    # Kill the process while waiting for the answer.
    app2 = build(model, saver, tools=Toolset([save_note, ask_user, publish, lookup]))
    result = await app2.resume(paused.thread_id, "playful")
    assert result.completed
    tool_msg = result.transcript[2]
    assert [r.text for r in tool_msg.tool_results] == [
        "saved 'before'",
        "user says: playful",
        "published T",
    ]
    assert RAN["save_note"] == 1
    assert RAN["publish"] == 1  # approval was not asked twice
    for req in model.requests:  # real loop layout: no request with unanswered calls
        Request(messages=req.messages).validate_conversation()


@pytest.mark.parametrize("seed", range(8))
async def test_two_pausing_tools_in_one_turn_get_their_own_answers(seed: int) -> None:
    random.seed(seed)
    saver = InMemorySaver()
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("ask_user", {"question": "TONE"}, id="t"),
                    tool_call("ask_user", {"question": "LENGTH"}, id="l"),
                ]
            ),
            reply("thanks"),
        ]
    )
    events = sink()
    app = build(model, saver, tools=Toolset([ask_user, lookup]), events=events)
    r = await app.run("interview me")
    while r.interrupted:
        question = r.interrupts[0]["question"]
        r = await app.resume(r.thread_id, f"answer-for-{question}")
    assert r.completed
    # Exactly once across the pauses and resumes: every key is delivered once, and each
    # call has one ToolCallStarted, before its ToolCallFinished.
    keys = [e.key for e in events.events]
    assert len(keys) == len(set(keys))
    order = [(e.type, getattr(e, "call_id", None)) for e in events.events]
    for cid in ("t", "l"):
        assert order.count(("tool_call_started", cid)) == 1
        assert order.count(("tool_call_finished", cid)) == 1
        assert order.index(("tool_call_started", cid)) < order.index(("tool_call_finished", cid))
    texts = [x.text for x in r.transcript[2].tool_results]
    assert texts == ["user says: answer-for-TONE", "user says: answer-for-LENGTH"]


# --------------------------------------------------------------------------- process kills


@pytest.mark.parametrize(
    ("where", "node"),
    [
        ("after", "begin"),
        ("after", "model"),
        ("before", "tools"),
        ("after", "tools"),
        ("before", "finalize"),
    ],
)
async def test_kill_at_each_node_boundary_then_resume_in_a_new_process(
    where: str, node: str
) -> None:
    saver = InMemorySaver()
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("save_note", {"text": "x"}),
                    tool_call("lookup", {"query": "q"}),
                ]
            ),
            reply("done"),
        ]
    )
    kw: dict[str, Any] = (
        {"interrupt_after": [node]} if where == "after" else {"interrupt_before": [node]}
    )
    app1 = build(model, saver, **kw)
    stopped = await app1.run("go", thread_id="t")
    assert stopped.stop is None or node == "finalize"
    app2 = build(model, saver)
    result = await app2.resume("t")
    while not result.completed:  # a node visited twice may stop again in app1-style apps
        result = await app2.resume("t")
    assert result.text == "done"
    assert_valid(result)
    # "after tools" stops after the first tools step: the in-flight marker commit. The
    # new process cannot know whether the call ran, so it is answered "lost", never re-run.
    assert RAN["save_note"] <= 1
    assert model.calls == 2


class Kill(BaseException):
    """Simulates the process dying (not caught by the executor)."""


async def test_kill_during_a_side_effecting_call_is_never_rerun() -> None:
    saver = InMemorySaver()
    events = sink()

    @tool(side_effect="spend")
    async def render(prompt: str) -> str:
        """Paid render: the money is spent, then the process dies."""
        RAN["render"] += 1
        raise Kill

    tools = Toolset([render, lookup])
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("lookup", {"query": "ref"}),
                    tool_call("render", {"prompt": "p"}),
                ]
            ),
            expect(
                lambda r: "may or may not have executed" in r.messages[-1].tool_results[1].text,
                reply("I'll check before rendering again."),
            ),
        ]
    )
    app1 = build(model, saver, executor=ToolExecutor(tools, passthrough=(Kill,)), events=events)
    with pytest.raises(Kill):
        await app1.run("render it", thread_id="t")
    assert RAN["render"] == 1
    app2 = build(model, saver, executor=ToolExecutor(tools, passthrough=(Kill,)), events=events)
    result = await app2.resume("t")
    assert result.completed
    assert RAN["render"] == 1  # at most once
    assert RAN["lookup"] == 1  # the read finished in its own segment before the render
    lost = [e for e in events.of_type(ToolCallFinished) if e.outcome == "lost"]
    assert [e.tool for e in lost] == ["render"]
    assert events.of_type(RepairApplied)
    assert_valid(result)


async def test_new_run_after_a_kill_mid_tools_closes_the_dangling_calls() -> None:
    saver = InMemorySaver()

    @tool(side_effect="write")
    async def explode(x: str) -> str:
        """Dies mid-call."""
        RAN["explode"] += 1
        raise Kill

    tools = Toolset([explode, save_note])
    model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("save_note", {"text": "a"}), tool_call("explode", {"x": "1"})]
            ),
            reply("fresh"),
        ]
    )
    app1 = build(model, saver, executor=ToolExecutor(tools, passthrough=(Kill,)))
    with pytest.raises(Kill):
        await app1.run("go", thread_id="t")
    app2 = build(model, saver, executor=ToolExecutor(tools, passthrough=(Kill,)))
    result = await app2.run("forget that, new question", thread_id="t")
    assert result.completed
    closed = result.transcript[2].tool_results
    assert closed[0].text == "saved 'a'"  # the real result is kept
    assert "may or may not have executed" in closed[1].text
    assert RAN["explode"] == 1
    assert RAN["save_note"] == 1
    assert_valid(result)


async def test_cancel_mid_side_effect_then_resume_in_the_same_process_does_not_rerun() -> None:
    saver = InMemorySaver()
    gate = asyncio.Event()
    spent = asyncio.Event()

    @tool(side_effect="spend")
    async def slow_spend(x: str) -> str:
        """Spends, then hangs."""
        RAN["slow_spend"] += 1
        spent.set()
        await gate.wait()
        return "never"

    model = ScriptedModel([reply(tool_calls=[tool_call("slow_spend", {"x": "1"})]), reply("ok")])
    app = build(model, saver, tools=Toolset([slow_spend, lookup]))
    task = asyncio.create_task(app.run("go", thread_id="t"))
    await spent.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = await app.resume("t")
    assert result.completed
    assert RAN["slow_spend"] == 1
    assert "may or may not have executed" in result.transcript[2].tool_results[0].text


async def test_executor_approver_callback_decides_without_pausing() -> None:
    asked: list[str] = []

    async def approver(reqs: list[Any]) -> dict[str, ApprovalDecision]:
        asked.extend(r.call_id for r in reqs)
        return {r.call_id: r.approve() for r in reqs}

    tools = Toolset([publish, lookup])
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("publish", {"title": "A"}, id="p")]), reply("ok")]
    )
    agent = Agent(name="a", model=model, executor=ToolExecutor(tools, approver=approver))
    r = await agent.run("go")
    assert r.completed
    assert not r.interrupted
    assert asked == ["p"]
    assert RAN["publish"] == 1
    assert r.stop_reason is StopReason.COMPLETED


async def test_stop_on_failure_spans_segments() -> None:
    @tool(side_effect="write")
    async def fail_write(x: str) -> str:
        """Always fails."""
        from kit.tools import ToolError

        raise ToolError("disk full")

    tools = Toolset([fail_write, save_note, lookup])
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("fail_write", {"x": "1"}),
                    tool_call("lookup", {"query": "still runs"}),
                    tool_call("save_note", {"text": "skipped"}),
                ]
            ),
            reply("ok"),
        ]
    )
    agent = Agent(name="a", model=model, executor=ToolExecutor(tools, stop_on_failure=True))
    r = await agent.run("go")
    assert r.completed
    texts = [x.text for x in r.transcript[2].tool_results]
    assert texts[0] == "disk full"
    assert texts[1] == "result for still runs"
    assert texts[2].startswith("Not executed because an earlier call")
    assert RAN["save_note"] == 0
    assert RAN["lookup"] == 1
