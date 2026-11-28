"""``kit.tools.step``: the tool-batch protocol on its own, inside a real model ⇄ tools
``StateGraph`` (wired with ``add_tool_step_node``) and with direct ``ToolStep`` calls."""

from __future__ import annotations

import asyncio
import operator
import random
from collections import Counter
from typing import Annotated, Any, NotRequired, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphInterrupt, ParentCommand
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from kit.llm.types import Message, Request, ToolCallBlock
from kit.testing import ScriptedModel, expect, reply, tool_call
from kit.tools import (
    APPROVAL_INTERRUPT_TYPE,
    ApprovalRequest,
    SideEffect,
    StepObserver,
    StepRuntime,
    ToolExecutor,
    ToolOutcome,
    Toolset,
    ToolStep,
    ToolStepState,
    add_tool_step_node,
    run_tool_step,
    tool,
)

RAN: Counter[str] = Counter()


@pytest.fixture(autouse=True)
def _reset() -> None:
    RAN.clear()


class Kill(BaseException):
    """Simulated process death (passed through the executor)."""


class LoopState(TypedDict):
    messages: Annotated[list[dict[str, Any]], operator.add]
    tool_step: NotRequired[dict[str, Any] | None]


def build_loop(model: ScriptedModel, executor: ToolExecutor, runtime: StepRuntime) -> Any:
    """model → (calls?) → tools ⟲ (while a step state is stored) → model."""

    async def model_node(state: LoopState) -> dict[str, Any]:
        history = [Message.model_validate(m) for m in state["messages"]]
        # ScriptedModel validates like a provider: unanswered calls raise BadRequestError.
        response = await model.complete(Request(messages=history, tools=executor.toolset.specs()))
        return {"messages": [response.message.model_dump(mode="json")]}

    def after_model(state: LoopState) -> str:
        return "tools" if Message.model_validate(state["messages"][-1]).tool_calls else END

    async def tools_node(state: LoopState) -> dict[str, Any]:
        last = Message.model_validate(state["messages"][-1])
        result = await run_tool_step(
            executor,
            last,
            state.get("tool_step"),
            runtime=runtime,
            batch_id=str(len(state["messages"])),
        )
        if result.paused:
            assert result.state is not None
            return {"tool_step": result.state.model_dump(mode="json")}
        assert result.batch is not None
        assert result.batch.message is not None
        return {"messages": [result.batch.message.model_dump(mode="json")], "tool_step": None}

    builder = StateGraph(LoopState)
    builder.add_node("model", model_node)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", after_model, ["tools", END])
    add_tool_step_node(builder, "tools", tools_node, state_key="tool_step", then="model")
    return builder


def start(text: str = "go") -> dict[str, Any]:
    return {"messages": [Message.user(text).model_dump(mode="json")]}


def results(out: dict[str, Any]) -> list[tuple[str, bool, str]]:
    msg = Message.model_validate(out["messages"][2])
    return [(r.tool_call_id, r.is_error, r.text) for r in msg.tool_results]


@tool(side_effect="write")
async def note(text: str) -> str:
    """Write a note."""
    RAN[f"note {text}"] += 1
    return "noted"


@tool(interrupts=True)
async def ask_user(question: str) -> str:
    """Ask the human (the body re-runs from the top on resume)."""
    for _ in range(random.randint(0, 5)):  # varying latency, no real time
        await asyncio.sleep(0)
    answer = interrupt({"question": question})
    RAN[f"answer {question}"] += 1
    return f"{question} -> {answer}"


@tool(side_effect="irreversible")
async def publish(video: str) -> str:
    """Publish (needs approval)."""
    RAN[f"publish {video}"] += 1
    return "published"


@tool
async def look(q: str) -> str:
    """Read."""
    RAN[f"look {q}"] += 1
    return f"seen {q}"


# --------------------------------------------------------------------------- in a graph


async def test_approval_and_tool_interrupt_run_everything_once() -> None:
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("note", {"text": "x"}, id="n"),
                    tool_call("ask_user", {"question": "Tone?"}, id="q"),
                    tool_call("publish", {"video": "v1"}, id="p"),
                ]
            ),
            expect(lambda r: r.validate_conversation(), reply("All done.")),
        ]
    )
    graph = build_loop(model, ToolExecutor(Toolset([note, ask_user, publish])), StepRuntime())
    app = graph.compile(checkpointer=InMemorySaver())
    config: Any = {"configurable": {"thread_id": "loop"}}
    out = await app.ainvoke(start(), config, durability="sync")
    approvals = questions = 0
    while "__interrupt__" in out:
        value = out["__interrupt__"][0].value
        if value.get("type") == APPROVAL_INTERRUPT_TYPE:
            approvals += 1
            assert not RAN  # nothing runs before the approval
            resume: Any = {r["call_id"]: {**r, "approved": True} for r in value["requests"]}
        else:
            questions += 1
            resume = "noir"
        out = await app.ainvoke(Command(resume=resume), config, durability="sync")
    assert (approvals, questions) == (1, 1)
    assert RAN == {"note x": 1, "answer Tone?": 1, "publish v1": 1}
    assert results(out) == [
        ("n", False, "noted"),
        ("q", False, "Tone? -> noir"),
        ("p", False, "published"),
    ]
    assert out.get("tool_step") is None
    model.assert_exhausted()


async def test_malformed_approval_answer_is_rejected_and_the_thread_stays_answerable() -> None:
    """Review F2: validated inside interrupt(), so a bad answer is never recorded."""
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("publish", {"video": "v"}, id="p")]), reply("ok")]
    )
    app = build_loop(model, ToolExecutor(Toolset([publish])), StepRuntime()).compile(
        checkpointer=InMemorySaver()
    )
    config: Any = {"configurable": {"thread_id": "f2"}}
    out = await app.ainvoke(start(), config, durability="sync")
    request = out["__interrupt__"][0].value["requests"][0]
    for bad in (
        {"p": "yes please"},
        {"p": True},
        {"p": {"approved": "yes"}},
        {"p": {"approved": True}},
    ):
        with pytest.raises(ValidationError):
            await app.ainvoke(Command(resume=bad), config, durability="sync")
    out = await app.ainvoke(
        Command(resume={"p": {**request, "approved": True}}), config, durability="sync"
    )
    assert RAN["publish v"] == 1
    assert results(out) == [("p", False, "published")]


async def test_denial_is_persisted_and_reported() -> None:
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("publish", {"video": "v1"}, id="p"),
                    tool_call("ask_user", {"question": "Why?"}, id="q"),
                ]
            ),
            reply("Understood."),
        ]
    )
    app = build_loop(model, ToolExecutor(Toolset([ask_user, publish])), StepRuntime()).compile(
        checkpointer=InMemorySaver()
    )
    config: Any = {"configurable": {"thread_id": "deny"}}
    out = await app.ainvoke(start(), config, durability="sync")
    asked = 0
    while "__interrupt__" in out:
        value = out["__interrupt__"][0].value
        if value.get("type") == APPROVAL_INTERRUPT_TYPE:
            asked += 1
            resume: Any = {"p": {"approved": False, "reason": "not yet"}}
        else:
            resume = "because"
        out = await app.ainvoke(Command(resume=resume), config, durability="sync")
    assert asked == 1
    assert RAN["publish v1"] == 0
    (p, q) = results(out)
    assert p[1] is True
    assert "Reason: not yet" in p[2]
    assert q == ("q", False, "Why? -> because")


@pytest.mark.parametrize("seed", range(10))
async def test_two_interrupting_tools_get_their_own_answers(seed: int) -> None:
    random.seed(seed)
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("ask_user", {"question": "TONE"}, id="a"),
                    tool_call("ask_user", {"question": "LENGTH"}, id="b"),
                ]
            ),
            reply("ok"),
        ]
    )
    app = build_loop(model, ToolExecutor(Toolset([ask_user])), StepRuntime()).compile(
        checkpointer=InMemorySaver()
    )
    config: Any = {"configurable": {"thread_id": f"t{seed}"}}
    out = await app.ainvoke(start(), config, durability="sync")
    while "__interrupt__" in out:
        question = out["__interrupt__"][0].value["question"]
        out = await app.ainvoke(Command(resume=f"answer-for-{question}"), config, durability="sync")
    assert [t for _, _, t in results(out)] == [
        "TONE -> answer-for-TONE",
        "LENGTH -> answer-for-LENGTH",
    ]


async def test_kill_during_a_side_effect_then_restart_never_reruns_it() -> None:
    """At most once: the marker was stored before the call; the restarted process does
    not own its token, so the call is answered LOST."""

    @tool(side_effect="spend")
    async def render(prompt: str) -> str:
        """Spends, then the process dies."""
        RAN["render"] += 1
        raise Kill

    model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("look", {"q": "ref"}), tool_call("render", {"prompt": "p"})]
            ),
            expect(
                lambda r: "may or may not have executed" in r.messages[-1].tool_results[1].text,
                reply("checking first"),
            ),
        ]
    )
    tools = Toolset([render, look])
    saver = InMemorySaver()
    config: Any = {"configurable": {"thread_id": "kill"}}
    app1 = build_loop(model, ToolExecutor(tools, passthrough=(Kill,)), StepRuntime()).compile(
        checkpointer=saver
    )
    with pytest.raises(Kill):
        await app1.ainvoke(start(), config, durability="sync")
    app2 = build_loop(model, ToolExecutor(tools, passthrough=(Kill,)), StepRuntime()).compile(
        checkpointer=saver
    )  # a new process: a fresh runtime
    out = await app2.ainvoke(None, config, durability="sync")
    assert RAN == {"look ref": 1, "render": 1}
    assert [e for _, e, _ in results(out)] == [False, True]


async def test_callback_approver_is_asked_once_for_the_whole_batch_before_anything_runs() -> None:
    """Review major 1 at the helper level."""
    log: list[str] = []

    @tool(side_effect="spend")
    async def spend(item: str) -> str:
        """Paid."""
        log.append(f"spend {item}")
        return "spent"

    async def approver(requests: list[ApprovalRequest]) -> dict[str, Any]:
        log.append(f"asked {[r.call_id for r in requests]}")
        return {r.call_id: True for r in requests}

    executor = ToolExecutor(Toolset([spend, publish]), approver=approver)
    calls = [
        ToolCallBlock(id="s", name="spend", arguments={"item": "a"}),
        ToolCallBlock(id="p1", name="publish", arguments={"video": "1"}),
        ToolCallBlock(id="p2", name="publish", arguments={"video": "2"}),
    ]
    state: Any = None
    runtime = StepRuntime()
    while True:
        result = await run_tool_step(executor, calls, state, runtime=runtime, batch_id="b1")
        if not result.paused:
            break
        assert result.state is not None
        state = result.state.model_dump(mode="json")
    assert log == ["asked ['p1', 'p2']", "spend a"]
    assert RAN["publish 1"] == RAN["publish 2"] == 1


# --------------------------------------------------------------------------- direct calls


async def drive(step_factory: Any, *, max_steps: int = 20) -> Any:
    state: Any = None
    for _ in range(max_steps):
        result = await step_factory(state).advance()
        if not result.paused:
            return result.batch
        state = result.state.model_dump(mode="json")
    raise AssertionError("did not finish")


async def test_parent_command_propagates_without_rerunning_finished_calls() -> None:
    """Review F4: a handoff is not a pause."""

    @tool
    async def handoff(to: str) -> str:
        """Hand off to another agent."""
        RAN["handoff"] += 1
        raise ParentCommand(Command(graph=Command.PARENT, goto=to))

    executor = ToolExecutor(Toolset([look, handoff, note]))
    calls = [
        ToolCallBlock(id="l", name="look", arguments={"q": "a"}),
        ToolCallBlock(id="h", name="handoff", arguments={"to": "other"}),
    ]
    with pytest.raises(ParentCommand):
        await ToolStep(executor, calls, runtime=StepRuntime(), batch_id="b1").advance()
    assert RAN == {"look a": 1, "handoff": 1}  # not persisted-and-re-entered


async def test_a_pause_with_nothing_new_propagates_and_with_progress_persists() -> None:
    signal = GraphInterrupt(())

    @tool(interrupts=True)
    async def ask() -> str:
        """Pauses."""
        raise signal

    executor = ToolExecutor(Toolset([look, ask]))
    calls = [
        ToolCallBlock(id="l", name="look", arguments={"q": "a"}),
        ToolCallBlock(id="q", name="ask", arguments={}),
    ]
    runtime = StepRuntime()
    first = await ToolStep(executor, calls, runtime=runtime, batch_id="b1").advance()
    assert first.paused  # the read segment finished: persist it
    assert first.state is not None
    saved = first.state.model_dump(mode="json")
    assert ToolStepState.model_validate(saved) == first.state
    # `ask` starts for the first time and pauses: its start is new, so it is persisted.
    second = await ToolStep(executor, calls, saved, runtime=runtime, batch_id="b1").advance()
    assert second.paused
    assert second.state is not None
    assert second.state.started_calls == ["l", "q"]
    # Re-entry: nothing new happens any more, so the pause goes through.
    with pytest.raises(GraphInterrupt) as info:
        await ToolStep(executor, calls, second.state, runtime=runtime, batch_id="b1").advance()
    assert info.value is signal
    assert RAN == {"look a": 1}


async def test_two_runners_claim_the_token_only_once() -> None:
    """Review major 2: the token is claimed per attempt."""
    gate = asyncio.Event()

    entered = asyncio.Event()

    @tool(side_effect="spend")
    async def slow_spend(x: str) -> str:
        """Spends."""
        RAN["spend"] += 1
        entered.set()
        await gate.wait()
        return "ok"

    executor = ToolExecutor(Toolset([slow_spend]))
    calls = [ToolCallBlock(id="s", name="slow_spend", arguments={"x": "1"})]
    runtime = StepRuntime()
    marked = await ToolStep(executor, calls, runtime=runtime, batch_id="b1").advance()
    assert marked.state is not None
    saved = marked.state.model_dump(mode="json")
    first = asyncio.create_task(
        ToolStep(executor, calls, saved, runtime=runtime, batch_id="b1").advance()
    )
    await entered.wait()
    # (A safety net: a regression would make the second runner wait on the gate.)
    second = await asyncio.wait_for(
        ToolStep(executor, calls, saved, runtime=runtime, batch_id="b1").advance(), timeout=5
    )
    gate.set()
    done = await first
    assert RAN["spend"] == 1
    assert done.batch is not None
    assert done.batch.records[0].outcome is ToolOutcome.OK
    assert second.batch is not None  # the second runner did not run it again
    assert second.batch.records[0].outcome is ToolOutcome.LOST


async def test_deadline_keeps_partial_progress_and_stop_answers_honestly() -> None:
    gate = asyncio.Event()

    looked = asyncio.Event()

    @tool
    async def slow_look(q: str) -> str:
        """A read that hangs."""
        looked.set()
        await gate.wait()
        return q

    class Deadline(Exception):
        pass

    executor = ToolExecutor(Toolset([look, slow_look, note]))
    calls = [
        ToolCallBlock(id="a", name="look", arguments={"q": "fast"}),
        ToolCallBlock(id="b", name="slow_look", arguments={"q": "slow"}),
        ToolCallBlock(id="c", name="note", arguments={"text": "later"}),
    ]
    finished: list[str] = []

    async def run(work: Any) -> Any:
        task = asyncio.ensure_future(work)
        await looked.wait()
        for _ in range(5):  # let the fast read finish
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        raise Deadline

    step = ToolStep(
        executor,
        calls,
        batch_id="b1",
        runtime=StepRuntime(),
        observer=StepObserver(finished=lambda r: finished.append(f"{r.call_id}:{r.outcome}")),
    )
    with pytest.raises(Deadline):
        await step.advance(run=run)
    batch = step.stop("the time budget ran out", maybe_running=step.running)
    outcomes = [r.outcome for r in batch.records]
    assert outcomes == [ToolOutcome.OK, ToolOutcome.LOST, ToolOutcome.NOT_EXECUTED]
    assert "safe to call it again" in batch.results[1].text
    assert batch.results[2].text.startswith("Not executed: the time budget ran out")
    assert finished == ["a:ok", "b:lost", "c:not_executed"]


async def test_stop_on_failure_spans_segments() -> None:
    @tool(side_effect="write")
    async def fail_write() -> str:
        """Fails."""
        from kit.tools import ToolError

        raise ToolError("disk full")

    executor = ToolExecutor(Toolset([fail_write, note, look]), stop_on_failure=True)
    calls = [
        ToolCallBlock(id="f", name="fail_write", arguments={}),
        ToolCallBlock(id="l", name="look", arguments={"q": "x"}),
        ToolCallBlock(id="n", name="note", arguments={"text": "t"}),
    ]
    runtime = StepRuntime()
    batch = await drive(lambda s: ToolStep(executor, calls, s, runtime=runtime, batch_id="b1"))
    assert [r.outcome for r in batch.records] == [
        ToolOutcome.TOOL_ERROR,
        ToolOutcome.OK,
        ToolOutcome.SKIPPED,
    ]
    assert RAN == {"look x": 1}


async def test_side_effecting_tool_that_pauses_is_at_least_once_against_a_kill_mid_effect() -> None:
    """Documented limit (review m2): the effect after interrupt() is not protected by the
    marker once the tool has paused; a kill during it re-asks and repeats it."""
    killed = {"once": False}

    @tool(side_effect="spend", interrupts=True)
    async def styled_render(prompt: str) -> str:
        """Ask a style, then spend."""
        style = interrupt({"question": "style?"})
        RAN["spend"] += 1
        if not killed["once"]:
            killed["once"] = True
            raise Kill
        return f"{prompt} in {style}"

    tools = Toolset([styled_render])
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("styled_render", {"prompt": "p"})]), reply("ok")]
    )
    saver = InMemorySaver()
    config: Any = {"configurable": {"thread_id": "m2"}}
    app1 = build_loop(model, ToolExecutor(tools, passthrough=(Kill,)), StepRuntime()).compile(
        checkpointer=saver
    )
    out = await app1.ainvoke(start(), config, durability="sync")
    assert out["__interrupt__"][0].value == {"question": "style?"}
    with pytest.raises(Kill):
        await app1.ainvoke(Command(resume="noir"), config, durability="sync")
    app2 = build_loop(model, ToolExecutor(tools, passthrough=(Kill,)), StepRuntime()).compile(
        checkpointer=saver
    )
    out = await app2.ainvoke(None, config, durability="sync")
    # The answer was already recorded by LangGraph, so it is reused (not asked again),
    # and the effect after interrupt() runs a second time: at-least-once.
    assert "__interrupt__" not in out
    assert results(out) == [("call_1", False, "p in noir")]
    assert RAN["spend"] == 2


def test_add_tool_step_node_routes_back_only_while_a_state_is_stored() -> None:
    """Review F5: the safe wiring comes as a helper."""

    class S(TypedDict, total=False):
        step: Any

    async def node(state: S) -> dict[str, Any]:
        return {}

    builder: Any = StateGraph(S)
    builder.add_edge(START, "tools")
    add_tool_step_node(builder, "tools", node, state_key="step", then="next")
    builder.add_node("next", node)
    builder.add_edge("next", END)
    graph = builder.compile()
    edges = {(e.source, e.target) for e in graph.get_graph().edges}
    assert ("tools", "tools") in edges
    assert ("tools", "next") in edges
    assert not any(src == "tools" and dst not in {"tools", "next"} for src, dst in edges)


# --------------------------------------------------------------------------- review 2


async def test_a_marker_under_async_durability_is_refused_before_anything_runs() -> None:
    """m-A: LangGraph's default durability could store the marker after the spend."""
    from kit.tools import ToolStepDurabilityError

    model = ScriptedModel([reply(tool_calls=[tool_call("note", {"text": "x"})]), reply("ok")])
    app = build_loop(model, ToolExecutor(Toolset([note, look])), StepRuntime()).compile(
        checkpointer=InMemorySaver()
    )
    config: Any = {"configurable": {"thread_id": "async"}}
    with pytest.raises(ToolStepDurabilityError, match="durability='sync'"):
        await app.ainvoke(start(), config)  # LangGraph's default: async
    assert not RAN
    # Read-only batches need no marker and run under any durability.
    model2 = ScriptedModel([reply(tool_calls=[tool_call("look", {"q": "x"})]), reply("ok")])
    app2 = build_loop(model2, ToolExecutor(Toolset([note, look])), StepRuntime()).compile(
        checkpointer=InMemorySaver()
    )
    out = await app2.ainvoke(start(), {"configurable": {"thread_id": "r"}})
    assert results(out) == [("call_1", False, "seen x")]


def test_batch_id_is_required() -> None:
    """m-C."""
    with pytest.raises(TypeError):
        ToolStep(ToolExecutor(Toolset([look])), [])  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="unique per batch"):
        ToolStep(ToolExecutor(Toolset([look])), [], batch_id="")


async def test_a_state_from_another_batch_is_never_reused_not_even_its_approvals() -> None:
    """m-C: a stage that re-runs the same call ids with a new batch id asks again."""
    calls = [ToolCallBlock(id="kf-s1", name="publish", arguments={"video": "s1"})]
    executor = ToolExecutor(Toolset([publish]))
    runtime = StepRuntime()
    old = ToolStepState(
        batch_id="run-1/keyframes",
        approvals_done=True,
        decisions={
            "kf-s1": ApprovalRequest(
                call_id="kf-s1",
                tool="publish",
                arguments={"video": "s1"},
                side_effect=SideEffect.IRREVERSIBLE,
                idempotency_key=executor.call_key(calls[0]),
            ).approve()
        },
    )
    step = ToolStep(
        executor, calls, old.model_dump(mode="json"), batch_id="run-2/keyframes", runtime=runtime
    )
    assert step.state.decisions == {}
    assert not step.state.approvals_done
    pending = executor.approvals_needed(
        calls, completed=step.state.completed, decisions=step.state.decisions
    )
    assert [r.call_id for r in pending] == ["kf-s1"]  # the new batch asks again


async def test_stop_says_not_executed_while_this_process_holds_the_unclaimed_token() -> None:
    """m-D: the marker was stored but the call never started (we still hold the token);
    a new process cannot know that and says lost."""
    executor = ToolExecutor(Toolset([note]))
    calls = [ToolCallBlock(id="n", name="note", arguments={"text": "x"})]
    runtime = StepRuntime()
    marked = await ToolStep(executor, calls, batch_id="b", runtime=runtime).advance()
    assert marked.state is not None
    saved = marked.state.model_dump(mode="json")
    assert len(runtime) == 1

    same = ToolStep(executor, calls, saved, batch_id="b", runtime=runtime).stop("stopped")
    assert same.records[0].outcome is ToolOutcome.NOT_EXECUTED
    assert len(runtime) == 0  # the unclaimed token is discarded with the batch

    other = ToolStep(executor, calls, saved, batch_id="b", runtime=StepRuntime()).stop("stopped")
    assert other.records[0].outcome is ToolOutcome.LOST
    assert not RAN


def test_step_runtime_keeps_a_bounded_number_of_unclaimed_tokens() -> None:
    runtime = StepRuntime()
    runtime.MAX_TOKENS = 3  # type: ignore[misc]
    tokens = [runtime.issue() for _ in range(5)]
    assert len(runtime) == 3
    assert not runtime.owns(tokens[0])  # oldest forgotten: its marker reads as lost
    assert runtime.claim(tokens[-1])
