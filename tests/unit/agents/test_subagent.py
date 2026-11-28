"""Agent-as-tool (``kit.agents.subagent``): context isolation, condensed returns, the
child-stop → parent-result table, policy derivation, child pauses answered through the
parent on a real checkpointer, crash recovery, parallel delegation, budgets, ledger and
one event tree."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from kit.agents import Agent, AgentApp, StopReason, SubagentAnswer, SubagentPause, subagent
from kit.agents.subagent import SubagentReport, subagent_policy
from kit.llm.errors import AdapterError
from kit.llm.ledger import Ledger
from kit.llm.types import Request, Usage
from kit.runtime import (
    AGENT_LEDGER_LABELS,
    ApprovalDecided,
    Budget,
    RunContext,
    RunFailed,
    RunPaused,
    RunStarted,
    ToolCallFinished,
)
from kit.testing import ScriptedModel, expect, http_error, json_reply, refusal, reply, tool_call
from kit.tools import (
    ApprovalDecision,
    SideEffect,
    ToolExecutor,
    ToolOutput,
    Toolset,
    tool,
)
from tests.unit.agents.helpers import RAN, assert_valid, lookup, publish, save_note, sink
from tests.unit.agents.test_loop_basic import price_table


class Kill(BaseException):
    """Simulates the process dying (not caught by the executors)."""


def child_agent(model: ScriptedModel, tools: list[Any] | None = None, **kw: Any) -> Agent:
    return Agent(
        name=kw.pop("name", "researcher"),
        model=model,
        system="You research.",
        tools=Toolset(tools if tools is not None else [lookup]),
        **kw,
    )


def parent_agent(model: ScriptedModel, *tools: Any, **kw: Any) -> Agent:
    return Agent(
        name=kw.pop("name", "director"),
        model=model,
        system="You direct.",
        tools=Toolset(list(tools)),
        **kw,
    )


def report_of(result_items: list[Any], index: int = 0) -> SubagentReport:
    return SubagentReport.model_validate(result_items[index])


# --------------------------------------------------------------------------- isolation


async def test_child_sees_only_its_task_and_parent_sees_only_the_condensed_answer() -> None:
    child_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup", {"query": "deep fact"})]),
            reply("Noir began in 1940s Hollywood."),
        ]
    )
    child = child_agent(child_model, tools=[lookup, save_note])
    delegate = subagent(child, description="Research a topic and report the key facts.")
    parent_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("researcher", {"task": "When did noir begin?"})]),
            reply("Noted."),
        ]
    )
    events = sink()
    parent = parent_agent(parent_model, delegate, sinks=[events])
    history = "the secret plot twist is X"
    result = await parent.compile().run(history, context=RunContext(run_id="r1", stage="plot"))
    assert result.completed
    assert_valid(result)

    # The child saw its own system prompt and the task, nothing of the parent's run.
    first = child_model.requests[0]
    assert first.system == "You research."
    assert [m.text for m in first.messages] == ["When did noir begin?"]
    assert all(history not in str(r.model_dump()) for r in child_model.requests)
    # The parent saw only the condensed answer: not the child's tool call or result.
    answer = parent_model.requests[1].messages[-1].tool_results[0]
    assert answer.text == "Noir began in 1940s Hollywood."
    assert not answer.is_error
    parent_view = str([m.model_dump() for m in parent_model.requests[1].messages])
    assert "deep fact" not in parent_view
    assert "result for" not in parent_view

    # The application gets the whole outcome as the call's item.
    report = report_of(result.items)
    assert report.agent == "researcher"
    assert report.stop is not None
    assert report.stop.reason == "completed"
    assert report.text == "Noir began in 1940s Hollywood."
    assert report.turns == 2
    assert report.usage.total_tokens > 0
    # ... and the child's full transcript stays on its own thread, on the parent's saver.
    assert report.thread_id.startswith(result.thread_id + "/")

    # One event tree: the child's run hangs under the parent's tools span.
    starts = {e.agent: e for e in events.of_type(RunStarted)}
    p, c = starts["director"], starts["researcher"]
    assert c.parent_invocation_id == p.invocation_id
    assert c.root_invocation_id == p.invocation_id
    assert c.parent_span_id == f"{p.invocation_id}/1/tools"
    assert {e.run_id for e in events.events} == {"r1"}
    assert {e.stage for e in events.events} == {"plot"}
    assert len({e.key for e in events.events}) == len(events.events)
    finished = events.of_type(ToolCallFinished)
    outer = next(e for e in finished if e.agent == "director")
    assert outer.items == result.items


class Brief(BaseModel):
    tone: str = Field(description="The tone of the piece.")
    length_s: int = Field(default=30, description="Target length in seconds.")


async def test_typed_arguments_are_tool_parameters_and_reach_the_child_as_json() -> None:
    child_model = ScriptedModel([reply("ok")])
    delegate = subagent(child_agent(child_model), description="Draft.", args=Brief)
    params = delegate.spec.parameters
    assert set(params["properties"]) == {"task", "tone", "length_s"}
    assert params["required"] == ["task", "tone"]
    assert params["properties"]["tone"]["description"] == "The tone of the piece."
    assert "sees nothing of this conversation" in params["properties"]["task"]["description"]

    parent_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("researcher", {"task": "Draft it.", "tone": "dry"})]),
            reply("done"),
        ]
    )
    await parent_agent(parent_model, delegate).run("go")
    assert child_model.requests[0].messages[0].text == (
        'Draft it.\n\nInputs (JSON):\n{"length_s":30,"tone":"dry"}'
    )


async def test_args_clashing_with_the_tools_own_parameters_are_rejected() -> None:
    class Bad(BaseModel):
        task: str

    with pytest.raises(ValueError, match="clash"):
        subagent(child_agent(ScriptedModel()), description="x", args=Bad)


class Facts(BaseModel):
    facts: list[str]


async def test_structured_output_is_returned_as_json_and_a_summarizer_replaces_it() -> None:
    child_model = ScriptedModel([json_reply({"facts": ["a", "b"]}), json_reply({"facts": ["c"]})])
    child = child_agent(child_model, output_schema=Facts)
    plain = subagent(child, description="Facts.", name="facts")
    summarised = subagent(
        child,
        description="Facts, summarised.",
        name="facts_summary",
        summarize=lambda r: f"{len(r.output.facts)} fact(s)",
    )
    parent_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("facts", {"task": "t1"})]),
            reply(tool_calls=[tool_call("facts_summary", {"task": "t2"})]),
            reply("done"),
        ]
    )
    result = await parent_agent(parent_model, plain, summarised).run("go")
    assert result.completed
    texts = [m.tool_results[0].text for m in result.transcript if m.tool_results]
    assert texts == ['{"facts":["a","b"]}', "1 fact(s)"]
    assert report_of(result.items, 0).output == {"facts": ["a", "b"]}
    assert report_of(result.items, 1).output == {"facts": ["c"]}


# --------------------------------------------------------------------------- stop reasons


@pytest.mark.parametrize(
    ("script", "budget", "reason", "last_message"),
    [
        pytest.param(
            [reply("checking", tool_calls=[tool_call("lookup", {"query": "q"})])],
            Budget(max_turns=1),
            StopReason.MAX_TURNS,
            "checking",
            id="budget",
        ),
        pytest.param(
            [refusal("I can't research that.")],
            None,
            StopReason.REFUSAL,
            "I can't research that.",
            id="refusal",
        ),
        pytest.param([http_error(500)], None, StopReason.MODEL_ERROR, None, id="model_error"),
        pytest.param(
            [reply("not json"), reply("still not json")],
            None,
            StopReason.INVALID_OUTPUT,
            "still not json",
            id="invalid_output",
        ),
    ],
)
async def test_each_child_stop_is_a_tool_result_the_parent_can_act_on(
    script: list[Any], budget: Budget | None, reason: StopReason, last_message: str | None
) -> None:
    child_model = ScriptedModel(script)
    kw: dict[str, Any] = {"budget": budget} if budget else {}
    if reason is StopReason.INVALID_OUTPUT:
        kw["output_schema"] = Facts
    delegate = subagent(child_agent(child_model, **kw), description="Research.")
    expected = f"The sub-agent 'researcher' did not finish ({reason.value}"
    parent_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("researcher", {"task": "t"})]),
            expect(
                lambda r: r.messages[-1].tool_results[0].text.startswith(expected),
                reply("I'll proceed without it."),
            ),
        ]
    )
    result = await parent_agent(parent_model, delegate).run("go")
    assert result.completed  # the parent carries on
    text = result.transcript[2].tool_results[0].text
    if last_message is None:
        assert "Its last message" not in text
    else:
        assert text.endswith(f"Its last message: {last_message}")
    report = report_of(result.items)
    assert report.stop is not None
    assert report.stop.reason == reason.value


async def test_a_parent_budget_exhausted_by_the_child_stops_the_child_then_the_parent() -> None:
    big = Usage(input_tokens=400, output_tokens=100)
    child_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup", {"query": "q"})], usage=big),
            reply("never reached"),
        ]
    )
    delegate = subagent(child_agent(child_model), description="Research.")
    small = Usage(input_tokens=50, output_tokens=10)
    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("researcher", {"task": "t"})], usage=small)]
    )
    parent = parent_agent(parent_model, delegate, budget=Budget(max_tokens=500))
    result = await parent.run("go")
    # The child's 500 tokens reached the parent's ceiling: the child stopped before its
    # second model call, the parent before its second.
    assert child_model.calls == 1
    assert report_of(result.items).stop.reason == "budget_tokens"  # type: ignore[union-attr]
    assert "did not finish (budget_tokens" in result.transcript[2].tool_results[0].text
    assert result.stop_reason is StopReason.BUDGET_TOKENS
    assert result.budget is not None
    assert result.budget.usage.tokens == 560
    assert_valid(result)


async def test_a_bug_class_child_error_propagates_out_of_the_tool() -> None:
    child_model = ScriptedModel([AdapterError("adapter bug")])
    delegate = subagent(child_agent(child_model), description="Research.")
    events = sink()
    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("researcher", {"task": "t"})]), reply("ok")]
    )
    result = await parent_agent(parent_model, delegate, sinks=[events]).run("go")
    # The parent's executor reports the escaped exception as the call's internal error
    # (sanitised for the model); the child's run failed visibly.
    assert result.completed
    call = next(e for e in events.of_type(ToolCallFinished) if e.agent == "director")
    assert call.outcome == "internal_error"
    assert call.error_type == "AdapterError"
    assert [e.agent for e in events.of_type(RunFailed)] == ["researcher"]
    # An executor that re-raises internal errors lets the bug escape the parent run too.
    strict = Agent(
        name="director",
        model=ScriptedModel([reply(tool_calls=[tool_call("researcher", {"task": "t"})])]),
        executor=ToolExecutor(Toolset([delegate]), on_internal_error="raise"),
    )
    child_model.add(AdapterError("adapter bug"))
    with pytest.raises(AdapterError):
        await strict.run("go")


# --------------------------------------------------------------------------- policy


def test_policy_is_derived_from_the_child() -> None:
    m = ScriptedModel()
    reader = subagent_policy(child_agent(m, tools=[lookup]))
    assert reader.side_effect is SideEffect.READ
    assert not reader.interrupts
    assert reader.is_concurrent
    assert reader.timeout_s == 3600 + 5  # just above the child's own time budget

    publisher = subagent_policy(child_agent(m, tools=[lookup, save_note, publish]))
    assert publisher.side_effect is SideEffect.IRREVERSIBLE  # the most dangerous tool
    assert publisher.interrupts  # publish needs approval inside the child
    assert not publisher.requires_approval  # asked inside the child, not again here
    assert not publisher.is_concurrent

    async def yes(requests: list[Any]) -> dict[str, bool]:
        return {r.call_id: True for r in requests}

    callback = Agent(
        name="c",
        model=m,
        executor=ToolExecutor(Toolset([publish]), approver=yes),
    )
    assert not subagent_policy(callback).interrupts  # approvals never pause
    assert subagent_policy(child_agent(m, tools=[]), timeout_s=9).timeout_s == 9
    assert subagent_policy(child_agent(m, tools=[])).side_effect is SideEffect.READ

    nested = subagent(child_agent(m, tools=[publish], name="inner"), description="x")
    assert subagent_policy(child_agent(m, tools=[nested])).interrupts


# --------------------------------------------------------------------------- pauses


def publisher_child(model: ScriptedModel) -> Agent:
    return Agent(
        name="publisher",
        model=model,
        system="You publish.",
        tools=Toolset([save_note, publish]),
    )


def build_parent(
    parent_model: ScriptedModel,
    child_model: ScriptedModel,
    saver: InMemorySaver,
    events: Any = None,
) -> AgentApp:
    """A fresh parent, sub-agent tool and child: what a restarted process would build."""
    delegate = subagent(publisher_child(child_model), description="Publish posts.")
    sinks = [events] if events is not None else []
    return parent_agent(parent_model, delegate, sinks=sinks).compile(saver)


async def test_child_approval_pause_is_answered_through_the_parent_after_a_restart() -> None:
    saver = InMemorySaver()
    events = sink()
    child_model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("save_note", {"text": "draft"}),
                    tool_call("publish", {"title": "Launch"}),
                ]
            ),
            expect(
                lambda r: "published Launch" in r.messages[-1].tool_results[1].text,
                reply("Published the launch post."),
            ),
        ]
    )
    parent_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("publisher", {"task": "Publish the launch post."})]),
            expect(
                lambda r: r.messages[-1].tool_results[0].text == "Published the launch post.",
                reply("Done."),
            ),
        ]
    )
    app = build_parent(parent_model, child_model, saver, events)
    paused = await app.run("ship it", thread_id="p")
    assert paused.interrupted
    assert paused.stop is None
    assert RAN == {}  # nothing ran before the approval, not even the note
    pause = SubagentPause.model_validate(paused.interrupts[0])
    assert pause.agent == "publisher"
    assert pause.value["type"] == "tool_approval"
    assert [r["tool"] for r in pause.value["requests"]] == ["publish"]
    # Asking again without an answer re-raises the same pause.
    again = await app.resume("p")
    assert SubagentPause.model_validate(again.interrupts[0]) == pause

    # A new process answers it.
    result = await build_parent(parent_model, child_model, saver, events).resume(
        "p", pause.approve_all("go ahead")
    )
    assert result.completed, result.stop
    assert RAN == {"save_note": 1, "publish": 1}  # each side effect exactly once
    assert child_model.calls == 2
    assert parent_model.calls == 2
    assert_valid(result)
    report = report_of(result.items)
    assert report.thread_id == pause.thread_id
    assert report.stop is not None
    assert report.stop.reason == "completed"

    decided = events.of_type(ApprovalDecided)
    assert [(e.agent, e.decisions[0]["approved"]) for e in decided] == [("publisher", True)]
    paused_events = events.of_type(RunPaused)
    assert {e.agent for e in paused_events} == {"director", "publisher"}
    root = events.of_type(RunStarted)[0].invocation_id
    assert {e.root_invocation_id for e in events.events} == {root}


async def test_a_child_that_pauses_twice_gets_each_answer_exactly_once() -> None:
    saver = InMemorySaver()
    child_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("publish", {"title": "A"})]),
            reply(tool_calls=[tool_call("publish", {"title": "B"})]),
            expect(
                lambda r: "published B" in r.messages[-1].tool_results[0].text,
                reply("Published A and B."),
            ),
        ]
    )
    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("publisher", {"task": "Publish A then B."})]), reply("ok")]
    )
    app = build_parent(parent_model, child_model, saver)
    first = SubagentPause.model_validate((await app.run("go", thread_id="p")).interrupts[0])
    assert first.value["requests"][0]["arguments"] == {"title": "A"}
    second_result = await app.resume("p", first.approve_all())
    second = SubagentPause.model_validate(second_result.interrupts[0])
    assert second.pause_id != first.pause_id
    assert second.value["requests"][0]["arguments"] == {"title": "B"}
    assert RAN["publish"] == 1
    # LangGraph replays the first answer before the second one on this re-run: it is
    # bound to the first pause, so it is skipped instead of being applied to B.
    result = await app.resume("p", second.approve_all())
    assert result.completed, result.stop
    assert RAN["publish"] == 2
    assert result.transcript[2].tool_results[0].text == "Published A and B."


async def test_answers_that_do_not_fit_the_pause_are_not_applied() -> None:
    saver = InMemorySaver()
    child_model = ScriptedModel(
        [reply(tool_calls=[tool_call("publish", {"title": "A"})]), reply("Published A.")]
    )
    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("publisher", {"task": "Publish A."})]), reply("ok")]
    )
    app = build_parent(parent_model, child_model, saver)
    pause = SubagentPause.model_validate((await app.run("go", thread_id="p")).interrupts[0])
    call_id = pause.value["requests"][0]["call_id"]

    # Stale: bound to another pause. Ignored; the same pause is asked again.
    stale = await app.resume("p", SubagentAnswer(pause_id="other", value={}))
    assert SubagentPause.model_validate(stale.interrupts[0]) == pause
    # Rejected by the child (a bare boolean is not a bound approval): asked again, with why.
    bad = await app.resume("p", pause.answer({call_id: True}))
    asked = SubagentPause.model_validate(bad.interrupts[0])
    assert asked.pause_id == pause.pause_id
    assert asked.rejected is not None
    assert "bare boolean" in asked.rejected
    assert RAN["publish"] == 0
    # Not a SubagentAnswer at all: not applied, asked again with why.
    malformed = await app.resume("p", {"value": {}})
    asked = SubagentPause.model_validate(malformed.interrupts[0])
    assert asked.pause_id == pause.pause_id
    assert asked.rejected is not None
    assert "pause_id" in asked.rejected
    assert RAN["publish"] == 0

    result = await app.resume("p", asked.answer({call_id: ApprovalDecision.deny("no")}))
    assert result.completed
    assert RAN["publish"] == 0
    assert "did not approve" in str(child_model.requests[-1].messages[-1].model_dump())
    with pytest.raises(ValueError, match="not waiting for an approval"):
        SubagentPause(agent="a", thread_id="t", pause_id="i", value="a question?").approve_all()


async def test_a_nested_sub_agent_pause_is_answered_from_the_top() -> None:
    saver = InMemorySaver()
    inner_model = ScriptedModel(
        [reply(tool_calls=[tool_call("publish", {"title": "Deep"})]), reply("inner published")]
    )
    inner = subagent(publisher_child(inner_model), description="Publish.")
    middle_model = ScriptedModel(
        [reply(tool_calls=[tool_call("publisher", {"task": "publish Deep"})]), reply("middle ok")]
    )
    middle = subagent(
        Agent(name="editor", model=middle_model, tools=Toolset([inner])), description="Edit."
    )
    top_model = ScriptedModel(
        [reply(tool_calls=[tool_call("editor", {"task": "handle it"})]), reply("top ok")]
    )
    app = parent_agent(top_model, middle).compile(saver)
    paused = await app.run("go", thread_id="p")
    pause = SubagentPause.model_validate(paused.interrupts[0])
    assert pause.agent == "editor"
    assert pause.value["agent"] == "publisher"
    result = await app.resume("p", pause.approve_all())
    assert result.completed, result.stop
    assert RAN["publish"] == 1
    assert result.transcript[2].tool_results[0].text == "middle ok"


# --------------------------------------------------------------------------- crashes


async def test_a_side_effecting_delegation_cut_by_a_crash_is_never_rerun() -> None:
    saver = InMemorySaver()

    @tool(side_effect="spend")
    async def render(prompt: str) -> str:
        """Paid render: the money is spent, then the process dies."""
        RAN["render"] += 1
        raise Kill

    child_model = ScriptedModel([reply(tool_calls=[tool_call("render", {"prompt": "p"})])])
    parent_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("renderer", {"task": "render it"})]),
            expect(
                lambda r: "may or may not have executed" in r.messages[-1].tool_results[0].text,
                reply("I'll check the render before trying again."),
            ),
        ]
    )

    def build() -> AgentApp:
        child = Agent(
            name="renderer",
            model=child_model,
            executor=ToolExecutor(Toolset([render]), passthrough=(Kill,)),
        )
        delegate = subagent(child, description="Render.")
        assert delegate.policy.side_effect is SideEffect.SPEND
        parent = Agent(
            name="director",
            model=parent_model,
            executor=ToolExecutor(Toolset([delegate]), passthrough=(Kill,)),
        )
        return parent.compile(saver)

    with pytest.raises(Kill):
        await build().run("go", thread_id="p")
    result = await build().resume("p")
    assert result.completed
    assert RAN["render"] == 1  # the child's spend is not repeated
    assert child_model.calls == 1
    assert_valid(result)


async def test_a_read_only_delegation_cut_by_a_crash_continues_the_child_thread() -> None:
    saver = InMemorySaver()

    @tool
    async def flaky(query: str) -> str:
        """A read; the process dies the first time it runs."""
        RAN["flaky"] += 1
        if RAN["flaky"] == 1:
            raise Kill
        return f"found {query}"

    child_model = ScriptedModel(
        [reply(tool_calls=[tool_call("flaky", {"query": "q"})]), reply("child found q")]
    )
    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("researcher", {"task": "find q"})]), reply("ok")]
    )

    def build() -> AgentApp:
        child = Agent(
            name="researcher",
            model=child_model,
            executor=ToolExecutor(Toolset([flaky]), passthrough=(Kill,)),
        )
        parent = Agent(
            name="director",
            model=parent_model,
            executor=ToolExecutor(
                Toolset([subagent(child, description="Research.")]), passthrough=(Kill,)
            ),
        )
        return parent.compile(saver)

    with pytest.raises(Kill):
        await build().run("go", thread_id="p")
    result = await build().resume("p")
    assert result.completed
    assert result.transcript[2].tool_results[0].text == "child found q"
    # The child continued from its checkpoint: its first model turn was not paid again.
    assert child_model.calls == 2
    assert RAN["flaky"] == 2


# --------------------------------------------------------------------------- parallel


async def test_parallel_delegations_in_one_turn_run_concurrently_on_their_own_threads() -> None:
    arrived: list[str] = []
    both = asyncio.Event()

    @tool
    async def survey(area: str) -> str:
        """A read that only finishes once both sub-agents are inside it."""
        arrived.append(area)
        if len(arrived) == 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=5)
        return f"surveyed {area}"

    def child_step(request: Request) -> Any:
        task = request.messages[0].text
        if len(request.messages) == 1:
            return reply(tool_calls=[tool_call("survey", {"area": task})])
        return reply(f"report on {task}")

    child_model = ScriptedModel([child_step] * 4)
    delegate = subagent(
        child_agent(child_model, tools=[survey], name="scout"), description="Scout an area."
    )
    parent_model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("scout", {"task": "north"}),
                    tool_call("scout", {"task": "south"}),
                ]
            ),
            reply("both scouted"),
        ]
    )
    result = await asyncio.wait_for(parent_agent(parent_model, delegate).run("go"), timeout=10)
    assert result.completed
    assert sorted(arrived) == ["north", "south"]
    texts = [r.text for r in result.transcript[2].tool_results]
    assert texts == ["report on north", "report on south"]
    threads = {report_of(result.items, i).thread_id for i in range(2)}
    assert len(threads) == 2


# --------------------------------------------------------------------------- budget, ledger


async def test_child_spend_is_counted_once_in_the_run_budget_and_ledger() -> None:
    child_model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("lookup", {"query": "q"})],
                usage=Usage(input_tokens=300, output_tokens=20),
            ),
            reply("child answer", usage=Usage(input_tokens=400, output_tokens=30)),
        ]
    )
    parent_model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("researcher", {"task": "t"})],
                usage=Usage(input_tokens=100, output_tokens=10),
            ),
            reply("done", usage=Usage(input_tokens=200, output_tokens=5)),
        ]
    )
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    ledger.attach(parent_model)
    ledger.attach(child_model)
    delegate = subagent(child_agent(child_model), description="Research.")
    parent = parent_agent(
        parent_model, delegate, ledger=ledger, budget=Budget(max_dollars=Decimal(10))
    )
    result = await parent.compile().run("go", context=RunContext(run_id="r1", stage="research"))
    assert result.completed

    entries = ledger.entries
    agents = sorted(e.agent or "" for e in entries)
    assert agents == ["director", "director", "researcher", "researcher"]
    assert {(e.run_id, e.stage) for e in entries} == {("r1", "research")}
    total_dollars = sum((e.cost.total for e in entries if e.cost), Decimal(0))
    total_tokens = sum(e.tokens.total for e in entries)
    assert total_tokens == 1065
    assert result.budget is not None
    assert result.budget.usage.dollars == total_dollars  # counted once, not twice
    assert result.budget.usage.tokens == total_tokens
    assert result.budget.usage.turns == 2  # the child's turns are its own
    assert ledger.totals(run_id="r1").cost.total == total_dollars
    child_report = report_of(result.items)
    assert child_report.usage.total_tokens == 750
    child_entries = [e for e in entries if e.agent == "researcher"]
    assert {e.labels["root_invocation_id"] for e in entries} == {result.invocation_id}
    assert {e.labels["invocation_id"] for e in child_entries} == {child_report.invocation_id}


async def test_items_of_the_child_travel_inside_the_report() -> None:
    @tool(side_effect="write")
    async def save(text: str) -> ToolOutput:
        """Save."""
        return ToolOutput("saved", items=[{"artifact": text}])

    child_model = ScriptedModel(
        [reply(tool_calls=[tool_call("save", {"text": "scene 1"})]), reply("saved scene 1")]
    )
    delegate = subagent(child_agent(child_model, tools=[save]), description="Save.")
    parent_model = ScriptedModel(
        [reply(tool_calls=[tool_call("researcher", {"task": "save"})]), reply("ok")]
    )
    result = await parent_agent(parent_model, delegate).run("go")
    assert len(result.items) == 1  # one report per delegation; child items inside it
    assert report_of(result.items).items == [{"artifact": "scene 1"}]


async def test_parent_budget_with_a_ledger_counts_child_spend_across_pauses_once() -> None:
    saver = InMemorySaver()

    def used(tokens: int) -> Usage:
        return Usage(input_tokens=tokens, output_tokens=0)

    child_model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("publish", {"title": "A"})], usage=used(100)),
            reply(tool_calls=[tool_call("publish", {"title": "B"})], usage=used(200)),
            reply("Published A and B.", usage=used(400)),
        ]
    )
    parent_model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("publisher", {"task": "Publish A then B."})], usage=used(10)
            ),
            reply("ok", usage=used(20)),
        ]
    )
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    ledger.attach(parent_model)
    ledger.attach(child_model)

    def build() -> AgentApp:  # a new process for every step
        delegate = subagent(publisher_child(child_model), description="Publish posts.")
        return parent_agent(parent_model, delegate, ledger=ledger).compile(saver)

    first = SubagentPause.model_validate((await build().run("go", thread_id="p")).interrupts[0])
    second_result = await build().resume("p", first.approve_all())
    second = SubagentPause.model_validate(second_result.interrupts[0])
    result = await build().resume("p", second.approve_all())
    assert result.completed, result.stop
    assert RAN["publish"] == 2

    # 10 + 20 for the parent, 100 + 200 + 400 for the child: each call billed once, and
    # the root's budget reads its whole subtree from the ledger, including the 200 spent
    # between the two pauses.
    assert [e.tokens.total for e in ledger.entries] == [10, 100, 200, 400, 20]
    assert result.budget is not None
    assert result.budget.usage.tokens == 730
    assert result.budget.usage.dollars == sum(
        (e.cost.total for e in ledger.entries if e.cost), Decimal(0)
    )
