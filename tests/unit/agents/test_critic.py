"""Evaluator–optimizer (``kit.agents.critic``): accept, revise, max rounds, the critic's
notes reaching the writer, structured-verdict repair / refusal, the deterministic
validator variant, budget trips, events and ledger labels, and use as a graph node."""

from __future__ import annotations

from typing import Any, NotRequired, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from kit.agents import (
    Agent,
    Criterion,
    RefineOutcome,
    RefineResult,
    Rubric,
    Verdict,
    WriterCritic,
)
from kit.llm.ledger import Ledger
from kit.llm.types import Request, Usage
from kit.runtime import (
    AGENT_LEDGER_LABELS,
    Budget,
    BudgetScope,
    RunContext,
    RunStarted,
)
from kit.testing import ScriptedModel, expect, json_reply, refusal, reply, tool_call
from kit.tools import Toolset, tool
from tests.unit.agents.helpers import publish, sink
from tests.unit.agents.test_loop_basic import price_table

RUBRIC = Rubric(
    criteria=[
        Criterion(name="hook", description="The first line grabs attention."),
        Criterion(name="length", description="Fits in 30 seconds of narration."),
    ]
)


def verdict(hook: int, length: int, *notes: str, passed: bool | None = None) -> dict[str, Any]:
    """A critic answer: a criterion passes at score >= 4 unless ``passed`` overrides."""

    def score(name: str, s: int) -> dict[str, Any]:
        ok = s >= 4 if passed is None else passed
        return {"criterion": name, "score": s, "passed": ok, "notes": f"{name} is {s}/5"}

    return {"scores": [score("hook", hook), score("length", length)], "revision_notes": list(notes)}


def writer(model: ScriptedModel, **kw: Any) -> Agent:
    return Agent(name="writer", model=model, system="You write scripts.", **kw)


def critic(model: ScriptedModel, **kw: Any) -> Agent:
    return Agent(
        name="critic", model=model, system="You review scripts.", output_schema=Verdict, **kw
    )


def last_user_text(request: Request) -> str:
    return request.messages[-1].text


# --------------------------------------------------------------------------- critic agent


async def test_a_good_first_draft_is_accepted_after_one_round() -> None:
    w = ScriptedModel([reply("Draft 1")])
    c = ScriptedModel([json_reply(verdict(5, 4))])
    result = await WriterCritic(writer(w), critic(c), rubric=RUBRIC).run("Write a noir short.")
    assert result.outcome is RefineOutcome.ACCEPTED
    assert result.best == "Draft 1"
    assert result.best_round == 1
    assert len(result.rounds) == 1
    assert result.rounds[0].score == 4.5
    assert result.rounds[0].verdict is not None
    assert w.calls == 1
    assert c.calls == 1
    # The critic got the task, every rubric criterion and the draft; nothing else.
    sent = last_user_text(c.requests[0])
    assert "Write a noir short." in sent
    assert "- hook: The first line grabs attention." in sent
    assert "- length: Fits in 30 seconds of narration." in sent
    assert "<draft>\nDraft 1\n</draft>" in sent
    assert c.requests[0].system == "You review scripts."


async def test_the_writer_revises_with_the_critics_notes_then_is_accepted() -> None:
    w = ScriptedModel(
        [
            reply("Draft 1"),
            expect(
                lambda r: (
                    "<draft>\nDraft 1\n</draft>" in last_user_text(r)
                    and "- Open on the gunshot." in last_user_text(r)
                    and "- hook: hook is 2/5" in last_user_text(r)
                    and last_user_text(r).startswith("Write a noir short.")
                ),
                reply("Draft 2"),
            ),
        ]
    )
    c = ScriptedModel(
        [json_reply(verdict(2, 5, "Open on the gunshot.")), json_reply(verdict(5, 5))]
    )
    result = await WriterCritic(writer(w), critic(c), rubric=RUBRIC).run("Write a noir short.")
    assert result.outcome is RefineOutcome.ACCEPTED
    assert result.best == "Draft 2"
    assert result.best_round == 2
    assert [r.accepted for r in result.rounds] == [False, True]
    # Notes: the critic's revision notes first, then each failed criterion's notes.
    assert result.rounds[0].notes == ["Open on the gunshot.", "hook: hook is 2/5"]
    # Each writer run is fresh: one user message, never the whole history.
    assert len(w.requests[1].messages) == 1


async def test_max_rounds_returns_the_best_scoring_draft() -> None:
    w = ScriptedModel([reply("D1"), reply("D2"), reply("D3")])
    c = ScriptedModel(
        [json_reply(verdict(2, 2)), json_reply(verdict(3, 3)), json_reply(verdict(3, 2))]
    )
    loop = WriterCritic(writer(w), critic(c), rubric=RUBRIC, max_rounds=3)
    result = await loop.run("t")
    assert result.outcome is RefineOutcome.MAX_ROUNDS
    assert [r.score for r in result.rounds] == [2.0, 3.0, 2.5]
    assert result.best == "D2"
    assert result.best_round == 2
    assert w.calls == 3
    assert c.calls == 3
    # The third draft revises the latest (not the best) draft.
    assert "<draft>\nD2\n</draft>" in last_user_text(w.requests[2])


async def test_a_custom_acceptance_rule_and_a_skipped_criterion() -> None:
    w = ScriptedModel([reply("D1"), reply("D2")])
    partial = {
        "scores": [{"criterion": "hook", "score": 5, "passed": True, "notes": "great"}],
        "revision_notes": [],
    }
    c = ScriptedModel([json_reply(partial), json_reply(partial)])
    # Default rule: a criterion the critic did not judge counts as failed (score 0).
    result = await WriterCritic(writer(w), critic(c), rubric=RUBRIC, max_rounds=1).run("t")
    assert result.outcome is RefineOutcome.MAX_ROUNDS
    assert result.rounds[0].score == 2.5
    lenient = WriterCritic(
        writer(w),
        critic(c),
        rubric=RUBRIC,
        accept=lambda v: all(s.passed for s in v.scores),
    )
    assert (await lenient.run("t")).outcome is RefineOutcome.ACCEPTED


async def test_an_invalid_verdict_is_repaired_once_by_the_adapter() -> None:
    w = ScriptedModel([reply("D1")])
    out_of_range = verdict(9, 5)  # score must be 1..5: Pydantic rejects it
    c = ScriptedModel([json_reply(out_of_range), json_reply(verdict(5, 5))])
    result = await WriterCritic(writer(w), critic(c), rubric=RUBRIC).run("t")
    assert result.outcome is RefineOutcome.ACCEPTED
    assert c.calls == 2  # the answer and its repair, within one critic run


async def test_a_critic_that_stays_invalid_or_refuses_ends_the_loop_with_a_typed_outcome() -> None:
    w = ScriptedModel([reply("D1"), reply("D2")])
    c = ScriptedModel(
        [json_reply(verdict(2, 2, "shorter")), reply("not json"), reply("still not json")]
    )
    result = await WriterCritic(writer(w), critic(c), rubric=RUBRIC).run("t")
    assert result.outcome is RefineOutcome.FAILED
    assert result.stopped_by == "critic"
    assert result.stop is not None
    assert result.stop.reason == "invalid_output"
    # Round 2's draft was never judged: the best judged draft is round 1's.
    assert [r.score for r in result.rounds] == [2.0, None]
    assert result.best == "D1"
    assert result.best_round == 1

    refused = await WriterCritic(
        writer(ScriptedModel([reply("D1")])),
        critic(ScriptedModel([refusal("I won't review this.")])),
        rubric=RUBRIC,
    ).run("t")
    assert refused.outcome is RefineOutcome.FAILED
    assert refused.stop is not None
    assert refused.stop.reason == "refusal"
    assert refused.best == "D1"  # no judged draft: the unjudged one is kept


async def test_a_writer_that_refuses_ends_the_loop() -> None:
    result = await WriterCritic(
        writer(ScriptedModel([refusal()])), critic(ScriptedModel()), rubric=RUBRIC
    ).run("t")
    assert result.outcome is RefineOutcome.FAILED
    assert result.stopped_by == "writer"
    assert result.best is None
    assert result.rounds == []


class Script(BaseModel):
    title: str
    lines: list[str]


async def test_a_structured_writer_draft_is_judged_as_json() -> None:
    w = ScriptedModel([json_reply({"title": "Rain", "lines": ["It rained."]})])
    c = ScriptedModel([json_reply(verdict(5, 5))])
    result = await WriterCritic(writer(w, output_schema=Script), critic(c), rubric=RUBRIC).run("t")
    assert result.outcome is RefineOutcome.ACCEPTED
    assert result.best == Script(title="Rain", lines=["It rained."])
    assert '{"lines":["It rained."],"title":"Rain"}' in last_user_text(c.requests[0])


# --------------------------------------------------------------------------- validator


async def test_the_deterministic_validator_feeds_its_problems_back() -> None:
    checked: list[str] = []

    async def continuity(draft: str) -> list[str]:  # sync validators work too (below)
        checked.append(draft)
        return ["Shot 2: the coat changed from red to blue."] if "blue coat" in draft else []

    w = ScriptedModel(
        [
            reply("Shot 1 red coat. Shot 2 blue coat."),
            expect(
                lambda r: "- Shot 2: the coat changed from red to blue." in last_user_text(r),
                reply("Shot 1 red coat. Shot 2 red coat."),
            ),
        ]
    )
    result = await WriterCritic(writer(w), continuity, max_rounds=3).run("Storyboard it.")
    assert result.outcome is RefineOutcome.ACCEPTED
    assert result.best == "Shot 1 red coat. Shot 2 red coat."
    assert result.best_round == 2
    assert result.rounds[0].notes == ["Shot 2: the coat changed from red to blue."]
    assert result.rounds[0].score == -1.0
    assert result.rounds[1].score == 0.0
    assert result.rounds[0].verdict is None
    assert len(checked) == 2
    assert w.calls == 2

    stuck = await WriterCritic(
        writer(ScriptedModel([reply("x"), reply("y")])),
        lambda d: ["a", "b"] if d == "x" else ["c"],
        max_rounds=2,
    ).run("t")
    assert stuck.outcome is RefineOutcome.MAX_ROUNDS
    assert stuck.best == "y"  # fewer problems


def test_construction_is_checked() -> None:
    m = ScriptedModel()
    with pytest.raises(ValueError, match="needs a rubric"):
        WriterCritic(writer(m), critic(m))
    with pytest.raises(ValueError, match="output_schema=Verdict"):
        WriterCritic(writer(m), writer(m), rubric=RUBRIC)
    with pytest.raises(ValueError, match="apply to a critic agent"):
        WriterCritic(writer(m), lambda d: [], rubric=RUBRIC)
    with pytest.raises(ValueError, match="max_rounds"):
        WriterCritic(writer(m), lambda d: [], max_rounds=0)
    with pytest.raises(ValueError, match="pause"):
        WriterCritic(writer(m, tools=Toolset([publish])), lambda d: [])
    with pytest.raises(ValueError, match="unique"):
        Rubric(
            criteria=[Criterion(name="a", description="x"), Criterion(name="a", description="y")]
        )


# --------------------------------------------------------------------------- budget, events


async def test_a_budget_trip_mid_loop_leaves_a_typed_outcome_and_the_best_draft() -> None:
    usage = Usage(input_tokens=200, output_tokens=50)
    w = ScriptedModel([reply("D1", usage=usage), reply("D2", usage=usage)])
    c = ScriptedModel([json_reply(verdict(2, 3, "more"), usage=usage)])
    stage = BudgetScope(Budget(max_tokens=500), name="stage:script")
    loop = WriterCritic(writer(w), critic(c), rubric=RUBRIC)
    result = await loop.run("t", context=RunContext(budget_parent=stage))
    # Writer + critic used the stage's 500 tokens: the second writer run stops first.
    assert result.outcome is RefineOutcome.BUDGET
    assert result.stopped_by == "writer"
    assert result.stop is not None
    assert result.stop.reason == "budget_tokens"
    assert result.best == "D1"
    assert result.best_round == 1
    assert w.calls == 1
    assert stage.used().tokens == 500


async def test_events_and_ledger_labels_attribute_each_call_to_run_stage_agent_and_round() -> None:
    w = ScriptedModel([reply("D1"), reply("D2")])
    c = ScriptedModel([json_reply(verdict(2, 2, "fix")), json_reply(verdict(5, 5))])
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    ledger.attach(w)
    ledger.attach(c)
    events = sink()
    ctx = RunContext(run_id="r1", stage="script", sinks=[events])
    result = await WriterCritic(writer(w), critic(c), rubric=RUBRIC).run("t", context=ctx)
    assert result.outcome is RefineOutcome.ACCEPTED

    labels = [(e.agent, e.labels.get("refine_round")) for e in ledger.entries]
    assert labels == [("writer", "1"), ("critic", "1"), ("writer", "2"), ("critic", "2")]
    assert {(e.run_id, e.stage) for e in ledger.entries} == {("r1", "script")}
    starts = events.of_type(RunStarted)
    assert [s.agent for s in starts] == ["writer", "critic", "writer", "critic"]
    assert {e.run_id for e in events.events} == {"r1"}
    assert {e.stage for e in events.events} == {"script"}


async def test_inside_an_agents_tool_the_loop_nests_in_one_event_tree() -> None:
    w = ScriptedModel([reply("D1")])
    c = ScriptedModel([json_reply(verdict(5, 5))])
    loop = WriterCritic(writer(w), critic(c), rubric=RUBRIC)

    @tool
    async def write_script(brief: str) -> str:
        """Write and review a script."""
        return str((await loop.run(brief)).best)

    events = sink()
    parent = Agent(
        name="director",
        model=ScriptedModel(
            [reply(tool_calls=[tool_call("write_script", {"brief": "noir"})]), reply("done")]
        ),
        tools=Toolset([write_script]),
        sinks=[events],
    )
    result = await parent.compile().run("go", context=RunContext(run_id="r9", stage="script"))
    assert result.completed
    assert result.transcript[2].tool_results[0].text == "D1"
    starts = events.of_type(RunStarted)
    root = starts[0].invocation_id
    assert [s.agent for s in starts] == ["director", "writer", "critic"]
    assert {s.root_invocation_id for s in starts} == {root}
    assert {s.parent_invocation_id for s in starts[1:]} == {root}
    assert {e.run_id for e in events.events} == {"r9"}


class _State(TypedDict):
    task: str
    refined: NotRequired[dict[str, Any]]


async def test_usable_as_a_node_in_a_checkpointed_graph() -> None:
    w = ScriptedModel([reply("D1"), reply("D2")])
    c = ScriptedModel([json_reply(verdict(1, 1, "redo")), json_reply(verdict(4, 4))])
    loop = WriterCritic(writer(w), critic(c), rubric=RUBRIC)

    async def script(state: _State) -> dict[str, Any]:
        result = await loop.run(state["task"], context=RunContext(run_id="r2", stage="script"))
        return {"refined": result.model_dump(mode="json")}

    g: StateGraph[_State, Any, _State, _State] = StateGraph(_State)
    g.add_node("script", script)
    g.add_edge(START, "script")
    g.add_edge("script", END)
    graph = g.compile(checkpointer=InMemorySaver())
    config: Any = {"configurable": {"thread_id": "g1"}}
    out = await graph.ainvoke({"task": "Write it."}, config)
    refined = RefineResult.model_validate(out["refined"])
    assert refined.outcome is RefineOutcome.ACCEPTED
    assert refined.best == "D2"
    assert [r.verdict is not None for r in refined.rounds] == [True, True]
    stored = (await graph.aget_state(config)).values["refined"]
    assert stored["outcome"] == "accepted"
