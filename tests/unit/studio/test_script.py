"""The script stage on ``ScriptedModel`` and the RAG fakes: the writer/critic loop with the
rubric and the code checks, the approval gate (approve, revise, the cap), labels, and
kill/resume of the gate on a rebuilt graph.

The graph under test is a small pipeline built the way the real one adds the stages:
``research → plot → script_write ⇄ script_review → END`` on one checkpointer. A script
alternates writer replies (:func:`draft`) and critic replies (:func:`verdict`); a critic
reply is only consumed when the draft passes every code check."""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import ValidationError

from kit.llm.types import Request
from kit.prompts import FilePromptSource, MemoryPromptSource
from kit.testing import ScriptedModel, ScriptedReply, json_reply, refusal
from studio.schemas import Scene, Script, SourcePassage, citation_problems
from studio.stages.plot import PlotChannels, PlotResult, PlotStage
from studio.stages.research import ResearchChannels, ResearchStage
from studio.stages.script import (
    CRITIC_PROMPT,
    PROMPT_DIR,
    RUBRIC_PROMPT,
    WRITE_PROMPT,
    ScriptApproval,
    ScriptChannels,
    ScriptError,
    ScriptResult,
    ScriptStage,
    duration_bounds,
    load_rubric,
    narration_limit,
    pending_approval,
    scene_plan,
    script_checks,
)
from tests.unit.studio.stage_fakes import BRIEF, interview_result, retriever
from tests.unit.studio.test_plot import OUTLINE

MODEL_CRITERIA = ("story", "brief_fit", "visuals", "grounded")
CONFIG: Any = {"configurable": {"thread_id": "run-1"}}


def scenes(*citations: list[int], seconds: int = 10, extra: str = "") -> list[dict[str, Any]]:
    """Three 10-second scenes (30 s, the brief's length) with the given citations."""
    base = [
        (
            "Rain on the docks at night; the lighthouse beam sweeps the fog. High angle on "
            "Inspector Whiskers, a grey tabby in a trench coat.",
            "The docks keep their secrets.",
        ),
        (
            "Low-key light, slanted shadows; a key glints in a puddle." + extra,
            "But the beam never lies.",
        ),
        ("Slow push-in on his face as he lifts the key.", "Case closed, almost."),
    ]
    return [
        {"duration_s": seconds, "visuals": v, "narration": n, "citations": c}
        for (v, n), c in zip(base, citations, strict=True)
    ]


def draft(*citations: list[int], title: str = "The Key at the Docks", **kw: Any) -> ScriptedReply:
    return json_reply({"title": title, "scenes": scenes(*citations, **kw)})


GOOD = ([1], [2], [3])


def verdict(*failing: str, score: int = 4, notes: list[str] | None = None) -> ScriptedReply:
    return json_reply(
        {
            "scores": [
                {
                    "criterion": name,
                    "score": 2 if name in failing else score,
                    "passed": name not in failing,
                    "notes": f"{name} needs work" if name in failing else "fine",
                }
                for name in MODEL_CRITERIA
            ],
            "revision_notes": notes if notes is not None else [f"fix {n}" for n in failing],
        }
    )


class Pipeline(ResearchChannels, PlotChannels, ScriptChannels, total=False):
    run_id: str
    interview_result: dict[str, Any] | None


def pipeline(model: ScriptedModel, saver: InMemorySaver, **kw: Any) -> Any:
    g: StateGraph[Any, Any, Any, Any] = StateGraph(Pipeline)
    g.add_node("research", ResearchStage(retriever()).as_node())
    g.add_node("plot", PlotStage(model).as_node())
    entry = ScriptStage(model, **kw).add_to(g, then=END)
    g.add_edge(START, "research")
    g.add_edge("research", "plot")
    g.add_edge("plot", entry)
    return g.compile(checkpointer=saver)


START_STATE: Any = {"run_id": "run-1", "interview_result": interview_result()}


async def start(model: ScriptedModel, saver: InMemorySaver | None = None, **kw: Any) -> Any:
    graph = pipeline(model, saver or InMemorySaver(), **kw)
    await graph.ainvoke(START_STATE, CONFIG, durability="sync")
    return graph


async def pause(graph: Any) -> ScriptApproval:
    pending = await pending_approval(graph, CONFIG)
    assert pending is not None, "the script stage is not waiting for approval"
    return pending.approval


async def answer(graph: Any, decision: dict[str, Any]) -> dict[str, Any]:
    pending = await pending_approval(graph, CONFIG)
    assert pending is not None
    return await graph.ainvoke(pending.resume(decision), CONFIG, durability="sync")


def prompts_of(model: ScriptedModel) -> list[str]:
    return [r.metadata["prompt"] for r in model.requests]


def text_of(request: Request) -> str:
    return request.messages[-1].text


def outline() -> ScriptedReply:
    return json_reply(OUTLINE)


# --------------------------------------------------------------------------- the loop


async def test_happy_path_accepted_first_round_then_approved() -> None:
    model = ScriptedModel([outline(), draft(*GOOD), verdict()])
    graph = await start(model)

    shown = await pause(graph)
    assert shown.type == "script_approval"
    assert (shown.version, shown.revisions_left, shown.decisions) == (1, 2, ["approve", "revise"])
    assert shown.refine_outcome == "accepted"
    assert shown.open_problems == []
    assert (shown.total_duration_s, shown.target_duration_s) == (30, 30)
    assert [s.number for s in shown.sources] == [1, 2, 3]
    assert prompts_of(model) == ["plot/outline", WRITE_PROMPT, CRITIC_PROMPT]

    out = await answer(graph, {"decision": "approve"})
    result = ScriptResult.model_validate(out["script_result"])
    assert result.outcome == "approved"
    assert result.script == shown.script
    assert result.sources == shown.sources
    assert result.version == 1
    assert [(r.version, r.decision) for r in result.reviews] == [(1, "approve")]
    assert result.model_calls == 2  # writer + critic (the plot call is the plot stage's)
    assert result.usage.total_tokens > 0
    assert {p.name for p in result.prompts} == {WRITE_PROMPT, CRITIC_PROMPT, RUBRIC_PROMPT}
    [only] = result.drafts
    assert (only.refine_outcome, only.best_round) == ("accepted", 1)
    [round1] = only.rounds
    assert round1.accepted
    assert round1.critic_called
    assert {s.criterion for s in round1.scores} == {
        "duration_fit",
        "citations",
        "must_have_avoid",
        "lengths",
        *MODEL_CRITERIA,
    }
    assert await pending_approval(graph, CONFIG) is None


async def test_the_critic_sends_it_back_then_accepts() -> None:
    model = ScriptedModel(
        [
            outline(),
            draft(*GOOD, title="First"),
            verdict("story", notes=["give it a real turn in scene 2"]),
            draft(*GOOD, title="Second"),
            verdict(),
        ]
    )
    graph = await start(model)
    shown = await pause(graph)
    assert shown.script.title == "Second"
    assert shown.refine_outcome == "accepted"
    revision = text_of(model.requests[3])
    assert "give it a real turn in scene 2" in revision
    assert "story: story needs work" in revision
    assert '"title":"First"' in revision.replace(" ", "")  # the previous draft is shown
    out = await answer(graph, {"decision": "approve"})
    result = ScriptResult.model_validate(out["script_result"])
    assert [r.accepted for r in result.drafts[0].rounds] == [False, True]


@pytest.mark.parametrize(
    ("citations", "problem"),
    [(([], [], []), "cites no passage"), (([1], [7], [3]), "scene 2 cites [7]")],
)
async def test_the_validator_rejects_bad_citations_and_the_writer_fixes_them(
    citations: tuple[list[int], ...], problem: str
) -> None:
    model = ScriptedModel([outline(), draft(*citations), draft(*GOOD), verdict()])
    graph = await start(model)
    shown = await pause(graph)
    # The bad draft never reached the critic model: code judged it.
    assert prompts_of(model) == ["plot/outline", WRITE_PROMPT, WRITE_PROMPT, CRITIC_PROMPT]
    assert problem in text_of(model.requests[2])
    assert shown.script.cited() == [1, 2, 3]
    out = await answer(graph, {"decision": "approve"})
    result = ScriptResult.model_validate(out["script_result"])
    first = result.drafts[0].rounds[0]
    assert not first.critic_called
    failed = {s.criterion: s for s in first.scores if not s.passed}
    assert list(failed) == ["citations"]
    assert problem in failed["citations"].notes
    second = result.drafts[0].rounds[1]
    assert first.score is not None
    assert second.score is not None
    assert first.score < second.score


async def test_max_rounds_returns_the_best_draft() -> None:
    model = ScriptedModel(
        [
            outline(),
            draft(*GOOD, title="Weak"),
            verdict("story", "visuals", score=3),
            draft(*GOOD, title="Better"),
            verdict("story", score=5),
            draft([1], [9], [3], title="Broken"),  # wrong citation: judged by code, scores low
        ]
    )
    graph = await start(model, max_rounds=3)
    shown = await pause(graph)
    assert shown.script.title == "Better"
    assert shown.refine_outcome == "max_rounds"
    assert "story: story needs work" in shown.open_problems
    out = await answer(graph, {"decision": "approve"})
    result = ScriptResult.model_validate(out["script_result"])
    assert result.script.title == "Better"
    assert result.drafts[0].best_round == 2
    assert [r.critic_called for r in result.drafts[0].rounds] == [True, True, False]


async def test_a_best_draft_with_unretrieved_citations_is_never_offered() -> None:
    model = ScriptedModel([outline(), draft([1], [9], [3]), draft([8], [2], [3])])
    graph = pipeline(model, InMemorySaver(), max_rounds=2)
    with pytest.raises(ScriptError, match="cited only retrieved passages"):
        await graph.ainvoke(START_STATE, CONFIG, durability="sync")
    assert await pending_approval(graph, CONFIG) is None


async def test_duration_and_must_have_failures_are_fed_back() -> None:
    model = ScriptedModel(
        [
            outline(),
            draft(*GOOD, seconds=20),  # 60 s for a 30 s brief
            json_reply(
                {
                    "title": "No beam",
                    "scenes": [
                        {
                            "duration_s": 30,
                            "visuals": "Rain on the docks; gunfire in the fog.",
                            "narration": "Quiet.",
                            "citations": [1],
                        }
                    ],
                }
            ),
            draft(*GOOD),
            verdict(),
        ]
    )
    graph = await start(model)
    await pause(graph)
    second = text_of(model.requests[2])
    assert "add up to 20 + 20 + 20 = 60 s" in second
    third = text_of(model.requests[3])
    assert "must-have 'the lighthouse beam' does not appear" in third
    assert "must-avoid 'gunfire' appears" in third


# --------------------------------------------------------------------------- the gate


async def test_revise_with_notes_then_approve() -> None:
    model = ScriptedModel(
        [
            outline(),
            draft(*GOOD, title="One"),
            verdict(),
            draft(*GOOD, title="Two"),
            verdict(),
        ]
    )
    graph = await start(model)
    first = await pause(graph)
    await answer(graph, {"decision": "revise", "notes": "Make the ending warmer."})

    second = await pause(graph)
    assert (second.version, second.revisions_left) == (2, 1)
    assert second.script.title == "Two"
    reviewed = f"<reviewed>\n{first.script.model_dump_json()}\n</reviewed>"
    rewrite, judged = text_of(model.requests[3]), text_of(model.requests[4])
    # The writer revises the version the client saw, with the notes; so does the critic.
    for text in (rewrite, judged):
        assert reviewed in text
        assert "- Make the ending warmer." in text
    assert "keep everything the client did not ask to change" in rewrite
    assert "nothing the client did not ask to change may be changed" in judged
    # The writer's revision prompt lists the passages without their text; the critic
    # still gets them in full.
    shown = [s.text for s in first.sources]
    assert '<passage n="1" source=' in rewrite
    assert not any(t in rewrite for t in shown)
    assert all(t in judged for t in shown)

    out = await answer(graph, {"decision": "approve"})
    result = ScriptResult.model_validate(out["script_result"])
    assert result.script == second.script != first.script
    assert result.version == 2
    assert [(r.version, r.decision, r.notes) for r in result.reviews] == [
        (1, "revise", "Make the ending warmer."),
        (2, "approve", None),
    ]
    assert [d.client_notes for d in result.drafts] == [[], ["Make the ending warmer."]]
    assert result.model_calls == 4


async def test_revisions_are_bounded() -> None:
    model = ScriptedModel([outline(), draft(*GOOD), verdict(), draft(*GOOD), verdict()])
    graph = await start(model, max_revisions=1)
    await answer(graph, {"decision": "revise", "notes": "Shorter narration."})
    capped = await pause(graph)
    assert (capped.revisions_left, capped.decisions) == (0, ["approve"])
    with pytest.raises(ValidationError):
        await answer(graph, {"decision": "revise", "notes": "Again."})
    assert await pause(graph) == capped  # still waiting, nothing recorded
    out = await answer(graph, {"decision": "approve"})
    assert ScriptResult.model_validate(out["script_result"]).version == 2


@pytest.mark.parametrize(
    "bad", [{"decision": "revise"}, {"decision": "revise", "notes": "  "}, {"decision": "maybe"}]
)
async def test_an_invalid_decision_is_refused_and_the_pause_kept(bad: dict[str, Any]) -> None:
    model = ScriptedModel([outline(), draft(*GOOD), verdict()])
    graph = await start(model)
    shown = await pause(graph)
    with pytest.raises(ValidationError):
        await answer(graph, bad)
    assert await pause(graph) == shown
    out = await answer(graph, {"decision": "approve"})
    assert ScriptResult.model_validate(out["script_result"]).reviews[0].decision == "approve"


# --------------------------------------------------------------------------- kill / resume


async def test_kill_at_the_gate_and_approve_on_a_rebuilt_graph() -> None:
    """The process dies while the human reads the script; a fresh process (new stages,
    graph and model, same checkpointer) shows the same script without a model call and
    approves exactly that script."""
    saver = InMemorySaver()
    first = ScriptedModel([outline(), draft(*GOOD), verdict("story"), draft(*GOOD), verdict()])
    graph = await start(first, saver)
    shown = await pause(graph)
    calls_before = len(first.requests)
    del graph, first

    second = ScriptedModel([])  # any model call would raise ScriptExhausted
    graph = pipeline(second, saver)
    assert await pause(graph) == shown
    out = await answer(graph, {"decision": "approve"})
    result = ScriptResult.model_validate(out["script_result"])
    assert result.script == shown.script
    assert second.requests == []
    assert result.model_calls == calls_before - 1  # every script call counted once (minus plot)


async def test_a_plain_resume_works_and_a_crash_after_revise_never_reuses_the_answer() -> None:
    """The writer crashes in the pass after a revise; the revise is recorded once, the
    pipeline's snapshot shows no stale pause, and the run continues on a rebuilt graph
    to a new pause that a plain ``Command(resume=...)`` answers."""
    saver = InMemorySaver()
    first = ScriptedModel(
        [outline(), draft(*GOOD), verdict(), RuntimeError("process killed in the writer")]
    )
    graph = await start(first, saver)
    await pause(graph)
    with pytest.raises(RuntimeError, match="process killed"):
        await graph.ainvoke(
            Command(resume={"decision": "revise", "notes": "Add more rain."}),
            CONFIG,
            durability="sync",
        )
    snapshot = await graph.aget_state(CONFIG)
    assert snapshot.interrupts == ()
    assert snapshot.next == ("script_write",)
    del graph, first

    second = ScriptedModel([draft(*GOOD, title="Rainier"), verdict()])
    graph = pipeline(second, saver)
    await graph.ainvoke(None, CONFIG, durability="sync")
    shown = await pause(graph)
    assert (shown.version, shown.script.title) == (2, "Rainier")
    assert "Add more rain." in text_of(second.requests[0])
    out = await graph.ainvoke(Command(resume={"decision": "approve"}), CONFIG, durability="sync")
    result = ScriptResult.model_validate(out["script_result"])
    assert [(r.version, r.decision) for r in result.reviews] == [(1, "revise"), (2, "approve")]
    assert result.script.title == "Rainier"


# --------------------------------------------------------------------------- labels


async def test_requests_carry_stage_run_prompt_and_rubric_labels() -> None:
    model = ScriptedModel([outline(), draft([], [], []), draft(*GOOD), verdict()])
    graph = await start(model)
    await pause(graph)
    source = FilePromptSource(PROMPT_DIR)
    versions = {n: source.get(n).version for n in (WRITE_PROMPT, CRITIC_PROMPT)}
    _, rubric = load_rubric(source)
    script_requests = model.requests[1:]
    assert [(r.metadata["prompt"], r.metadata["refine_round"]) for r in script_requests] == [
        (WRITE_PROMPT, "1"),
        (WRITE_PROMPT, "2"),
        (CRITIC_PROMPT, "2"),
    ]
    for request in script_requests:
        md = request.metadata
        assert md["stage"] == "script"
        assert md["run_id"] == "run-1"
        assert md["prompt_version"] == versions[md["prompt"]]
        assert md["prompt_source"] == "files"
        assert (md["rubric"], md["rubric_version"]) == (RUBRIC_PROMPT, rubric.version)
    assert model.requests[0].metadata["stage"] == "plot"


# --------------------------------------------------------------------------- rubric / checks


def test_the_rubric_is_data_with_a_version() -> None:
    source = FilePromptSource(PROMPT_DIR)
    rubric, rendered = load_rubric(source)
    assert rendered.version == source.get(RUBRIC_PROMPT).version
    assert rubric.for_model().names == list(MODEL_CRITERIA)
    assert rubric.full().names == [
        "duration_fit",
        "citations",
        "must_have_avoid",
        "lengths",
        *MODEL_CRITERIA,
    ]


def test_a_rubric_whose_code_criteria_do_not_match_the_checks_is_refused() -> None:
    text = (
        "criteria:\n"
        "  - {name: duration_fit, judged_by: code, description: d}\n"
        "  - {name: story, judged_by: model, description: s}\n"
    )
    with pytest.raises(ValidationError, match="must be exactly"):
        load_rubric(MemoryPromptSource({RUBRIC_PROMPT: text}))


def script(*items: tuple[int, str, str, list[int]]) -> Script:
    return Script(
        title="t",
        scenes=[Scene(duration_s=d, visuals=v, narration=n, citations=c) for d, v, n, c in items],
    )


def test_duration_bounds() -> None:
    assert duration_bounds(30) == (27, 33)
    assert duration_bounds(5) == (4, 6)
    assert duration_bounds(180) == (162, 198)


def test_checks_pass_for_a_fitting_script() -> None:
    s = script((15, "The lighthouse beams over the docks.", "Night falls.", [1]), (15, "x", "", []))
    passages = [p for p in _passages() if p.number <= 2]
    assert script_checks(s, BRIEF, passages) == {
        "duration_fit": [],
        "citations": [],
        "must_have_avoid": [],
        "lengths": [],
    }


def test_narration_too_long_for_its_scene() -> None:
    assert narration_limit(10) == 28  # 25 words, plus 10% rounded up
    fits = script((10, "the lighthouse beam", " ".join(["word"] * 28), [1]), (20, "x", "", []))
    assert script_checks(fits, BRIEF, _passages())["duration_fit"] == []
    s = script((10, "the lighthouse beam", " ".join(["word"] * 29), [1]), (20, "x", "", []))
    problems = script_checks(s, BRIEF, _passages())
    assert problems["duration_fit"] == [
        "scene 1: 29 words of narration do not fit 10 s (at most 28); shorten it or lengthen "
        "the scene"
    ]


def test_citation_markers_in_text_are_flagged_once() -> None:
    s = script((15, "the lighthouse beam [1]", "", [1]), (15, "x", "as [2, 3] says", [2]))
    assert citation_problems(s, _passages()) == [
        'scenes 1, 2: delete every "[n]" marker from the narration and visuals text; passage '
        'numbers go only in the "citations" list'
    ]


def test_no_passages_retrieved_means_no_citation_is_required() -> None:
    s = script((30, "the lighthouse beam", "", []))
    assert citation_problems(s, []) == []


def _passages() -> list[SourcePassage]:
    return [
        SourcePassage(
            number=n,
            chunk_id=f"doc#{n}",
            source_id="doc",
            title="Doc",
            author=None,
            url=None,
            user_supplied=False,
            location="paragraph 1",
            char_start=0,
            char_end=10,
            text="text",
            query="q",
            rerank_score=None,
        )
        for n in (1, 2, 3)
    ]


@pytest.mark.parametrize(
    ("duration", "beats", "plan"),
    [(30, 3, (3, 10)), (5, 4, (1, 5)), (180, 8, (8, 22)), (45, 4, (4, 11))],
)
def test_scene_plan(duration: int, beats: int, plan: tuple[int, int]) -> None:
    assert scene_plan(duration, beats) == plan


# --------------------------------------------------------------------------- review 1 fixes


def _limits(schema: Any) -> list[str]:
    found: list[str] = []
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key in ("maxLength", "maxItems"):
                found.append(key)
            found += _limits(value)
    elif isinstance(schema, list):
        for value in schema:
            found += _limits(value)
    return found


async def test_no_length_limit_is_sent_to_the_model_and_code_checks_lengths() -> None:
    """A grammar-constrained decoder would cut text at a ``maxLength``; so the schemas
    sent carry none, and an over-long scene is sent back by code with a note."""
    long_visuals = "A long, slow crane shot over the docks in the rain. " * 7  # > 300 chars
    model = ScriptedModel([outline(), draft(*GOOD, extra=long_visuals), draft(*GOOD), verdict()])
    graph = await start(model)
    shown = await pause(graph)
    plot_request, writer_request = model.requests[0], model.requests[1]
    for request in (plot_request, writer_request):
        assert request.output_schema is not None
        assert _limits(request.output_schema.json_schema) == []
    assert prompts_of(model) == ["plot/outline", WRITE_PROMPT, WRITE_PROMPT, CRITIC_PROMPT]
    note = text_of(model.requests[2])
    assert "scene 2: the visuals have" in note
    assert "at most 300 (one or two complete sentences)" in note
    assert all(len(s.visuals) <= 300 for s in shown.script.scenes)


async def test_an_over_long_outline_is_invalid_output_and_asked_again() -> None:
    too_long = {**OUTLINE, "beats": ["x" * 301, *OUTLINE["beats"][1:]]}
    model = ScriptedModel([json_reply(too_long), outline(), draft(*GOOD), verdict()])
    graph = await start(model)
    await pause(graph)
    assert prompts_of(model)[:2] == ["plot/outline", "plot/outline"]  # the repair retry
    state = await graph.aget_state(CONFIG)
    beats = PlotResult.model_validate(state.values["plot_result"]).outline.beats
    assert beats == OUTLINE["beats"]


@pytest.mark.parametrize(
    "first", [draft(*GOOD, seconds=20), draft([1], [9], [3])], ids=["too long", "bad citation"]
)
async def test_a_draft_that_passed_the_code_checks_is_offered_when_the_critic_fails(
    first: ScriptedReply,
) -> None:
    model = ScriptedModel([outline(), first, draft(*GOOD, title="Clean"), refusal()])
    graph = await start(model)
    shown = await pause(graph)
    assert shown.script.title == "Clean"
    assert shown.refine_outcome == "failed"
    out = await answer(graph, {"decision": "approve"})
    result = ScriptResult.model_validate(out["script_result"])
    assert result.drafts[0].best_round == 2


async def test_the_accepted_draft_is_offered_over_an_earlier_draft_with_the_same_score() -> None:
    """Round 1 fails ``visuals`` with a 5 there (its mean equals the accepted round's):
    the accepted round 2 is offered, so ``refine_outcome`` and the draft agree."""
    tied = json_reply(
        {
            "scores": [
                {"criterion": n, "score": 4, "passed": n != "visuals", "notes": "n"}
                for n in MODEL_CRITERIA
            ],
            "revision_notes": ["sharpen the visuals"],
        }
    )
    model = ScriptedModel(
        [outline(), draft(*GOOD, title="Earlier"), tied, draft(*GOOD, title="Accepted"), verdict()]
    )
    graph = await start(model)
    shown = await pause(graph)
    assert shown.refine_outcome == "accepted"
    assert shown.script.title == "Accepted"
    assert shown.open_problems == []
    out = await answer(graph, {"decision": "approve"})
    rounds = ScriptResult.model_validate(out["script_result"]).drafts[0].rounds
    assert rounds[0].score == rounds[1].score  # the tie
    assert [r.accepted for r in rounds] == [False, True]
    assert ScriptResult.model_validate(out["script_result"]).drafts[0].best_round == 2
