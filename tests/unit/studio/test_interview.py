"""The interview stage on ``ScriptedModel``: questions, stopping, defaults, re-asks, the cap,
the interrupt payload, kill-and-resume and labels.

Each model call of the stage is one structured answer, so a script alternates
``extract(...)`` (fields from the request / the last answer) and ``ask(...)`` (the wording
of the next question)."""

from __future__ import annotations

from typing import Any, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import ValidationError

from kit.llm.types import Request
from kit.prompts import FilePromptSource
from kit.runtime import MemoryEventSink, ModelCallFinished
from kit.testing import ScriptedModel, ScriptedReply, json_reply, refusal
from studio.schemas import MAX_DURATION_S, MIN_DURATION_S, BriefDraft, CharacterDraft
from studio.stages.interview import (
    DEFAULT_PROMPT,
    EXTRACT_PROMPT,
    PROMPT_DIR,
    QUESTION_PROMPT,
    BriefUpdate,
    InterviewError,
    InterviewQuestion,
    InterviewResult,
    InterviewStage,
    InterviewStateError,
    apply_update,
    pending_question,
    supported,
)

FULL: dict[str, Any] = {
    "audience": "kids aged 6-9",
    "tone": "playful",
    "style_references": ["Studio Ghibli"],
    "duration_s": 30,
    "aspect_ratio": "16:9",
    "characters": [{"name": "Pip", "description": "a small red fox with a blue scarf"}],
    "must_have": ["a snowy forest"],
    "must_avoid": ["scary scenes"],
}
COMPLETE_REQUEST = (
    "A 30-second, 16:9, playful short in the style of Studio Ghibli, for kids aged 6-9, about "
    "Pip, a small red fox with a blue scarf, in a snowy forest; no scary scenes."
)
SPARSE_REQUEST = "A playful short about a fox, for kids aged 6-9."


def extract(**fields: Any) -> ScriptedReply:
    return json_reply(fields)


def ask(question: str) -> ScriptedReply:
    return json_reply({"question": question})


def stage_on(model: ScriptedModel, **kw: Any) -> InterviewStage:
    return InterviewStage(model, **kw)


async def drive(
    stage: InterviewStage, request: str, answers: list[str], *, thread_id: str = "t", **kw: Any
) -> tuple[list[InterviewQuestion], InterviewResult]:
    """Run the interview, answering each question with the next answer."""
    step = await stage.run(request, thread_id=thread_id, **kw)
    questions: list[InterviewQuestion] = []
    pending = iter(answers)
    while step.question is not None:
        questions.append(step.question)
        step = await stage.resume(thread_id, next(pending))
    assert step.result is not None
    assert next(pending, None) is None, "not every scripted answer was used"
    return questions, step.result


def prompt_names(model: ScriptedModel) -> list[str]:
    return [r.metadata["prompt"] for r in model.requests]


def user_text(request: Request) -> str:
    return request.messages[-1].text


# --------------------------------------------------------------------------- questions


async def test_a_complete_request_needs_no_questions() -> None:
    model = ScriptedModel([extract(**FULL)])
    questions, result = await drive(stage_on(model), COMPLETE_REQUEST, [])
    assert questions == []
    assert result.outcome == "complete"
    assert result.brief is not None
    assert result.brief.request == COMPLETE_REQUEST
    assert result.brief.characters[0].name == "Pip"
    assert result.questions_asked == 0
    assert result.missing == []
    assert result.model_calls == 1
    assert prompt_names(model) == [EXTRACT_PROMPT]


async def test_a_sparse_request_asks_for_each_missing_field_once_in_order() -> None:
    model = ScriptedModel(
        [
            extract(audience="kids aged 6-9", tone="playful"),
            ask("Which visual style should it have?"),
            extract(style_references=["Studio Ghibli"]),
            ask("How long, in seconds?"),
            extract(duration_s=30),
            ask("Landscape, vertical or square?"),
            extract(aspect_ratio="16:9"),
            ask("Who is in it?"),
            extract(characters=FULL["characters"]),
            ask("Anything that must be in it?"),
            extract(must_have=["a snowy forest"]),
            ask("Anything to keep out?"),
            extract(must_avoid=[]),
        ]
    )
    answers = [
        "Like Studio Ghibli",
        "30 seconds",
        "landscape",
        "Pip, a small red fox with a blue scarf",
        "a snowy forest",
        "nothing in particular",
    ]
    questions, result = await drive(stage_on(model), SPARSE_REQUEST, answers)

    assert [q.field for q in questions] == [
        "style_references",
        "duration_s",
        "aspect_ratio",
        "characters",
        "must_have",
        "must_avoid",
    ]
    assert [q.number for q in questions] == [1, 2, 3, 4, 5, 6]
    assert all(q.missing[0].field == q.field and q.reason is None for q in questions)
    assert result.outcome == "complete"
    assert result.brief is not None
    assert result.brief.must_avoid == []
    assert [qa.answer for qa in result.transcript] == answers
    assert [qa.question for qa in result.transcript] == [q.question for q in questions]
    assert result.model_calls == 13
    # The question prompt names the field code picked; the extract prompt shows the Q&A.
    phrase_requests = [r for r in model.requests if r.metadata["prompt"] == QUESTION_PROMPT]
    assert 'asks only for the field "style_references"' in user_text(phrase_requests[0])
    last_extract = model.requests[-1]
    assert "You asked about must_avoid: Anything to keep out?" in user_text(last_extract)
    assert "Client's answer: nothing in particular" in user_text(last_extract)


async def test_a_field_already_given_is_never_asked() -> None:
    model = ScriptedModel(
        [
            extract(
                audience="kids",
                tone="playful",
                duration_s=30,
                characters=FULL["characters"],
                must_have=["a snowy forest"],
            ),
            ask("Which visual style?"),
            # The answer also gives the aspect ratio and the things to avoid.
            extract(style_references=["paper cut-out"], aspect_ratio="9:16", must_avoid=["text"]),
        ]
    )
    questions, result = await drive(
        stage_on(model), COMPLETE_REQUEST, ["paper cut-out, vertical for phones, no text on screen"]
    )
    assert [q.field for q in questions] == ["style_references"]
    assert result.outcome == "complete"
    assert result.brief is not None
    assert result.brief.aspect_ratio == "9:16"


async def test_you_decide_records_a_proposed_default() -> None:
    model = ScriptedModel(
        [
            extract(**{**FULL, "duration_s": None}),
            ask("How long should it be?"),
            extract(client_leaves_it_to_you=True),
            json_reply({"duration_s": 30}),  # the default proposal
        ]
    )
    questions, result = await drive(stage_on(model), COMPLETE_REQUEST, ["you decide"])
    assert [q.field for q in questions] == ["duration_s"]
    assert result.outcome == "complete"
    assert result.defaulted == ["duration_s"]
    assert result.brief is not None
    assert result.brief.duration_s == 30
    assert prompt_names(model)[-1] == DEFAULT_PROMPT
    assert 'The client left "duration_s" to you' in user_text(model.requests[-1])


async def test_an_invalid_answer_is_asked_again_with_the_reason() -> None:
    model = ScriptedModel(
        [
            extract(**{**FULL, "duration_s": None}),
            ask("How long should it be?"),
            extract(duration_s=180),
            ask("3 minutes is too long; up to 60 seconds. How long?"),
            extract(duration_s=45),
        ]
    )
    questions, result = await drive(stage_on(model), COMPLETE_REQUEST, ["three minutes", "45 s"])
    assert [q.field for q in questions] == ["duration_s", "duration_s"]
    assert questions[0].reason is None
    reason = "duration (seconds): must be at most 60 (got 180)"
    assert questions[1].reason == reason
    assert questions[1].missing[0].kind == "invalid"
    # The model was told why, so it can say so in the question.
    assert reason in user_text(model.requests[3])
    assert result.outcome == "complete"
    assert result.brief is not None
    assert result.brief.duration_s == 45
    assert result.transcript[1].reason == reason


def test_the_prompts_state_the_allowed_duration() -> None:
    source = FilePromptSource(PROMPT_DIR)
    text = source.get(QUESTION_PROMPT).render(request="r", brief="{}", field="tone", reason=None)
    assert f"length in whole seconds ({MIN_DURATION_S} to {MAX_DURATION_S})" in text.text


async def test_an_answer_that_gives_nothing_is_asked_again() -> None:
    model = ScriptedModel(
        [
            extract(**{**FULL, "tone": None}),
            ask("What mood?"),
            extract(),
            ask("Sorry, what mood should it have?"),
            extract(tone="cosy"),
        ]
    )
    questions, result = await drive(stage_on(model), COMPLETE_REQUEST, ["hmm", "cosy"])
    assert [q.field for q in questions] == ["tone", "tone"]
    assert questions[1].reason == "tone: not given"
    assert result.outcome == "complete"


async def test_the_question_cap_returns_a_typed_incomplete_outcome() -> None:
    model = ScriptedModel(
        [
            extract(audience="kids"),
            ask("What mood?"),
            extract(),
            ask("What mood, again?"),
            extract(),
        ]
    )
    questions, result = await drive(
        stage_on(model, max_questions=2), SPARSE_REQUEST, ["dunno", "no idea"]
    )
    assert len(questions) == 2
    assert result.outcome == "incomplete"
    assert result.brief is None
    assert [p.field for p in result.missing] == [
        "tone",
        "style_references",
        "duration_s",
        "aspect_ratio",
        "characters",
        "must_have",
        "must_avoid",
    ]
    assert result.draft.audience == "kids"
    assert result.questions_asked == 2
    # The incomplete result round-trips as JSON (what the graph state stores).
    assert InterviewResult.model_validate_json(result.model_dump_json()) == result


async def test_a_model_that_fails_raises_and_the_step_can_be_retried() -> None:
    model = ScriptedModel([refusal()])
    stage = stage_on(model)
    with pytest.raises(InterviewError, match="refusal"):
        await stage.run(COMPLETE_REQUEST, thread_id="t")
    retry = stage_on(ScriptedModel([extract(**FULL)]), checkpointer=stage.graph.checkpointer)
    step = await retry.resume("t")
    assert step.result is not None
    assert step.result.outcome == "complete"


# --------------------------------------------------------------------------- the interrupt


async def test_the_interrupt_payload_and_resume() -> None:
    model = ScriptedModel(
        [
            extract(**{**FULL, "aspect_ratio": None}),
            ask("Landscape or vertical?"),
            extract(aspect_ratio="9:16"),
        ]
    )
    stage = stage_on(model)
    await stage.run(COMPLETE_REQUEST, thread_id="t")
    snapshot = await stage.graph.aget_state({"configurable": {"thread_id": "t"}})
    (pending,) = snapshot.interrupts
    assert pending.value == {
        "type": "interview_question",
        "field": "aspect_ratio",
        "question": "Landscape or vertical?",
        "reason": None,
        "number": 1,
        "max_questions": 10,
        "missing": [
            {"field": "aspect_ratio", "kind": "missing", "message": "aspect ratio: not given"}
        ],
    }
    assert pending.response_schema == {"type": "string", "minLength": 1, "maxLength": 2000}

    # An empty answer is rejected inside interrupt() and not recorded: ask again.
    with pytest.raises(ValidationError):
        await stage.resume("t", "   ")
    again = await stage.current("t")
    assert again.question is not None
    assert again.question.question == "Landscape or vertical?"

    # A plain LangGraph resume works too (what a pipeline / UI does).
    await stage.graph.ainvoke(
        Command(resume="  vertical  "), {"configurable": {"thread_id": "t"}}, durability="sync"
    )
    done = await stage.current("t")
    assert done.result is not None
    assert done.result.transcript[0].answer == "vertical"  # validated and stripped
    assert "Client's answer: vertical" in user_text(model.requests[-1])


# --------------------------------------------------------------------------- kill and resume


async def test_kill_and_resume_mid_interview_on_a_rebuilt_stage() -> None:
    """A process answers one question and dies at the second; a fresh process (new stage,
    graph and model, same checkpointer) shows the same pending question without a model
    call, takes the answer and finishes; nothing is asked twice."""
    saver = InMemorySaver()
    first = ScriptedModel(
        [
            extract(**{**FULL, "tone": None, "duration_s": None}),
            ask("What mood?"),
            extract(tone="cosy"),
            ask("How long?"),
        ]
    )
    stage = stage_on(first, checkpointer=saver)
    step = await stage.run(COMPLETE_REQUEST, thread_id="t", run_id="run-1")
    assert step.question is not None
    assert step.question.field == "tone"
    step = await stage.resume("t", "cosy")
    assert step.question is not None
    assert step.question.field == "duration_s"
    del stage, first  # the process dies while the user reads question 2

    second = ScriptedModel([extract(duration_s=40)])
    reborn = stage_on(second, checkpointer=saver)
    pending = await reborn.current("t")
    assert pending.question == step.question
    assert second.requests == []
    done = await reborn.resume("t", "40 seconds")
    assert done.result is not None
    assert done.result.outcome == "complete"
    assert [qa.field for qa in done.result.transcript] == ["tone", "duration_s"]
    assert done.result.draft.tone == "cosy"
    assert done.result.run_id == "run-1"
    assert done.result.model_calls == 5  # 4 before the kill, 1 after: nothing re-run
    assert [r.metadata["prompt"] for r in second.requests] == [EXTRACT_PROMPT]


async def test_kill_during_a_model_call_reruns_only_that_call() -> None:
    saver = InMemorySaver()
    first = ScriptedModel(
        [
            extract(**{**FULL, "tone": None}),
            ask("What mood?"),
            RuntimeError("process killed during the extraction call"),
        ]
    )
    stage = stage_on(first, checkpointer=saver)
    await stage.run(COMPLETE_REQUEST, thread_id="t")
    with pytest.raises(RuntimeError, match="process killed"):
        await stage.resume("t", "cosy")
    del stage, first

    second = ScriptedModel([extract(tone="cosy")])
    reborn = stage_on(second, checkpointer=saver)
    mid_step = await reborn.current("t")
    assert mid_step.question is None
    assert mid_step.result is None
    done = await reborn.resume("t")  # no answer: continue from the checkpoint
    assert done.result is not None
    assert done.result.outcome == "complete"
    assert [qa.answer for qa in done.result.transcript] == ["cosy"]  # the answer was kept
    assert "Client's answer: cosy" in user_text(second.requests[0])


# --------------------------------------------------------------------------- pipeline node


class Pipeline(TypedDict, total=False):
    run_id: str
    interview_request: str
    interview_result: dict[str, Any] | None
    after: str


def pipeline(stage: InterviewStage, saver: InMemorySaver) -> Any:
    async def next_stage(state: Pipeline) -> dict[str, Any]:
        result = InterviewResult.model_validate(state.get("interview_result"))
        return {"after": f"{result.outcome}:{result.questions_asked}"}

    g: StateGraph[Any, Any, Any, Any] = StateGraph(Pipeline)
    g.add_node("interview", stage.as_node())
    g.add_node("next_stage", next_stage)
    g.add_edge(START, "interview")
    g.add_edge("interview", "next_stage")
    g.add_edge("next_stage", END)
    return g.compile(checkpointer=saver)


async def test_the_stage_runs_as_a_node_of_a_pipeline_and_resumes_after_a_rebuild() -> None:
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": "p"}}
    first = ScriptedModel([extract(**{**FULL, "tone": None}), ask("What mood?")])
    graph = pipeline(stage_on(first), saver)
    await graph.ainvoke(
        {"interview_request": COMPLETE_REQUEST, "run_id": "pipe-1"}, config, durability="sync"
    )
    pending = await pending_question(graph, config)
    assert pending is not None
    assert pending.question.field == "tone"
    assert pending.interrupt_id == (await graph.aget_state(config)).interrupts[0].id
    del graph, first

    second = ScriptedModel([extract(tone="cosy")])
    graph = pipeline(stage_on(second), saver)
    pending = await pending_question(graph, config)
    assert pending is not None
    out = await graph.ainvoke(pending.resume("cosy"), config, durability="sync")
    assert out["after"] == "complete:1"
    assert await pending_question(graph, config) is None
    result = InterviewResult.model_validate(out["interview_result"])
    assert result.run_id == "pipe-1"
    assert second.requests[0].metadata["run_id"] == "pipe-1"


async def test_pipeline_a_failed_step_after_an_answer_never_reuses_that_answer() -> None:
    """The step after an answer stops (here a model error; a killed process is the same)
    and the run is continued with ``ainvoke(None)``: the next question is shown, not
    answered with the previous answer, and each answer is recorded once."""
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": "p"}}
    base = {**FULL, "tone": None, "duration_s": None}
    first = ScriptedModel(
        [extract(**base), ask("What mood?"), RuntimeError("provider error during extract")]
    )
    graph = pipeline(stage_on(first), saver)
    await graph.ainvoke({"interview_request": COMPLETE_REQUEST}, config, durability="sync")
    pending = await pending_question(graph, config)
    assert pending is not None
    with pytest.raises(InterviewError, match="provider error"):
        await graph.ainvoke(pending.resume("cosy"), config, durability="sync")
    # The parent's snapshot still lists the answered question; the stage's own does not.
    assert (await graph.aget_state(config)).interrupts[0].value["field"] == "tone"
    assert await pending_question(graph, config) is None
    del graph, first

    second = ScriptedModel([extract(tone="cosy"), ask("How long?"), extract(duration_s=40)])
    graph = pipeline(stage_on(second), saver)
    await graph.ainvoke(None, config, durability="sync")  # continue the stopped step
    pending = await pending_question(graph, config)
    assert pending is not None
    assert (pending.question.field, pending.question.number) == ("duration_s", 2)
    out = await graph.ainvoke(pending.resume("40 seconds"), config, durability="sync")
    result = InterviewResult.model_validate(out["interview_result"])
    assert [(qa.number, qa.field, qa.answer) for qa in result.transcript] == [
        (1, "tone", "cosy"),
        (2, "duration_s", "40 seconds"),
    ]
    assert result.outcome == "complete"


async def test_run_refuses_a_thread_that_already_has_an_interview() -> None:
    model = ScriptedModel(
        [extract(**{**FULL, "tone": None}), ask("What mood?"), extract(tone="cosy")]
    )
    stage = stage_on(model)
    await stage.run(COMPLETE_REQUEST, thread_id="t")
    with pytest.raises(InterviewStateError, match=r"resume\(\)"):
        await stage.run(COMPLETE_REQUEST, thread_id="t")
    step = await stage.resume("t", "cosy")  # the interview is intact
    assert step.result is not None
    assert [qa.answer for qa in step.result.transcript] == ["cosy"]
    with pytest.raises(InterviewStateError):
        await stage.run(COMPLETE_REQUEST, thread_id="t")  # finished threads too


async def test_an_answer_with_no_pending_question_is_refused() -> None:
    saver = InMemorySaver()
    first = ScriptedModel(
        [extract(**{**FULL, "tone": None}), ask("What mood?"), RuntimeError("killed")]
    )
    stage = stage_on(first, checkpointer=saver)
    await stage.run(COMPLETE_REQUEST, thread_id="t")
    with pytest.raises(RuntimeError, match="killed"):
        await stage.resume("t", "cosy")
    reborn = stage_on(ScriptedModel([extract(tone="cosy")]), checkpointer=saver)
    with pytest.raises(InterviewStateError, match="no pending question"):
        await reborn.resume("t", "cosy, again")
    done = await reborn.resume("t")
    assert done.result is not None
    assert [qa.answer for qa in done.result.transcript] == ["cosy"]


# --------------------------------------------------------------------------- labels


async def test_requests_carry_the_stage_label_and_the_prompt_identity() -> None:
    sink = MemoryEventSink()
    model = ScriptedModel(
        [extract(**{**FULL, "tone": None}), ask("What mood?"), extract(tone="cosy")]
    )
    _, result = await drive(stage_on(model, sinks=[sink]), COMPLETE_REQUEST, ["cosy"], run_id="r-7")
    source = FilePromptSource(PROMPT_DIR)
    versions = {name: source.get(name).version for name in (EXTRACT_PROMPT, QUESTION_PROMPT)}
    assert [r.metadata["prompt"] for r in model.requests] == [
        EXTRACT_PROMPT,
        QUESTION_PROMPT,
        EXTRACT_PROMPT,
    ]
    for request in model.requests:
        md = request.metadata
        assert md["stage"] == "interview"
        assert md["run_id"] == "r-7"
        assert md["prompt_version"] == versions[md["prompt"]]
        assert md["prompt_source"] == "files"
    assert [(p.name, p.version) for p in result.prompts] == list(versions.items())
    assert result.stage == "interview"
    assert result.usage.total_tokens > 0
    finished = [e for e in sink.events if isinstance(e, ModelCallFinished)]
    assert len(finished) == 3
    assert {e.stage for e in finished} == {"interview"}


# --------------------------------------------------------------------------- merging


def test_apply_update_replaces_given_fields_and_tracks_defaults() -> None:
    draft = BriefDraft(request="r", tone="calm", style_references=["a"])
    merged, defaulted = apply_update(
        draft,
        [],
        BriefUpdate(
            tone="", style_references=["pastel", "Wes Anderson"], client_leaves_it_to_you=True
        ),
        asked="duration_s",
        said="you decide, but pastel and like Wes Anderson",
        proposal=BriefUpdate(duration_s=30, tone="proposed, ignored"),
    )
    assert merged.tone == "calm"  # an empty string is "not given"; a proposal is only read
    assert merged.style_references == [
        "pastel",
        "Wes Anderson",
    ]  # for the asked field; lists replaced whole
    assert merged.duration_s == 30
    assert defaulted == ["duration_s"]
    # The user later gives the field themselves: no longer defaulted.
    merged, defaulted = apply_update(
        merged, defaulted, BriefUpdate(duration_s=20), asked="tone", said="20 seconds"
    )
    assert merged.duration_s == 20
    assert defaulted == []
    # A delegation without a proposed value records nothing.
    _, defaulted = apply_update(
        merged, [], BriefUpdate(client_leaves_it_to_you=True), asked="tone", proposal=None
    )
    assert defaulted == []


def test_none_and_you_decide_count_only_for_the_field_just_asked() -> None:
    """A model fills ``[]`` in for fields nobody mentioned; only the answer to that
    field's own question may say "there are none" or "you decide"."""
    said = "cosy, 30 seconds, no characters, nothing to avoid"
    update = BriefUpdate(tone="cosy", characters=[], must_avoid=[], duration_s=30)
    merged, defaulted = apply_update(BriefDraft(request="r"), [], update, said=said)
    assert (merged.tone, merged.duration_s) == ("cosy", 30)
    assert merged.characters is None
    assert merged.must_avoid is None
    merged, _ = apply_update(BriefDraft(request="r"), [], update, asked="must_avoid", said=said)
    assert merged.must_avoid == []
    assert merged.characters is None
    # The initial request cannot delegate: the flag is ignored without an asked field.
    flagged = BriefUpdate(tone="cosy", client_leaves_it_to_you=True)
    _, defaulted = apply_update(BriefDraft(request="r"), [], flagged, said="cosy")
    assert defaulted == []


PROMPT_WORDS = InterviewStage(ScriptedModel()).prompt_words


@pytest.mark.parametrize(
    ("name", "value", "said", "ok"),
    [
        ("audience", "kids aged 6 to 9", "It's for kids, aged 6 to 9.", True),
        ("audience", "who the video is for", "I need a video for my bakery.", False),
        ("tone", "the mood", "A video about the mood in our office.", False),
        ("tone", "upbeat", "A video for my bakery.", False),
        ("style_references", ["film noir"], "A film noir short.", True),
        ("style_references", ["list of visual styles"], "Some visual styles.", False),
        ("must_have", ["lighthouse", "ocean view"], "A lighthouse keeper's cat.", False),
        ("must_have", ["lighthouse"], "A lighthouse keeper's cat.", True),
        ("characters", [CharacterDraft(name="Pip", description="x")], "about Pip", True),
        ("characters", [CharacterDraft(name="Whiskers", description="x")], "a cat", False),
        ("duration_s", 45, "a 45-second clip", True),
        ("duration_s", 60, "half a minute", True),
        ("duration_s", 60, "a short video", False),
        ("aspect_ratio", "9:16", "vertical, for phones", True),
        ("aspect_ratio", "9:16", "for Instagram", False),
    ],
)
def test_a_value_not_stated_in_the_message_is_not_accepted_unasked(
    name: str, value: Any, said: str, ok: bool
) -> None:
    assert supported(name, value, said, PROMPT_WORDS) is ok
    update = BriefUpdate.model_validate({name: value})
    merged, _ = apply_update(
        BriefDraft(request=said), [], update, said=said, prompt_words=PROMPT_WORDS
    )
    kept = getattr(merged, name)
    if ok:
        assert kept == getattr(update, name)
    else:  # dropped, or (lists) only the backed items kept
        assert kept != getattr(update, name)


def test_list_items_are_kept_one_by_one_and_made_up_ones_dropped() -> None:
    """The model pads a stated list with items of its own (seen on qwen3:8b)."""
    said = "A noir detective short, black and white, for adults."
    padded = ["film noir", "black and white cinematography", "chiaroscuro lighting"]
    update = BriefUpdate(
        style_references=padded,
        audience="adults who love classic cinema",  # 1 of 4 own words stated
        must_have=["rainy streets", "detective office"],  # nothing stated: dropped whole
        characters=[
            CharacterDraft(name="The Detective", description="made-up look"),
            CharacterDraft(name="Femme Fatale", description="made up"),
        ],
    )
    merged, _ = apply_update(
        BriefDraft(request=said), [], update, said=said, prompt_words=PROMPT_WORDS
    )
    assert merged.style_references == ["film noir"]
    assert merged.audience is None
    assert merged.must_have is None
    assert [c.name for c in merged.characters or []] == ["The Detective"]


async def test_a_copied_field_description_is_dropped_and_asked_about() -> None:
    """Vague request: the model fills fields with the prompt's own descriptions."""
    model = ScriptedModel(
        [
            extract(**{**FULL, "audience": "who the video is for", "tone": "the mood"}),
            ask("Who is it for?"),
            extract(audience="kids aged 6-9"),
            ask("What mood?"),
            extract(tone="playful"),
        ]
    )
    questions, result = await drive(
        stage_on(model),
        COMPLETE_REQUEST.replace("for kids aged 6-9", "for the video"),
        ["kids aged 6-9", "playful"],
    )
    assert [q.field for q in questions] == ["audience", "tone"]
    assert result.brief is not None
    assert result.brief.audience == "kids aged 6-9"


async def test_an_empty_list_in_the_request_extraction_is_asked_about() -> None:
    model = ScriptedModel(
        [
            extract(**{**FULL, "characters": []}),
            ask("Who appears in the video?"),
            extract(characters=[]),
        ]
    )
    questions, result = await drive(stage_on(model), COMPLETE_REQUEST, ["nobody, just scenery"])
    assert [q.field for q in questions] == ["characters"]
    assert result.brief is not None
    assert result.brief.characters == []
