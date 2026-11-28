"""The storyboard stage on ``ScriptedModel``: the character bible and its check, the
per-scene fan-out with ``Send`` (parallel, isolated context), the single-writer merge,
the continuity validator and its feedback to the faulty scenes only, the approval gate,
durability of the fan-out, and the labels.

The graph under test is the stage alone (:meth:`StoryboardStage.builder`) on an
``InMemorySaver``, started from an approved script of three 10-second scenes. Replies are
computed per request (:func:`responder`): the parallel workers call the model in any
order, so each answer is chosen by the request's ``scene`` / ``continuity_round`` labels.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from kit.llm.types import Request, Usage
from kit.testing import ScriptedModel, ScriptedReply, json_reply, refusal
from studio.schemas import CharacterBible, CreativeBrief, SceneShots, Script, ShotDraft
from studio.stages.common import words
from studio.stages.script import ScriptResult
from studio.stages.storyboard import (
    APPROVAL_INTERRUPT_TYPE,
    BIBLE_PROMPT,
    MAX_SHOTS,
    SHOTS_PROMPT,
    STAGE,
    StoryboardApproval,
    StoryboardError,
    StoryboardResult,
    StoryboardStage,
    bible_problems,
    continuity_problems,
    merge_shots,
    pending_storyboard_approval,
    shot_plan,
)
from tests.unit.studio.stage_fakes import BRIEF, interview_result
from tests.unit.studio.test_script import _limits

CONFIG: Any = {"configurable": {"thread_id": "run-1"}}
CAT = "Inspector Whiskers"

SCRIPT = Script.model_validate(
    {
        "title": "The Key at the Docks",
        "scenes": [
            {
                "duration_s": 10,
                "visuals": "Rain on the docks at night; the lighthouse beam sweeps the fog.",
                "narration": "The docks keep their secrets.",
                "citations": [],
            },
            {
                "duration_s": 10,
                "visuals": "Low-key light, slanted shadows; a key glints in a puddle.",
                "narration": "But the beam never lies.",
                "citations": [],
            },
            {
                "duration_s": 10,
                "visuals": "Slow push-in on his face as he lifts the key.",
                "narration": "Case closed, almost.",
                "citations": [],
            },
        ],
    }
)
SETTINGS = {1: "the docks at night", 2: "a puddle on the quay", 3: "the end of the pier"}


def script_result() -> dict[str, Any]:
    return ScriptResult(
        script=SCRIPT,
        sources=[],
        version=1,
        drafts=[],
        reviews=[],
        run_id="run-1",
        usage=Usage(),
        model_calls=0,
        prompts=[],
    ).model_dump(mode="json")


START: Any = {
    "run_id": "run-1",
    "interview_result": interview_result(),
    "script_result": script_result(),
}

BIBLE = {
    "style": "Film noir, black and white, hard low-key light.",
    "characters": [{"name": CAT, "role": "the detective", "look": "a grey tabby in a trench coat"}],
}


def shots(scene: int, **change: Any) -> dict[str, Any]:
    """Two 5-second shots for ``scene`` that pass every check (``change`` edits shot 2)."""
    words = SCRIPT.scenes[scene - 1].narration.split()
    half = len(words) // 2
    base = {
        "characters": [CAT],
        "setting": SETTINGS[scene],
        "action": f"{CAT} looks around.",
        "image_prompt": f"{CAT} on {SETTINGS[scene]}, rain, lighthouse beam",
    }
    first = {**base, "duration_s": 5, "framing": "wide shot", "narration": " ".join(words[:half])}
    second = {
        **base,
        "duration_s": 5,
        "framing": "close-up",
        "narration": " ".join(words[half:]),
        **change,
    }
    return {"shots": [first, second]}


Answer = Callable[[int, int], dict[str, Any] | ScriptedReply]
"""(scene, round) → the worker's answer."""


def responder(
    bibles: list[dict[str, Any]] | None = None, answer: Answer | None = None
) -> Callable[[Request], ScriptedReply]:
    """Bible calls get ``bibles`` in order (the last repeats); a worker gets
    ``answer(scene, round)`` (default: :func:`shots`)."""
    queue = list(bibles or [BIBLE])

    def respond(request: Request) -> ScriptedReply:
        prompt = request.metadata["prompt"]
        if prompt == BIBLE_PROMPT:
            return json_reply(queue.pop(0) if len(queue) > 1 else queue[0])
        assert prompt == SHOTS_PROMPT, prompt
        scene, round_ = int(request.metadata["scene"]), int(request.metadata["continuity_round"])
        value = (answer or (lambda s, _r: shots(s)))(scene, round_)
        return value if isinstance(value, ScriptedReply) else json_reply(value)

    return respond


def model(respond: Callable[[Request], ScriptedReply] | None = None, **kw: Any) -> ScriptedModel:
    return ScriptedModel([respond or responder()] * 60, **kw)


async def start(m: ScriptedModel, saver: InMemorySaver | None = None, **kw: Any) -> Any:
    graph = StoryboardStage(m, **kw).builder().compile(checkpointer=saver or InMemorySaver())
    await graph.ainvoke(START, CONFIG, durability="sync")
    return graph


async def pause(graph: Any) -> StoryboardApproval:
    pending = await pending_storyboard_approval(graph, CONFIG)
    assert pending is not None, "the storyboard stage is not waiting for approval"
    return pending.approval


async def answer(graph: Any, decision: dict[str, Any]) -> dict[str, Any]:
    pending = await pending_storyboard_approval(graph, CONFIG)
    assert pending is not None
    return await graph.ainvoke(pending.resume(decision), CONFIG, durability="sync")


def shot_requests(m: ScriptedModel) -> list[Request]:
    return [r for r in m.requests if r.metadata["prompt"] == SHOTS_PROMPT]


def text_of(request: Request) -> str:
    return request.messages[-1].text


# --------------------------------------------------------------------------- the stage


async def test_bible_fan_out_merge_and_approval() -> None:
    m = model()
    graph = await start(m)
    shown = await pause(graph)
    assert shown.type == APPROVAL_INTERRUPT_TYPE
    assert (shown.version, shown.revisions_left, shown.decisions) == (1, 2, ["approve", "revise"])
    assert shown.continuity_passed
    assert (shown.rounds, shown.open_problems) == (1, [])
    assert (shown.total_duration_s, shown.script_duration_s) == (30, 30)
    board = shown.storyboard
    assert board.bible == CharacterBible.model_validate(BIBLE)
    assert [s.id for s in board.shots] == [
        "sc01-sh01",
        "sc01-sh02",
        "sc02-sh01",
        "sc02-sh02",
        "sc03-sh01",
        "sc03-sh02",
    ]
    assert [s.scene for s in board.shots] == [1, 1, 2, 2, 3, 3]
    prompts = [r.metadata["prompt"] for r in m.requests]
    assert prompts == [BIBLE_PROMPT, SHOTS_PROMPT, SHOTS_PROMPT, SHOTS_PROMPT]
    assert sorted(int(r.metadata["scene"]) for r in shot_requests(m)) == [1, 2, 3]

    out = await answer(graph, {"decision": "approve"})
    result = StoryboardResult.model_validate(out["storyboard_result"])
    assert result.storyboard == board  # approved = shown
    assert (result.version, result.run_id, result.stage) == (1, "run-1", STAGE)
    assert result.model_calls == 4
    assert result.usage.total_tokens > 0
    assert {p.name for p in result.prompts} == {BIBLE_PROMPT, SHOTS_PROMPT}
    assert await pending_storyboard_approval(graph, CONFIG) is None


async def test_the_shot_writers_run_in_parallel() -> None:
    """Every worker's request is sent before the first one is answered."""
    in_flight: list[int] = []
    m: ScriptedModel

    def answer_(scene: int, round_: int) -> dict[str, Any]:
        in_flight.append(len(shot_requests(m)))
        return shots(scene)

    m = model(responder(answer=answer_), delay_s=0.05)
    await start(m)
    assert in_flight[0] == 3


async def test_each_worker_sees_only_its_scene_and_its_neighbours_visuals() -> None:
    m = model()
    await start(m)
    by_scene = {int(r.metadata["scene"]): text_of(r) for r in shot_requests(m)}
    first, middle, last = by_scene[1], by_scene[2], by_scene[3]
    assert SCRIPT.scenes[0].narration in first
    assert SCRIPT.scenes[1].visuals in first  # the next scene's visuals
    for other in (SCRIPT.scenes[1].narration, SCRIPT.scenes[2].visuals, SCRIPT.scenes[2].narration):
        assert other not in first
    assert SCRIPT.scenes[0].visuals in middle
    assert SCRIPT.scenes[2].visuals in middle
    assert SCRIPT.scenes[0].narration not in middle
    assert "this is the first scene" in first
    assert "this is the last scene" in last
    assert SCRIPT.title not in middle  # not the script, not the brief
    assert BRIEF.request not in middle
    assert "a grey tabby in a trench coat" in middle  # the bible's look
    assert "gunfire" in middle  # must-avoid
    assert "Suggested: 2 shot(s)" in middle
    for text in by_scene.values():
        assert len(text) < 3500  # ~1,000 tokens: small next to a 4,096-token context


async def test_continuity_problems_go_back_only_to_the_faulty_scene() -> None:
    def answer_(scene: int, round_: int) -> dict[str, Any]:
        if scene == 2 and round_ == 1:
            return shots(2, duration_s=9, framing="wide shot", narration="the beam lies")
        return shots(scene)

    m = model(responder(answer=answer_))
    graph = await start(m)
    shown = await pause(graph)
    assert shown.continuity_passed
    assert shown.rounds == 2
    rounds = [
        (int(r.metadata["continuity_round"]), int(r.metadata["scene"])) for r in shot_requests(m)
    ]
    assert sorted(rounds) == [(1, 1), (1, 2), (1, 3), (2, 2)]
    retry = text_of(shot_requests(m)[-1])
    assert "Your previous shots for this scene:" in retry
    assert "add up to 5 + 9 = 14 s, but the scene lasts 10 s (9-11 s is fine)" in retry
    assert "lasts 9 s; each shot lasts 2 to 8 s" in retry
    assert "word for word: 'But the beam never lies.'" in retry
    assert "shots sc02-sh01 and sc02-sh02 have the same framing ('wide shot')" in retry
    out = await answer(graph, {"decision": "approve"})
    result = StoryboardResult.model_validate(out["storyboard_result"])
    [draft] = result.drafts
    assert [r.scenes_run for r in draft.rounds] == [[1, 2, 3], [2]]
    assert list(draft.rounds[0].problems) == [2]
    assert draft.rounds[1].problems == {}
    assert result.model_calls == 5


async def test_rounds_are_bounded_and_the_last_problems_are_shown() -> None:
    def answer_(scene: int, round_: int) -> dict[str, Any]:
        return shots(scene, characters=["Mrs Mop"]) if scene == 3 else shots(scene)

    m = model(responder(answer=answer_))
    graph = await start(m, max_rounds=2)
    shown = await pause(graph)
    assert not shown.continuity_passed
    assert shown.rounds == 2
    assert len(shot_requests(m)) == 3 + 1
    assert shown.open_problems == [
        f"scene 3: shot sc03-sh02 lists 'Mrs Mop', who is not in the character bible "
        f"(characters: {CAT})",
        f"scene 3: shot sc03-sh02 names {CAT!r} in its action or image prompt but does not "
        "list them in characters",
    ]


async def test_a_failed_worker_stops_the_run_and_only_it_is_run_again() -> None:
    """A worker's call fails (a killed process inside the fan-out leaves the same
    checkpoint): the finished workers' pieces are saved as pending writes, so
    continuing runs only the failed worker."""
    saver = InMemorySaver()

    def failing(scene: int, round_: int) -> dict[str, Any] | ScriptedReply:
        return refusal("no") if scene == 2 else shots(scene)

    first = model(responder(answer=failing))
    with pytest.raises(StoryboardError, match="storyboard-scene-2"):
        await start(first, saver)
    assert len(shot_requests(first)) == 3

    second = model()
    graph = StoryboardStage(second).builder().compile(checkpointer=saver)
    await graph.ainvoke(None, CONFIG, durability="sync")
    assert [r.metadata["prompt"] for r in second.requests] == [SHOTS_PROMPT]
    assert second.requests[0].metadata["scene"] == "2"
    shown = await pause(graph)
    assert shown.continuity_passed
    assert [s.scene for s in shown.storyboard.shots] == [1, 1, 2, 2, 3, 3]


async def test_a_failed_feedback_call_keeps_the_scenes_earlier_shots() -> None:
    """A worker that fails in a later round does not stop the run: the scene keeps its
    round-1 shots, the failure is one of its problems, and the rounds stay bounded."""

    def answer_(scene: int, round_: int) -> dict[str, Any] | ScriptedReply:
        if scene == 2:
            return shots(2, duration_s=9) if round_ == 1 else refusal("no")
        return shots(scene)

    m = model(responder(answer=answer_))
    shown = await pause(await start(m))
    assert shown.rounds == 3
    assert not shown.continuity_passed
    assert [s.duration_s for s in shown.storyboard.shot_list.of_scene(2)] == [5, 9]
    assert shown.open_problems[0].startswith("scene 2: storyboard-scene-2: the model call stopped")
    assert shown.open_problems[0].endswith("; its earlier shots are kept")
    assert len(shot_requests(m)) == 3 + 2


async def test_the_bible_check_retries_once_with_its_problems() -> None:
    nameless = {**BIBLE, "characters": [{"name": "Cat", "role": "x", "look": "grey"}]}
    m = model(responder(bibles=[nameless, BIBLE]))
    graph = await start(m)
    shown = await pause(graph)
    bibles = [r for r in m.requests if r.metadata["prompt"] == BIBLE_PROMPT]
    assert len(bibles) == 2
    assert f"the brief's character {CAT!r} is missing" in text_of(bibles[1])
    assert shown.storyboard.bible.names() == [CAT]
    assert shown.open_problems == []


async def test_bible_problems_left_after_its_retry_are_shown() -> None:
    nameless = {**BIBLE, "characters": []}
    m = model(responder(bibles=[nameless], answer=lambda s, _r: shots(s, characters=[])))
    shown = await pause(await start(m, max_rounds=1))
    assert shown.open_problems[0] == (
        f"bible: the brief's character {CAT!r} is missing: add it under exactly that name"
    )


async def test_revise_redraws_with_the_notes_then_approve() -> None:
    m = model()
    graph = await start(m)
    first = await pause(graph)
    calls = len(m.requests)
    await answer(graph, {"decision": "revise", "notes": "rain in every shot"})
    second = await pause(graph)
    assert (second.version, second.revisions_left) == (2, 1)
    later = m.requests[calls:]
    assert [r.metadata["prompt"] for r in later].count(SHOTS_PROMPT) == 3
    bible_text = text_of(later[0])
    assert "The client reviewed this version of the bible:" in bible_text
    assert "rain in every shot" in bible_text
    for request in later[1:]:
        text = text_of(request)
        assert "rain in every shot" in text
        assert "Your previous shots for this scene:" in text  # the reviewed version
        assert request.metadata["storyboard_version"] == "2"
    assert first.storyboard.shots[0].action in text_of(later[1])
    out = await answer(graph, {"decision": "approve"})
    result = StoryboardResult.model_validate(out["storyboard_result"])
    assert result.version == 2
    assert [(r.version, r.decision) for r in result.reviews] == [(1, "revise"), (2, "approve")]
    assert [d.client_notes for d in result.drafts] == [[], ["rain in every shot"]]


async def test_revisions_are_bounded_and_bad_answers_refused() -> None:
    graph = await start(model(), max_revisions=1)
    with pytest.raises(ValidationError):
        await answer(graph, {"decision": "revise"})  # no notes
    await answer(graph, {"decision": "revise", "notes": "more fog"})
    shown = await pause(graph)
    assert shown.decisions == ["approve"]
    with pytest.raises(ValidationError):
        await answer(graph, {"decision": "revise", "notes": "again"})
    out = await answer(graph, {"decision": "approve"})
    assert out["storyboard_result"]["version"] == 2


async def test_the_gate_survives_a_rebuild_without_a_model_call() -> None:
    saver = InMemorySaver()
    graph = await start(model(), saver)
    before = await pause(graph)
    later = model()
    rebuilt = StoryboardStage(later).builder().compile(checkpointer=saver)
    assert await pause(rebuilt) == before
    out = await answer(rebuilt, {"decision": "approve"})
    assert StoryboardResult.model_validate(out["storyboard_result"]).storyboard == before.storyboard
    assert later.requests == []


async def test_requests_carry_stage_scene_round_and_prompt_labels() -> None:
    m = model()
    await start(m)
    bible, *workers = m.requests
    assert bible.metadata["stage"] == STAGE
    assert bible.metadata["run_id"] == "run-1"
    assert bible.metadata["storyboard_version"] == "1"
    for r in workers:
        assert r.metadata["stage"] == STAGE
        assert r.metadata["prompt"] == SHOTS_PROMPT
        assert r.metadata["continuity_round"] == "1"
        assert r.metadata["prompt_version"]
    assert {r.metadata["scene"] for r in workers} == {"1", "2", "3"}


async def test_no_length_limit_is_sent_to_the_model() -> None:
    m = model()
    await start(m)
    for request in m.requests:
        assert request.output_schema is not None
        assert _limits(request.output_schema.json_schema) == []


# --------------------------------------------------------------------------- the checks


def board(*pieces: dict[str, Any], bible: dict[str, Any] = BIBLE) -> Any:
    return merge_shots(
        CharacterBible.model_validate(bible),
        {n: SceneShots.model_validate(p) for n, p in enumerate(pieces, start=1)},
    )


def check(*pieces: dict[str, Any], brief: CreativeBrief = BRIEF) -> dict[int, list[str]]:
    return continuity_problems(board(*pieces), SCRIPT, brief)


def test_a_fitting_storyboard_passes() -> None:
    assert check(shots(1), shots(2), shots(3)) == {}


def test_merge_orders_by_scene_and_numbers_the_shots() -> None:
    merged = merge_shots(
        CharacterBible.model_validate(BIBLE),
        {3: SceneShots.model_validate(shots(3)), 1: SceneShots.model_validate(shots(1))},
    )
    assert [(s.id, s.scene) for s in merged.shots] == [
        ("sc01-sh01", 1),
        ("sc01-sh02", 1),
        ("sc03-sh01", 3),
        ("sc03-sh02", 3),
    ]


def test_a_missing_scene_and_a_wrong_total_are_flagged() -> None:
    found = continuity_problems(board(shots(1), shots(2)), SCRIPT, BRIEF)
    assert found == {3: ["the scene has no shots"]}
    found = check(shots(1), shots(2, duration_s=7), shots(3))
    assert found == {
        2: ["the shot durations add up to 5 + 7 = 12 s, but the scene lasts 10 s (9-11 s is fine)"]
    }
    assert check(shots(1), shots(2, duration_s=6), shots(3)) == {}  # within ±10%


def test_narration_must_be_split_word_for_word() -> None:
    same = shots(1, narration="KEEP their secrets!")  # case and punctuation are ignored
    assert check(same, shots(2), shots(3)) == {}
    found = check(shots(1, narration="their secrets"), shots(2), shots(3))
    assert list(found) == [1]
    assert "the shots say 'the docks their secrets'" in found[1][0]


def test_characters_must_be_in_the_bible_and_listed_when_named() -> None:
    found = check(shots(1), shots(2, characters=[CAT, "Mrs Mop"]), shots(3))
    assert found == {
        2: [
            f"shot sc02-sh02 lists 'Mrs Mop', who is not in the character bible (characters: {CAT})"
        ]
    }
    found = check(shots(1), shots(2), shots(3, characters=[]))
    assert found[3] == [
        f"shot sc03-sh02 names {CAT!r} in its action or image prompt but does not list them "
        "in characters"
    ]
    assert check(shots(1), shots(2), shots(3, characters=["inspector whiskers"])) == {}


def test_jump_cuts_within_and_across_scenes() -> None:
    found = check(shots(1, framing="Wide shot."), shots(2), shots(3))
    assert found[1] == [
        "shots sc01-sh01 and sc01-sh02 have the same framing ('Wide shot.'), setting and "
        "characters: a jump cut; change the shot size or angle"
    ]
    same_place = shots(2)
    same_place["shots"][0] |= {"framing": "close-up", "setting": SETTINGS[1]}
    same_place["shots"][1] |= {"framing": "wide shot"}
    found = check(shots(1), same_place, shots(3))
    assert list(found) == [2]  # blamed on the later scene
    assert "shots sc01-sh02 and sc02-sh01" in found[2][0]


def test_shot_bounds_lengths_and_must_avoid() -> None:
    found = check(
        shots(1, duration_s=1),
        shots(2, image_prompt="x" * 401),
        shots(3, action="Gunfire on the pier."),
    )
    assert any("lasts 1 s; each shot lasts 2 to 8 s" in p for p in found[1])
    assert found[2] == ["shot sc02-sh02's image_prompt has 401 characters; at most 400"]
    assert found[3] == ["shot sc03-sh02: must-avoid 'gunfire' appears; take it out"]


def test_at_most_max_shots_per_scene() -> None:
    many = {"shots": [{**shots(1)["shots"][0], "duration_s": 1, "narration": ""}] * 9}
    many["shots"][0] = {**many["shots"][0], "narration": SCRIPT.scenes[0].narration}
    found = check(many, shots(2), shots(3))
    assert f"the scene has 9 shots; at most {MAX_SHOTS}: merge some" in found[1]


def test_a_typographic_apostrophe_matches_a_plain_one() -> None:
    assert words("The fox\u2019s tail") == words("The fox's tail") == ["the", "fox's", "tail"]


def test_bible_problems() -> None:
    bible = CharacterBible.model_validate(BIBLE)
    assert bible_problems(bible, BRIEF) == []
    twice = CharacterBible.model_validate(
        {
            "style": "Noir with gunfire flashes." + "x" * 300,
            "characters": [BIBLE["characters"][0], {**BIBLE["characters"][0], "look": "y" * 301}],
        }
    )
    problems = bible_problems(twice, BRIEF)
    assert "the character 'inspector whiskers' is listed more than once: list it once" in problems
    assert any(p.startswith("the style has 326 characters") for p in problems)
    assert f"the look of {CAT!r} has 301 characters; at most 300" in problems
    assert "must-avoid 'gunfire' appears in the bible: take it out" in problems


@pytest.mark.parametrize(
    ("seconds", "plan"),
    [
        (10, (2, 2, 8)),
        (4, (1, 2, 8)),
        (1, (1, 1, 8)),
        (3, (1, 2, 8)),
        (30, (8, 2, 8)),
        (40, (8, 2, 8)),
        (60, (8, 2, 8)),  # the longest scene a script allows: never more than MAX_SHOTS
    ],
)
def test_shot_plan(seconds: int, plan: tuple[int, int, int]) -> None:
    assert shot_plan(seconds) == plan
    count, low, high = plan
    assert low * count <= seconds <= high * count  # the suggestion is satisfiable


def test_shot_draft_fields_the_image_stage_needs() -> None:
    """Per shot an image prompt and the characters present; per character a fixed look."""
    assert {"image_prompt", "characters", "framing", "setting"} <= set(ShotDraft.model_fields)
    assert "look" in CharacterBible.model_json_schema()["$defs"]["BibleCharacter"]["properties"]
