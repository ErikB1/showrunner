"""Storyboard stage: the approved script → a character bible and a shot list, drawn by one
shot writer per scene in parallel, merged by a single writer, checked for continuity in
code, then approved by a human.

The plan's step 4. Agent vs workflow: the path is known, so the stage is a workflow of
plain graph nodes; the one place it splits work across agents is the per-scene shot
writers, because the scenes are independent once the bible fixes the look, each needs
only a small context of its own (which a 4,096-token local model requires), and they can
run in parallel. Everything that needs the whole storyboard (ordering, ids, continuity)
stays with one node.

Graph: flat nodes in the pipeline
---------------------------------
::

    script_review → storyboard_bible ──Send×scenes──→ storyboard_shots ─→ storyboard_merge
                          ↑                ↑ Send × faulty scenes (≤ max_rounds)    │
                          │                └─────────────────────────────────────┤
                          │                                                      ↓
                          └──────────── revise (notes) ──────────── storyboard_review → <then>

* ``storyboard_bible``: one structured call (prompt ``storyboard/bible``) writes the
  :class:`~studio.schemas.CharacterBible` from the brief and the approved script. A code
  check (:func:`bible_problems`: every brief character present, unique names, lengths,
  must-avoid) gives it one more try with the problems as notes
  (:class:`kit.agents.WriterCritic` with a deterministic validator,
  :data:`BIBLE_ROUNDS` rounds); problems left over are shown at the approval.
* ``storyboard_shots``: a **worker**, started once per scene with LangGraph ``Send``. Its
  input is the ``Send`` payload alone, not the pipeline state (context isolation): its
  scene, the scene before and after (their visuals only), the bible's style and looks, the
  aspect ratio and must-avoid list, and in a later round its own previous shots and the
  problems found in them. It returns its piece (``storyboard_pieces``, a list channel with
  an ``add`` reducer, so parallel writes are collected); it writes nothing else. A worker
  whose call ends without a usable answer in the first round raises
  :class:`StoryboardError` (the run stops; continuing it re-runs only the workers that did
  not finish, see "Durability"); in a feedback round it returns the failure instead, the
  scene keeps its earlier shots and the failure counts as one of its problems.
* ``storyboard_merge``: the **single writer**. It takes each scene's latest piece of the
  current version, orders the shots by scene, assigns the ids (``sc02-sh01``), builds the
  :class:`~studio.schemas.Storyboard` and runs the continuity validator
  (:func:`continuity_problems`, pure code). Problems are attributed to scenes; only the
  workers of the faulty scenes are started again, with their problems, for at most
  ``max_rounds`` rounds in all. Then the draft goes to the approval.
* ``storyboard_review``: the approval gate in its own node (as the script's): resume with
  ``{"decision": "approve"}`` or ``{"decision": "revise", "notes": "..."}`` (at most
  ``max_revisions`` times). A revision starts a new version: the bible call and every
  scene's worker run again, each shown its part of the reviewed version and the notes,
  told to keep what the notes do not ask to change.

The continuity validator
------------------------
:func:`continuity_problems` → ``{scene: [problems]}`` (empty: passed). Per scene:

* the scene has shots, and their durations add up to the scene's within ±10%
  (:func:`studio.stages.script.duration_bounds`: 10 s → 9-11 s), so the storyboard's
  length follows the approved script;
* each shot lasts :data:`MIN_SHOT_S` to :data:`MAX_SHOT_S` seconds (a later image-to-video
  clip per shot), and a scene has at most :data:`MAX_SHOTS` shots (the worker's output
  budget);
* the shots' narration, joined in order, is the scene's narration word for word (case and
  punctuation ignored), so the voice-over can be laid over the shots;
* every character a shot lists is in the bible; every bible character named in a shot's
  action or image prompt is listed;
* no jump cut: two consecutive shots (also across a scene boundary, blamed on the later
  scene) do not share the same framing, setting and characters;
* no must-avoid item in the shot's text (literal word check, as the script's
  ``must_have_avoid``, with the same false passes and fails);
* lengths: framing ≤ 100, setting ≤ 200, action ≤ 300, image prompt ≤ 400 characters
  (checked here, never sent as JSON Schema limits: a grammar-constrained decoder would cut
  the text instead);
* shot ids unique (the merge assigns them; checked anyway).

A scene's latest piece is used even if it has more problems than an earlier one.

Durability
----------
The nodes are flat nodes of the pipeline graph with ``durability="sync"``. The ``Send``
payloads are part of the checkpoint written after ``storyboard_bible`` (or the merge), so
a killed process re-creates the same worker tasks on resume. LangGraph saves each
finished task's writes (its piece) as *pending writes* of that checkpoint as the task
finishes; on resume, tasks whose writes are saved are not run again, so a kill inside the
fan-out re-runs (and re-pays) only the workers that had not finished. Measured by the
Postgres CLI test (``tests/postgres/test_pipeline_cli.py``): see docs/pipeline.md. A kill inside
the bible call or the merge re-runs that node.

What a UI / CLI implements
--------------------------
The interrupt value is :class:`StoryboardApproval` as JSON::

    {"type": "storyboard_approval", "run_id": "run-…", "version": 1, "revisions_left": 2,
     "decisions": ["approve", "revise"],
     "storyboard": {"bible": {"style": "…", "characters": [{"name", "role", "look"}]},
                    "shot_list": {"shots": [{"id": "sc01-sh01", "scene": 1, "duration_s": 4,
                    "framing", "characters", "setting", "action", "image_prompt",
                    "narration"}, …]}},
     "scenes": [{"duration_s": 10, "visuals": "…", "narration": "…", "citations": [1]}, …],
     "total_duration_s": 30, "script_duration_s": 30,
     "continuity_passed": true, "rounds": 2, "open_problems": ["scene 2: …", …]}

Show it and resume as for the script approval (an invalid answer raises
``pydantic.ValidationError`` and nothing is saved).

State channels
--------------
In: ``run_id``, ``interview_result``, ``script_result``. Out: ``storyboard_result``
(:class:`StoryboardResult` as JSON, set on approval). Working channels: see
:class:`StoryboardChannels` (the parent graph must include it: ``storyboard_pieces``
needs its reducer).

Accounting
----------
Every request runs with ``run_id``, ``stage: storyboard``, the prompt's identity, the
storyboard version (``storyboard_version``) and, for a worker, ``scene`` and
``continuity_round`` (the bible's retry rounds: ``refine_round``). The agents are named
``storyboard-bible`` and ``storyboard-scene-<n>``, so each worker is its own
``invoke_agent`` span in the trace.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, ConfigDict, Field

from kit.agents import Agent, AgentResult, WriterCritic
from kit.llm.adapters.base import ChatModel
from kit.llm.types import Effort, Usage
from kit.prompts import FilePromptSource, PromptSource
from kit.runtime import Budget, EventSink, RunContext
from studio.budgets import RunBudgets
from studio.schemas import (
    CharacterBible,
    CreativeBrief,
    Scene,
    SceneShots,
    Script,
    Shot,
    ShotList,
    Storyboard,
)
from studio.stages.common import (
    ApprovalDecision,
    ApproveOnly,
    Tally,
    brief_from_state,
    emit_gate_decision,
    output_cap,
    prompt_ref,
    stage_input,
    stems,
    words,
)
from studio.stages.interview import PromptRef
from studio.stages.plot import brief_json
from studio.stages.script import ScriptResult, duration_bounds

__all__ = [
    "APPROVAL_INTERRUPT_TYPE",
    "BIBLE_NODE",
    "BIBLE_PROMPT",
    "BIBLE_ROUNDS",
    "DEFAULT_MAX_REVISIONS",
    "DEFAULT_MAX_ROUNDS",
    "MAX_SHOTS",
    "MAX_SHOT_S",
    "MERGE_NODE",
    "MIN_SHOT_S",
    "PROMPT_DIR",
    "REVIEW_NODE",
    "SHOTS_NODE",
    "SHOTS_PROMPT",
    "STAGE",
    "ContinuityRound",
    "PendingStoryboardApproval",
    "StoryboardApproval",
    "StoryboardChannels",
    "StoryboardDecision",
    "StoryboardDraft",
    "StoryboardError",
    "StoryboardResult",
    "StoryboardReview",
    "StoryboardStage",
    "StoryboardState",
    "bible_problems",
    "continuity_problems",
    "merge_shots",
    "pending_storyboard_approval",
    "shot_plan",
]

STAGE = "storyboard"
PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
BIBLE_PROMPT = "storyboard/bible"
SHOTS_PROMPT = "storyboard/shots"
APPROVAL_INTERRUPT_TYPE = "storyboard_approval"
BIBLE_NODE = "storyboard_bible"
SHOTS_NODE = "storyboard_shots"
MERGE_NODE = "storyboard_merge"
REVIEW_NODE = "storyboard_review"
DEFAULT_MAX_ROUNDS = 3
"""Continuity rounds per version: the first drawing plus two rounds of feedback."""
DEFAULT_MAX_REVISIONS = 2
BIBLE_ROUNDS = 2
"""Bible calls per version: the first, and one more if the code check finds problems."""
MIN_SHOT_S = 2
MAX_SHOT_S = 8
"""Bounds of one shot: a keyframe held at least 2 s, one image-to-video clip at most 8 s."""
SHOT_S = 4
"""The suggested shot length."""
MAX_SHOTS = 8
"""Shots per scene at most: a 60-second scene (the longest a script allows) in 7-8-second
shots. Keeps one worker's answer well inside its output budget."""
MAX_STYLE_CHARS = 300
MAX_LOOK_CHARS = 300
MAX_FRAMING_CHARS = 100
MAX_SETTING_CHARS = 200
MAX_ACTION_CHARS = 300
MAX_IMAGE_PROMPT_CHARS = 400

_CALL_BUDGET = Budget(max_turns=1, max_seconds=300)
_BIBLE_MAX_OUTPUT_TOKENS = 900
"""A style sentence and up to ten characters of ~300 characters each."""
_SHOTS_MAX_OUTPUT_TOKENS = 1800
"""Up to :data:`MAX_SHOTS` shots of ~130 tokens each (measured on qwen3:8b), with room to
spare; a feedback round's prompt (the previous shots and the problems, ~2,000 tokens at
the most shots) plus this still fits a 4,096-token context."""


# =========================================================================== checks


def shot_plan(scene_s: int) -> tuple[int, int, int]:
    """(suggested shots, shortest and longest allowed shot) for a scene of ``scene_s``
    seconds: shots of about :data:`SHOT_S` seconds within :data:`MIN_SHOT_S` to
    :data:`MAX_SHOT_S`, at most :data:`MAX_SHOTS` (a scene shorter than the minimum is one
    shot of its length)."""
    low = min(MIN_SHOT_S, scene_s)
    most = min(MAX_SHOTS, max(1, scene_s // low))
    least = -(-scene_s // MAX_SHOT_S)
    return max(least, min(most, round(scene_s / SHOT_S) or 1)), low, MAX_SHOT_S


def _long(what: str, text: str, limit: int) -> str | None:
    if len(text) > limit:
        return f"{what} has {len(text)} characters; at most {limit}"
    return None


def _avoided(text: str, must_avoid: Sequence[str]) -> list[str]:
    found = stems(text)
    return [item for item in must_avoid if (banned := stems(item)) and banned <= found]


def bible_problems(bible: CharacterBible, brief: CreativeBrief) -> list[str]:
    """What is wrong with the bible, in code: a brief character missing (by name, case
    ignored), a name twice, the style or a look too long, a must-avoid item in it."""
    problems: list[str] = []
    for character in brief.characters:
        if bible.find(character.name) is None:
            problems.append(
                f"the brief's character {character.name!r} is missing: add it under exactly "
                "that name"
            )
    names = [c.name.casefold() for c in bible.characters]
    for name in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"the character {name!r} is listed more than once: list it once")
    if (long := _long("the style", bible.style, MAX_STYLE_CHARS)) is not None:
        problems.append(long)
    for c in bible.characters:
        if (long := _long(f"the look of {c.name!r}", c.look, MAX_LOOK_CHARS)) is not None:
            problems.append(long)
    text = " ".join([bible.style, *(f"{c.role} {c.look}" for c in bible.characters)])
    for item in _avoided(text, brief.must_avoid):
        problems.append(f"must-avoid {item!r} appears in the bible: take it out")
    return problems


def _named(name: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE) is not None


def _framing_key(shot: Shot) -> tuple[str, str, frozenset[str]]:
    return (
        " ".join(words(shot.framing)),
        " ".join(words(shot.setting)),
        frozenset(n.casefold() for n in shot.characters),
    )


def continuity_problems(
    storyboard: Storyboard, script: Script, brief: CreativeBrief
) -> dict[int, list[str]]:
    """The deterministic continuity check: scene number → problems, only for scenes that
    have any (empty dict: the storyboard passes). See the module docstring."""
    bible = storyboard.bible
    problems: dict[int, list[str]] = {}

    def add(scene: int, problem: str) -> None:
        problems.setdefault(scene, []).append(problem)

    for number, scene in enumerate(script.scenes, start=1):
        shots = storyboard.shot_list.of_scene(number)
        if not shots:
            add(number, "the scene has no shots")
            continue
        low, high = duration_bounds(scene.duration_s)
        total = sum(s.duration_s for s in shots)
        if not low <= total <= high:
            sums = " + ".join(str(s.duration_s) for s in shots)
            add(
                number,
                f"the shot durations add up to {sums} = {total} s, but the scene lasts "
                f"{scene.duration_s} s ({low}-{high} s is fine)",
            )
        _, shortest, longest = shot_plan(scene.duration_s)
        if len(shots) > MAX_SHOTS:
            add(number, f"the scene has {len(shots)} shots; at most {MAX_SHOTS}: merge some")
        for shot in shots:
            if not shortest <= shot.duration_s <= longest:
                add(
                    number,
                    f"shot {shot.id} lasts {shot.duration_s} s; each shot lasts {shortest} to "
                    f"{longest} s",
                )
        said = words(" ".join(s.narration for s in shots))
        if said != words(scene.narration):
            add(
                number,
                "the shots' narration, joined in order, must be the scene's narration word "
                f"for word: {scene.narration!r}; the shots say {' '.join(said)!r}",
            )
        for shot in shots:
            for name in shot.characters:
                if bible.find(name) is None:
                    known = ", ".join(bible.names()) or "none"
                    add(
                        number,
                        f"shot {shot.id} lists {name!r}, who is not in the character bible "
                        f"(characters: {known})",
                    )
            listed = {n.casefold() for n in shot.characters}
            for c in bible.characters:
                text = f"{shot.action} {shot.image_prompt}"
                if c.name.casefold() not in listed and _named(c.name, text):
                    add(
                        number,
                        f"shot {shot.id} names {c.name!r} in its action or image prompt but "
                        "does not list them in characters",
                    )
            for field, limit in (
                ("framing", MAX_FRAMING_CHARS),
                ("setting", MAX_SETTING_CHARS),
                ("action", MAX_ACTION_CHARS),
                ("image_prompt", MAX_IMAGE_PROMPT_CHARS),
            ):
                long = _long(f"shot {shot.id}'s {field}", getattr(shot, field), limit)
                if long is not None and field == "framing":
                    long += (
                        ": keep only the shot size, angle and camera move (e.g. 'wide shot, "
                        "low angle') and put what we see in the action and image prompt"
                    )
                if long is not None:
                    add(number, long)
            text = " ".join([shot.framing, shot.setting, shot.action, shot.image_prompt])
            for item in _avoided(text, brief.must_avoid):
                add(number, f"shot {shot.id}: must-avoid {item!r} appears; take it out")

    shots = storyboard.shots
    for before, after in pairwise(shots):
        if _framing_key(before) == _framing_key(after):
            add(
                after.scene,
                f"shots {before.id} and {after.id} have the same framing ({after.framing!r}), "
                "setting and characters: a jump cut; change the shot size or angle",
            )
    seen: set[str] = set()
    for shot in shots:
        if shot.id in seen:
            add(shot.scene, f"the shot id {shot.id} is used twice")
        seen.add(shot.id)
    return dict(sorted(problems.items()))


def merge_shots(bible: CharacterBible, pieces: Mapping[int, SceneShots]) -> Storyboard:
    """The single writer's merge: the scenes' shots in scene order, each placed in its
    scene and given its id (``sc<scene>-sh<n>``)."""
    shots = [
        Shot(id=f"sc{scene:02d}-sh{k:02d}", scene=scene, **draft.model_dump())
        for scene in sorted(pieces)
        for k, draft in enumerate(pieces[scene].shots, start=1)
    ]
    return Storyboard(bible=bible, shot_list=ShotList(shots=shots))


# =========================================================================== records


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Piece(_Frozen):
    """What one worker returns (an item of ``storyboard_pieces``)."""

    version: int
    round: int
    scene: int
    shots: SceneShots | None
    """None: the call failed in a feedback round (``error``); the earlier shots stand."""
    error: str | None = None
    usage: Usage
    prompt: PromptRef


class _Task(_Frozen):
    """One worker's ``Send`` payload: everything it sees."""

    run_id: str
    version: int
    round: int
    scene_number: int
    scene_count: int
    scene: Scene
    previous_scene: str
    next_scene: str
    style: str
    characters: list[dict[str, str]]
    """``{"name", "look"}`` per bible character."""
    aspect_ratio: str
    must_avoid: list[str]
    previous: SceneShots | None
    """The worker's earlier shots for this scene (a later round or a revision)."""
    problems: list[str]
    client_notes: list[str]
    max_dollars: str = ""
    """The run's dollar ceiling (the worker sees no pipeline state)."""


class ContinuityRound(_Frozen):
    """One round of drawing and checking."""

    round: int
    scenes_run: list[int]
    """The scenes whose workers ran in this round."""
    problems: dict[int, list[str]]
    """What the validator found, per scene (empty: passed)."""


class StoryboardDraft(_Frozen):
    """One version offered for approval and how it was reached."""

    version: int = Field(ge=1)
    storyboard: Storyboard
    rounds: list[ContinuityRound]
    continuity_passed: bool
    bible_problems: list[str]
    """What the bible check left unresolved."""
    open_problems: list[str]
    """Bible and continuity problems left after the last round (empty: all passed)."""
    client_notes: list[str]


StoryboardDecision = ApprovalDecision
"""The resume value of the approval pause."""


class StoryboardReview(_Frozen):
    version: int
    decision: Literal["approve", "revise"]
    notes: str | None = None


class StoryboardApproval(_Frozen):
    """The interrupt payload (see the module docstring)."""

    type: Literal["storyboard_approval"] = APPROVAL_INTERRUPT_TYPE
    run_id: str
    version: int
    revisions_left: int
    decisions: list[Literal["approve", "revise"]]
    storyboard: Storyboard
    scenes: list[Scene]
    """The approved script's scenes, for showing each scene's shots under it."""
    total_duration_s: int
    script_duration_s: int
    continuity_passed: bool
    rounds: int
    open_problems: list[str]


class StoryboardResult(_Frozen):
    """The approved storyboard and how it was reached."""

    outcome: Literal["approved"] = "approved"
    storyboard: Storyboard
    version: int
    drafts: list[StoryboardDraft]
    reviews: list[StoryboardReview]
    run_id: str
    stage: Literal["storyboard"] = STAGE
    usage: Usage
    """Summed token usage of the stage's finished model calls."""
    model_calls: int
    prompts: list[PromptRef]


class StoryboardChannels(TypedDict, total=False):
    """The pipeline channels the storyboard nodes write (JSON values)."""

    storyboard_result: dict[str, Any] | None
    storyboard_bible: dict[str, Any] | None
    """``{"version", "bible", "problems"}`` of the current version."""
    storyboard_pieces: Annotated[list[dict[str, Any]], operator.add]
    """Every worker's piece (all versions and rounds); parallel writes are appended."""
    storyboard_rounds: list[dict[str, Any]]
    """:class:`ContinuityRound` records of the current version."""
    storyboard_next: list[int]
    """Scenes the merge sends back to their workers (empty: on to the approval)."""
    storyboard_drafts: list[dict[str, Any]]
    storyboard_reviews: list[dict[str, Any]]
    storyboard_tally: dict[str, Any]


class StoryboardState(StoryboardChannels, total=False):
    """Everything the storyboard nodes read and write."""

    run_id: str
    max_dollars: str
    """The run's dollar ceiling (see :mod:`studio.budgets`)."""
    interview_result: dict[str, Any] | None
    script_result: dict[str, Any] | None


class StoryboardError(RuntimeError):
    """The bible or a scene's shot writer ended without a usable answer. Continuing the
    run re-runs the node (for the workers: only those that had not finished)."""


@dataclass(frozen=True)
class PendingStoryboardApproval:
    interrupt_id: str
    approval: StoryboardApproval

    def resume(self, decision: ApprovalDecision | Mapping[str, Any]) -> Command[Any]:
        value = decision.model_dump() if isinstance(decision, BaseModel) else dict(decision)
        return Command(resume={self.interrupt_id: value})


async def pending_storyboard_approval(graph: Any, config: Any) -> PendingStoryboardApproval | None:
    """The storyboard approval ``graph`` is paused at, or None."""
    snapshot = await graph.aget_state(config)
    for pending in snapshot.interrupts:
        value = pending.value
        if isinstance(value, dict) and value.get("type") == APPROVAL_INTERRUPT_TYPE:
            return PendingStoryboardApproval(pending.id, StoryboardApproval.model_validate(value))
    return None


def _reviews(state: Mapping[str, Any]) -> list[StoryboardReview]:
    return [StoryboardReview.model_validate(r) for r in state.get("storyboard_reviews") or []]


# =========================================================================== agents


class _Counted(Agent):
    """An agent whose runs are added to a tally."""

    tally: Tally
    ref: PromptRef

    async def run(
        self,
        input: Any,  # noqa: A002
        *,
        context: RunContext | None = None,
    ) -> AgentResult:
        result = await super().run(input, context=context)
        self.tally.add(result, self.ref)
        return result


def _stopped(name: str, result: AgentResult) -> str:
    error = f": {result.error}" if result.error else ""
    return f"{name}: the model call stopped ({result.stop_reason}) without a usable answer{error}"


# =========================================================================== the stage


class StoryboardStage:
    """The storyboard stage on ``model`` (see the module docstring).

    In a pipeline: ``entry = stage.add_to(parent, then=END)``, then route the script's
    approval to ``entry``. Standalone (tests, evals): :meth:`builder`."""

    def __init__(
        self,
        model: ChatModel,
        *,
        prompts: PromptSource | None = None,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        max_revisions: int = DEFAULT_MAX_REVISIONS,
        effort: Effort | None = None,
        sinks: Sequence[EventSink] = (),
        event_sinks: Sequence[EventSink] = (),
        budgets: RunBudgets | None = None,
    ) -> None:
        """``budgets``: see :mod:`studio.budgets` (the bible's writer loop keeps its best
        bible when a ceiling stops it, as the script stage does; a shot writer stopped by a
        ceiling raises :class:`~studio.budgets.BudgetStopped`)."""
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        if max_revisions < 0:
            raise ValueError("max_revisions must be >= 0")
        source = prompts if prompts is not None else FilePromptSource(PROMPT_DIR)
        self.budgets = budgets
        self.model = model
        self.bible_prompt = source.get(BIBLE_PROMPT)
        self.shots_prompt = source.get(SHOTS_PROMPT)
        self.max_rounds = max_rounds
        self.max_revisions = max_revisions
        self.effort: Effort | None = effort
        self.sinks = tuple(sinks)
        self.event_sinks = tuple(event_sinks)
        """The run's event log: the human's decision at the approval gate is recorded there
        (:func:`~studio.stages.common.emit_gate_decision`)."""

    # ------------------------------------------------------------------ graph

    def add_to(self, graph: StateGraph[Any, Any, Any, Any], *, then: str) -> str:
        """Add the four nodes and their edges to ``graph``; an approved storyboard
        continues to ``then``. Returns the entry node (``storyboard_bible``)."""
        graph.add_node(BIBLE_NODE, self._bible)
        # a plain dict input: the Send payload (no channels inferred from a type hint)
        graph.add_node(SHOTS_NODE, cast(Any, self._shots))
        graph.add_node(MERGE_NODE, self._merge)
        graph.add_node(REVIEW_NODE, self._review)
        graph.add_conditional_edges(BIBLE_NODE, self._fan_out, [SHOTS_NODE])
        graph.add_edge(SHOTS_NODE, MERGE_NODE)
        graph.add_conditional_edges(MERGE_NODE, self._after_merge, [SHOTS_NODE, REVIEW_NODE])

        def route(state: StoryboardState) -> str:
            return then if state.get("storyboard_result") else BIBLE_NODE

        graph.add_conditional_edges(REVIEW_NODE, route, [BIBLE_NODE, then])
        return BIBLE_NODE

    def builder(self) -> StateGraph[Any, Any, Any, Any]:
        """The stage alone: ``START → storyboard_bible → … → END`` on
        :class:`StoryboardState` (its input must hold the interview and script results)."""
        g: StateGraph[Any, Any, Any, Any] = StateGraph(StoryboardState)
        g.add_edge(START, self.add_to(g, then=END))
        return g

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _version(state: Mapping[str, Any]) -> int:
        return len(state.get("storyboard_drafts") or []) + 1

    @staticmethod
    def _notes(state: Mapping[str, Any]) -> list[str]:
        reviews = [
            StoryboardReview.model_validate(r) for r in state.get("storyboard_reviews") or []
        ]
        return [r.notes for r in reviews if r.decision == "revise" and r.notes]

    @staticmethod
    def _reviewed(state: Mapping[str, Any]) -> StoryboardDraft | None:
        drafts = state.get("storyboard_drafts") or []
        return StoryboardDraft.model_validate(drafts[-1]) if drafts else None

    @staticmethod
    def _pieces(state: Mapping[str, Any], version: int) -> list[_Piece]:
        pieces = [_Piece.model_validate(p) for p in state.get("storyboard_pieces") or []]
        return [p for p in pieces if p.version == version]

    # ------------------------------------------------------------------ nodes

    async def _bible(self, state: StoryboardState) -> dict[str, Any]:
        brief = brief_from_state(state)
        script = stage_input(state, "script_result", ScriptResult)
        run_id = state.get("run_id") or script.run_id
        version = self._version(state)
        reviewed = self._reviewed(state)
        tally = Tally.model_validate(state.get("storyboard_tally") or {})
        task = self.bible_prompt.render(
            brief=brief_json(brief),
            script=script.script.model_dump_json(),
            reviewed=reviewed.storyboard.bible.model_dump_json() if reviewed else "",
            client_notes=self._notes(state),
        )
        writer = _Counted(
            name="storyboard-bible",
            model=self.model,
            output_schema=CharacterBible,
            effort=self.effort,
            max_output_tokens=output_cap(self.model, _BIBLE_MAX_OUTPUT_TOKENS),
            budget=_CALL_BUDGET,
            sinks=self.sinks,
        )
        writer.tally, writer.ref = tally, prompt_ref(task)

        def check(draft: Any) -> list[str]:
            return bible_problems(CharacterBible.model_validate(draft), brief)

        loop = WriterCritic(writer, check, max_rounds=BIBLE_ROUNDS)
        scope = self.budgets.scope(state, STAGE) if self.budgets is not None else None
        context = RunContext(
            run_id=run_id,
            stage=STAGE,
            labels={**task.labels(), "storyboard_version": str(version)},
            budget_parent=scope,
        )
        refined = await loop.run(task.text, context=context)
        if self.budgets is not None and refined.best is None:
            self.budgets.check_stop(refined.stop, scope, STAGE)
        if refined.best is None:
            stop = refined.stop
            why = f"{stop.reason}: {stop.detail}" if stop is not None else "unknown"
            raise StoryboardError(f"storyboard-bible: no bible was written ({why})")
        bible = CharacterBible.model_validate(refined.best)
        return {
            "run_id": run_id,
            "storyboard_bible": {
                "version": version,
                "bible": bible.model_dump(mode="json"),
                "problems": bible_problems(bible, brief),
            },
            "storyboard_rounds": [],
            "storyboard_next": [],
            "storyboard_tally": tally.model_dump(mode="json"),
            "storyboard_result": None,
        }

    def _fan_out(self, state: StoryboardState) -> list[Send]:
        script = stage_input(state, "script_result", ScriptResult).script
        return self._sends(state, list(range(1, len(script.scenes) + 1)), 1)

    def _after_merge(self, state: StoryboardState) -> Any:
        again = list(state.get("storyboard_next") or [])
        if not again:
            return REVIEW_NODE
        rounds = state.get("storyboard_rounds") or []
        return self._sends(state, again, len(rounds) + 1)

    def _sends(self, state: StoryboardState, scenes: Sequence[int], round_: int) -> list[Send]:
        """One ``Send`` per scene: the worker's isolated input (see the module docstring)."""
        brief = brief_from_state(state)
        script = stage_input(state, "script_result", ScriptResult).script
        record = state.get("storyboard_bible") or {}
        bible = CharacterBible.model_validate(record["bible"])
        version = self._version(state)
        pieces = sorted(self._pieces(state, version), key=lambda p: p.round)
        latest = {p.scene: p.shots for p in pieces if p.shots is not None}
        reviewed = self._reviewed(state)
        rounds = [ContinuityRound.model_validate(r) for r in state.get("storyboard_rounds") or []]
        found = rounds[-1].problems if rounds else {}
        notes = self._notes(state)
        run_id = state.get("run_id") or ""
        scenes_all = script.scenes
        sends: list[Send] = []
        for n in scenes:
            previous = latest.get(n)
            if previous is None and reviewed is not None:
                drafted = reviewed.storyboard.shot_list.of_scene(n)
                previous = SceneShots.model_validate(
                    {"shots": [s.model_dump(exclude={"id", "scene"}) for s in drafted]}
                )
            task = _Task(
                run_id=run_id,
                version=version,
                round=round_,
                scene_number=n,
                scene_count=len(scenes_all),
                scene=scenes_all[n - 1],
                previous_scene=scenes_all[n - 2].visuals if n > 1 else "",
                next_scene=scenes_all[n].visuals if n < len(scenes_all) else "",
                style=bible.style,
                characters=[{"name": c.name, "look": c.look} for c in bible.characters],
                aspect_ratio=brief.aspect_ratio,
                must_avoid=list(brief.must_avoid),
                previous=previous,
                problems=found.get(n, []),
                client_notes=notes if round_ == 1 else [],
                max_dollars=str(state.get("max_dollars") or ""),
            )
            sends.append(Send(SHOTS_NODE, task.model_dump(mode="json")))
        return sends

    async def _shots(self, payload: dict[str, Any]) -> dict[str, Any]:
        """A worker: one scene's shots from its ``Send`` payload alone."""
        task = _Task.model_validate(payload)
        scene_s = task.scene.duration_s
        count, shortest, longest = shot_plan(scene_s)
        prompt = self.shots_prompt.render(
            scene_number=task.scene_number,
            scene_count=task.scene_count,
            scene=task.scene.model_dump_json(exclude={"citations"}),
            scene_s=scene_s,
            previous_scene=task.previous_scene,
            next_scene=task.next_scene,
            style=task.style,
            characters=task.characters,
            aspect_ratio=task.aspect_ratio,
            must_avoid=", ".join(task.must_avoid),
            shot_count=count,
            max_shots=MAX_SHOTS,
            min_shot_s=shortest,
            max_shot_s=longest,
            previous=task.previous.model_dump_json() if task.previous is not None else "",
            problems=task.problems,
            client_notes=task.client_notes,
        )
        agent = Agent(
            name=f"storyboard-scene-{task.scene_number}",
            model=self.model,
            output_schema=SceneShots,
            effort=self.effort,
            max_output_tokens=output_cap(self.model, _SHOTS_MAX_OUTPUT_TOKENS),
            budget=_CALL_BUDGET,
            sinks=self.sinks,
        )
        labels = {
            **prompt.labels(),
            "storyboard_version": str(task.version),
            "continuity_round": str(task.round),
            "scene": str(task.scene_number),
        }
        budget = {"run_id": task.run_id, "max_dollars": task.max_dollars}
        scope = self.budgets.scope(budget, STAGE) if self.budgets is not None else None
        context = RunContext(
            run_id=task.run_id or None, stage=STAGE, labels=labels, budget_parent=scope
        )
        result = await agent.run(prompt.text, context=context)
        if self.budgets is not None:
            self.budgets.check_stop(result.stop, scope, STAGE)
        failed = not result.completed or result.output is None
        if failed and (task.round == 1 or task.previous is None):
            raise StoryboardError(_stopped(agent.name, result))
        piece = _Piece(
            version=task.version,
            round=task.round,
            scene=task.scene_number,
            shots=None if failed else SceneShots.model_validate(result.output),
            error=_stopped(agent.name, result) if failed else None,
            usage=result.usage,
            prompt=prompt_ref(prompt),
        )
        return {"storyboard_pieces": [piece.model_dump(mode="json")]}

    async def _merge(self, state: StoryboardState) -> dict[str, Any]:
        """The single writer (see the module docstring)."""
        brief = brief_from_state(state)
        script = stage_input(state, "script_result", ScriptResult).script
        record = state.get("storyboard_bible") or {}
        bible = CharacterBible.model_validate(record["bible"])
        version = self._version(state)
        pieces = self._pieces(state, version)
        rounds = [ContinuityRound.model_validate(r) for r in state.get("storyboard_rounds") or []]
        round_ = len(rounds) + 1
        this = [p for p in pieces if p.round == round_]
        ordered = sorted(pieces, key=lambda p: p.round)
        latest = {p.scene: p.shots for p in ordered if p.shots is not None}
        tally = Tally.model_validate(state.get("storyboard_tally") or {})
        for piece in this:
            tally.usage = tally.usage + piece.usage
            tally.model_calls += 1
            tally.note(piece.prompt)

        storyboard = merge_shots(bible, latest)
        problems = continuity_problems(storyboard, script, brief)
        for piece in this:  # a failed feedback call: the scene keeps its earlier shots
            if piece.error is not None:
                kept = "its earlier shots are kept"
                problems.setdefault(piece.scene, []).insert(0, f"{piece.error}; {kept}")
        problems = dict(sorted(problems.items()))
        done = ContinuityRound(
            round=round_, scenes_run=sorted(p.scene for p in this), problems=problems
        )
        all_rounds = [*rounds, done]
        update: dict[str, Any] = {
            "storyboard_rounds": [r.model_dump(mode="json") for r in all_rounds],
            "storyboard_tally": tally.model_dump(mode="json"),
        }
        if problems and round_ < self.max_rounds:
            return {**update, "storyboard_next": sorted(problems)}
        left = list(record.get("problems") or [])
        draft = StoryboardDraft(
            version=version,
            storyboard=storyboard,
            rounds=all_rounds,
            continuity_passed=not problems,
            bible_problems=left,
            open_problems=[
                *(f"bible: {p}" for p in left),
                *(f"scene {n}: {p}" for n, found in problems.items() for p in found),
            ],
            client_notes=self._notes(state),
        )
        drafts = list(state.get("storyboard_drafts") or [])
        return {
            **update,
            "storyboard_next": [],
            "storyboard_drafts": [*drafts, draft.model_dump(mode="json")],
        }

    async def _review(self, state: StoryboardState) -> dict[str, Any]:
        script = stage_input(state, "script_result", ScriptResult)
        raw_drafts = state.get("storyboard_drafts") or []
        if not raw_drafts:
            raise StoryboardError("no storyboard to review: the merge has not run")
        draft = StoryboardDraft.model_validate(raw_drafts[-1])
        reviews = [
            StoryboardReview.model_validate(r) for r in state.get("storyboard_reviews") or []
        ]
        revisions_left = self.max_revisions - sum(r.decision == "revise" for r in reviews)
        run_id = state.get("run_id") or script.run_id
        payload = StoryboardApproval(
            run_id=run_id,
            version=draft.version,
            revisions_left=max(0, revisions_left),
            decisions=["approve", "revise"] if revisions_left > 0 else ["approve"],
            storyboard=draft.storyboard,
            scenes=script.script.scenes,
            total_duration_s=draft.storyboard.shot_list.total_duration_s,
            script_duration_s=script.script.total_duration_s,
            continuity_passed=draft.continuity_passed,
            rounds=len(draft.rounds),
            open_problems=draft.open_problems,
        )
        schema = ApprovalDecision if revisions_left > 0 else ApproveOnly
        answer = interrupt(payload.model_dump(mode="json"), response_schema=schema)
        emit_gate_decision(
            self.event_sinks,
            run_id=run_id,
            stage=STAGE,
            gate=APPROVAL_INTERRUPT_TYPE,
            version=draft.version,
            decision=answer.decision,
        )
        review = StoryboardReview(
            version=draft.version, decision=answer.decision, notes=answer.notes
        )
        all_reviews = [*reviews, review]
        update: dict[str, Any] = {
            "storyboard_reviews": [r.model_dump(mode="json") for r in all_reviews]
        }
        if review.decision == "approve":
            tally = Tally.model_validate(state.get("storyboard_tally") or {})
            result = StoryboardResult(
                storyboard=draft.storyboard,
                version=draft.version,
                drafts=[StoryboardDraft.model_validate(d) for d in raw_drafts],
                reviews=all_reviews,
                run_id=run_id,
                usage=tally.usage,
                model_calls=tally.model_calls,
                prompts=tally.prompts,
            )
            update["storyboard_result"] = result.model_dump(mode="json")
        return update
