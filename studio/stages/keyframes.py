"""Keyframes stage: the approved storyboard → one gated keyframe per shot.

The plan's step 5: "N candidates per shot, scored and gated; bounded retries with prompt
revision". It runs after the storyboard approval (nothing is generated before it) and
puts together the image model (:mod:`studio.media`), the idempotent job table
(:class:`~studio.media.jobs.JobRunner`), the scorers
(:class:`~studio.scoring.KeyframeScorer`) and the gate (:func:`~studio.scoring.gate`).

What it does
------------
1. **Character references.** Per bible character, first one LLM call (prompt
   ``keyframes/subject``, the ``subjects`` phase) names what it is ("red fox", "old
   man"): the detector's query for the character's crop (a look such as "Late 30s,
   slender build, ..." does not name it). Then ``references_per_character`` images
   (default 3) of the character's fixed ``look`` in the bible's style (a plain-background
   full-body portrait; prompt :func:`reference_prompt`). When the image model takes
   reference images, the first is the **conditioning** image (passed with every shot the
   character is in) and the others are the **scoring** references (identity is scored
   against images the candidate was not conditioned on, so conditioning does not inflate
   the score); otherwise all are scoring references. The **style** references are all
   characters' scoring references (or, without characters, two images of the style
   alone): the consistency scorer needs at least two distinct references.
2. **Candidates.** Per shot, ``candidates`` images (default 2) of the attempt's prompt
   (:func:`compose_prompt`: the shot's image prompt, then ``Name: look`` per character on
   screen, then the style), with different seeds, conditioned on the shot's characters'
   conditioning images (at most the model's limit, in the shot's order).
3. **Score and gate.** Each candidate is scored (prompt alignment against the shot's
   image prompt, identity per character on screen, style, aesthetic); the scores go to the
   artifact's manifest and a ``ScoreRecorded`` event. The gate passes or fails each
   candidate and picks the best passing one.
4. **Revise.** A shot with no passing candidate and attempts left gets a new image prompt
   from the LLM (prompt ``keyframes/revise``: the shot, its prompt and the gate's failure
   reasons, most frequent first), then ``candidates`` new images. At most
   ``max_attempts`` attempts per shot (default 2: one revision). A shot whose candidates
   failed **only** the identity check gets no revision: it ends with its best failing
   candidate. The character's look is already in the prompt word for word and the image
   is conditioned on its reference; in the keyframes eval a revised prompt fixed 0 of 10
   and 1 of 14 such shots (two runs, before the 2026-11-27 identity fix), and in a live
   run 0 of 6, so the attempt would spend an LLM call and the images for nothing.
5. **Result** (:class:`KeyframesWork` with ``phase == "done"``): per shot the accepted
   keyframe (artifact digest), whether it **passed** the gate or is only the best
   failing candidate (the gate re-run over all the shot's candidates; the clips stage
   animates only passed shots), every attempt with its prompt, candidates, scores and gate
   verdicts. ``no_keyframe``: nothing was generated for the shot (the budget ran out).

Shots name characters loosely (extras, shortened names; see the storyboard eval report):
:func:`match_character` maps a name to a bible character (case and articles ignored, a
name that is part of exactly one bible name: "Ray" → "Ray Vance"); a name without a match
is recorded as an **extra** of the shot and is neither conditioned on nor scored.

Phases, one GPU
---------------
The local LLM (Ollama, ~5.6 GB), the image model (~7 GB) and the scorers (<1 GB each) do
not fit on an 8 GB GPU together, so the work runs in **phases across shots**:
references → generate → score → revise → generate → score → ..., and each phase first
frees what the others hold: the image model (``unload()``), the scorers (``unload()`` on
each model that has one) and the LLM (``release_llm``, e.g. Ollama's ``keep_alive: 0``).
Each phase is one call of :meth:`KeyframesStage.step` (the subjects and revise phases one
step per LLM call, so every paid call is checkpointed before the next); in the pipeline graph each
is one checkpointed step of the node ``keyframes_step`` (a loop), so a killed process
resumes at the phase it was in and pays again for at most the revision call in flight.
With the offline fakes none of the freeing matters.

Determinism and the job table
-----------------------------
Every image is a :class:`~studio.media.MediaRequest` run through the job table: same
request, same key, a cache hit at $0. Seeds are a hash of the prompt (and, for
candidates, the shot id, the attempt and the candidate index: two shots with the same
prompt still get different images), never of the run id or the time, so the same approved
storyboard gives the same requests in any run. A resumed phase re-requests
what it had made before the kill and gets it from the table (completed jobs are never
paid twice; see :mod:`studio.media.jobs` for the one window that remains).

A second pass (:meth:`KeyframesStage.new_work` with ``prior=``, as ``showrunner
keyframes <run_id>`` does) replays the first: the revised prompts are **reused** from the
prior result (no LLM call), so the requests are the same and every image is a cache hit;
scores are **reused** for a candidate whose artifact digest is the one scored before
(scoring a stored image again could differ in the last float bits on a GPU and so flip a
borderline gate decision), and the gate is recomputed from those exact numbers. With
unchanged inputs a second pass calls neither the image model, the scorers nor the LLM.

Budget
------
``max_dollars`` is the run's dollar ceiling (the ledger's total for the run: LLM and
media). The job runner checks it before every image; the stage checks it before every
subject and revision call. In a pipeline (``budgets=``, :mod:`studio.budgets`) the check
is against the run's and the keyframes stage's ceilings, and a reached ceiling raises
:class:`~studio.budgets.BudgetStopped`: the step writes nothing, so a resume with a higher
ceiling re-runs it; the images it had made come back from the job table at $0, and each
step makes at most one LLM call, after the check. Without ``budgets`` (a second pass, an
eval) the stage stops generating instead: candidates made so far are scored and gated,
shots get no more attempts, shots with no candidate end ``no_keyframe``, and
``budget_trip`` says what tripped.

Events and accounting
---------------------
Each step emits, under invocation ``keyframes:<run>:p<pass>:s<step>``: the media job
events (:mod:`studio.media.jobs`), ``ScoreRecorded`` per scored candidate and
:class:`~kit.runtime.ArtifactAccepted` per accepted keyframe. The storyboard approval
itself is recorded by the storyboard stage's review node, where the human's answer
arrives (:func:`~studio.stages.common.emit_gate_decision`, gate ``storyboard_approval``),
so "no media job before the approval" is checked on the event log against the decision
actually taken, not against the start of this stage.

Ledger labels: ``run_id``, ``stage: keyframes``,
``keyframes_pass``, ``role`` (``reference`` / ``style`` / ``candidate``), ``shot``,
``attempt``, ``character``; revision calls carry the prompt's labels, ``shot`` and
``attempt``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol, TypedDict

from langgraph.graph import StateGraph
from pydantic import BaseModel, ConfigDict, Field

from kit.agents import Agent
from kit.llm.adapters.base import ChatModel
from kit.llm.types import Effort, Usage
from kit.prompts import FilePromptSource, PromptSource
from kit.runtime import (
    ArtifactAccepted,
    Budget,
    BudgetKind,
    BudgetScope,
    BudgetSnapshot,
    BudgetTrip,
    EventEmitter,
    EventSink,
    RunContext,
    ledger_meter,
)
from studio.budgets import BudgetStopped, RunBudgets
from studio.media.fake import FakeImageProvider
from studio.media.jobs import JobResult, JobRunner, MediaBudgetExceeded
from studio.media.types import MediaProvider, MediaRequest
from studio.schemas import BibleCharacter, CharacterBible, Shot, Storyboard
from studio.scoring import (
    Box,
    CandidateScores,
    CharacterRefs,
    CharacterScore,
    GateConfig,
    GateDecision,
    JudgeModel,
    KeyframeScorer,
    ReferenceSet,
    StyleScore,
    gate,
)
from studio.stages.common import brief_from_state, output_cap, stage_input, words
from studio.stages.storyboard import StoryboardResult

__all__ = [
    "FLUX_MAX_CONDITIONING",
    "PROMPT_DIR",
    "REVISE_PROMPT",
    "STAGE",
    "START_NODE",
    "STEP_NODE",
    "SUBJECT_PROMPT",
    "Attempt",
    "Candidate",
    "CharacterReference",
    "CharacterSubject",
    "FakeImages",
    "FluxImages",
    "ImageModel",
    "KeyframesChannels",
    "KeyframesConfig",
    "KeyframesStage",
    "KeyframesState",
    "KeyframesWork",
    "RevisedPrompt",
    "ShotKeyframe",
    "compose_prompt",
    "frame_size",
    "gate_config",
    "identity_only",
    "match_character",
    "reference_prompt",
    "scores_from_json",
    "scores_to_json",
    "seed_of",
]

STAGE = "keyframes"
PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
REVISE_PROMPT = "keyframes/revise"
SUBJECT_PROMPT = "keyframes/subject"
MAX_SUBJECT_WORDS = 4
START_NODE = "keyframes_start"
STEP_NODE = "keyframes_step"
MAX_PROMPT_CHARS = 400
"""A revised prompt is cut to this length (as the storyboard's image prompts are bounded)."""
_REVISE_BUDGET = Budget(max_turns=1, max_seconds=300)
_REVISE_MAX_OUTPUT_TOKENS = 400
_SUBJECT_MAX_OUTPUT_TOKENS = 60

Phase = Literal["subjects", "references", "generate", "score", "revise", "done"]
Progress = Callable[[str], None]


# =========================================================================== config


class KeyframesConfig(BaseModel):
    """How many images, how big; recorded in the work so a resume or a second pass makes
    the same requests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidates: int = Field(default=2, ge=1, le=8)
    """Candidates per shot and attempt."""
    max_attempts: int = Field(default=2, ge=1, le=5)
    """Attempts per shot (the first prompt plus revisions)."""
    references_per_character: int = Field(default=3, ge=2, le=6)
    long_side: int = Field(default=768, ge=16, le=1024)
    """The long side of a 16:9 (or 9:16) frame; every aspect ratio gets about the same
    number of pixels (:func:`frame_size`: 768 → 768x432, 432x768, 576x576), so one GPU
    budget fits them all."""


def gate_config(data: Mapping[str, Any]) -> GateConfig:
    """A :class:`GateConfig` from its ``as_json()`` form."""
    return GateConfig(
        min_alignment=float(data["min_alignment"]),
        min_character_ratio=float(data["min_character_ratio"]),
        min_style_ratio=float(data["min_style_ratio"]),
        require_detection=bool(data["require_detection"]),
        weights=MappingProxyType({k: float(v) for k, v in data["weights"].items()}),
        calibrated=bool(data["calibrated"]),
        judge=JudgeModel.from_json(data["judge"]) if data.get("judge") else None,
    )


# =========================================================================== image models


class ImageModel(Protocol):
    """What the stage needs of an image provider: requests it serves, its size rules, how
    many reference images it takes, and a way to free the GPU."""

    @property
    def provider(self) -> MediaProvider: ...

    @property
    def max_references(self) -> int:
        """Reference images a request may carry (0: no reference conditioning)."""
        ...

    def size(self, aspect_ratio: str, long_side: int) -> tuple[int, int]: ...

    def request(
        self, prompt: str, *, seed: int, width: int, height: int, references: tuple[str, ...]
    ) -> MediaRequest: ...

    def unload(self) -> None: ...


def frame_size(aspect_ratio: str, long_side: int, *, step: int = 1) -> tuple[int, int]:
    """(width, height) of ``aspect_ratio`` with the pixel count of a 16:9 frame whose long
    side is ``long_side``, each side a multiple of ``step``."""
    w, _, h = aspect_ratio.partition(":")
    pixels = long_side * long_side * 9 / 16
    width = math.sqrt(pixels * int(w) / int(h))
    height = pixels / width
    return max(step, step * round(width / step)), max(step, step * round(height / step))


FLUX_MAX_CONDITIONING = 2
"""Reference images per FLUX.2 request, below the model's own limit of 4: each one adds
the cost of an image to the transformer's sequence, and two at 768x432 already peak at
about 7.8 GB on an 8 GB card (measured). A shot with more characters is conditioned on
its first two."""


class FluxImages:
    """:class:`ImageModel` for :class:`studio.media.flux2.Flux2KleinProvider`."""

    def __init__(self, provider: Any) -> None:
        from studio.media import flux2  # no torch at import

        self._provider = provider
        self._flux = flux2

    @property
    def provider(self) -> MediaProvider:
        return self._provider

    @property
    def max_references(self) -> int:
        return min(int(self._flux.MAX_REFERENCES), FLUX_MAX_CONDITIONING)

    def size(self, aspect_ratio: str, long_side: int) -> tuple[int, int]:
        lo, hi = self._flux.MIN_SIDE, self._flux.MAX_SIDE
        w, h = frame_size(aspect_ratio, long_side, step=16)
        return min(hi, max(lo, w)), min(hi, max(lo, h))

    def request(
        self, prompt: str, *, seed: int, width: int, height: int, references: tuple[str, ...]
    ) -> MediaRequest:
        return self._provider.request(
            prompt, seed=seed, width=width, height=height, references=references
        )

    def unload(self) -> None:
        self._provider.unload()


class FakeImages:
    """:class:`ImageModel` for :class:`studio.media.FakeImageProvider` (tests, offline)."""

    MODEL = "fake-image"
    MODEL_VERSION = "fake-v1"

    def __init__(self, provider: FakeImageProvider, *, max_references: int = 4) -> None:
        self._provider = provider
        self._max_references = max_references

    @property
    def provider(self) -> MediaProvider:
        return self._provider

    @property
    def max_references(self) -> int:
        return self._max_references

    def size(self, aspect_ratio: str, long_side: int) -> tuple[int, int]:
        return frame_size(aspect_ratio, long_side)

    def request(
        self, prompt: str, *, seed: int, width: int, height: int, references: tuple[str, ...]
    ) -> MediaRequest:
        return MediaRequest(
            kind="image",
            provider=self._provider.name,
            model=self.MODEL,
            model_version=self.MODEL_VERSION,
            prompt=prompt,
            seed=seed,
            width=width,
            height=height,
            references=references,
        )

    def unload(self) -> None:
        return None


# =========================================================================== pure helpers


def seed_of(*parts: object) -> int:
    """A seed from the content (31 bits of sha256 over the parts)."""
    digest = hashlib.sha256("\0".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def reference_prompt(look: str, style: str) -> str:
    """A character reference image's prompt: the look as a plain-background portrait."""
    return (
        f"{look.rstrip('. ')}, full-body character portrait, standing, plain light "
        f"background. {style}"
    )


def compose_prompt(prompt: str, characters: Sequence[BibleCharacter], style: str) -> str:
    """What the image model is asked: the shot's prompt, each character's look, the style
    (the looks and the style word for word from the bible)."""
    parts = [prompt.strip().rstrip(".") + "."]
    parts += [f"{c.name}: {c.look.strip().rstrip('.')}." for c in characters]
    parts.append(f"Style: {style.strip()}")
    return " ".join(parts)


_ARTICLES = frozenset({"the", "a", "an"})


def _name_words(name: str) -> set[str]:
    return {w for w in words(name) if w not in _ARTICLES}


def match_character(bible: CharacterBible, name: str) -> BibleCharacter | None:
    """The bible character a shot's ``name`` means, or None (an extra): an exact match
    (case ignored), else the same words without articles, else the one bible name that
    contains all of the name's words ("Ray" → "Ray Vance")."""
    found = bible.find(name)
    if found is not None:
        return found
    key = _name_words(name)
    if not key:
        return None
    same = [c for c in bible.characters if _name_words(c.name) == key]
    if len(same) == 1:
        return same[0]
    within = [c for c in bible.characters if key <= _name_words(c.name)]
    return within[0] if len(within) == 1 else None


def scores_to_json(s: CandidateScores) -> dict[str, Any]:
    """:class:`CandidateScores` as JSON (exact floats, so a gate re-run is identical)."""

    def box(b: Box | None) -> dict[str, Any] | None:
        if b is None:
            return None
        return {"x0": b.x0, "y0": b.y0, "x1": b.x1, "y1": b.y1, "score": b.score}

    return {
        "artifact": s.artifact,
        "prompt": s.prompt,
        "alignment": s.alignment,
        "aesthetic": s.aesthetic,
        "characters": [
            {
                "name": c.name,
                "similarity": c.similarity,
                "ratio": c.ratio,
                "reference_mean": c.reference_mean,
                "detected": c.detected,
                "query": c.query,
                "box": box(c.box),
            }
            for c in s.characters
        ],
        "style": (
            None
            if s.style is None
            else {
                "similarity": s.style.similarity,
                "ratio": s.style.ratio,
                "reference_mean": s.style.reference_mean,
            }
        ),
    }


def scores_from_json(d: Mapping[str, Any]) -> CandidateScores:
    style = d.get("style")
    return CandidateScores(
        artifact=d["artifact"],
        prompt=d["prompt"],
        alignment=float(d["alignment"]),
        aesthetic=float(d["aesthetic"]),
        characters=tuple(
            CharacterScore(
                name=c["name"],
                similarity=float(c["similarity"]),
                ratio=float(c["ratio"]),
                reference_mean=float(c["reference_mean"]),
                detected=bool(c["detected"]),
                query=c["query"],
                box=Box(**c["box"]) if c.get("box") else None,
            )
            for c in d.get("characters") or []
        ),
        style=(
            None
            if style is None
            else StyleScore(
                float(style["similarity"]), float(style["ratio"]), float(style["reference_mean"])
            )
        ),
    )


# =========================================================================== records


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Candidate(_Model):
    """One candidate image of one attempt."""

    digest: str
    seed: int
    job_key: str
    cache_hit: bool
    """Served from the job table in this pass (no provider call)."""
    scores: dict[str, Any] | None = None
    """:func:`scores_to_json` of its scores (None: not scored yet)."""
    scores_reused: bool = False
    """The scores were taken from the prior pass (not computed in this one)."""
    passed: bool | None = None
    failures: list[str] = []
    """The gate's failure sentences."""
    rank_score: float | None = None


class Attempt(_Model):
    """One prompt of one shot and its candidates."""

    number: int = Field(ge=1)
    prompt: str
    """The shot's image prompt for this attempt (what alignment is scored against)."""
    request_prompt: str
    """What the image model was asked (:func:`compose_prompt`)."""
    references: list[str]
    """Conditioning images (artifact digests)."""
    revision: Literal["original", "model", "reused", "kept"] = "original"
    """Where the prompt came from: the storyboard, the LLM, the prior pass, or the
    previous attempt's (the revision call failed)."""
    revised_for: list[str] = []
    """The gate reasons the revision was asked to fix."""
    revision_error: str | None = None
    candidates: list[Candidate] = []
    generated: bool = False
    """All candidates were requested (or the budget stopped it)."""
    best: str | None = None
    """The gate's best passing candidate of this attempt."""


class ShotKeyframe(_Model):
    """One shot's keyframe and how it was reached."""

    id: str
    characters: list[str]
    """The bible characters on screen (matched names)."""
    extras: list[str] = []
    """Names the shot lists that match no bible character (not conditioned, not scored)."""
    attempts: list[Attempt] = []
    status: Literal["pending", "passed", "failed", "no_keyframe"] = "pending"
    """``passed``: a candidate passed the gate; ``failed``: none did, ``accepted`` is the
    best failing one; ``no_keyframe``: no candidate was made (budget)."""
    accepted: str | None = None
    accepted_attempt: int | None = None

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def candidate(self, digest: str) -> Candidate | None:
        return next((c for a in self.attempts for c in a.candidates if c.digest == digest), None)


class CharacterReference(_Model):
    name: str
    prompt: str
    digests: list[str]
    conditioning: str | None
    """The image passed to the image model with the character's shots (None: the model
    takes no reference images)."""
    scoring: list[str]
    """The images identity is scored against."""
    query: str | None = None
    """What the character is ("red fox", "old man"), the detector's query for its crop
    (prompt ``keyframes/subject``); None: identity is scored on whole images."""


class KeyframesWork(_Model):
    """The stage's progress and, at ``phase == "done"``, its result (JSON in the
    pipeline's ``keyframes_work`` / ``keyframes_result`` channels)."""

    run_id: str
    pass_number: int = 1
    storyboard: Storyboard
    config: KeyframesConfig
    gate: dict[str, Any]
    """The gate's configuration (``GateConfig.as_json()``)."""
    width: int
    height: int
    max_dollars: str | None = None
    phase: Phase = "subjects"
    attempt: int = 1
    steps: int = 0
    """Steps (phases) done so far."""
    references: list[CharacterReference] = []
    style_references: list[str] = []
    shots: list[ShotKeyframe] = []
    budget_trip: str | None = None
    generated: int = 0
    """Images this pass generated (provider calls), over its finished steps."""
    cache_hits: int = 0
    """Images this pass got from the job table without a provider call."""
    subjects: dict[str, str | None] = {}
    """Character name -> what it is (the detector query; None: none), from the subjects
    phase."""
    revision_calls: int = 0
    subject_calls: int = 0
    """LLM calls naming the characters for the detector (one per character, pass 1)."""
    revision_usage: Usage = Usage()
    """Usage of all the stage's LLM calls (revisions and subjects)."""

    def shot(self, shot_id: str) -> ShotKeyframe | None:
        return next((s for s in self.shots if s.id == shot_id), None)

    def reference(self, name: str) -> CharacterReference | None:
        return next((r for r in self.references if r.name == name), None)

    @property
    def done(self) -> bool:
        return self.phase == "done"


class CharacterSubject(BaseModel):
    """The subject call's answer."""

    model_config = ConfigDict(extra="forbid")

    subject: str = Field(description="What the character is, in one to three words.")


class RevisedPrompt(BaseModel):
    """The revision call's answer."""

    model_config = ConfigDict(extra="forbid")

    image_prompt: str = Field(description="The new image prompt for the shot.")


class KeyframesChannels(TypedDict, total=False):
    """The pipeline channels the keyframes nodes write (JSON values)."""

    keyframes_work: dict[str, Any] | None
    keyframes_result: dict[str, Any] | None


class KeyframesState(KeyframesChannels, total=False):
    """Everything the keyframes nodes read and write."""

    run_id: str
    max_dollars: str
    """The run's dollar ceiling (decimal string; empty: none)."""
    interview_result: dict[str, Any] | None
    storyboard_result: dict[str, Any] | None


# =========================================================================== the stage


class KeyframesStage:
    """The keyframes stage (see the module docstring).

    ``model``: the LLM for prompt revisions. ``images``, ``scorer``, ``runner``: the image
    model, the scorers and the job runner (its ledger is the run's). ``sinks``: the LLM
    agents' sinks (tracing, the event log); ``event_sinks``: where the stage's own events
    go (the event log). ``release_llm``: frees the LLM's GPU memory before an image or
    scoring phase (None: nothing to free). ``progress``: one line per step of work, for a
    CLI."""

    def __init__(
        self,
        model: ChatModel,
        *,
        images: ImageModel,
        scorer: KeyframeScorer,
        runner: JobRunner,
        gate: GateConfig | None = None,
        config: KeyframesConfig | None = None,
        prompts: PromptSource | None = None,
        effort: Effort | None = None,
        sinks: Sequence[EventSink] = (),
        event_sinks: Sequence[EventSink] = (),
        release_llm: Callable[[], Awaitable[None]] | None = None,
        progress: Progress | None = None,
        budgets: RunBudgets | None = None,
    ) -> None:
        source = prompts if prompts is not None else FilePromptSource(PROMPT_DIR)
        self.budgets = budgets
        """The pipeline's ceilings (:mod:`studio.budgets`); None: only ``max_dollars``
        (see "Budget")."""
        self.model = model
        self.images = images
        self.scorer = scorer
        self.runner = runner
        self.gate = gate or GateConfig()
        self.config = config or KeyframesConfig()
        self.revise_prompt = source.get(REVISE_PROMPT)
        self.subject_prompt = source.get(SUBJECT_PROMPT)
        self.effort: Effort | None = effort
        self.sinks = tuple(sinks)
        self.event_sinks = tuple(event_sinks)
        self.release_llm = release_llm
        self.progress = progress
        self._llm_loaded = True  # the storyboard stage ran on it just before

    # ------------------------------------------------------------------ graph

    def add_to(self, graph: StateGraph[Any, Any, Any, Any], *, then: str) -> str:
        """Add ``keyframes_start`` and the ``keyframes_step`` loop to ``graph``; the
        finished stage continues to ``then``. Returns the entry node."""
        graph.add_node(START_NODE, self._start)
        graph.add_node(STEP_NODE, self._step_node)
        graph.add_edge(START_NODE, STEP_NODE)

        def route(state: KeyframesState) -> str:
            return then if state.get("keyframes_result") else STEP_NODE

        graph.add_conditional_edges(STEP_NODE, route, [STEP_NODE, then])
        return START_NODE

    async def _start(self, state: KeyframesState) -> dict[str, Any]:
        approved = stage_input(state, "storyboard_result", StoryboardResult)
        brief = brief_from_state(state)
        run_id = str(state.get("run_id") or approved.run_id)
        max_dollars = state.get("max_dollars") or None
        work = self.new_work(
            approved.storyboard,
            run_id=run_id,
            aspect_ratio=brief.aspect_ratio,
            max_dollars=Decimal(max_dollars) if max_dollars else None,
        )
        return {"keyframes_work": work.model_dump(mode="json"), "keyframes_result": None}

    async def _step_node(self, state: KeyframesState) -> dict[str, Any]:
        raw = state.get("keyframes_work")
        if not raw:
            raise RuntimeError("keyframes_step without keyframes_work: the start node did not run")
        work = await self.step(KeyframesWork.model_validate(raw))
        data = work.model_dump(mode="json")
        if work.done:
            return {"keyframes_work": None, "keyframes_result": data}
        return {"keyframes_work": data}

    # ------------------------------------------------------------------ driving

    def new_work(
        self,
        storyboard: Storyboard,
        *,
        run_id: str,
        aspect_ratio: str,
        max_dollars: Decimal | None = None,
        prior: KeyframesWork | None = None,
        pass_number: int | None = None,
    ) -> KeyframesWork:
        """The stage's starting point for ``storyboard``. With ``prior`` (an earlier
        pass's result for the same storyboard) the pass replays it: its configuration,
        frame size, gate settings and revised prompts are reused. ``pass_number``
        (default: 1, or the prior's + 1) labels the pass's ledger entries."""
        config = prior.config if prior is not None else self.config
        gate_json = prior.gate if prior is not None else self.gate.as_json()
        if prior is not None:
            width, height = prior.width, prior.height
        else:
            width, height = self.images.size(aspect_ratio, config.long_side)
        if pass_number is None:
            pass_number = prior.pass_number + 1 if prior is not None else 1
        bible = storyboard.bible
        shots = []
        for shot in storyboard.shots:
            matched: list[str] = []
            extras: list[str] = []
            for name in shot.characters:
                found = match_character(bible, name)
                if found is None:
                    extras.append(name)
                elif found.name not in matched:
                    matched.append(found.name)
            shots.append(ShotKeyframe(id=shot.id, characters=matched, extras=extras))
        return KeyframesWork(
            run_id=run_id,
            pass_number=pass_number,
            storyboard=storyboard,
            config=config,
            gate=gate_json,
            width=width,
            height=height,
            max_dollars=str(max_dollars) if max_dollars is not None else None,
            shots=shots,
        )

    async def run(
        self, work: KeyframesWork, *, prior: KeyframesWork | None = None
    ) -> KeyframesWork:
        """Step ``work`` until it is done (outside a graph: a second pass, an eval)."""
        while not work.done:
            work = await self.step(work, prior=prior)
        return work

    async def step(
        self, work: KeyframesWork, *, prior: KeyframesWork | None = None
    ) -> KeyframesWork:
        """Do the work's current phase for every shot; returns the updated work (a copy)."""
        work = work.model_copy(deep=True)
        step = _Step(self, work, prior)
        if work.phase == "subjects":
            await step.subjects()
        elif work.phase == "references":
            await step.references()
        elif work.phase == "generate":
            await step.generate()
        elif work.phase == "score":
            await step.score()
        elif work.phase == "revise":
            await step.revise()
        if work.phase == "done":
            await self.free(images=True, scorer=True)
        work.steps += 1
        return work

    # ------------------------------------------------------------------ the GPU

    async def free(self, *, images: bool = False, scorer: bool = False, llm: bool = False) -> None:
        """Free the GPU memory of the image model / the scorers / the LLM."""
        if images:
            self.images.unload()
        if scorer:
            s = self.scorer
            for m in (s.alignment, s.identity, s.aesthetic, s.detector, s.style):
                unload = getattr(m, "unload", None)
                if callable(unload):
                    unload()
        if llm and self._llm_loaded and self.release_llm is not None:
            await self.release_llm()
        if llm:
            self._llm_loaded = False

    def say(self, line: str) -> None:
        if self.progress is not None:
            self.progress(line)


def _envelope(run_id: str, invocation: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "invocation_id": invocation,
        "root_invocation_id": invocation,
        "agent": STAGE,
        "stage": STAGE,
    }


class _BudgetStop(Exception):
    pass


class _Step:
    """One phase of one pass (keeps :meth:`KeyframesStage.step` readable)."""

    def __init__(self, stage: KeyframesStage, work: KeyframesWork, prior: KeyframesWork | None):
        self.stage = stage
        self.work = work
        self.prior = prior
        self.cfg = work.config
        self.gate_cfg = gate_config(work.gate)
        self.bible = work.storyboard.bible
        self.shots: dict[str, Shot] = {s.id: s for s in work.storyboard.shots}
        self.inv = f"keyframes:{work.run_id}:p{work.pass_number}:s{work.steps}"
        self.span = f"keyframes:{work.run_id}:p{work.pass_number}"
        self.events = EventEmitter(
            envelope=_envelope(work.run_id, self.inv), seq=0, sinks=stage.event_sinks
        )
        self.budget = self._budget()
        self._refs: dict[str, CharacterRefs] = {}
        self._style: ReferenceSet | None = None

    def _budget(self) -> BudgetScope | None:
        budgets = self.stage.budgets
        if budgets is not None:  # in a pipeline: the run's and the stage's ceilings
            state = {"run_id": self.work.run_id, "max_dollars": self.work.max_dollars or ""}
            return budgets.scope(state, STAGE, check=False)  # trips are handled here
        if self.work.max_dollars is None:
            return None
        return BudgetScope(
            Budget(max_dollars=Decimal(self.work.max_dollars)),
            name="run",
            dollars=ledger_meter(self.stage.runner.ledger, run_id=self.work.run_id),
            snapshot=BudgetSnapshot(dollar_baseline=Decimal(0)),  # the run's whole spend
        )

    def tripped(self) -> BudgetTrip | None:
        """A ceiling reached before an LLM call: in a pipeline, raises
        :class:`~studio.budgets.BudgetStopped` (resumable); else the dollar trip."""
        if self.budget is None:
            return None
        if self.stage.budgets is None:
            return self.budget.check(frozenset({BudgetKind.DOLLARS}))
        trip = self.budget.check()
        if trip is not None:
            raise BudgetStopped(STAGE, trip, started=True)
        return None

    def labels(self, **extra: str) -> dict[str, str]:
        return {
            "run_id": self.work.run_id,
            "stage": STAGE,
            "keyframes_pass": str(self.work.pass_number),
            **extra,
        }

    def pending(self) -> list[ShotKeyframe]:
        return [s for s in self.work.shots if s.status == "pending"]

    async def job(self, request: MediaRequest, labels: dict[str, str]) -> JobResult:
        try:
            result = await self.stage.runner.run(
                request,
                self.stage.images.provider,
                labels=labels,
                budget=self.budget,
                events=self.events,
                parent_span_id=self.span,
            )
        except MediaBudgetExceeded as exc:
            if self.stage.budgets is not None:
                raise BudgetStopped(STAGE, exc.trip, started=True) from exc
            self.work.budget_trip = str(exc.trip)
            raise _BudgetStop from exc
        if result.cache_hit:
            self.work.cache_hits += 1
        else:
            self.work.generated += 1
        return result

    # ------------------------------------------------------------------ phases

    async def references(self) -> None:
        stage, work = self.stage, self.work
        queries = work.subjects
        await stage.free(scorer=True, llm=True)
        size = {"width": work.width, "height": work.height}
        conditioning = stage.images.max_references > 0
        try:
            for c in self.bible.characters:
                prompt = reference_prompt(c.look, self.bible.style)
                digests: list[str] = []
                made = 0
                for i in range(self.cfg.references_per_character):
                    request = stage.images.request(
                        prompt, seed=seed_of("reference", prompt, i), references=(), **size
                    )
                    result = await self.job(
                        request, self.labels(role="reference", character=c.name)
                    )
                    made += not result.cache_hit
                    if result.artifact.digest not in digests:
                        digests.append(result.artifact.digest)
                cond = digests[0] if conditioning and len(digests) >= 3 else None
                work.references.append(
                    CharacterReference(
                        name=c.name,
                        prompt=prompt,
                        digests=digests,
                        conditioning=cond,
                        scoring=digests[1:] if cond else digests,
                        query=queries.get(c.name),
                    )
                )
                stage.say(
                    f"  references for {c.name} ({queries.get(c.name) or 'no detector query'}): "
                    f"{len(digests)} image(s) ({made} generated, {len(digests) - made} from "
                    "the cache)"
                )
            if stage.scorer.style is not None:
                style = [d for r in work.references for d in r.scoring]
                if len(set(style)) < 2:
                    prompt = self.bible.style
                    style = []
                    for i in range(2):
                        request = stage.images.request(
                            prompt, seed=seed_of("style", prompt, i), references=(), **size
                        )
                        result = await self.job(request, self.labels(role="style"))
                        style.append(result.artifact.digest)
                work.style_references = list(dict.fromkeys(style))
        except _BudgetStop:
            stage.say(f"  budget reached: {work.budget_trip}")
            for shot in work.shots:
                shot.status = "no_keyframe"
            work.phase = "done"
            return
        for shot in work.shots:
            self._new_attempt(shot, 1, self.shots[shot.id].image_prompt, "original", [])
        work.phase = "generate"

    async def subjects(self) -> None:
        """Name each character for the detector, at most one LLM call per step (so a kill
        re-pays at most the call in flight); answers of the prior pass need no call."""
        work = self.work
        await self.stage.free(images=True, scorer=True)
        for c in self.bible.characters:
            if c.name in work.subjects:
                continue
            calls = work.subject_calls
            work.subjects[c.name] = await self._subject(c)
            if work.subject_calls > calls and any(
                x.name not in work.subjects for x in self.bible.characters
            ):
                return  # one paid call per step; the next step names the next character
        work.phase = "references"

    async def _subject(self, c: BibleCharacter) -> str | None:
        """What ``c`` is, for the detector: the prior pass's answer, else one LLM call
        (None when the call fails, the budget is reached, or the answer is empty)."""
        if self.prior is not None:
            before = self.prior.reference(c.name)
            if before is not None:
                return before.query
        if self.tripped() is not None:
            return None
        stage = self.stage
        rendered = stage.subject_prompt.render(name=c.name, look=c.look)
        agent = Agent(
            name="keyframes-subject",
            model=stage.model,
            output_schema=CharacterSubject,
            effort=stage.effort,
            max_output_tokens=output_cap(stage.model, _SUBJECT_MAX_OUTPUT_TOKENS),
            budget=_REVISE_BUDGET,
            sinks=stage.sinks,
        )
        labels = {**rendered.labels(), "keyframes_pass": str(self.work.pass_number)}
        context = RunContext(
            run_id=self.work.run_id,
            stage=STAGE,
            labels={**labels, "character": c.name},
            budget_parent=self.budget if stage.budgets is not None else None,
        )
        stage._llm_loaded = True
        result = await agent.run(rendered.text, context=context)
        if stage.budgets is not None:
            stage.budgets.check_stop(result.stop, self.budget, STAGE)
        self.work.subject_calls += 1
        self.work.revision_usage = self.work.revision_usage + result.usage
        if not result.completed or result.output is None:
            return None
        words_ = CharacterSubject.model_validate(result.output).subject.strip(" .\"'").split()
        return " ".join(words_[:MAX_SUBJECT_WORDS]) or None

    def _new_attempt(
        self,
        shot: ShotKeyframe,
        number: int,
        prompt: str,
        revision: Literal["original", "model", "reused", "kept"],
        reasons: list[str],
        error: str | None = None,
    ) -> None:
        cast = [c for c in (self.bible.find(n) for n in shot.characters) if c is not None]
        refs = [
            r.conditioning
            for r in (self.work.reference(c.name) for c in cast)
            if r is not None and r.conditioning is not None
        ][: self.stage.images.max_references]
        shot.attempts.append(
            Attempt(
                number=number,
                prompt=prompt,
                request_prompt=compose_prompt(prompt, cast, self.bible.style),
                references=refs,
                revision=revision,
                revised_for=reasons,
                revision_error=error,
            )
        )

    async def generate(self) -> None:
        stage, work = self.stage, self.work
        await stage.free(scorer=True, llm=True)
        todo = [s for s in self.pending() if not s.attempts[-1].generated]
        stage.say(
            f"Keyframes, attempt {work.attempt}: {self.cfg.candidates} candidate(s) for "
            f"{len(todo)} shot(s), {work.width}x{work.height}"
        )
        try:
            for shot in todo:
                att = shot.attempts[-1]
                made = hits = 0
                for i in range(len(att.candidates), self.cfg.candidates):
                    seed = seed_of("keyframe", shot.id, att.request_prompt, att.number, i)
                    request = stage.images.request(
                        att.request_prompt,
                        seed=seed,
                        width=work.width,
                        height=work.height,
                        references=tuple(att.references),
                    )
                    result = await self.job(
                        request,
                        self.labels(role="candidate", shot=shot.id, attempt=str(att.number)),
                    )
                    made += not result.cache_hit
                    hits += result.cache_hit
                    if any(c.digest == result.artifact.digest for c in att.candidates):
                        continue  # the same image twice: one candidate
                    att.candidates.append(
                        Candidate(
                            digest=result.artifact.digest,
                            seed=seed,
                            job_key=result.key,
                            cache_hit=result.cache_hit,
                        )
                    )
                att.generated = True
                stage.say(f"  {shot.id}: {made} generated, {hits} from the cache")
        except _BudgetStop:
            stage.say(f"  budget reached: {work.budget_trip}")
        work.phase = "score"

    def _prior_scores(self, shot: ShotKeyframe, digest: str) -> dict[str, Any] | None:
        if self.prior is None:
            return None
        before = self.prior.shot(shot.id)
        found = before.candidate(digest) if before is not None else None
        return found.scores if found is not None else None

    async def _character_refs(self, name: str) -> CharacterRefs | None:
        if name not in self._refs:
            ref = self.work.reference(name)
            if ref is None or len(set(ref.scoring)) < 2:
                return None
            self._refs[name] = await self.stage.scorer.character_refs(
                name, ref.scoring, query=ref.query
            )
        return self._refs[name]

    async def _style_refs(self) -> ReferenceSet | None:
        if self._style is None and len(set(self.work.style_references)) >= 2:
            self._style = await self.stage.scorer.style_refs(self.work.style_references)
        return self._style

    async def score(self) -> None:
        stage, work = self.stage, self.work
        await stage.free(images=True, llm=True)
        stage.say(f"Keyframes, attempt {work.attempt}: scoring and gating")
        for shot in self.pending():
            att = shot.attempts[-1]
            if not att.candidates:
                self._finish_failed(shot)
                continue
            for cand in att.candidates:
                if cand.scores is not None:
                    continue
                reused = self._prior_scores(shot, cand.digest)
                if reused is not None:
                    cand.scores, cand.scores_reused = reused, True
                    continue
                characters = [
                    r for r in [await self._character_refs(n) for n in shot.characters] if r
                ]
                scores = await stage.scorer.score(
                    cand.digest,
                    prompt=att.prompt,
                    characters=characters,
                    style=await self._style_refs(),
                    events=self.events,
                    parent_span_id=self.span,
                )
                cand.scores = scores_to_json(scores)
            decision = gate(
                [scores_from_json(c.scores or {}) for c in att.candidates], self.gate_cfg
            )
            for cand, verdict in zip(att.candidates, decision.verdicts, strict=True):
                cand.passed = verdict.passed
                cand.failures = [f.reason for f in verdict.failures]
                cand.rank_score = verdict.rank_score
            att.best = decision.best
            if decision.best is not None:
                self._accept(shot, decision.best, att.number, passed=True)
                stage.say(f"  {shot.id}: passed ({_brief_scores(shot, decision.best)})")
            elif identity_only(decision):
                stage.say(f"  {shot.id}: only identity failed; no prompt revision for that")
                self._finish_failed(shot)
            elif len(shot.attempts) < self.cfg.max_attempts and work.budget_trip is None:
                reasons = decision.reasons()
                stage.say(f"  {shot.id}: no candidate passed: {reasons[0] if reasons else '?'}")
            else:
                self._finish_failed(shot)
        work.phase = "revise" if self.pending() else "done"

    def _finish_failed(self, shot: ShotKeyframe) -> None:
        """No more attempts: the best candidate over all attempts, though it failed."""
        scored = {
            c.digest: (a.number, c)
            for a in shot.attempts
            for c in a.candidates
            if c.scores is not None
        }
        if not scored:
            shot.status = "no_keyframe"
            self.stage.say(f"  {shot.id}: no keyframe (nothing was generated)")
            return
        decision = gate(
            [scores_from_json(c.scores or {}) for _, c in scored.values()], self.gate_cfg
        )
        best = max(decision.verdicts, key=lambda v: v.rank_score).artifact
        self._accept(shot, best, scored[best][0], passed=False)
        self.stage.say(
            f"  {shot.id}: FAILED the gate after {len(shot.attempts)} attempt(s); keeping the "
            f"best failing candidate ({_brief_scores(shot, best)})"
        )

    def _accept(self, shot: ShotKeyframe, digest: str, attempt: int, *, passed: bool) -> None:
        shot.status = "passed" if passed else "failed"
        shot.accepted, shot.accepted_attempt = digest, attempt
        self.events.emit(
            ArtifactAccepted,
            span_id=f"accept/{shot.id}",
            parent_span_id=self.span,
            artifact=digest,
            subject=shot.id,
            passed=passed,
            attempt=attempt,
        )

    async def revise(self) -> None:
        """Revise the prompts of the round's failed shots: at most one LLM call per step,
        so each paid revision is checkpointed before the next (a kill re-runs at most the
        call in flight); prompts reused from the prior pass need no call."""
        stage, work = self.stage, self.work
        await stage.free(images=True, scorer=True)
        todo = [s for s in self.pending() if len(s.attempts) == work.attempt]
        if len(todo) == len(self.pending()) and todo:
            stage.say(f"Revising {len(todo)} prompt(s) from the gate's reasons")
        for shot in todo:
            att = shot.attempts[-1]
            reasons = _reasons(att)
            number = att.number + 1
            before = self.prior.shot(shot.id) if self.prior is not None else None
            if before is not None and len(before.attempts) >= number:
                prompt = before.attempts[number - 1].prompt
                self._new_attempt(shot, number, prompt, "reused", reasons)
                stage.say(f"  {shot.id}: the revised prompt of the earlier pass is reused")
                continue
            trip = self.tripped()
            if trip is not None:
                work.budget_trip = str(trip)
                self._finish_failed(shot)
                continue
            prompt, revision, error = await self._revised(shot, att, reasons, number)
            self._new_attempt(shot, number, prompt, revision, reasons, error)
            shown = prompt if revision == "model" else f"kept ({error})"
            stage.say(f"  {shot.id}: {shown}")
            if any(len(s.attempts) == work.attempt for s in self.pending()):
                return  # one paid call per step; the next step revises the next shot
        work.attempt += 1
        work.phase = "generate" if self.pending() else "done"

    async def _revised(
        self, shot: ShotKeyframe, att: Attempt, reasons: list[str], number: int
    ) -> tuple[str, Literal["model", "kept"], str | None]:
        stage = self.stage
        source = self.shots[shot.id]
        cast = [c for c in (self.bible.find(n) for n in shot.characters) if c is not None]
        rendered = stage.revise_prompt.render(
            shot_id=shot.id,
            framing=source.framing,
            setting=source.setting,
            action=source.action,
            prompt=att.prompt,
            characters=[{"name": c.name, "look": c.look} for c in cast],
            style=self.bible.style,
            reasons=reasons,
            attempt=number,
            max_attempts=self.cfg.max_attempts,
        )
        agent = Agent(
            name="keyframes-revise",
            model=stage.model,
            output_schema=RevisedPrompt,
            effort=stage.effort,
            max_output_tokens=output_cap(stage.model, _REVISE_MAX_OUTPUT_TOKENS),
            budget=_REVISE_BUDGET,
            sinks=stage.sinks,
        )
        context = RunContext(
            run_id=self.work.run_id,
            stage=STAGE,
            labels={
                **rendered.labels(),
                "keyframes_pass": str(self.work.pass_number),
                "shot": shot.id,
                "attempt": str(number),
            },
            budget_parent=self.budget if stage.budgets is not None else None,
        )
        stage._llm_loaded = True
        result = await agent.run(rendered.text, context=context)
        if stage.budgets is not None:
            stage.budgets.check_stop(result.stop, self.budget, STAGE)
        self.work.revision_calls += 1
        self.work.revision_usage = self.work.revision_usage + result.usage
        text = ""
        if result.completed and result.output is not None:
            text = RevisedPrompt.model_validate(result.output).image_prompt.strip()
        if not text:
            why = result.error or f"stopped: {result.stop_reason}"
            return att.prompt, "kept", f"the revision call gave no prompt ({why})"
        return text[:MAX_PROMPT_CHARS], "model", None


def identity_only(decision: GateDecision) -> bool:
    """Every failure of every candidate is the identity check (see step 4 in the module
    docstring: a prompt revision does not fix those)."""
    failures = [f for v in decision.verdicts for f in v.failures]
    return bool(failures) and all(f.check == "character" for f in failures)


def _reasons(att: Attempt) -> list[str]:
    """The attempt's distinct failure sentences, most frequent first."""
    counts: dict[str, int] = {}
    for c in att.candidates:
        for r in c.failures:
            counts[r] = counts.get(r, 0) + 1
    return sorted(counts, key=lambda r: -counts[r])


def _brief_scores(shot: ShotKeyframe, digest: str) -> str:
    cand = shot.candidate(digest)
    if cand is None or cand.scores is None:
        return "no scores"
    s = cand.scores
    parts = [f"alignment {s['alignment']:.2f}"]
    parts += [f"{c['name']} {c['ratio']:.2f}x" for c in s.get("characters") or []]
    if s.get("style"):
        parts.append(f"style {s['style']['ratio']:.2f}x")
    parts.append(f"aesthetic {s['aesthetic']:.2f}")
    return ", ".join(parts)
