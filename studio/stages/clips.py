"""Clips stage: one clip per shot from its accepted keyframe, as long as the shot's slot.

The plan's step 6: "image-to-video only for shots that passed the keyframe gate". A
paid image-to-video model (``paid``, a :class:`VideoModel`; none is configured today: there
is no hosted video key) is used **only** for a shot whose keyframe passed the gate; every
other shot, and every shot when no paid model is configured, gets a **Ken-Burns** clip of
its accepted keyframe (:class:`studio.media.ffmpeg.KenBurnsProvider`: a slow zoom or pan,
$0, on the CPU), so the short is always complete:

==================================  ===============================================
the shot's keyframe                 its clip
==================================  ===============================================
passed the gate                     the paid model if configured, else Ken-Burns
best failing candidate              Ken-Burns of that candidate
no keyframe (the budget ran out)    Ken-Burns of the nearest earlier (else later)
                                    shot's keyframe
==================================  ===============================================

Lengths come from the audio stage's timing (:class:`~studio.stages.audio.Timing`): each
clip is its shot's slot plus the crossfade into the next shot (all but the last), so the
crossfades at assembly do not shorten the timeline. The Ken-Burns motion (zoom in or out,
pan left or right) is picked from a hash of the shot id and its keyframe, so the requests
are the same in every run and a second run is all cache hits. Video size: the brief's
aspect ratio at about the pixels of a 16:9 frame :attr:`VideoConfig.long_side` wide
(1280 → 1280x720, 720x1280, 960x960), even sides.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from kit.runtime import EventSink
from studio.budgets import RunBudgets
from studio.media.ffmpeg import MOTIONS
from studio.media.jobs import JobRunner
from studio.media.types import MediaProvider, MediaRequest
from studio.schemas import Storyboard
from studio.stages.audio import AudioResult, Timing
from studio.stages.common import StageInputError, brief_from_state, stage_input
from studio.stages.keyframes import KeyframesWork, frame_size, seed_of
from studio.stages.media import MediaCall, MediaState, Progress, money

__all__ = [
    "STAGE",
    "ClipRecord",
    "ClipsChannels",
    "ClipsResult",
    "ClipsStage",
    "VideoConfig",
    "VideoModel",
    "clip_source",
]

STAGE = "clips"


class VideoModel(MediaProvider, Protocol):
    """A video provider that builds image-to-video requests and frees its memory."""

    def request(
        self,
        keyframe: str,
        *,
        width: int,
        height: int,
        duration_s: float,
        fps: int,
        motion: str,
    ) -> MediaRequest: ...

    def unload(self) -> None: ...


class VideoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    long_side: int = Field(default=1280, ge=16, le=1920)
    crossfade_s: float = Field(default=0.4, ge=0, le=2)


class ClipRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shot: str
    digest: str
    job_key: str
    route: Literal["paid", "ken_burns"]
    reason: str
    keyframe: str
    keyframe_status: str
    """The keyframe's gate result (``passed``, ``failed``, ``no_keyframe``)."""
    motion: str
    start_s: float
    duration_s: float
    """The shot's slot on the timeline."""
    render_s: float
    """The clip's own length (the slot plus the crossfade into the next shot)."""
    cache_hit: bool
    cost: str


class ClipsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    pass_number: int = 1
    width: int
    height: int
    fps: int
    crossfade_s: float
    clips: list[ClipRecord]
    paid_model: str | None = None
    generated: int = 0
    cache_hits: int = 0
    charged: str = "0"


class ClipsChannels(TypedDict, total=False):
    clips_result: dict[str, Any] | None


def clip_source(work: KeyframesWork, index: int) -> tuple[str, str]:
    """(the keyframe digest shot ``index`` is animated from, why): its own accepted
    keyframe, else the nearest earlier one, else the nearest later one."""
    shots = work.shots
    own = shots[index]
    if own.accepted is not None:
        return own.accepted, (
            "passed the gate" if own.status == "passed" else "best failing candidate"
        )
    order = [*range(index - 1, -1, -1), *range(index + 1, len(shots))]
    for j in order:
        if shots[j].accepted is not None:
            return shots[j].accepted or "", f"no keyframe: {shots[j].id}'s keyframe is used"
    raise StageInputError("no shot has a keyframe: nothing to make clips of")


class ClipsStage:
    """The clips stage (see the module docstring)."""

    def __init__(
        self,
        *,
        ken_burns: VideoModel,
        runner: JobRunner,
        paid: VideoModel | None = None,
        config: VideoConfig | None = None,
        budgets: RunBudgets | None = None,
        event_sinks: Sequence[EventSink] = (),
        progress: Progress | None = None,
    ) -> None:
        self.ken_burns = ken_burns
        self.paid = paid
        self.runner = runner
        self.config = config or VideoConfig()
        self.budgets = budgets
        self.event_sinks = tuple(event_sinks)
        self.progress = progress

    async def node(self, state: MediaState) -> dict[str, Any]:
        work = stage_input(state, "keyframes_result", KeyframesWork)
        audio = stage_input(state, "audio_result", AudioResult)
        brief = brief_from_state(state)
        result = await self.run(
            work,
            audio.timing,
            aspect_ratio=brief.aspect_ratio,
            run_id=str(state.get("run_id") or work.run_id),
            state=dict(state),
        )
        return {"clips_result": result.model_dump(mode="json")}

    def size(self, aspect_ratio: str) -> tuple[int, int]:
        return frame_size(aspect_ratio, self.config.long_side, step=2)

    async def run(
        self,
        work: KeyframesWork,
        timing: Timing,
        *,
        aspect_ratio: str,
        run_id: str,
        pass_number: int = 1,
        state: dict[str, Any] | None = None,
        max_dollars: str | None = None,
        size: tuple[int, int] | None = None,
    ) -> ClipsResult:
        call = MediaCall(
            STAGE,
            run_id,
            pass_number,
            self.runner,
            budgets=self.budgets if state is not None else None,
            state=state or {},
            max_dollars=max_dollars,
            event_sinks=self.event_sinks,
            progress=self.progress,
        )
        storyboard: Storyboard = work.storyboard
        width, height = size or self.size(aspect_ratio)
        fps, fade = timing.fps, self.config.crossfade_s
        paid = self.paid
        call.say(
            f"Clips: {len(storyboard.shots)} shot(s) at {width}x{height}, {fps} fps; "
            + (
                f"{paid.name} for shots that passed the gate, Ken-Burns for the rest"
                if paid
                else "Ken-Burns for every shot (no paid video model)"
            )
        )
        clips: list[ClipRecord] = []
        last = len(work.shots) - 1
        try:
            for index, shot in enumerate(work.shots):
                slot = timing.shot(shot.id)
                keyframe, reason = clip_source(work, index)
                render = slot.duration_s + (fade if index < last else 0.0)
                motion = MOTIONS[seed_of("motion", shot.id, keyframe) % len(MOTIONS)]
                use_paid = paid is not None and shot.status == "passed"
                model = paid if use_paid and paid is not None else self.ken_burns
                request = model.request(
                    keyframe, width=width, height=height, duration_s=render, fps=fps,
                    motion=motion,
                )  # fmt: skip
                result = await call.job(request, model, "clip", shot=shot.id)
                if paid is not None and not use_paid:
                    reason += ": Ken-Burns (the paid model is only for shots that passed)"
                clips.append(
                    ClipRecord(
                        shot=shot.id,
                        digest=result.artifact.digest,
                        job_key=result.key,
                        route="paid" if use_paid else "ken_burns",
                        reason=reason,
                        keyframe=keyframe,
                        keyframe_status=shot.status,
                        motion=motion,
                        start_s=slot.start_s,
                        duration_s=slot.duration_s,
                        render_s=round(render, 3),
                        cache_hit=result.cache_hit,
                        cost=money(result.cost),
                    )
                )
                call.say(
                    f"  {shot.id}: {'paid' if use_paid else 'Ken-Burns ' + motion}, "
                    f"{render:.2f} s ({reason})"
                    f"{' from the cache' if result.cache_hit else ''}"
                )
        finally:
            for model in (self.ken_burns, paid):
                if model is not None:
                    model.unload()
        return ClipsResult(
            run_id=run_id,
            pass_number=pass_number,
            width=width,
            height=height,
            fps=fps,
            crossfade_s=fade,
            clips=clips,
            paid_model=paid.name if paid is not None else None,
            generated=call.generated,
            cache_hits=call.cache_hits,
            charged=money(call.charged),
        )
