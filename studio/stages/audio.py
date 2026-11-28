"""Audio stage: narration lines (TTS), the shots' final timing, and a music bed.

The plan's step 7, run **before** the clips (step 6): a clip's length depends on how long
its scene's narration takes to say, which is only known once the line is spoken.

1. **Narration.** One TTS request per script scene with narration (the scene's
   ``narration`` text as approved), through the job table; each line's length is read
   from its WAV header.
2. **Timing** (:func:`plan_timing`). The storyboard gives each shot whole seconds and each
   scene the sum of its shots; speech has its own length. A scene's line starts
   :data:`LEAD_S` after the scene does and must end :data:`TAIL_S` before it ends. A line
   that does not fit is first **sped up** (``atempo`` at assembly, at most
   :data:`MAX_TEMPO`, i.e. 15% faster, which keeps the voice natural); if it still does not
   fit, the **scene is lengthened** by what is missing, spread over its shots in proportion
   to their lengths and rounded up to whole frames. A line that fits is left alone and the
   rest of the scene plays without narration. Shots never get shorter, so the short can only
   grow (by what the narration needs; reported as ``extended_s``), never cut a word.
3. **Music** (optional: a stage without a music model ships narration only). One request
   for :func:`music_caption` of the brief (tone and style), for the short's length plus
   :data:`MUSIC_EXTRA_S` (the music model often ends its piece early; the assembly trims
   and fades it), seed from the caption and length. Before the music model loads, the LLM
   is released (``release_llm``); after it, the music model is unloaded: the GPU holds one
   model at a time.

Result (:class:`AudioResult`, channel ``audio_result``): the lines (text, artifact, length),
the timing (:class:`Timing`), the music track, and how many jobs ran or came from the cache.
Everything is a pure function of the approved script and storyboard, the brief and the
models, so a second run makes the same requests and pays nothing.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict

from kit.artifacts import ArtifactStore
from kit.runtime import EventSink
from studio.budgets import RunBudgets
from studio.media.jobs import JobRunner
from studio.media.types import MediaProvider, MediaRequest
from studio.media.wav import wav_info
from studio.schemas import CreativeBrief, Script, Shot, Storyboard
from studio.stages.common import brief_from_state, stage_input
from studio.stages.keyframes import seed_of
from studio.stages.media import MediaCall, MediaState, Progress, money
from studio.stages.script import ScriptResult
from studio.stages.storyboard import StoryboardResult

__all__ = [
    "LEAD_S",
    "MAX_TEMPO",
    "MUSIC_EXTRA_S",
    "STAGE",
    "TAIL_S",
    "AudioChannels",
    "AudioResult",
    "AudioStage",
    "MusicModel",
    "MusicTrack",
    "NarrationLine",
    "SceneTiming",
    "ShotTiming",
    "SpeechModel",
    "Timing",
    "music_caption",
    "plan_timing",
]

STAGE = "audio"
LEAD_S = 0.3
"""Silence at the start of a scene before its narration."""
TAIL_S = 0.4
"""Silence after a line before the scene ends (the crossfade sits in it)."""
MAX_TEMPO = 1.15
"""The most a line is sped up before its scene is lengthened instead."""
MUSIC_EXTRA_S = 8
FPS = 24
"""Frames per second of the timeline (shot lengths are whole frames)."""


class SpeechModel(MediaProvider, Protocol):
    """A TTS provider that also builds its requests and frees its memory."""

    def request(self, text: str) -> MediaRequest: ...

    def unload(self) -> None: ...


class MusicModel(MediaProvider, Protocol):
    """A music provider that also builds its requests and frees its memory."""

    def request(self, caption: str, *, duration_s: int, seed: int) -> MediaRequest: ...

    def unload(self) -> None: ...


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# =========================================================================== timing


class ShotTiming(_Model):
    id: str
    scene: int
    start_s: float
    duration_s: float
    storyboard_s: int


class SceneTiming(_Model):
    scene: int
    start_s: float
    duration_s: float
    storyboard_s: int
    speech_s: float | None = None
    """The line's length as spoken (None: no narration)."""
    tempo: float = 1.0
    narration_start_s: float | None = None
    extended_s: float = 0.0
    """How much longer the scene is than the storyboard's (to fit its line)."""

    @property
    def spoken_s(self) -> float:
        return (self.speech_s or 0.0) / self.tempo


class Timing(_Model):
    fps: int
    shots: list[ShotTiming]
    scenes: list[SceneTiming]
    total_s: float
    storyboard_s: int

    def shot(self, shot_id: str) -> ShotTiming:
        return next(s for s in self.shots if s.id == shot_id)

    def scene(self, number: int) -> SceneTiming | None:
        return next((s for s in self.scenes if s.scene == number), None)


def _frames_up(seconds: float, fps: int) -> int:
    return math.ceil(round(seconds * fps, 6))


def plan_timing(shots: Sequence[Shot], speech: Mapping[int, float], *, fps: int = FPS) -> Timing:
    """The timeline of ``shots`` (storyboard order) with each scene's narration of
    ``speech[scene]`` seconds placed in it (see step 2 of the module docstring)."""
    scenes: dict[int, list[Shot]] = {}
    for shot in shots:
        scenes.setdefault(shot.scene, []).append(shot)
    out_shots: list[ShotTiming] = []
    out_scenes: list[SceneTiming] = []
    frame = 0  # the timeline in whole frames
    for number, members in scenes.items():
        slot = sum(s.duration_s for s in members)
        spoken = speech.get(number)
        tempo, extra = 1.0, 0.0
        if spoken is not None:
            room = slot - LEAD_S - TAIL_S
            if spoken > room:
                tempo = min(MAX_TEMPO, spoken / room) if room > 0 else MAX_TEMPO
                tempo = math.ceil(tempo * 1000) / 1000
                extra = max(0.0, LEAD_S + spoken / tempo + TAIL_S - slot)
        scene_start = frame
        for shot in members:
            share = extra * shot.duration_s / slot
            frames = max(_frames_up(shot.duration_s, fps), _frames_up(shot.duration_s + share, fps))
            out_shots.append(
                ShotTiming(
                    id=shot.id,
                    scene=number,
                    start_s=frame / fps,
                    duration_s=frames / fps,
                    storyboard_s=shot.duration_s,
                )
            )
            frame += frames
        start = scene_start / fps
        duration = (frame - scene_start) / fps
        out_scenes.append(
            SceneTiming(
                scene=number,
                start_s=start,
                duration_s=duration,
                storyboard_s=slot,
                speech_s=spoken,
                tempo=tempo,
                narration_start_s=start + LEAD_S if spoken is not None else None,
                extended_s=round(duration - slot, 6),
            )
        )
    return Timing(
        fps=fps,
        shots=out_shots,
        scenes=out_scenes,
        total_s=frame / fps,
        storyboard_s=sum(s.duration_s for s in shots),
    )


# =========================================================================== records


class NarrationLine(_Model):
    scene: int
    text: str
    digest: str
    job_key: str
    speech_s: float
    cache_hit: bool
    cost: str
    """Dollars generating it cost (when it ran)."""


class MusicTrack(_Model):
    digest: str
    job_key: str
    caption: str
    seed: int
    requested_s: int
    length_s: float
    cache_hit: bool
    cost: str


class AudioResult(_Model):
    run_id: str
    pass_number: int = 1
    lines: list[NarrationLine]
    timing: Timing
    music: MusicTrack | None = None
    music_note: str | None = None
    """Why there is no music (no music model configured)."""
    generated: int = 0
    cache_hits: int = 0
    charged: str = "0"
    """Dollars this run of the stage paid (cache hits are free)."""


class AudioChannels(TypedDict, total=False):
    audio_result: dict[str, Any] | None


def music_caption(brief: CreativeBrief) -> str:
    """The music model's caption, from the brief's tone and style references."""
    styles = ", ".join(brief.style_references[:3])
    return (
        f"Instrumental underscore for a short film. Mood: {brief.tone}. In the spirit of "
        f"{styles}. Gentle, steady and continuous, soft dynamics, no vocals."
    )


# =========================================================================== the stage


class AudioStage:
    """The audio stage (see the module docstring). ``music`` None: narration only."""

    def __init__(
        self,
        *,
        speech: SpeechModel,
        music: MusicModel | None,
        runner: JobRunner,
        budgets: RunBudgets | None = None,
        event_sinks: Sequence[EventSink] = (),
        release_llm: Callable[[], Awaitable[None]] | None = None,
        progress: Progress | None = None,
        fps: int = FPS,
    ) -> None:
        self.speech = speech
        self.music = music
        self.runner = runner
        self.budgets = budgets
        self.event_sinks = tuple(event_sinks)
        self.release_llm = release_llm
        self.progress = progress
        self.fps = fps

    @property
    def artifacts(self) -> ArtifactStore:
        return self.runner.artifacts

    async def node(self, state: MediaState) -> dict[str, Any]:
        """The pipeline node: reads the approved script and storyboard and the brief."""
        script = stage_input(state, "script_result", ScriptResult).script
        storyboard = stage_input(state, "storyboard_result", StoryboardResult).storyboard
        brief = brief_from_state(state)
        result = await self.run(
            script,
            storyboard,
            brief,
            run_id=str(state.get("run_id") or ""),
            state=dict(state),
        )
        return {"audio_result": result.model_dump(mode="json")}

    async def run(
        self,
        script: Script,
        storyboard: Storyboard,
        brief: CreativeBrief,
        *,
        run_id: str,
        pass_number: int = 1,
        state: dict[str, Any] | None = None,
        max_dollars: str | None = None,
    ) -> AudioResult:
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
        scenes_with_shots = {s.scene for s in storyboard.shots}
        lines: list[NarrationLine] = []
        speaking = [
            (n, s.narration.strip())
            for n, s in enumerate(script.scenes, start=1)
            if s.narration.strip() and n in scenes_with_shots
        ]
        call.say(f"Narration: {len(speaking)} line(s) ({self.speech.name})")
        for number, text in speaking:
            result = await call.job(
                self.speech.request(text), self.speech, "narration", scene=str(number)
            )
            info = wav_info(await self.artifacts.get(result.artifact.digest))
            lines.append(
                NarrationLine(
                    scene=number,
                    text=text,
                    digest=result.artifact.digest,
                    job_key=result.key,
                    speech_s=info.duration_s,
                    cache_hit=result.cache_hit,
                    cost=money(result.cost),
                )
            )
            words = len(text.split())
            call.say(
                f"  scene {number}: {info.duration_s:.2f} s for {words} words"
                f"{' (from the cache)' if result.cache_hit else ''}"
            )
        self.speech.unload()
        timing = plan_timing(
            storyboard.shots, {line.scene: line.speech_s for line in lines}, fps=self.fps
        )
        for scene in timing.scenes:
            if scene.tempo != 1.0 or scene.extended_s > 0:
                call.say(
                    f"  scene {scene.scene}: the line is {scene.speech_s:.2f} s for a "
                    f"{scene.storyboard_s} s scene: spoken {scene.tempo:.3f}x faster"
                    + (f", scene {scene.extended_s:.2f} s longer" if scene.extended_s else "")
                )
        call.say(
            f"Timing: {timing.total_s:.2f} s in all (storyboard {timing.storyboard_s} s, "
            f"{len(timing.shots)} shots)"
        )
        music, note = None, None
        if self.music is None:
            note = "no music model configured: narration only"
            call.say(f"Music: {note}")
        else:
            music = await self._music(call, brief, timing)
        return AudioResult(
            run_id=run_id,
            pass_number=pass_number,
            lines=lines,
            timing=timing,
            music=music,
            music_note=note,
            generated=call.generated,
            cache_hits=call.cache_hits,
            charged=money(call.charged),
        )

    async def _music(self, call: MediaCall, brief: CreativeBrief, timing: Timing) -> MusicTrack:
        assert self.music is not None
        caption = music_caption(brief)
        duration = min(240, max(10, math.ceil(timing.total_s) + MUSIC_EXTRA_S))
        seed = seed_of("music", caption, duration)
        request = self.music.request(caption, duration_s=duration, seed=seed)
        if self.release_llm is not None:
            await self.release_llm()  # the GPU is the music model's now
        try:
            result = await call.job(request, self.music, "music")
        finally:
            self.music.unload()
        info = wav_info(await self.artifacts.get(result.artifact.digest))
        call.say(
            f"Music: {info.duration_s:.1f} s for a {timing.total_s:.1f} s short"
            f"{' (from the cache)' if result.cache_hit else ''}: {caption}"
        )
        return MusicTrack(
            digest=result.artifact.digest,
            job_key=result.key,
            caption=caption,
            seed=seed,
            requested_s=duration,
            length_s=info.duration_s,
            cache_hit=result.cache_hit,
            cost=money(result.cost),
        )
