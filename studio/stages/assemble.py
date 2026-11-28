"""Assemble stage: the finished short (one mp4 under the run's files) and its manifest.

The plan's step 8. The stage builds the edit decision list (:class:`~studio.media.assembly.Edl`)
from the clips and audio stages' results: every clip at its shot's start on the timeline,
crossfades of :attr:`~studio.stages.clips.ClipsResult.crossfade_s`, each narration line at
its scene's narration start with its tempo, the music, the subtitles (:func:`subtitle_cues`:
each line cut into short cues timed by their share of the line's characters), loudness
target -16 LUFS integrated / -1.5 dBTP true peak. The render is one job of
:class:`~studio.media.assembly.AssemblyProvider` through the job table (same inputs, same
request: a second run gets the stored file at $0).

Outputs, in ``<files>/videos/<run_id>/pass-<n>/``:

* ``<run_id>.mp4``: the short (copied from the artifact store);
* ``manifest.json``: every artifact that went into it, with model, version, seed, prompt,
  cost (what generating it cost when it ran) and, for keyframes, the scores and the gate
  result: the character references the keyframes were conditioned on, each shot's
  keyframe and clip, the narration lines, the music, and the video itself; plus the
  timing plan and the measured streams (ffprobe).

The stage reads the file back with ffprobe and records its duration, size and streams in
the result (:class:`AssembleResult`, channel ``assemble_result``).
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict

from kit.artifacts import ArtifactStore
from kit.runtime import EventSink
from studio.budgets import RunBudgets
from studio.media.assembly import AssemblyProvider, ClipCue, Cue, Edl, LineCue
from studio.media.ffmpeg import probe
from studio.media.jobs import JobRunner
from studio.stages.audio import AudioResult
from studio.stages.clips import ClipsResult
from studio.stages.common import StageInputError, stage_input
from studio.stages.keyframes import KeyframesWork
from studio.stages.media import MediaCall, MediaState, Progress, money

__all__ = [
    "STAGE",
    "AssembleChannels",
    "AssembleResult",
    "AssembleStage",
    "build_edl",
    "subtitle_cues",
    "video_dir",
]

STAGE = "assemble"
FADE_S = 0.5
MAX_CUE_WORDS = 7
MAX_CUE_CHARS = 42
MIN_TAIL_WORDS = 2
"""A line's last cue of at most this many words is merged into the one before."""


class AssembleResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    pass_number: int = 1
    path: str
    """The finished short (absolute path)."""
    manifest: str
    """Its manifest (absolute path)."""
    digest: str
    job_key: str
    cache_hit: bool
    duration_s: float
    """Measured (ffprobe) length of the file."""
    planned_s: float
    """The timeline's length (the audio stage's timing)."""
    width: int
    height: int
    fps: int
    video_streams: int
    audio_streams: int
    size_bytes: int
    charged: str = "0"


class AssembleChannels(TypedDict, total=False):
    assemble_result: dict[str, Any] | None


def video_dir(files: Path, run_id: str, pass_number: int) -> Path:
    return files / "videos" / run_id / f"pass-{pass_number}"


def _chunks(text: str) -> list[str]:
    """``text`` in subtitle-sized pieces: at most :data:`MAX_CUE_WORDS` words and about
    :data:`MAX_CUE_CHARS` characters, broken after punctuation where one is near; a last
    piece of one or two words is joined to the one before (a little over the limits) or
    the two are split evenly."""
    out: list[str] = []
    current: list[str] = []
    for word in text.split():
        candidate = " ".join([*current, word])
        if current and (len(current) >= MAX_CUE_WORDS or len(candidate) > MAX_CUE_CHARS):
            out.append(" ".join(current))
            current = []
        current.append(word)
        if re.search(r"[.!?;:]$", word) and len(current) >= 3:
            out.append(" ".join(current))
            current = []
    if current:
        out.append(" ".join(current))
    if len(out) > 1 and len(out[-1].split()) <= MIN_TAIL_WORDS:
        # a lone word or two would flash by: join it to the cue before, or split the two
        # cues' words evenly when one cue would be too long
        joined = f"{out[-2]} {out[-1]}".split()
        if len(" ".join(joined)) <= MAX_CUE_CHARS + 8 and len(joined) <= MAX_CUE_WORDS + 2:
            out[-2:] = [" ".join(joined)]
        else:
            half = (len(joined) + 1) // 2
            out[-2:] = [" ".join(joined[:half]), " ".join(joined[half:])]
    return out


def subtitle_cues(text: str, start_s: float, spoken_s: float) -> list[Cue]:
    """Cues for one narration line spoken from ``start_s`` for ``spoken_s`` seconds, each
    on screen for its share of the line's characters."""
    pieces = _chunks(text)
    total = sum(len(p) for p in pieces) or 1
    cues = []
    t = start_s
    for piece in pieces:
        length = spoken_s * len(piece) / total
        cues.append(Cue(start_s=round(t, 3), end_s=round(t + length, 3), text=piece))
        t += length
    return cues


def build_edl(clips: ClipsResult, audio: AudioResult) -> tuple[Edl, list[str], dict[str, Any]]:
    """The edit list, its references (clips, lines, music) and a map from each
    reference index to what it is (for the manifest)."""
    refs: list[str] = []
    what: dict[str, Any] = {}

    def ref(digest: str, role: str, subject: str) -> int:
        refs.append(digest)
        what[str(len(refs) - 1)] = {"role": role, "subject": subject}
        return len(refs) - 1

    cues_clips = [
        ClipCue(input=ref(c.digest, "clip", c.shot), start_s=c.start_s) for c in clips.clips
    ]
    lines: list[LineCue] = []
    subtitles: list[Cue] = []
    for line in audio.lines:
        scene = audio.timing.scene(line.scene)
        if scene is None or scene.narration_start_s is None:
            continue
        index = ref(line.digest, "narration", f"scene {line.scene}")
        lines.append(LineCue(input=index, start_s=scene.narration_start_s, tempo=scene.tempo))
        subtitles += subtitle_cues(line.text, scene.narration_start_s, scene.spoken_s)
    music = ref(audio.music.digest, "music", "music") if audio.music is not None else None
    edl = Edl(
        width=clips.width,
        height=clips.height,
        fps=clips.fps,
        total_s=audio.timing.total_s,
        crossfade_s=clips.crossfade_s,
        fade_s=FADE_S,
        clips=cues_clips,
        narration=lines,
        music=music,
        subtitles=subtitles,
    )
    return edl, refs, what


class AssembleStage:
    """The assemble stage (see the module docstring). ``videos``: where the files go when
    the pipeline state names no run directory (``files``)."""

    def __init__(
        self,
        *,
        assembler: AssemblyProvider,
        runner: JobRunner,
        budgets: RunBudgets | None = None,
        event_sinks: Sequence[EventSink] = (),
        progress: Progress | None = None,
        files: Path | None = None,
    ) -> None:
        self.assembler = assembler
        self.runner = runner
        self.budgets = budgets
        self.event_sinks = tuple(event_sinks)
        self.progress = progress
        self.files = files

    @property
    def artifacts(self) -> ArtifactStore:
        return self.runner.artifacts

    async def node(self, state: MediaState) -> dict[str, Any]:
        work = stage_input(state, "keyframes_result", KeyframesWork)
        audio = stage_input(state, "audio_result", AudioResult)
        clips = stage_input(state, "clips_result", ClipsResult)
        named = state.get("files")
        files = Path(named) if named else self.files
        if files is None:
            raise StageInputError("no run directory (state 'files') to write the video to")
        result = await self.run(
            work,
            audio,
            clips,
            files=files,
            run_id=str(state.get("run_id") or work.run_id),
            state=dict(state),
        )
        return {"assemble_result": result.model_dump(mode="json")}

    async def run(
        self,
        work: KeyframesWork,
        audio: AudioResult,
        clips: ClipsResult,
        *,
        files: Path,
        run_id: str,
        pass_number: int = 1,
        state: dict[str, Any] | None = None,
        max_dollars: str | None = None,
    ) -> AssembleResult:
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
        edl, refs, what = build_edl(clips, audio)
        call.say(
            f"Assembling: {len(edl.clips)} clips, {len(edl.narration)} narration line(s), "
            f"{'music' if edl.music is not None else 'no music'}, {len(edl.subtitles)} "
            f"subtitle cue(s), {edl.total_s:.2f} s, loudness target {edl.loudness_i:g} LUFS"
        )
        result = await call.job(self.assembler.request(edl, refs), self.assembler, "video")
        out = video_dir(files, run_id, pass_number)  # files: absolute (the run state)
        path = out / f"{run_id}.mp4"
        data = await self.artifacts.get(result.artifact.digest)
        await asyncio.to_thread(_write, path, data)
        probed = await probe(path)
        streams = probed.get("streams") or []
        video = next((s for s in streams if s.get("codec_type") == "video"), {})
        manifest = await self._manifest(work, audio, clips, edl, what, refs, result, probed, path)
        manifest_path = out / "manifest.json"
        await asyncio.to_thread(
            manifest_path.write_text, json.dumps(manifest, indent=2) + "\n", "utf-8"
        )
        duration = float(probed.get("format", {}).get("duration") or 0.0)
        call.say(
            f"Finished video: {path} ({duration:.2f} s"
            f"{', from the cache' if result.cache_hit else ''})"
        )
        return AssembleResult(
            run_id=run_id,
            pass_number=pass_number,
            path=str(path),
            manifest=str(manifest_path),
            digest=result.artifact.digest,
            job_key=result.key,
            cache_hit=result.cache_hit,
            duration_s=duration,
            planned_s=edl.total_s,
            width=int(video.get("width") or 0),
            height=int(video.get("height") or 0),
            fps=edl.fps,
            video_streams=sum(s.get("codec_type") == "video" for s in streams),
            audio_streams=sum(s.get("codec_type") == "audio" for s in streams),
            size_bytes=len(data),
            charged=money(call.charged),
        )

    async def _provenance(self, digest: str) -> dict[str, Any]:
        m = await self.artifacts.manifest(digest)
        p = m.provenance
        keep = ("kind", "provider", "model", "model_version", "seed", "prompt", "cost", "job_key")
        return {"digest": digest, "media_type": m.media_type, **{k: p.get(k) for k in keep}}

    async def _manifest(
        self,
        work: KeyframesWork,
        audio: AudioResult,
        clips: ClipsResult,
        edl: Edl,
        what: Mapping[str, Any],
        refs: Sequence[str],
        result: Any,
        probed: Mapping[str, Any],
        path: Path,
    ) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        seen: set[str] = set()

        async def add(digest: str, role: str, **extra: Any) -> None:
            key = f"{role}:{digest}:{extra.get('shot') or extra.get('scene') or ''}"
            if key in seen:
                return
            seen.add(key)
            items.append({"role": role, **extra, **await self._provenance(digest)})

        for ref in work.references:
            for digest in ref.digests:
                await add(
                    digest,
                    "character_reference",
                    character=ref.name,
                    conditioning=digest == ref.conditioning,
                )
        for shot in work.shots:
            if shot.accepted is None:
                continue
            cand = shot.candidate(shot.accepted)
            await add(
                shot.accepted,
                "keyframe",
                shot=shot.id,
                gate=shot.status,
                attempt=shot.accepted_attempt,
                scores=cand.scores if cand is not None else None,
                gate_failures=cand.failures if cand is not None else [],
            )
        for clip in clips.clips:
            await add(
                clip.digest,
                "clip",
                shot=clip.shot,
                route=clip.route,
                reason=clip.reason,
                keyframe=clip.keyframe,
                start_s=clip.start_s,
                duration_s=clip.duration_s,
            )
        for line in audio.lines:
            scene = audio.timing.scene(line.scene)
            await add(
                line.digest,
                "narration",
                scene=line.scene,
                text=line.text,
                speech_s=line.speech_s,
                tempo=scene.tempo if scene else 1.0,
                start_s=scene.narration_start_s if scene else None,
            )
        if audio.music is not None:
            await add(audio.music.digest, "music", caption=audio.music.caption,
                      requested_s=audio.music.requested_s)  # fmt: skip
        await add(result.artifact.digest, "video", inputs=dict(what))
        cost = sum((Decimal(str(i.get("cost") or "0")) for i in items), Decimal(0))
        return {
            "run_id": work.run_id,
            "video": str(path),
            "digest": result.artifact.digest,
            "job_key": result.key,
            "edl": edl.model_dump(mode="json"),
            "references": list(refs),
            "timing": audio.timing.model_dump(mode="json"),
            "music_note": audio.music_note,
            "probe": dict(probed),
            "artifacts": items,
            "generation_cost": money(cost),
            "currency": "USD",
            "note": (
                "cost per artifact is what generating it cost when it ran (job table); "
                "a cache hit costs nothing again"
            ),
        }


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
