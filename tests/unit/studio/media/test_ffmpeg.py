"""The ffmpeg providers for real (Ken-Burns clips, the assembly), checked with ffprobe.

Skipped when ffmpeg / ffprobe are not installed. Small frames, so each test takes a few
seconds on the CPU. What is checked: a clip is deterministic and as long as asked; the
finished short is as long as the timeline (within a frame), has one video and one audio
stream, the size of the brief's aspect ratio, and an integrated loudness near the target;
a short with nothing to hear still has its audio stream.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from decimal import Decimal
from pathlib import Path

import pytest

from kit.artifacts import FilesystemArtifactStore
from kit.llm.ledger import Ledger
from kit.llm.pricing import PriceTable
from kit.runtime import AGENT_LEDGER_LABELS
from studio.media import JobRunner, MediaRequest, MemoryJobStore, UnsupportedMediaRequest
from studio.media.assembly import AssemblyProvider, ClipCue, Edl
from studio.media.fake import encode_png
from studio.media.ffmpeg import KenBurnsProvider, has_ffmpeg, probe
from studio.schemas import CreativeBrief
from studio.stages.assemble import AssembleStage
from studio.stages.clips import ClipsStage, VideoConfig
from tests.unit.studio.stage_fakes import BRIEF
from tests.unit.studio.test_media_tail import BOARD, RUN, SCRIPT, Media

pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="ffmpeg / ffprobe not installed")


def still(store_dir: Path) -> tuple[FilesystemArtifactStore, bytes]:
    store = FilesystemArtifactStore(store_dir)
    width, height = 32, 18
    rgb = bytes((x * 8 + y * 5) % 256 for y in range(height) for x in range(width) for _ in "rgb")
    return store, encode_png(width, height, rgb)


async def test_a_ken_burns_clip_is_deterministic_and_as_long_as_asked(tmp_path: Path) -> None:
    store, png = still(tmp_path / "a")
    ref = await store.put(png, media_type="image/png")
    kb = KenBurnsProvider(store)
    request = kb.request(ref.digest, width=96, height=54, duration_s=1.5, fps=24, motion="pan_left")
    first = await kb.generate(request, idempotency_key=request.key)
    again = await kb.generate(request, idempotency_key=request.key)
    assert first.data == again.data
    assert first.cost == 0
    path = tmp_path / "clip.mp4"
    path.write_bytes(first.data)
    info = await probe(path)
    (video,) = info["streams"]
    assert (video["codec_type"], video["width"], video["height"]) == ("video", 96, 54)
    assert int(video["nb_frames"]) == 36
    assert float(info["format"]["duration"]) == pytest.approx(1.5, abs=0.05)


async def test_ken_burns_refuses_what_it_cannot_make(tmp_path: Path) -> None:
    store, png = still(tmp_path / "a")
    ref = await store.put(png, media_type="image/png")
    kb = KenBurnsProvider(store)
    good = kb.request(ref.digest, width=96, height=54, duration_s=1, fps=24, motion="zoom_in")
    for bad in (
        good.model_copy(update={"width": 95}),
        MediaRequest(**{**good.model_dump(), "params": {**good.params, "motion": "spin"}}),
        MediaRequest(**{**good.model_dump(), "references": ()}),
    ):
        with pytest.raises(UnsupportedMediaRequest):
            await kb.generate(bad, idempotency_key=bad.key)


def loudness(path: Path) -> float:
    """Integrated loudness (LUFS) by ffmpeg's EBU R128 meter."""
    out = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "ebur128",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", out)[-1])


@pytest.mark.parametrize(
    ("aspect", "shape"), [("16:9", "wide"), ("9:16", "tall"), ("1:1", "square")]
)
async def test_the_finished_short_matches_the_timeline_and_the_brief(
    tmp_path: Path, aspect: str, shape: str
) -> None:
    m = Media(tmp_path)
    work = await m.keyframes(["passed", "failed", "passed", "passed"])
    brief: CreativeBrief = BRIEF.model_copy(update={"aspect_ratio": aspect})
    audio = await m.audio().run(SCRIPT, BOARD, brief, run_id=RUN)
    clips = await ClipsStage(
        ken_burns=KenBurnsProvider(m.artifacts), runner=m.runner, config=VideoConfig(long_side=160)
    ).run(work, audio.timing, aspect_ratio=aspect, run_id=RUN)
    stage = AssembleStage(assembler=AssemblyProvider(m.artifacts), runner=m.runner)
    done = await stage.run(work, audio, clips, files=tmp_path / "runs", run_id=RUN)

    path = Path(done.path)
    assert path == tmp_path / "runs" / "videos" / RUN / "pass-1" / f"{RUN}.mp4"
    assert done.duration_s == pytest.approx(audio.timing.total_s, abs=1 / 24 + 0.03)
    assert audio.timing.total_s > audio.timing.storyboard_s  # scene 3's line needed more
    assert (done.video_streams, done.audio_streams) == (1, 1)
    w, h = done.width, done.height
    assert {"wide": w > h, "tall": w < h, "square": w == h}[shape]
    assert (w, h) == (clips.width, clips.height)
    assert loudness(path) == pytest.approx(-16.0, abs=1.0)
    manifest = json.loads(await asyncio.to_thread(Path(done.manifest).read_text))
    roles = [a["role"] for a in manifest["artifacts"]]
    assert roles.count("keyframe") == roles.count("clip") == 4
    assert roles.count("narration") == 2
    assert roles.count("music") == 1
    assert roles[-1] == "video"
    for item in manifest["artifacts"]:
        assert {"model", "model_version", "seed", "prompt", "cost"} <= item.keys()
    keyframe = next(a for a in manifest["artifacts"] if a["role"] == "keyframe")
    assert keyframe["gate"] == "passed"
    assert "scores" in keyframe

    again = await stage.run(work, audio, clips, files=tmp_path / "runs", run_id=RUN)
    assert again.cache_hit
    assert again.digest == done.digest
    assert m.ledger.totals(run_id=RUN, stage="assemble").media_calls == 1


async def test_a_short_with_nothing_to_hear_still_has_an_audio_stream(tmp_path: Path) -> None:
    store, png = still(tmp_path / "a")
    ref = await store.put(png, media_type="image/png")
    kb = KenBurnsProvider(store)
    runner = JobRunner(
        MemoryJobStore(), store, Ledger(table=PriceTable(), index_labels=AGENT_LEDGER_LABELS)
    )
    clip = await runner.run(
        kb.request(ref.digest, width=64, height=36, duration_s=1.0, fps=12, motion="zoom_out"), kb
    )
    edl = Edl(
        width=64,
        height=36,
        fps=12,
        total_s=1.0,
        crossfade_s=0,
        fade_s=0,
        clips=[ClipCue(input=0, start_s=0)],
    )
    assembler = AssemblyProvider(store)
    out = await assembler.generate(
        assembler.request(edl, [clip.artifact.digest]), idempotency_key="k"
    )
    assert out.cost == Decimal(0)
    path = tmp_path / "silent.mp4"
    path.write_bytes(out.data)
    kinds = sorted(s["codec_type"] for s in (await probe(path))["streams"])
    assert kinds == ["audio", "video"]
