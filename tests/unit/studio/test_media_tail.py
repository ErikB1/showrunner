"""The media tail's stage logic (audio, clips, assemble), offline: no ffmpeg, no GPU.

Speech, music and video are the deterministic fakes of ``studio.media.fake`` (a priced
fake video provider stands in for a paid image-to-video model, a free one for Ken-Burns);
the job table is in memory. What is checked: the timing plan (narration fits, is sped up,
or lengthens its scene), the gate rule for paid clips, request determinism and a second
run at $0, a budget stop in each stage, the GPU hand-over, the subtitle cues.
"""

from __future__ import annotations

from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from kit.artifacts import FilesystemArtifactStore
from kit.llm.ledger import Ledger
from kit.llm.pricing import PriceTable
from kit.runtime import AGENT_LEDGER_LABELS, Budget
from studio.budgets import BudgetStopped, RunBudgets
from studio.media import JobRunner, MemoryJobStore
from studio.media.assembly import AssemblyProvider
from studio.media.fake import (
    FakeMusicProvider,
    FakeSpeechProvider,
    FakeVideoProvider,
    encode_png,
)
from studio.media.wav import wav_info
from studio.schemas import CharacterBible, Scene, Script, Shot, ShotList, Storyboard
from studio.scoring import GateConfig
from studio.stages.assemble import AssembleStage, build_edl, subtitle_cues
from studio.stages.audio import (
    LEAD_S,
    MAX_TEMPO,
    TAIL_S,
    AudioResult,
    AudioStage,
    music_caption,
    plan_timing,
)
from studio.stages.clips import ClipsStage, VideoConfig, clip_source
from studio.stages.keyframes import KeyframesConfig, KeyframesWork, ShotKeyframe
from tests.unit.studio.stage_fakes import BRIEF

RUN = "run-media"


def shot(sid: str, seconds: int) -> Shot:
    return Shot(
        id=sid,
        scene=int(sid[2:4]),
        duration_s=seconds,
        framing="wide shot",
        characters=[],
        setting="a snowy forest",
        action="Something happens.",
        image_prompt=f"prompt of {sid}",
        narration="",
    )


SHOTS = [shot("sc01-sh01", 4), shot("sc01-sh02", 4), shot("sc02-sh01", 5), shot("sc03-sh01", 3)]
BOARD = Storyboard(
    bible=CharacterBible(style="soft watercolour", characters=[]),
    shot_list=ShotList(shots=SHOTS),
)
SCRIPT = Script(
    title="Pip",
    scenes=[
        Scene(duration_s=8, visuals="v1", narration="Pip wakes up in the snow.", citations=[]),
        Scene(duration_s=5, visuals="v2", narration="", citations=[]),
        Scene(
            duration_s=3,
            visuals="v3",
            # 12 words at 0.4 s each = 4.8 s of fake speech (+0.2 s): far more than 3 s
            narration="She runs and runs across the hills until the sun comes up again.",
            citations=[],
        ),
    ],
)


# =========================================================================== timing


def test_a_line_that_fits_is_left_alone_and_timing_is_in_whole_frames() -> None:
    t = plan_timing(SHOTS, {1: 3.0}, fps=24)
    one = t.scene(1)
    assert one is not None
    assert (one.tempo, one.extended_s, one.narration_start_s) == (1.0, 0.0, LEAD_S)
    assert [s.duration_s for s in t.shots] == [4, 4, 5, 3]
    assert [s.start_s for s in t.shots] == [0, 4, 8, 13]
    assert t.total_s == t.storyboard_s == 16


def test_a_slightly_long_line_is_sped_up_up_to_the_limit() -> None:
    room = 8 - LEAD_S - TAIL_S
    t = plan_timing(SHOTS, {1: room * 1.1}, fps=24)
    one = t.scene(1)
    assert one is not None
    assert 1.09 < one.tempo <= 1.101
    assert one.extended_s == 0
    assert t.total_s == 16
    assert LEAD_S + one.spoken_s + TAIL_S <= one.duration_s + 1e-9


def test_a_line_too_long_lengthens_its_scene_spread_over_its_shots() -> None:
    t = plan_timing(SHOTS, {1: 12.0}, fps=24)
    one = t.scene(1)
    assert one is not None
    assert one.tempo == MAX_TEMPO
    assert one.extended_s > 0
    assert LEAD_S + one.spoken_s + TAIL_S <= one.duration_s + 1e-9  # the whole line fits
    first, second = t.shot("sc01-sh01"), t.shot("sc01-sh02")
    assert first.duration_s == second.duration_s  # equal shots get equal shares
    assert first.duration_s > 4
    for s in t.shots:  # whole frames, never shorter than the storyboard
        assert s.duration_s >= s.storyboard_s
        assert abs(s.duration_s * 24 - round(s.duration_s * 24)) < 1e-9
    later = t.shot("sc02-sh01")
    assert later.start_s == first.duration_s + second.duration_s  # the timeline shifts
    assert t.total_s == pytest.approx(16 + one.extended_s)


# =========================================================================== rigs


class Media:
    """Fakes, a job table and a ledger that survive between stage runs (a "process")."""

    def __init__(self, tmp: Path, *, paid: bool = False) -> None:
        self.log: list[str] = []
        self.artifacts = FilesystemArtifactStore(tmp / "artifacts")
        self.jobs = MemoryJobStore()
        self.ledger = Ledger(table=PriceTable(), index_labels=AGENT_LEDGER_LABELS)
        self.runner = JobRunner(self.jobs, self.artifacts, self.ledger)
        self.speech = FakeSpeechProvider(on_call=lambda r: self.log.append("speech"))
        self.music = FakeMusicProvider(on_call=lambda r: self.log.append("music"))
        self.ken_burns = FakeVideoProvider(name="fake-kb", price_per_second=Decimal(0))
        self.paid = FakeVideoProvider(price_per_second=Decimal("0.02")) if paid else None

    async def release(self) -> None:
        self.log.append("release:llm")

    def audio(self, budgets: RunBudgets | None = None, *, music: bool = True) -> AudioStage:
        return AudioStage(
            speech=self.speech,
            music=self.music if music else None,
            runner=self.runner,
            budgets=budgets,
            release_llm=self.release,
        )

    def clips(self, budgets: RunBudgets | None = None) -> ClipsStage:
        return ClipsStage(
            ken_burns=self.ken_burns,
            paid=self.paid,
            runner=self.runner,
            budgets=budgets,
            config=VideoConfig(long_side=64),
        )

    async def keyframes(self, statuses: list[str]) -> KeyframesWork:
        shots = []
        for i, (s, status) in enumerate(zip(SHOTS, statuses, strict=True)):
            digest = None
            if status != "no_keyframe":
                png = encode_png(4, 2, bytes([i * 40 % 256]) * 24)
                digest = (await self.artifacts.put(png, media_type="image/png")).digest
            shots.append(
                ShotKeyframe.model_validate(
                    {"id": s.id, "characters": [], "status": status, "accepted": digest}
                )
            )
        return KeyframesWork(
            run_id=RUN,
            storyboard=BOARD,
            config=KeyframesConfig(long_side=64),
            gate=GateConfig().as_json(),
            width=64,
            height=36,
            phase="done",
            shots=shots,
        )

    def media_calls(self, stage: str) -> int:
        return self.ledger.totals(run_id=RUN, stage=stage).media_calls

    def charged(self) -> Decimal:
        return self.ledger.totals(run_id=RUN).cost_total


def budgets(ledger: Ledger, *, run: str | None = None, **stages: str) -> RunBudgets:
    return RunBudgets(
        ledger,
        stages={k: Budget(max_dollars=Decimal(v)) for k, v in stages.items()},
        max_dollars=Decimal(run) if run is not None else None,
    )


STATE = {"run_id": RUN, "max_dollars": ""}


# =========================================================================== audio


async def test_audio_speaks_each_scene_with_narration_and_times_the_shots(tmp_path: Path) -> None:
    m = Media(tmp_path)
    result = await m.audio().run(SCRIPT, BOARD, BRIEF, run_id=RUN)
    assert [line.scene for line in result.lines] == [1, 3]  # scene 2 is silent
    first = await m.artifacts.get(result.lines[0].digest)
    assert result.lines[0].speech_s == pytest.approx(wav_info(first).duration_s)
    three = result.timing.scene(3)
    assert three is not None
    assert three.tempo == MAX_TEMPO
    assert three.extended_s > 0  # 5 s of speech in 3 s
    assert result.timing.total_s > result.timing.storyboard_s
    assert result.music is not None
    assert result.music.caption == music_caption(BRIEF)
    assert result.music.requested_s >= result.timing.total_s
    # the GPU: the LLM is released before the music model runs, the music model unloaded
    assert m.log == ["speech", "speech", "release:llm", "music"]
    assert m.music.unloads == 1


async def test_without_a_music_model_the_short_has_narration_only(tmp_path: Path) -> None:
    m = Media(tmp_path)
    result = await m.audio(music=False).run(SCRIPT, BOARD, BRIEF, run_id=RUN)
    assert result.music is None
    assert result.music_note is not None
    assert "narration only" in result.music_note
    assert "music" not in m.log


# =========================================================================== clips


async def test_paid_video_only_for_shots_that_passed_the_gate(tmp_path: Path) -> None:
    m = Media(tmp_path, paid=True)
    work = await m.keyframes(["passed", "failed", "passed", "no_keyframe"])
    audio = await m.audio().run(SCRIPT, BOARD, BRIEF, run_id=RUN)
    result = await m.clips().run(work, audio.timing, aspect_ratio="16:9", run_id=RUN)
    assert [c.route for c in result.clips] == ["paid", "ken_burns", "paid", "ken_burns"]
    assert m.paid is not None
    assert [r.references[0] for r in m.paid.requests] == [
        work.shots[0].accepted,
        work.shots[2].accepted,
    ]
    # the failed shot is animated from its best failing candidate; the shot without a
    # keyframe borrows the nearest earlier one's
    assert result.clips[1].keyframe == work.shots[1].accepted
    assert result.clips[3].keyframe == work.shots[2].accepted
    assert "no keyframe" in result.clips[3].reason
    # each clip lasts its slot plus the crossfade into the next shot (not the last)
    fade = result.crossfade_s
    for clip, slot in zip(result.clips, audio.timing.shots, strict=True):
        last = clip is result.clips[-1]
        assert clip.render_s == pytest.approx(slot.duration_s + (0 if last else fade), abs=1e-3)
    paid_cost = sum(Decimal(c.cost) for c in result.clips if c.route == "paid")
    assert paid_cost > 0
    assert m.ledger.totals(run_id=RUN, stage="clips").cost_total == paid_cost


async def test_without_a_paid_model_every_shot_is_ken_burns(tmp_path: Path) -> None:
    m = Media(tmp_path)
    work = await m.keyframes(["passed", "failed", "passed", "passed"])
    audio = await m.audio().run(SCRIPT, BOARD, BRIEF, run_id=RUN)
    result = await m.clips().run(work, audio.timing, aspect_ratio="9:16", run_id=RUN)
    assert {c.route for c in result.clips} == {"ken_burns"}
    assert result.width < result.height  # the brief's aspect ratio
    assert result.width % 2 == 0
    assert result.height % 2 == 0


async def test_no_keyframe_at_all_is_an_error(tmp_path: Path) -> None:
    m = Media(tmp_path)
    work = await m.keyframes(["no_keyframe"] * 4)
    with pytest.raises(Exception, match="no shot has a keyframe"):
        clip_source(work, 0)


# =========================================================================== whole tail


async def run_tail(m: Media, work: KeyframesWork, tmp: Path, **kw: Any) -> list[Any]:
    """Audio and clips, then the assembly's request (no ffmpeg here)."""
    audio = await m.audio(kw.get("budgets")).run(
        SCRIPT, BOARD, BRIEF, run_id=RUN, state=kw.get("state")
    )
    clips = await m.clips(kw.get("budgets")).run(
        work, audio.timing, aspect_ratio="16:9", run_id=RUN, state=kw.get("state")
    )
    edl, refs, _ = build_edl(clips, audio)
    return [audio, clips, edl, refs]


async def test_requests_are_the_same_in_every_run_and_a_second_run_costs_nothing(
    tmp_path: Path,
) -> None:
    m = Media(tmp_path, paid=True)
    work = await m.keyframes(["passed", "failed", "passed", "passed"])
    audio1, clips1, edl1, refs1 = await run_tail(m, work, tmp_path)
    spent = m.charged()
    assert spent > 0
    keys1 = [r.key for r in m.speech.requests + m.music.requests]
    assert m.paid is not None
    keys1 += [r.key for r in m.paid.requests + m.ken_burns.requests]

    audio2, clips2, edl2, refs2 = await run_tail(m, work, tmp_path)
    assert (edl2, refs2) == (edl1, refs1)  # the same assembly request
    assert audio2.timing == audio1.timing
    assert [c.digest for c in clips2.clips] == [c.digest for c in clips1.clips]
    assert audio2.generated == clips2.generated == 0
    assert audio2.cache_hits == len(audio1.lines) + 1
    assert clips2.cache_hits == len(clips1.clips)
    assert m.charged() == spent  # nothing paid twice
    # the same job keys in a fresh job table ("another machine") too
    fresh = Media(tmp_path / "other", paid=True)
    await run_tail(fresh, await fresh.keyframes(["passed", "failed", "passed", "passed"]), tmp_path)
    keys2 = [r.key for r in fresh.speech.requests + fresh.music.requests]
    assert fresh.paid is not None
    keys2 += [r.key for r in fresh.paid.requests + fresh.ken_burns.requests]
    assert keys2 == keys1


async def test_a_reached_run_ceiling_stops_each_stage_before_it_spends(tmp_path: Path) -> None:
    m = Media(tmp_path, paid=True)
    work = await m.keyframes(["passed"] * 4)
    stopped = budgets(m.ledger, run="0")
    with pytest.raises(BudgetStopped) as audio_stop:
        await m.audio(stopped).run(SCRIPT, BOARD, BRIEF, run_id=RUN, state=STATE)
    assert audio_stop.value.stage == "audio"
    assert not audio_stop.value.started
    audio = await m.audio().run(SCRIPT, BOARD, BRIEF, run_id=RUN)
    with pytest.raises(BudgetStopped) as clips_stop:
        await m.clips(stopped).run(work, audio.timing, aspect_ratio="16:9", run_id=RUN, state=STATE)
    assert clips_stop.value.stage == "clips"
    clips = await m.clips().run(work, audio.timing, aspect_ratio="16:9", run_id=RUN)
    assembler = AssemblyProvider(m.artifacts)
    stage = AssembleStage(assembler=assembler, runner=m.runner, budgets=stopped)
    with pytest.raises(BudgetStopped) as assemble_stop:
        await stage.run(work, audio, clips, files=tmp_path, run_id=RUN, state=STATE)
    assert assemble_stop.value.stage == "assemble"
    assert m.media_calls("assemble") == 0


async def test_a_stage_ceiling_stops_mid_stage_and_a_resume_pays_nothing_twice(
    tmp_path: Path,
) -> None:
    m = Media(tmp_path, paid=True)
    work = await m.keyframes(["passed"] * 4)
    audio = await m.audio().run(SCRIPT, BOARD, BRIEF, run_id=RUN)
    tight = budgets(m.ledger, clips="0.05")  # the first paid clip (> $0.08) reaches it
    with pytest.raises(BudgetStopped) as stop:
        await m.clips(tight).run(work, audio.timing, aspect_ratio="16:9", run_id=RUN, state=STATE)
    assert stop.value.started
    assert m.paid is not None
    assert m.paid.calls == 1
    loose = budgets(m.ledger, clips="10")
    result = await m.clips(loose).run(
        work, audio.timing, aspect_ratio="16:9", run_id=RUN, state=STATE
    )
    assert m.paid.calls == len(SHOTS)  # the first clip came from the job table
    assert result.cache_hits == 1
    paid = [e for e in m.ledger.entries if e.media is not None and not e.cache_hit]
    keys = [e.media.job_key for e in paid if e.media is not None and e.stage == "clips"]
    assert len(keys) == len(set(keys)) == len(SHOTS)


async def test_a_reached_audio_ceiling_stops_before_the_music(tmp_path: Path) -> None:
    m = Media(tmp_path)
    tight = budgets(m.ledger, audio="0.0001")  # the first line's characters reach it
    with pytest.raises(BudgetStopped) as stop:
        await m.audio(tight).run(SCRIPT, BOARD, BRIEF, run_id=RUN, state=STATE)
    assert stop.value.stage == "audio"
    assert stop.value.started
    assert m.log == ["speech"]  # no second line, no music, the LLM never released


# =========================================================================== subtitles


def test_subtitle_cues_cover_the_line_in_order() -> None:
    text = "Pip wakes up in the snow. She stretches, sniffs the cold air and sets off at once."
    cues = subtitle_cues(text, 1.0, 6.0)
    assert " ".join(c.text for c in cues) == text
    assert cues[0].start_s == 1.0
    assert cues[-1].end_s == pytest.approx(7.0, abs=1e-3)
    assert all(a.end_s == pytest.approx(b.start_s, abs=1e-3) for a, b in pairwise(cues))
    assert all(len(c.text.split()) <= 9 for c in cues)
    assert cues[0].text == "Pip wakes up in the snow."  # broken after the full stop


def test_a_line_never_ends_on_a_lone_word() -> None:
    text = "Ada has watched the sea for decades. Tonight, the storm calls for one final act."
    cues = subtitle_cues(text, 0.3, 5.12)
    assert " ".join(c.text for c in cues) == text
    assert all(len(c.text.split()) >= 3 for c in cues)
    assert min(c.end_s - c.start_s for c in cues) > 1.0


async def test_the_edit_list_places_lines_at_their_scenes(tmp_path: Path) -> None:
    m = Media(tmp_path)
    work = await m.keyframes(["passed"] * 4)
    audio, clips, edl, refs = await run_tail(m, work, tmp_path)
    assert isinstance(audio, AudioResult)
    assert refs[: len(SHOTS)] == [c.digest for c in clips.clips]
    assert [c.start_s for c in edl.clips] == [s.start_s for s in audio.timing.shots]
    three = audio.timing.scene(3)
    assert three is not None
    line = edl.narration[1]
    assert (line.start_s, line.tempo) == (three.narration_start_s, three.tempo)
    assert edl.music == len(refs) - 1
    assert edl.total_s == audio.timing.total_s
    assert edl.subtitles[-1].end_s <= edl.total_s
