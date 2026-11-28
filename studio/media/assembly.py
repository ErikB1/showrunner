"""The final cut as one ffmpeg job: clips with crossfades, narration on its scenes, music
ducked under it, loudness normalised, subtitles burned in.

:class:`AssemblyProvider` is a ``video`` :class:`~studio.media.MediaProvider` (provider
``ffmpeg``, model ``assemble``, an explicit $0 price): its request lists every input by
artifact digest (``references``: the clips in order, then the narration lines, then the
music) and carries the whole edit in ``params["edl"]`` (:class:`Edl`, built by the
assemble stage). So the finished short is a job like any other: the same storyboard, clips
and audio give the same request, and a second run gets the stored mp4 at $0.

What it renders (two ffmpeg passes in a temporary directory):

1. **Audio mix** (48 kHz stereo): each narration line resampled, sped up by its ``tempo``
   (``atempo``, when the timing plan asked for it) and delayed to its start; the lines
   summed; the music trimmed to the video's length, faded in and out, lowered by
   ``music_gain_db`` and **ducked** under the narration (``sidechaincompress`` keyed on the
   narration); narration and music summed. Its loudness is measured (``loudnorm``, EBU
   R128 integrated, true peak, range).
2. **Video + final audio**: the clips joined with ``xfade`` crossfades (clip ``k`` starts at
   ``clips[k].start_s``; each clip but the last is ``crossfade_s`` longer than its slot, so
   the crossfades do not shorten the timeline), the subtitles burned in (``subtitles``, an
   ASS file written from ``edl.subtitles``), a fade from and to black; the mix normalised to
   ``loudness_i`` LUFS / ``true_peak`` dBTP with the measured values (``loudnorm``
   ``linear=true``, the second pass of the usual two-pass method). ``libx264`` ``yuv420p``
   (``crf`` 20) and AAC 192 kb/s in an mp4 with ``+faststart``, cut to ``total_s``.

A short with no narration and no music gets a silent stereo track (one audio stream
always).
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from kit.artifacts import ArtifactStore
from kit.llm.pricing import PriceTable, default_price_table, media_cost
from studio.media.ffmpeg import BITEXACT, PROVIDER, ffmpeg_version, run_ffmpeg
from studio.media.types import GeneratedMedia, MediaRequest, UnsupportedMediaRequest

__all__ = [
    "ASSEMBLE_MODEL",
    "AssemblyProvider",
    "ClipCue",
    "Cue",
    "Edl",
    "LineCue",
    "ass_subtitles",
]

ASSEMBLE_MODEL = "assemble"
ASSEMBLE_RECIPE = "assemble-v1"
SAMPLE_RATE = 48_000
SUBTITLE_FONT = "DejaVu Sans"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClipCue(_Model):
    input: int = Field(ge=0)
    """Index into the request's ``references``."""
    start_s: float = Field(ge=0)
    """Where the clip starts on the timeline (its crossfade in begins here)."""


class LineCue(_Model):
    input: int = Field(ge=0)
    start_s: float = Field(ge=0)
    tempo: float = Field(default=1.0, ge=0.5, le=2.0)


class Cue(_Model):
    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)
    text: str


class Edl(_Model):
    """The edit decision list (``params["edl"]`` of an assembly request)."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: int = Field(ge=1, le=60)
    total_s: float = Field(gt=0)
    crossfade_s: float = Field(ge=0)
    fade_s: float = Field(ge=0)
    clips: list[ClipCue] = Field(min_length=1)
    narration: list[LineCue] = []
    music: int | None = None
    """The music's index in ``references`` (None: no music)."""
    music_gain_db: float = -8.0
    subtitles: list[Cue] = []
    loudness_i: float = -16.0
    """Integrated loudness target, LUFS (a common target for online video)."""
    true_peak: float = -1.5
    loudness_range: float = 11.0


def _ass_time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    h, rest = divmod(cs, 360_000)
    m, rest = divmod(rest, 6000)
    s, cs = divmod(rest, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("\\", "/").replace("{", "(").replace("}", ")")


def ass_subtitles(cues: Sequence[Cue], *, width: int, height: int) -> str:
    """An ASS subtitle file: white text with a black outline, bottom centre, sized to the
    frame (``PlayRes`` is the video's size)."""
    size = max(8, round(height * 0.055))
    outline = max(1, round(height / 360))
    margin = max(2, round(height * 0.06))
    side = max(2, round(width * 0.05))
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{SUBTITLE_FONT},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,"
        f"0,0,0,0,100,100,0,0,1,{outline},0,2,{side},{side},{margin},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for c in cues:
        lines.append(
            f"Dialogue: 0,{_ass_time(c.start_s)},{_ass_time(c.end_s)},Default,,0,0,0,,"
            f"{_ass_text(c.text)}"
        )
    return "\n".join(lines) + "\n"


def _f(x: float) -> str:
    """A number for a filter graph (no exponent, trailing zeros dropped)."""
    return format(Decimal(repr(round(x, 6))).normalize(), "f")


def mix_graph(edl: Edl) -> tuple[str, list[int]] | None:
    """The audio-mix filter graph and the reference indices it reads (in input order);
    None when there is no narration and no music."""
    inputs: list[int] = []
    parts: list[str] = []
    fmt = f"aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo"
    total = _f(edl.total_s)
    narr = None
    if edl.narration:
        labels = []
        for k, line in enumerate(edl.narration):
            inputs.append(line.input)
            tempo = f",atempo={_f(line.tempo)}" if line.tempo != 1.0 else ""
            delay = round(line.start_s * 1000)
            parts.append(f"[{len(inputs) - 1}:a]{fmt}{tempo},adelay={delay}:all=1[n{k}]")
            labels.append(f"[n{k}]")
        if len(labels) == 1:
            parts.append(f"{labels[0]}apad=whole_dur={total}[narr]")
        else:
            parts.append(
                f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:duration=longest,"
                f"apad=whole_dur={total}[narr]"
            )
        narr = "[narr]"
    mus = None
    if edl.music is not None:
        inputs.append(edl.music)
        fade_out = max(0.0, edl.total_s - 2.0)
        parts.append(
            f"[{len(inputs) - 1}:a]{fmt},atrim=0:{total},asetpts=N/SR/TB,"
            f"volume={_f(edl.music_gain_db)}dB,afade=t=in:d=1,"
            f"afade=t=out:st={_f(fade_out)}:d=2,apad=whole_dur={total}[mus]"
        )
        mus = "[mus]"
    if narr and mus:
        parts.append("[narr]asplit=2[voice][key]")
        parts.append(
            "[mus][key]sidechaincompress=threshold=0.02:ratio=8:attack=20:release=400[duck]"
        )
        parts.append(
            f"[duck][voice]amix=inputs=2:normalize=0:duration=longest,atrim=0:{total}[mix]"
        )
    elif narr or mus:
        parts.append(f"{narr or mus}atrim=0:{total}[mix]")
    else:
        return None
    return ";".join(parts), inputs


def video_graph(edl: Edl, first_input: int = 0) -> str:
    """The video filter graph: clips (inputs ``first_input``..) joined with crossfades,
    subtitles from ``subs.ass`` (when there are cues), fades from and to black."""
    parts = []
    n = len(edl.clips)
    for k in range(n):
        parts.append(f"[{first_input + k}:v]settb=AVTB,fps={edl.fps},format=yuv420p,setsar=1[c{k}]")
    last = "[c0]"
    for k in range(1, n):
        if edl.crossfade_s > 0:
            parts.append(
                f"{last}[c{k}]xfade=transition=fade:duration={_f(edl.crossfade_s)}:"
                f"offset={_f(edl.clips[k].start_s)}[x{k}]"
            )
        else:
            parts.append(f"{last}[c{k}]concat=n=2:v=1:a=0[x{k}]")
        last = f"[x{k}]"
    chain = []
    if edl.subtitles:
        chain.append("subtitles=subs.ass")
    if edl.fade_s > 0:
        chain.append(f"fade=t=in:st=0:d={_f(edl.fade_s)}")
        chain.append(f"fade=t=out:st={_f(max(0.0, edl.total_s - edl.fade_s))}:d={_f(edl.fade_s)}")
    chain.append(f"trim=duration={_f(edl.total_s)},format=yuv420p")
    parts.append(f"{last}{','.join(chain)}[vout]")
    return ";".join(parts)


_JSON_BLOCK = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def _loudness(log: str) -> dict[str, str] | None:
    """``loudnorm``'s measurement (its JSON block in the log); None for silence."""
    found = _JSON_BLOCK.findall(log)
    if not found:
        return None
    data = json.loads(found[-1])
    if not all(str(data.get(k, "-inf")).lstrip("-").replace(".", "", 1).isdigit()
               for k in ("input_i", "input_tp", "input_lra", "input_thresh")):  # fmt: skip
        return None  # -inf: silence
    return {k: str(v) for k, v in data.items()}


class AssemblyProvider:
    """See the module docstring. ``artifacts``: where the inputs are read from."""

    def __init__(self, artifacts: ArtifactStore, *, table: PriceTable | None = None) -> None:
        self.artifacts = artifacts
        self.table = table if table is not None else default_price_table()

    @property
    def name(self) -> str:
        return PROVIDER

    @staticmethod
    def model_version() -> str:
        return f"{ASSEMBLE_RECIPE}+ffmpeg-{ffmpeg_version()}"

    def request(self, edl: Edl, references: Sequence[str], *, title: str = "") -> MediaRequest:
        return MediaRequest(
            kind="video",
            provider=PROVIDER,
            model=ASSEMBLE_MODEL,
            model_version=self.model_version(),
            prompt=title,
            width=edl.width,
            height=edl.height,
            references=tuple(references),
            params={"edl": edl.model_dump(mode="json")},
        )

    def _edl(self, r: MediaRequest) -> Edl:
        if r.kind != "video" or r.provider != PROVIDER or r.model != ASSEMBLE_MODEL:
            raise UnsupportedMediaRequest(f"not an assembly request: {r.provider}/{r.model}")
        if r.model_version != self.model_version():
            raise UnsupportedMediaRequest(
                f"request wants {r.model_version!r}; this build is {self.model_version()!r}"
            )
        try:
            edl = Edl.model_validate(dict(r.params).get("edl"))
        except ValueError as exc:
            raise UnsupportedMediaRequest(f"bad edit decision list: {exc}") from exc
        used = [c.input for c in edl.clips] + [n.input for n in edl.narration]
        used += [edl.music] if edl.music is not None else []
        if any(i >= len(r.references) for i in used):
            raise UnsupportedMediaRequest("the edit list names an input the request lacks")
        if edl.width % 2 or edl.height % 2:
            raise UnsupportedMediaRequest("width and height must be even")
        return edl

    async def generate(self, request: MediaRequest, *, idempotency_key: str) -> GeneratedMedia:
        edl = self._edl(request)
        cost = media_cost(
            self.table,
            provider=PROVIDER,
            model=ASSEMBLE_MODEL,
            unit="second",
            quantity=Decimal(str(round(edl.total_s, 3))),
        )
        with tempfile.TemporaryDirectory(prefix="assemble-") as tmp:
            cwd = Path(tmp)
            for i, digest in enumerate(request.references):
                (cwd / f"in{i}").write_bytes(await self.artifacts.get(digest))
            if edl.subtitles:
                text = ass_subtitles(edl.subtitles, width=edl.width, height=edl.height)
                (cwd / "subs.ass").write_text(text, encoding="utf-8")
            measured = await self._mix(edl, cwd)
            await self._render(edl, cwd, measured)
            data = (cwd / "out.mp4").read_bytes()
        return GeneratedMedia(
            data=data,
            media_type="video/mp4",
            cost=cost,
            metadata={
                "ffmpeg": ffmpeg_version(),
                "width": edl.width,
                "height": edl.height,
                "fps": edl.fps,
                "total_s": edl.total_s,
                "loudness_target_lufs": edl.loudness_i,
                "measured_before_normalising": dict(measured) if measured else None,
            },
        )

    async def _mix(self, edl: Edl, cwd: Path) -> dict[str, str] | None:
        """Pass 1: the audio mix into ``mix.wav`` and its loudness (None: silent)."""
        graph = mix_graph(edl)
        if graph is None:
            await run_ffmpeg(
                ["-v", "error", "-f", "lavfi", "-i",
                 f"anullsrc=r={SAMPLE_RATE}:cl=stereo", "-t", _f(edl.total_s),
                 "-c:a", "pcm_f32le", "mix.wav"],
                cwd=cwd,
            )  # fmt: skip
            return None
        text, inputs = graph
        args: list[str] = ["-v", "error"]
        for i in inputs:
            args += ["-i", f"in{i}"]
        args += ["-filter_complex", text, "-map", "[mix]", "-c:a", "pcm_f32le", "mix.wav"]
        await run_ffmpeg(args, cwd=cwd)
        log = await run_ffmpeg(
            ["-v", "info", "-nostats", "-i", "mix.wav", "-af",
             f"loudnorm=I={_f(edl.loudness_i)}:TP={_f(edl.true_peak)}:"
             f"LRA={_f(edl.loudness_range)}:print_format=json", "-f", "null", "-"],
            cwd=cwd,
        )  # fmt: skip
        return _loudness(log)

    async def _render(self, edl: Edl, cwd: Path, measured: dict[str, str] | None) -> None:
        """Pass 2: the video, the normalised mix, muxed into ``out.mp4``."""
        args: list[str] = ["-v", "error"]
        for clip in edl.clips:
            args += ["-i", f"in{clip.input}"]
        args += ["-i", "mix.wav"]
        audio_in = len(edl.clips)
        if measured is not None:
            norm = (
                f"loudnorm=I={_f(edl.loudness_i)}:TP={_f(edl.true_peak)}:"
                f"LRA={_f(edl.loudness_range)}:measured_I={measured['input_i']}:"
                f"measured_TP={measured['input_tp']}:measured_LRA={measured['input_lra']}:"
                f"measured_thresh={measured['input_thresh']}:"
                f"offset={measured.get('target_offset', '0')}:linear=true,"
            )
        else:
            norm = ""
        audio = f"[{audio_in}:a]{norm}aresample={SAMPLE_RATE}[aout]"
        args += [
            "-filter_complex",
            f"{video_graph(edl)};{audio}",
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-r", str(edl.fps),
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SAMPLE_RATE), "-ac", "2",
            "-t", _f(edl.total_s),
            "-movflags", "+faststart",
            *BITEXACT, "-flags:a", "+bitexact",
            "out.mp4",
        ]  # fmt: skip
        await run_ffmpeg(args, cwd=cwd)
