"""ffmpeg as a media provider: Ken-Burns clips of a still, and the helpers both ffmpeg
providers share (running it, its version, probing a file).

:class:`KenBurnsProvider` is the plan's video fallback ("skip clips; Ken-Burns the
keyframes"), and with no hosted video key it is the working video provider: one clip per
shot, a slow zoom or pan over the shot's keyframe (ffmpeg ``zoompan``), ``libx264``
``yuv420p``, no audio. It runs on the CPU, so it never competes for the GPU, and it costs
an explicit $0 (price table entry ``ffmpeg / ken-burns``, unit ``second``).

Request (:meth:`KenBurnsProvider.request`): ``references``: the keyframe's digest;
``width`` / ``height``: the clip's size (even numbers); ``params``: ``duration_s``,
``fps``, ``motion`` (one of :data:`MOTIONS`). The motion is chosen by the caller (the clips
stage picks it from a hash of the shot), so the request says everything the output
depends on. ``model_version`` names the filter recipe and the ffmpeg build
(:func:`ffmpeg_version`): another ffmpeg never hits this one's cache.

Determinism: the same request run twice on this machine gave identical bytes (``-bitexact``
container and stream flags, no timestamps or encoder strings in the file; checked in
``tests/unit/studio/media/test_ffmpeg.py``). The job table keeps the first result anyway.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Any

from kit.artifacts import ArtifactStore
from kit.llm.pricing import PriceTable, default_price_table, media_cost
from studio.media.types import GeneratedMedia, MediaRequest, UnsupportedMediaRequest

__all__ = [
    "BITEXACT",
    "KEN_BURNS_MODEL",
    "MOTIONS",
    "PROVIDER",
    "FfmpegError",
    "KenBurnsProvider",
    "ffmpeg_version",
    "has_ffmpeg",
    "probe",
    "run_ffmpeg",
]

PROVIDER = "ffmpeg"
KEN_BURNS_MODEL = "ken-burns"
KEN_BURNS_RECIPE = "zoompan-v1"
MOTIONS = ("zoom_in", "zoom_out", "pan_left", "pan_right")
ZOOM = 1.12
"""How far a clip zooms in (or starts zoomed, for a pan or a zoom out)."""
MAX_SIDE = 1920
MAX_DURATION_S = 60.0
BITEXACT = ["-fflags", "+bitexact", "-flags:v", "+bitexact", "-map_metadata", "-1"]
"""Output flags that keep encoder strings and timestamps out of the file."""


class FfmpegError(RuntimeError):
    """ffmpeg (or ffprobe) failed; the message ends with its last lines of stderr."""


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@cache
def ffmpeg_version() -> str:
    """The ffmpeg build ("6.1.1-3ubuntu5"); raises :class:`FfmpegError` without ffmpeg."""
    if not has_ffmpeg():
        raise FfmpegError("ffmpeg / ffprobe not found on PATH (install ffmpeg)")
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-version"], capture_output=True, text=True, check=False
    ).stdout
    words = out.split()
    return words[2] if len(words) > 2 and words[0] == "ffmpeg" else "unknown"


async def run_ffmpeg(args: Sequence[str], *, cwd: Path, tool: str = "ffmpeg") -> str:
    """Run ``ffmpeg`` (or ``ffprobe``) with ``args`` in ``cwd``; returns stderr (ffmpeg's
    log; stdout for ffprobe). Raises :class:`FfmpegError` on a non-zero exit."""
    proc = await asyncio.create_subprocess_exec(
        tool,
        "-hide_banner",
        *args,
        cwd=cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await proc.communicate()
    except asyncio.CancelledError:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        raise
    text = err.decode("utf-8", "replace")
    if proc.returncode != 0:
        tail = "\n".join(text.strip().splitlines()[-6:])
        raise FfmpegError(f"{tool} exited with {proc.returncode}: {tail}")
    return out.decode("utf-8", "replace") if tool == "ffprobe" else text


async def probe(path: Path) -> dict[str, Any]:
    """``ffprobe`` of a file: ``{"format": ..., "streams": [...]}``."""
    out = await run_ffmpeg(
        ["-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        cwd=path.parent,
        tool="ffprobe",
    )
    return json.loads(out)


def _motion_filter(motion: str, frames: int, width: int, height: int, fps: int) -> str:
    """``zoompan`` over an input scaled to twice the output size (sub-pixel steps)."""
    last = max(1, frames - 1)
    t = f"(on/{last})"
    z = ZOOM - 1
    zoom, x, y = {
        "zoom_in": (f"1+{z}*{t}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"),
        "zoom_out": (f"{ZOOM}-{z}*{t}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"),
        "pan_left": (f"{ZOOM}", f"(iw-iw/zoom)*(1-{t})", "ih/2-(ih/zoom/2)"),
        "pan_right": (f"{ZOOM}", f"(iw-iw/zoom)*{t}", "ih/2-(ih/zoom/2)"),
    }[motion]
    return (
        f"scale={2 * width}:{2 * height}:flags=lanczos,setsar=1,"
        f"zoompan=z='{zoom}':x='{x}':y='{y}':d={frames}:s={width}x{height}:fps={fps},"
        "format=yuv420p"
    )


class KenBurnsProvider:
    """A ``video`` :class:`~studio.media.MediaProvider`: a slow zoom or pan over a still
    (see the module docstring). ``artifacts``: where the keyframe is read from."""

    def __init__(self, artifacts: ArtifactStore, *, table: PriceTable | None = None) -> None:
        self.artifacts = artifacts
        self.table = table if table is not None else default_price_table()

    @property
    def name(self) -> str:
        return PROVIDER

    @staticmethod
    def model_version() -> str:
        return f"{KEN_BURNS_RECIPE}+ffmpeg-{ffmpeg_version()}"

    def request(
        self,
        keyframe: str,
        *,
        width: int,
        height: int,
        duration_s: float,
        fps: int,
        motion: str,
    ) -> MediaRequest:
        return MediaRequest(
            kind="video",
            provider=PROVIDER,
            model=KEN_BURNS_MODEL,
            model_version=self.model_version(),
            prompt="",
            width=width,
            height=height,
            references=(keyframe,),
            params={"duration_s": round(duration_s, 3), "fps": fps, "motion": motion},
        )

    def unload(self) -> None:
        return None

    def _check(self, r: MediaRequest) -> tuple[int, int, float, int, str]:
        if r.kind != "video" or r.provider != PROVIDER or r.model != KEN_BURNS_MODEL:
            raise UnsupportedMediaRequest(f"not a Ken-Burns request: {r.provider}/{r.model}")
        if r.model_version != self.model_version():
            raise UnsupportedMediaRequest(
                f"request wants {r.model_version!r}; this build is {self.model_version()!r}"
            )
        if len(r.references) != 1:
            raise UnsupportedMediaRequest("a Ken-Burns clip takes exactly one still")
        width, height = r.width or 0, r.height or 0
        if width % 2 or height % 2 or not (2 <= width <= MAX_SIDE and 2 <= height <= MAX_SIDE):
            raise UnsupportedMediaRequest(f"width and height must be even, got {width}x{height}")
        params = dict(r.params)
        duration, fps, motion = params.get("duration_s"), params.get("fps"), params.get("motion")
        if not isinstance(duration, int | float) or not 0 < duration <= MAX_DURATION_S:
            raise UnsupportedMediaRequest(f"duration_s must be in (0, {MAX_DURATION_S}]")
        if not isinstance(fps, int) or not 1 <= fps <= 60:
            raise UnsupportedMediaRequest("fps must be an integer in 1..60")
        if motion not in MOTIONS:
            raise UnsupportedMediaRequest(f"motion must be one of {MOTIONS}")
        return width, height, float(duration), fps, str(motion)

    async def generate(self, request: MediaRequest, *, idempotency_key: str) -> GeneratedMedia:
        width, height, duration, fps, motion = self._check(request)
        cost = media_cost(
            self.table,
            provider=PROVIDER,
            model=KEN_BURNS_MODEL,
            unit="second",
            quantity=Decimal(str(duration)),
        )
        still = await self.artifacts.get(request.references[0])
        frames = max(1, round(duration * fps))
        with tempfile.TemporaryDirectory(prefix="kenburns-") as tmp:
            cwd = Path(tmp)
            (cwd / "still").write_bytes(still)
            await run_ffmpeg(
                [
                    "-v",
                    "error",
                    "-i",
                    "still",
                    "-vf",
                    _motion_filter(motion, frames, width, height, fps),
                    "-frames:v",
                    str(frames),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-threads",
                    "1",
                    *BITEXACT,
                    "clip.mp4",
                ],
                cwd=cwd,
            )
            data = (cwd / "clip.mp4").read_bytes()
        return GeneratedMedia(
            data=data,
            media_type="video/mp4",
            cost=cost,
            metadata={
                "frames": frames,
                "fps": fps,
                "motion": motion,
                "width": width,
                "height": height,
                "ffmpeg": ffmpeg_version(),
            },
        )
