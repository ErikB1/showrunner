"""Recorded demo runs: a finished real run packaged as a bundle, replayed to visitors.

A small public server has no GPU and the pipeline's image, speech and music models are
local, so the public demo shows the pipeline by **replaying** a recording of a real run:
its event log streamed at a readable pace over the same SSE message shape as a live run
(``GET /runs/{id}/events``, see :mod:`serve.api`), next to what the run produced. A
recording is never presented as live: every view carries ``"recording": true`` and
``"live": false`` with the original run's date, models and real durations, every replayed
event carries ``"recording": true``, and the UI says so on every screen.

The bundle (``demo/recordings/<run_id>/``, written by ``scripts/package_recording.py``)
===================================================================================
``recording.json``   what the replay shows: the request, the interview's questions and
                     answers, the plot, the script, the storyboard, the keyframes with
                     their gate scores, the cost ledger summary, the video's facts, the
                     original timings, and ``files``: every other file of the bundle with
                     its size and SHA-256
``events.jsonl``     the run's event log (the pipeline pass), one JSON event per line
``keyframes/*.jpg``  each shot's accepted keyframe (re-encoded for the web)
``video.mp4``        the finished short (metadata stripped)
===================================================================================

:func:`load_recording` checks a bundle before anything is served: the id, that every
file on disk is listed in ``files`` (and nothing else is there), that each is a regular
file inside the bundle (no symlinks, no ``..``) with the listed size and digest, and that
the events parse. Requests name a recording by id and a keyframe by shot id; both are
looked up in what was loaded, so no request path ever reaches the filesystem.
:func:`privacy_problems` scans a bundle for what must never be committed (home paths, a
user name, e-mail addresses, API keys); the bundle's test runs it on the committed bundle.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast

__all__ = [
    "BUNDLE_FILE",
    "DEFAULT_PACING",
    "DEFAULT_RECORDINGS_DIR",
    "EVENTS_FILE",
    "RECORDING_FORMAT",
    "Pacing",
    "Recording",
    "RecordingError",
    "load_library",
    "load_recording",
    "privacy_problems",
    "replay",
]

RECORDING_FORMAT = 1
BUNDLE_FILE = "recording.json"
EVENTS_FILE = "events.jsonl"
DEFAULT_RECORDINGS_DIR = Path(__file__).resolve().parents[1] / "demo" / "recordings"
"""The committed recordings (a source checkout; the image sets ``--recordings``)."""

RUN_ID = re.compile(r"run-[0-9a-f]{16}")
SHOT_ID = re.compile(r"sc[0-9]{2}-sh[0-9]{2}")
_FILE_NAME = re.compile(r"(?:keyframes/)?[a-z0-9][a-z0-9_.-]{0,80}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_EVENT_TYPE = re.compile(r"[a-z_]+")
MAX_BUNDLE_BYTES = 40 * 1024 * 1024
"""A bundle larger than this is refused (the committed one is a few megabytes)."""
RETRY_MS = 2000


class RecordingError(ValueError):
    """A bundle that fails its checks; ``str(err)`` names the bundle and the problem."""


@dataclass(frozen=True)
class Pacing:
    """How fast a recording replays: each recorded gap between two events is divided by
    ``speed`` and capped at ``max_gap_s`` (a ten-second image generation shows as a short
    pause, a burst of events stays a burst). The replay's own length is reported in the
    recording's view next to the real one."""

    speed: float = 2.0
    max_gap_s: float = 1.2

    def __post_init__(self) -> None:
        if not (self.speed > 0 and self.max_gap_s >= 0):
            raise ValueError("pacing needs speed > 0 and max_gap_s >= 0")

    def delays(self, times: Sequence[datetime]) -> list[float]:
        """Seconds to wait before each event (the first: none)."""
        out = [0.0] * len(times)
        for i in range(1, len(times)):
            gap = max(0.0, (times[i] - times[i - 1]).total_seconds())
            out[i] = min(gap / self.speed, self.max_gap_s)
        return out


DEFAULT_PACING = Pacing()

Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class Recording:
    """One loaded, checked bundle."""

    id: str
    root: Path
    meta: Mapping[str, Any]
    lines: tuple[bytes, ...]
    """The recorded events, one JSON object each, in log order (ids 1..n)."""
    times: tuple[datetime, ...]
    keyframes: Mapping[str, Path] = field(default_factory=dict)
    """Shot id → its keyframe image inside the bundle."""
    video: Path | None = None

    @property
    def events(self) -> int:
        return len(self.lines)

    def replay_seconds(self, pacing: Pacing) -> float:
        return round(sum(pacing.delays(self.times)), 1)

    def summary(self, pacing: Pacing = DEFAULT_PACING) -> dict[str, Any]:
        """A line of the recordings list."""
        m = self.meta
        return {
            "id": self.id,
            "recording": True,
            "live": False,
            "request": m["request"],
            "title": m.get("title"),
            "recorded_at": m["recorded_at"],
            "duration_s": m["duration_s"],
            "replay_s": self.replay_seconds(pacing),
            "models": m["models"],
            "events": self.events,
        }

    def view(self, pacing: Pacing = DEFAULT_PACING) -> dict[str, Any]:
        """Everything the replay page shows (the bundle's ``recording.json`` without its
        file list, with the replay's pace and the media URLs)."""
        out = {k: v for k, v in self.meta.items() if k != "files"}
        shots = []
        for shot in self.meta["keyframes"]["shots"]:
            shot = {k: v for k, v in shot.items() if k != "image"}
            if shot["id"] in self.keyframes:
                shot["image_url"] = f"/recordings/{self.id}/keyframes/{shot['id']}"
            shots.append(shot)
        out["keyframes"] = {**self.meta["keyframes"], "shots": shots}
        if self.video is not None:
            out["video"] = {
                **{k: v for k, v in self.meta["video"].items() if k != "file"},
                "url": f"/recordings/{self.id}/video",
            }
        out.update(
            id=self.id,
            recording=True,
            live=False,
            events=self.events,
            replay={
                "speed": pacing.speed,
                "max_gap_s": pacing.max_gap_s,
                "replay_s": self.replay_seconds(pacing),
                "events_url": f"/recordings/{self.id}/events",
            },
        )
        return out


# =========================================================================== loading


def _fail(root: Path, problem: str) -> RecordingError:
    return RecordingError(f"recording bundle {root.name}: {problem}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _bundle_files(root: Path) -> dict[str, Path]:
    """Every entry under ``root`` (relative POSIX path → path), symlinks included."""
    found: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise _fail(root, f"{rel} is a symbolic link")
        if path.is_dir():
            continue
        if not path.is_file():
            raise _fail(root, f"{rel} is not a regular file")
        found[rel] = path
    return found


def load_recording(root: Path) -> Recording:
    """Load and check the bundle in ``root`` (see the module docstring); raises
    :class:`RecordingError`."""
    if root.is_symlink() or not root.is_dir():
        raise _fail(root, "not a directory")
    if not RUN_ID.fullmatch(root.name):
        raise _fail(root, "the directory is not named by a run id")
    on_disk = _bundle_files(root)
    try:
        meta = json.loads((root / BUNDLE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _fail(root, f"cannot read {BUNDLE_FILE}: {exc}") from exc
    if not isinstance(meta, dict):
        raise _fail(root, f"{BUNDLE_FILE} is not an object")
    meta = cast(dict[str, Any], meta)
    if meta.get("format") != RECORDING_FORMAT:
        raise _fail(root, f"unknown format {meta.get('format')!r}")
    if meta.get("run_id") != root.name or meta.get("recording") is not True:
        raise _fail(root, "run_id must be the directory's name and recording must be true")
    for key in ("request", "recorded_at", "duration_s", "models", "keyframes", "video"):
        if key not in meta:
            raise _fail(root, f"{BUNDLE_FILE} has no {key!r}")

    listed = meta.get("files")
    if not isinstance(listed, dict) or not listed:
        raise _fail(root, f"{BUNDLE_FILE} lists no files")
    listed = cast(dict[str, Any], listed)
    unlisted = set(on_disk) - set(listed) - {BUNDLE_FILE}
    if unlisted:
        raise _fail(root, f"files not listed in {BUNDLE_FILE}: {sorted(unlisted)}")
    total = (root / BUNDLE_FILE).stat().st_size
    for rel, info in listed.items():
        if not _FILE_NAME.fullmatch(rel) or ".." in rel or rel == BUNDLE_FILE:
            raise _fail(root, f"bad file name {rel!r}")
        path = on_disk.get(rel)
        if path is None:
            raise _fail(root, f"{rel} is listed but missing")
        if not path.resolve().is_relative_to(root.resolve()):
            raise _fail(root, f"{rel} is outside the bundle")
        if not isinstance(info, dict):
            raise _fail(root, f"{rel}: no size and digest")
        info = cast(dict[str, Any], info)
        size = path.stat().st_size
        total += size
        if info.get("bytes") != size:
            raise _fail(root, f"{rel} is {size} bytes, listed as {info.get('bytes')}")
        digest = str(info.get("sha256") or "")
        if not _DIGEST.fullmatch(digest) or _sha256(path) != digest:
            raise _fail(root, f"{rel} does not match its listed SHA-256")
    if total > MAX_BUNDLE_BYTES:
        raise _fail(root, f"the bundle is {total} bytes (at most {MAX_BUNDLE_BYTES})")

    if EVENTS_FILE not in listed:
        raise _fail(root, f"no {EVENTS_FILE}")
    lines, times = _read_events(root, on_disk[EVENTS_FILE])

    keyframes: dict[str, Path] = {}
    shots = meta["keyframes"].get("shots") if isinstance(meta["keyframes"], dict) else None
    if not isinstance(shots, list):
        raise _fail(root, "keyframes.shots is not a list")
    for shot in cast(list[Any], shots):
        if not isinstance(shot, dict) or not SHOT_ID.fullmatch(str(shot.get("id"))):
            raise _fail(root, f"bad shot {shot!r:.80}")
        shot = cast(dict[str, Any], shot)
        image = shot.get("image")
        if image is not None:
            if image not in listed:
                raise _fail(root, f"shot {shot['id']}: image {image!r} is not in the bundle")
            keyframes[shot["id"]] = on_disk[image]
    video_file = meta["video"].get("file") if isinstance(meta["video"], dict) else None
    if video_file is not None and video_file not in listed:
        raise _fail(root, f"the video {video_file!r} is not in the bundle")
    return Recording(
        id=root.name,
        root=root,
        meta=meta,
        lines=tuple(lines),
        times=tuple(times),
        keyframes=keyframes,
        video=on_disk[video_file] if video_file is not None else None,
    )


def _read_events(root: Path, path: Path) -> tuple[list[bytes], list[datetime]]:
    lines: list[bytes] = []
    times: list[datetime] = []
    for n, raw in enumerate(path.read_bytes().split(b"\n"), start=1):
        if not raw.strip():
            continue
        try:
            event = json.loads(raw)
            kind = str(event["type"])
            at = datetime.fromisoformat(str(event["at"]))
        except (ValueError, KeyError, TypeError) as exc:
            raise _fail(root, f"{EVENTS_FILE}:{n}: not an event ({exc})") from exc
        if not _EVENT_TYPE.fullmatch(kind):
            raise _fail(root, f"{EVENTS_FILE}:{n}: bad event type {kind!r}")
        if event.get("run_id") != root.name:
            raise _fail(root, f"{EVENTS_FILE}:{n}: an event of another run")
        if times and at < times[-1]:
            at = times[-1]  # parallel agents: log order wins, never a negative gap
        lines.append(raw.strip())
        times.append(at)
    if not lines:
        raise _fail(root, f"{EVENTS_FILE} is empty")
    return lines, times


def load_library(directory: Path) -> dict[str, Recording]:
    """Every bundle in ``directory`` (none when it does not exist), newest first; a bad
    bundle raises :class:`RecordingError` (a server refuses to start on one)."""
    if not directory.is_dir():
        return {}
    loaded = [
        load_recording(p) for p in sorted(directory.iterdir()) if p.is_dir() or p.is_symlink()
    ]
    loaded.sort(key=lambda r: str(r.meta["recorded_at"]), reverse=True)
    return {r.id: r for r in loaded}


# =========================================================================== replay


def _message(number: int, line: bytes) -> str:
    event = json.loads(line)
    event["recording"] = True  # a replayed event says so, wherever it ends up
    data = json.dumps(event, separators=(",", ":"), ensure_ascii=False)
    return f"id: {number}\nevent: {event['type']}\ndata: {data}\n\n"


async def replay(
    recording: Recording,
    after: int = 0,
    *,
    pacing: Pacing = DEFAULT_PACING,
    sleep: Sleep = asyncio.sleep,
) -> AsyncIterator[str]:
    """The recording's events as SSE messages after id ``after``, in log order, each
    after its paced delay (``sleep`` is injectable: tests never wait), then ``event:
    end`` with ``{"status": "finished", "last_event_id", "recording": true}``. The ids are
    log positions, as for a live run, so ``Last-Event-ID`` resumes exactly."""
    yield f"retry: {RETRY_MS}\n\n"
    delays = pacing.delays(recording.times)
    for number, line in enumerate(recording.lines, start=1):
        if number <= after:
            continue
        if number > after + 1 and delays[number - 1] > 0:  # the first one: at once
            await sleep(delays[number - 1])
        yield _message(number, line)
    end = {"status": "finished", "last_event_id": max(after, recording.events), "recording": True}
    yield f"event: end\ndata: {json.dumps(end)}\n\n"


# =========================================================================== privacy


_EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]*[A-Za-z]{2,}")
_SECRET = re.compile(
    rb"(?:sk-[A-Za-z0-9_-]{16,}|sk-ant-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{30,}"
    rb"|ghp_[A-Za-z0-9]{30,}|xox[abp]-[A-Za-z0-9-]{10,}|hf_[A-Za-z0-9]{30,})"
)
_HOME = re.compile(rb"(?:/home/|/Users/|/root/|C:\\\\Users\\\\|/tmp/claude)")


def privacy_problems(directory: Path, markers: Iterable[str] = ()) -> list[str]:
    """What must not be in a committed bundle, file by file (empty: clean): absolute
    home paths, e-mail addresses, API-key shapes, and each of ``markers`` (e.g. the user
    name and home directory) as a whole word. Binary files are scanned as bytes."""
    words = [
        re.compile(rb"(?<![A-Za-z0-9])" + re.escape(m.encode()) + rb"(?![A-Za-z0-9])", re.I)
        for m in markers
        if m
    ]
    problems: list[str] = []
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        data = path.read_bytes()
        rel = path.relative_to(directory).as_posix()
        for name, pattern in (("a home path", _HOME), ("an e-mail address", _EMAIL)):
            if found := pattern.search(data):
                problems.append(f"{rel}: {name} ({found.group(0)[:40]!r})")
        if _SECRET.search(data):
            problems.append(f"{rel}: something shaped like an API key")
        for word in words:
            if word.search(data):
                problems.append(f"{rel}: a private marker ({word.pattern[:60]!r})")
    return problems
