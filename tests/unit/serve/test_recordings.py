"""Recorded demo runs (``serve/recordings.py``) offline: the committed bundle (loads,
is labelled as a recording, is small, holds nothing private), the bundle checks (unlisted
files, symlinks, ``..``, digests), the pacing and the replay stream (order, injectable
sleep: no real waits, resume after an id, the final ``end``)."""

from __future__ import annotations

import getpass
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from serve.recordings import (
    DEFAULT_RECORDINGS_DIR,
    Pacing,
    RecordingError,
    load_library,
    load_recording,
    privacy_problems,
    replay,
)

REC = "run-00000000000000cc"
T0 = datetime(2026, 11, 27, 19, 15, 39, tzinfo=UTC)
GAPS = [0.0, 0.5, 10.0, 0.01, 3.0]
"""Seconds between the synthetic events (the first: none)."""


def event(n: int, at: datetime, **extra: Any) -> dict[str, Any]:
    return {"type": "model_call_started", "run_id": REC, "at": at.isoformat(), "n": n, **extra}


def make_bundle(root: Path, *, events: list[dict[str, Any]] | None = None) -> Path:
    """A small valid bundle in ``root/<REC>``."""
    out = root / REC
    (out / "keyframes").mkdir(parents=True)
    if events is None:
        at, events = T0, []
        for n, gap in enumerate(GAPS, start=1):
            at += timedelta(seconds=gap)
            events.append(event(n, at, stage="keyframes"))
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (out / "keyframes" / "sc01-sh01.jpg").write_bytes(b"\xff\xd8\xff fake jpeg")
    (out / "video.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom fake mp4")
    meta: dict[str, Any] = {
        "format": 1,
        "run_id": REC,
        "recording": True,
        "live": False,
        "request": "a fox",
        "recorded_at": T0.isoformat(),
        "duration_s": sum(GAPS),
        "models": {"llm": ["ollama/qwen3:8b"], "media": []},
        "keyframes": {"shots": [{"id": "sc01-sh01", "image": "keyframes/sc01-sh01.jpg"}]},
        "video": {"file": "video.mp4", "duration_s": 1.0},
    }
    write_listing(out, meta)
    return out


def write_listing(out: Path, meta: dict[str, Any]) -> None:
    files = {}
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "recording.json"):
        data = path.read_bytes()
        files[path.relative_to(out).as_posix()] = {
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    meta["files"] = files
    (out / "recording.json").write_text(json.dumps(meta))


async def collect(stream: Any) -> list[str]:
    return [m async for m in stream]


def parse(messages: list[str]) -> list[dict[str, str]]:
    out = []
    for text in messages:
        fields: dict[str, str] = {}
        for line in text.strip().splitlines():
            key, _, value = line.partition(": ")
            fields[key] = value
        out.append(fields)
    return out


# =========================================================================== committed


def test_the_committed_recording_loads_and_is_labelled_a_recording() -> None:
    library = load_library(DEFAULT_RECORDINGS_DIR)
    assert library, "demo/recordings/ holds at least one recording"
    for rec in library.values():
        view = rec.view()
        assert (view["recording"], view["live"]) == (True, False)
        assert view["recorded_at"]
        assert view["duration_s"] > 0
        assert view["models"]["llm"]
        assert view["interview"]["questions"]
        assert view["script"]["scenes"]
        assert view["storyboard"]["shots"]
        assert view["cost"]["totals"]["cost_complete"]
        assert rec.video is not None
        assert rec.video.stat().st_size > 100_000
        shots = view["keyframes"]["shots"]
        assert shots
        assert all(s["image_url"] for s in shots if s["status"] != "no_keyframe")
        assert all(s["alignment"] is not None for s in shots if s["status"] == "passed")
        assert rec.events > 50
        assert 20 < rec.replay_seconds(Pacing()) < 120  # a short replay of a long run


def test_the_committed_bundle_is_small_and_holds_nothing_private() -> None:
    root = DEFAULT_RECORDINGS_DIR.parent
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    assert total <= 15 * 1024 * 1024, f"demo/ is {total} bytes"
    markers = [str(Path.home())]
    user = getpass.getuser()
    if user not in {"runner", "root", "ubuntu", "user", "app"}:  # CI accounts: common words
        markers.append(user)
    assert privacy_problems(root, markers) == []
    for path in root.rglob("*"):
        assert not path.is_symlink(), path


def test_the_privacy_scan_finds_what_it_looks_for(tmp_path: Path) -> None:
    bundle = make_bundle(tmp_path)
    assert privacy_problems(bundle, ["someuser"]) == []
    (bundle / "a.txt").write_text("see /home/someone/x")
    (bundle / "b.bin").write_bytes(b"\x00 mail me: someone@example.org \x00")
    (bundle / "c.json").write_text('{"key": "sk-ant-api03-abcdefghijklmnop"}')
    (bundle / "d.txt").write_text("made by SomeUser on a laptop")
    found = "\n".join(privacy_problems(bundle, ["someuser"]))
    for name in ("a.txt: a home path", "b.bin: an e-mail", "c.json: something shaped like an "
                 "API key", "d.txt: a private marker"):  # fmt: skip
        assert name in found, found


# =========================================================================== checks


def test_a_valid_bundle_loads(tmp_path: Path) -> None:
    rec = load_recording(make_bundle(tmp_path))
    assert rec.events == len(GAPS)
    assert set(rec.keyframes) == {"sc01-sh01"}
    assert rec.video is not None
    assert list(load_library(tmp_path)) == [REC]
    assert load_library(tmp_path / "missing") == {}


@pytest.mark.parametrize(
    "damage",
    [
        "unlisted",
        "symlink",
        "digest",
        "size",
        "dotdot",
        "absolute",
        "not-a-recording",
        "other-run",
        "bad-dir-name",
        "missing-image",
    ],
)
def test_a_damaged_bundle_is_refused(tmp_path: Path, damage: str) -> None:
    out = make_bundle(tmp_path)
    meta = json.loads((out / "recording.json").read_text())
    if damage == "unlisted":
        (out / "extra.txt").write_text("not listed")
    elif damage == "symlink":
        (out / "keyframes" / "sc01-sh01.jpg").unlink()
        (out / "keyframes" / "sc01-sh01.jpg").symlink_to(tmp_path / "elsewhere.jpg")
    elif damage == "digest":
        (out / "video.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom FAKE mp4")
    elif damage == "size":
        meta["files"]["video.mp4"]["bytes"] += 1
    elif damage == "dotdot":
        meta["files"]["../outside.mp4"] = meta["files"]["video.mp4"]
    elif damage == "absolute":
        meta["files"]["/etc/passwd"] = meta["files"]["video.mp4"]
    elif damage == "not-a-recording":
        meta["recording"] = False
    elif damage == "other-run":
        lines = (out / "events.jsonl").read_text().replace(REC, "run-00000000000000dd")
        (out / "events.jsonl").write_text(lines)
        write_listing(out, meta)
    elif damage == "bad-dir-name":
        out = out.rename(tmp_path / "not-a-run")
    elif damage == "missing-image":
        meta["keyframes"]["shots"][0]["image"] = "keyframes/sc09-sh09.jpg"
    if damage not in ("other-run", "bad-dir-name", "unlisted", "symlink", "digest"):
        (out / "recording.json").write_text(json.dumps(meta))
    with pytest.raises(RecordingError):
        load_recording(out)


# =========================================================================== replay


def test_pacing_divides_and_caps_the_recorded_gaps() -> None:
    times = [T0 + timedelta(seconds=s) for s in (0, 0.5, 10.5, 10.51, 13.51)]
    assert Pacing(speed=2, max_gap_s=1.2).delays(times) == pytest.approx([0, 0.25, 1.2, 0.005, 1.2])
    assert Pacing(speed=1, max_gap_s=100).delays(times) == pytest.approx([0, 0.5, 10, 0.01, 3])
    with pytest.raises(ValueError, match="speed > 0"):
        Pacing(speed=0)


async def test_the_replay_streams_every_event_in_order_at_the_paced_delays(
    tmp_path: Path,
) -> None:
    rec = load_recording(make_bundle(tmp_path))
    slept: list[float] = []

    async def sleep(seconds: float) -> None:  # the injectable clock: no real waits
        slept.append(seconds)

    pacing = Pacing(speed=2, max_gap_s=1.2)
    messages = parse(await collect(replay(rec, 0, pacing=pacing, sleep=sleep)))
    assert messages[0] == {"retry": "2000"}
    body = messages[1:-1]
    assert [int(m["id"]) for m in body] == list(range(1, len(GAPS) + 1))
    for m in body:
        data = json.loads(m["data"])
        assert data["type"] == m["event"]
        assert data["recording"] is True
        assert data["run_id"] == REC
    assert [json.loads(m["data"])["n"] for m in body] == [1, 2, 3, 4, 5]
    assert slept == pytest.approx([0.25, 1.2, 0.005, 1.2])
    assert messages[-1]["event"] == "end"
    assert json.loads(messages[-1]["data"]) == {
        "status": "finished",
        "last_event_id": len(GAPS),
        "recording": True,
    }


async def test_the_replay_resumes_after_an_id(tmp_path: Path) -> None:
    rec = load_recording(make_bundle(tmp_path))
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    messages = parse(await collect(replay(rec, 3, pacing=Pacing(2, 1.2), sleep=sleep)))
    assert [int(m["id"]) for m in messages if "id" in m] == [4, 5]
    assert slept == pytest.approx([1.2])  # the first event after a resume comes at once
    assert json.loads(messages[-1]["data"])["last_event_id"] == 5
    done = parse(await collect(replay(rec, 99, sleep=sleep)))
    assert [m.get("event") for m in done[1:]] == ["end"]
    assert json.loads(done[-1]["data"])["last_event_id"] == 99


def test_events_out_of_order_never_make_a_negative_gap(tmp_path: Path) -> None:
    late, early = T0 + timedelta(seconds=5), T0 + timedelta(seconds=2)
    rec = load_recording(make_bundle(tmp_path, events=[event(1, late), event(2, early)]))
    assert Pacing(1, 100).delays(rec.times) == [0, 0]
