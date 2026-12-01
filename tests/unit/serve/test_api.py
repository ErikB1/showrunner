"""The web API (``serve/api.py``) offline: FastAPI's in-process test client on a fake
:class:`~serve.runs.RunService` (the real one needs Postgres: the full path runs in
``tests/postgres/test_api.py``). Covers the status codes, the event stream (history then
live, resuming from ``Last-Event-ID`` without gaps or duplicates, a client that
disconnects, two followers), the artifact endpoints, the UI's routes and the ``serve``
command's bind check."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import serve.api as api_module
from kit.artifacts import FilesystemArtifactStore
from kit.runtime.events import AnyEvent
from serve.api import UI_DIR, build_app, is_local
from serve.cli import EXIT_CONFIG
from serve.cli import app as cli_app
from serve.runs import RunActionError, RunSetupError, event_file

RUN = "run-00000000000000aa"
OTHER = "run-00000000000000bb"
QUESTION = {
    "type": "interview_question",
    "pause_id": "p1",
    "field": "audience",
    "question": "Who is the video for?",
    "number": 1,
    "max_questions": 10,
}
GATE = {"type": "script_approval", "pause_id": "g1", "decisions": ["approve", "revise"]}


def view(run_id: str, status: str, pause: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "status": status,
        "request": "a fox" if status != "not_found" else "",
        "model": "offline/offline-interview",
        "last_action": None,
        "error": None,
        "busy": "another process holds the run" if status == "busy" else None,
        "progress": [],
        "pause": pause,
        "result": None,
        "keyframes_pass": None,
        "cost": {"dollars": "0.01", "calls": 2, "complete": True},
    }


class FakeService:
    """The part of RunService the API uses, with test controls (``emit``, ``settle``)
    that may be called from the test's thread."""

    def __init__(self, files_dir: Path) -> None:
        self.files_dir = files_dir
        self.views: dict[str, dict[str, Any]] = {}
        self.held: set[str] = set()
        self.calls: list[tuple[Any, ...]] = []
        self.setup_error: str | None = None
        self.pulses: dict[str, asyncio.Event] = {}
        self.loop: asyncio.AbstractEventLoop | None = None
        self.emitted: dict[str, int] = {}
        self.keyframes_of: dict[str, dict[str, Any]] = {}
        self.on_view: Any = None
        self.research_modes: list[str] = []

    # ------------------------------------------------------------ RunService surface
    async def start(
        self, request: str, *, max_dollars: Any = None, research_mode: str = "fixed"
    ) -> dict[str, Any]:
        if self.setup_error:
            raise RunSetupError(self.setup_error)
        self.research_modes.append(research_mode)
        self.calls.append(("start", request, max_dollars))
        self.views[RUN] = view(RUN, "running")
        return self.views[RUN]

    async def view(self, run_id: str, *, wait_s: float = 0) -> dict[str, Any]:
        if self.on_view is not None:
            self.on_view(run_id)
        if run_id in self.held:
            return {**self.views[run_id], "status": "busy", "pause": None}
        return dict(self.views.get(run_id) or view(run_id, "not_found"))

    def _check(self, run_id: str, pause_id: str, types: tuple[str, ...]) -> None:
        current = self.views.get(run_id)
        if current is None:
            raise RunActionError(f"no run {run_id!r}")
        if current["status"] == "running":
            raise RunActionError(f"run {run_id} is running")
        pause = current["pause"]
        if pause is None or pause["type"] not in types:
            raise RunActionError(f"run {run_id} does not wait for that")
        if pause["pause_id"] != pause_id:
            raise RunActionError("the run moved on")

    async def answer(self, run_id: str, pause_id: str, answer: str) -> dict[str, Any]:
        self._check(run_id, pause_id, ("interview_question",))
        return self._resume(run_id, ("answer", run_id, pause_id, answer))

    async def review(
        self, run_id: str, pause_id: str, decision: str, notes: str | None = None
    ) -> dict[str, Any]:
        self._check(run_id, pause_id, ("script_approval", "storyboard_approval"))
        if decision == "revise" and "revise" not in self.views[run_id]["pause"]["decisions"]:
            raise RunActionError("no revisions left at this gate: approve it")
        return self._resume(run_id, ("review", run_id, pause_id, decision, notes))

    async def proceed(self, run_id: str, *, max_dollars: Any = None) -> dict[str, Any]:
        current = self.views.get(run_id)
        if current is None:
            raise RunActionError(f"no run {run_id!r}")
        if current["status"] not in ("stopped", "failed"):
            raise RunActionError(f"run {run_id} is {current['status']}")
        return self._resume(run_id, ("continue", run_id, max_dollars))

    def _resume(self, run_id: str, call: tuple[Any, ...]) -> dict[str, Any]:
        if run_id in self.held:
            return {**self.views[run_id], "status": "busy", "pause": None}
        self.calls.append(call)
        self.views[run_id] = view(run_id, "running")
        return self.views[run_id]

    async def files(self, run_id: str) -> Path | None:
        return self.files_dir if run_id in self.views else None

    def running(self, run_id: str) -> bool:
        return self.views.get(run_id, {}).get("status") == "running"

    def changed(self, run_id: str) -> asyncio.Event:
        self.loop = asyncio.get_running_loop()
        return self.pulses.setdefault(run_id, asyncio.Event())

    def _wake(self, run_id: str) -> None:
        pulse = self.pulses.pop(run_id, None)
        if pulse is not None:
            pulse.set()

    async def keyframes(self, run_id: str) -> dict[str, Any]:
        if run_id not in self.keyframes_of:
            raise RunActionError(f"run {run_id} has no keyframes yet")
        return self.keyframes_of[run_id]

    async def keyframe_image(self, run_id: str, shot_id: str) -> tuple[bytes, str, dict[str, Any]]:
        if run_id not in self.keyframes_of:
            raise RunActionError(f"run {run_id} has no keyframes yet")
        return b"\x89PNG fake", "image/png", {}

    async def contact_sheet(self, run_id: str) -> Path:
        if run_id not in self.keyframes_of:
            raise RunActionError(f"run {run_id} has no keyframes yet")
        out = self.files_dir / "sheet"
        (out / "img").mkdir(parents=True, exist_ok=True)
        (out / "index.html").write_text('<img src="img/' + "a" * 64 + '.png">')
        (out / "img" / ("a" * 64 + ".png")).write_bytes(b"\x89PNG sheet")
        return out

    # ------------------------------------------------------------ test controls
    def _threadsafe(self, fn: Any, *args: Any) -> None:
        if self.loop is None:
            fn(*args)
        else:
            self.loop.call_soon_threadsafe(fn, *args)

    def emit(self, run_id: str, count: int = 1, *, partial_tail: bool = False) -> None:
        """Append ``count`` events to the run's log and wake its followers."""
        path = event_file(self.files_dir, run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as fh:
            for _ in range(count):
                n = self.emitted.get(run_id, 0)
                self.emitted[run_id] = n + 1
                line = json.dumps({"type": "model_call_started", "run_id": run_id, "n": n + 1})
                if partial_tail:  # half a line now, the rest later
                    fh.write(line[:10].encode())
                    fh.flush()
                    fh.write(line[10:].encode() + b"\n")
                else:
                    fh.write(line.encode() + b"\n")
        self._threadsafe(self._wake, run_id)

    def settle(self, run_id: str, status: str, pause: dict[str, Any] | None = None) -> None:
        def apply() -> None:
            self.views[run_id] = view(run_id, status, pause)
            self._wake(run_id)

        self._threadsafe(apply)


@pytest.fixture
def fake(tmp_path: Path) -> FakeService:
    return FakeService(tmp_path / "runs")


@pytest.fixture
def client(fake: FakeService) -> Iterator[TestClient]:
    app = build_app(lambda: nullcontext(fake))  # type: ignore[arg-type, return-value]
    with TestClient(app) as test_client:
        yield test_client


def messages(lines: Iterator[str]) -> Iterator[dict[str, str]]:
    """SSE messages (``id``, ``event``, ``data``) from response lines."""
    fields: dict[str, str] = {}
    for line in lines:
        if not line:
            if fields:
                yield fields
            fields = {}
        elif not line.startswith(":"):
            name, _, value = line.partition(":")
            fields[name] = value.removeprefix(" ")


def collect(client: TestClient, path: str, **kwargs: Any) -> list[dict[str, str]]:
    with client.stream("GET", path, **kwargs) as response:
        assert response.status_code == 200, response.read()
        return list(messages(response.iter_lines()))


def ids(msgs: list[dict[str, str]]) -> list[int]:
    return [int(m["id"]) for m in msgs if "id" in m]


# =========================================================================== actions


def test_a_run_starts_in_the_research_mode_asked_for(client: TestClient, fake: FakeService) -> None:
    assert client.post("/runs", json={"request": "a fox"}).status_code == 202
    body = {"request": "a fox", "research": "fixed"}
    assert client.post("/runs", json=body).status_code == 202
    assert fake.research_modes == ["agent", "fixed"]  # the default is the research agent
    assert client.post("/runs", json={**body, "research": "magic"}).status_code == 422


def test_start_answer_review_continue(client: TestClient, fake: FakeService) -> None:
    started = client.post("/runs", json={"request": "  a fox  ", "max_dollars": 1.5})
    assert started.status_code == 202
    assert started.json()["status"] == "running"
    assert fake.calls[-1] == ("start", "a fox", pytest.approx(1.5))

    fake.views[RUN] = view(RUN, "waiting_for_answer", QUESTION)
    got = client.get(f"/runs/{RUN}")
    assert got.status_code == 200
    assert got.json()["pause"]["question"] == "Who is the video for?"
    answered = client.post(f"/runs/{RUN}/answer", json={"pause_id": "p1", "answer": "kids"})
    assert answered.status_code == 202
    assert fake.calls[-1] == ("answer", RUN, "p1", "kids")

    fake.views[RUN] = view(RUN, "waiting_for_review", GATE)
    body = {"pause_id": "g1", "decision": "revise", "notes": "happier"}
    assert client.post(f"/runs/{RUN}/review", json=body).status_code == 202
    assert fake.calls[-1] == ("review", RUN, "g1", "revise", "happier")

    fake.views[RUN] = view(RUN, "failed")
    assert client.post(f"/runs/{RUN}/continue").status_code == 202
    assert fake.calls[-1] == ("continue", RUN, None)
    fake.views[RUN] = view(RUN, "stopped")
    assert client.post(f"/runs/{RUN}/continue", json={"max_dollars": 3}).status_code == 202
    assert fake.calls[-1][2] == 3


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("post", "/runs", {"request": "   "}),
        ("post", "/runs", {"request": "x", "max_dollars": 21}),
        ("post", "/runs", {"request": "x", "surprise": 1}),
        ("get", "/runs/not-a-run", None),
        ("get", f"/runs/{RUN}?wait_s=31", None),
        ("post", f"/runs/{RUN}/answer", {"pause_id": "p1", "answer": ""}),
        ("post", f"/runs/{RUN}/review", {"pause_id": "g1", "decision": "maybe"}),
        ("post", f"/runs/{RUN}/review", {"pause_id": "g1", "decision": "revise"}),
        ("post", f"/runs/{RUN}/continue", {"max_dollars": -1}),
        ("get", f"/runs/{RUN}/keyframes/not-a-shot", None),
        ("get", f"/runs/{RUN}/contact-sheet/img/..%2F..%2Fsecret.png", None),
        ("post", "/runs", '{"request": "x", "max_dollars": NaN}'),
        ("post", "/runs", '{"request": "x", "max_dollars": 1e400}'),
        ("post", f"/runs/{RUN}/continue", '{"max_dollars": Infinity}'),
    ],
)
def test_malformed_input_is_422(
    client: TestClient, fake: FakeService, method: str, path: str, body: Any
) -> None:
    fake.views[RUN] = view(RUN, "waiting_for_review", GATE)
    if isinstance(body, str):  # raw JSON (non-finite numbers)
        headers = {"content-type": "application/json"}
        response = client.request(method.upper(), path, content=body, headers=headers)
        assert response.json()["detail"]  # the 422 body itself is valid JSON
    else:
        response = client.request(method.upper(), path, json=body)
    assert response.status_code in (404, 422), response.text
    if "secret" not in path:  # an encoded slash may not even match the route
        assert response.status_code == 422, response.text
    assert not fake.calls


def test_error_codes(client: TestClient, fake: FakeService) -> None:
    def error(response: Any) -> tuple[int, str]:
        return response.status_code, response.json()["error"]

    answer = {"pause_id": "p1", "answer": "kids"}
    assert error(client.get(f"/runs/{OTHER}")) == (404, "not_found")
    assert error(client.post(f"/runs/{OTHER}/answer", json=answer)) == (404, "not_found")
    assert error(client.post(f"/runs/{OTHER}/continue")) == (404, "not_found")

    fake.views[RUN] = view(RUN, "running")
    assert error(client.post(f"/runs/{RUN}/answer", json=answer)) == (409, "running")

    fake.views[RUN] = view(RUN, "waiting_for_review", GATE)  # answering at a gate
    refused = client.post(f"/runs/{RUN}/answer", json=answer)
    assert error(refused) == (409, "no_pause")
    assert refused.json()["view"]["pause"]["pause_id"] == "g1"  # what it waits for instead

    fake.views[RUN] = view(RUN, "waiting_for_answer", {**QUESTION, "pause_id": "p2"})
    stale = client.post(f"/runs/{RUN}/answer", json=answer)  # p1: a question it has left
    assert error(stale) == (409, "stale_pause")
    assert stale.json()["view"]["pause"]["pause_id"] == "p2"

    fake.views[RUN] = view(RUN, "waiting_for_review", {**GATE, "decisions": ["approve"]})
    body = {"pause_id": "g1", "decision": "revise", "notes": "more"}
    assert error(client.post(f"/runs/{RUN}/review", json=body)) == (409, "conflict")
    assert error(client.post(f"/runs/{RUN}/continue")) == (409, "conflict")

    fake.views[RUN] = view(RUN, "waiting_for_answer", QUESTION)
    fake.held.add(RUN)  # another process holds the run
    assert client.get(f"/runs/{RUN}").json()["status"] == "busy"
    assert error(client.post(f"/runs/{RUN}/answer", json=answer)) == (409, "busy")
    fake.held.clear()

    fake.setup_error = "the real retriever needs the optional ml extra"
    assert error(client.post("/runs", json={"request": "x"})) == (503, "setup")
    assert not [c for c in fake.calls if c[0] != "start"]


def test_list_runs(client: TestClient, fake: FakeService) -> None:
    assert client.get("/runs").json() == {"runs": []}
    fake.views[RUN] = view(RUN, "finished")
    fake.emit(RUN)
    fake.emit(OTHER)  # a log without a run in the database: left out
    (fake.files_dir / "events" / "notes.jsonl").write_text("{}\n")
    runs = client.get("/runs").json()["runs"]
    assert [(r["run_id"], r["status"]) for r in runs] == [(RUN, "finished")]


# =========================================================================== artifacts


def test_keyframes_contact_sheet_and_video(client: TestClient, fake: FakeService) -> None:
    fake.views[RUN] = view(RUN, "waiting_for_review", GATE)
    assert client.get(f"/runs/{RUN}/keyframes").json()["error"] == "no_keyframes"
    assert client.get(f"/runs/{OTHER}/keyframes").json()["error"] == "not_found"
    assert client.get(f"/runs/{RUN}/keyframes/sc01-sh01").status_code == 404
    assert client.get(f"/runs/{RUN}/contact-sheet/").status_code == 404

    fake.keyframes_of[RUN] = {
        "run_id": RUN,
        "pass": 1,
        "shots": [
            {
                "id": "sc01-sh01",
                "status": "passed",
                "attempt": 1,
                "attempts": 1,
                "digest": "a" * 64,
                "prompt": "a fox",
                "alignment": 0.3,
                "aesthetic": 5.0,
                "failures": [],
            }
        ],
        "generated": 3,
        "cache_hits": 0,
        "budget_trip": None,
    }
    listing = client.get(f"/runs/{RUN}/keyframes").json()
    assert listing["pass"] == 1
    assert listing["shots"][0]["id"] == "sc01-sh01"
    image = client.get(f"/runs/{RUN}/keyframes/sc01-sh01")
    assert image.headers["content-type"] == "image/png"
    assert image.content.startswith(b"\x89PNG")
    redirect = client.get(f"/runs/{RUN}/contact-sheet", follow_redirects=False)
    assert redirect.status_code == 307
    sheet = client.get(f"/runs/{RUN}/contact-sheet/")
    assert sheet.headers["content-type"].startswith("text/html")
    assert client.get(f"/runs/{RUN}/contact-sheet/img/{'a' * 64}.png").content.endswith(b"sheet")
    missing = client.get(f"/runs/{RUN}/contact-sheet/img/{'b' * 64}.png")
    assert missing.json()["error"] == "no_image"
    outside = fake.files_dir.parent / "outside.txt"
    outside.write_text("not for you")
    (fake.files_dir / "sheet" / "img" / ("c" * 64 + ".png")).symlink_to(outside)
    planted = client.get(f"/runs/{RUN}/contact-sheet/img/{'c' * 64}.png")
    assert planted.json()["error"] == "no_image"  # a symlink out of the sheet: refused

    # the finished video (through the placeholder accessor), with range requests
    assert client.get(f"/runs/{RUN}/video").json()["error"] == "no_video"
    store = FilesystemArtifactStore(fake.files_dir / "artifacts")
    ref = asyncio.run(store.put(b"0123456789" * 10, media_type="video/mp4"))
    shape = {"path": "/elsewhere/x.mp4", "duration_s": 10.0, "width": 64, "height": 36}
    fake.views[RUN] = {
        **view(RUN, "finished"),
        "result": {"video": {**shape, "digest": ref.digest}},
    }
    video = client.get(f"/runs/{RUN}/video")
    assert video.status_code == 200
    assert video.headers["content-type"] == "video/mp4"
    assert len(video.content) == 100
    part = client.get(f"/runs/{RUN}/video", headers={"Range": "bytes=10-19"})
    assert part.status_code == 206
    assert part.content == b"0123456789"
    # a store blob that is a symlink out of the run's files is not served
    linked = "d" * 64
    blob = store.path(linked)
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.symlink_to(outside)
    fake.views[RUN]["result"] = {"video": {"digest": linked}}
    assert client.get(f"/runs/{RUN}/video").json()["error"] == "no_video"
    # a result naming a file outside the run's files is never served
    fake.views[RUN]["result"] = {"video": {"path": "../../etc/passwd"}}
    assert client.get(f"/runs/{RUN}/video").json()["error"] == "no_video"
    fake.views[RUN]["result"] = {"video": {"path": "/etc/passwd"}}
    assert client.get(f"/runs/{RUN}/video").json()["error"] == "no_video"
    # a path inside the run's files is served (when the result has no digest)
    inside = fake.files_dir / "videos" / RUN / "pass-1" / f"{RUN}.mp4"
    inside.parent.mkdir(parents=True)
    inside.write_bytes(b"mp4 bytes")
    fake.views[RUN]["result"] = {"video": {"path": str(inside)}}
    assert client.get(f"/runs/{RUN}/video").content == b"mp4 bytes"


def test_the_video_accessor() -> None:
    digest = "f" * 64
    assert api_module.finished_video({"video": {"digest": digest, "path": "/x.mp4"}}) == digest
    assert api_module.finished_video({"video": {"path": "/x.mp4"}}) == "/x.mp4"
    assert api_module.finished_video({"video": None}) is None
    assert api_module.finished_video({"video": digest}) is None  # not the agreed shape
    assert api_module.finished_video({}) is None
    assert api_module.finished_video(None) is None


# =========================================================================== events


@pytest.mark.timeout(15)
def test_history_then_live_then_end(client: TestClient, fake: FakeService) -> None:
    fake.views[RUN] = view(RUN, "running")
    fake.emit(RUN, 3)
    with client.stream("GET", f"/runs/{RUN}/events") as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        stream = messages(response.iter_lines())
        assert next(stream) == {"retry": "2000"}
        history = [next(stream) for _ in range(3)]
        assert ids(history) == [1, 2, 3]
        assert {m["event"] for m in history} == {"model_call_started"}
        assert json.loads(history[0]["data"])["n"] == 1
        fake.emit(RUN, 2, partial_tail=True)  # live
        live = [next(stream) for _ in range(2)]
        assert ids(live) == [4, 5]
        fake.settle(RUN, "waiting_for_answer", QUESTION)
        end = next(stream)
        assert end["event"] == "end"
        assert json.loads(end["data"]) == {"status": "waiting_for_answer", "last_event_id": 5}
        assert list(stream) == []  # closed


@pytest.mark.timeout(15)
def test_resume_from_last_event_id_without_gaps_or_duplicates(
    client: TestClient, fake: FakeService
) -> None:
    fake.views[RUN] = view(RUN, "running")
    fake.emit(RUN, 4)
    seen: list[int] = []
    with client.stream("GET", f"/runs/{RUN}/events") as response:  # drops after two
        stream = messages(response.iter_lines())
        next(stream)
        seen += ids([next(stream), next(stream)])
    fake.emit(RUN, 2)  # while nobody listens
    with client.stream(
        "GET", f"/runs/{RUN}/events", headers={"Last-Event-ID": str(seen[-1])}
    ) as response:
        stream = messages(response.iter_lines())
        next(stream)
        seen += ids([next(stream) for _ in range(4)])
        fake.emit(RUN)
        seen += ids([next(stream)])
    fake.settle(RUN, "finished")
    rest = collect(client, f"/runs/{RUN}/events?after={seen[-1]}")
    assert rest[-1]["event"] == "end"
    assert ids(rest) == []
    assert seen == [1, 2, 3, 4, 5, 6, 7]
    # the header wins over ?after (a browser's EventSource reconnects with both)
    again = collect(client, f"/runs/{RUN}/events?after=1", headers={"Last-Event-ID": "6"})
    assert ids(again) == [7]
    # a settled run: the whole history, then the end
    everything = collect(client, f"/runs/{RUN}/events")
    assert ids(everything) == [1, 2, 3, 4, 5, 6, 7]
    assert json.loads(everything[-1]["data"]) == {"status": "finished", "last_event_id": 7}


@pytest.mark.timeout(15)
def test_a_vanished_client_does_not_stop_the_others(client: TestClient, fake: FakeService) -> None:
    fake.views[RUN] = view(RUN, "running")
    fake.emit(RUN, 2)
    results: dict[str, list[dict[str, str]]] = {}
    ready = threading.Barrier(3, timeout=10)

    def follower(name: str) -> None:
        with client.stream("GET", f"/runs/{RUN}/events") as response:
            stream = messages(response.iter_lines())
            got = [next(stream), next(stream), next(stream)]  # retry + history
            ready.wait()
            got += list(stream)
            results[name] = got

    threads = [threading.Thread(target=follower, args=(n,)) for n in ("a", "b")]
    for t in threads:
        t.start()
    # a third client reads one event and disconnects mid-run
    with client.stream("GET", f"/runs/{RUN}/events") as response:
        stream = messages(response.iter_lines())
        next(stream)
        next(stream)
    ready.wait()
    fake.emit(RUN, 3)
    fake.settle(RUN, "finished")
    for t in threads:
        t.join(timeout=10)
    assert set(results) == {"a", "b"}
    for got in results.values():
        assert ids(got) == [1, 2, 3, 4, 5]
        assert got[-1]["event"] == "end"
    assert results["a"] == results["b"]


@pytest.mark.timeout(15)
def test_events_written_while_the_run_settles_come_before_the_end(
    client: TestClient, fake: FakeService
) -> None:
    """Another process appends its last events and lets go between the stream's read
    and its look at the run: they are still sent, before ``end``."""
    fake.views[RUN] = view(RUN, "waiting_for_answer", QUESTION)
    fake.emit(RUN, 2)

    def last_words(run_id: str) -> None:
        fake.on_view = None
        fake.emit(run_id, 3)

    fake.on_view = last_words
    got = collect(client, f"/runs/{RUN}/events")
    assert ids(got) == [1, 2, 3, 4, 5]
    assert json.loads(got[-1]["data"])["last_event_id"] == 5


def test_events_errors(client: TestClient, fake: FakeService) -> None:
    assert client.get(f"/runs/{OTHER}/events").json()["error"] == "not_found"
    fake.views[RUN] = view(RUN, "finished")
    for value in (b"x1", "\u00b2".encode("latin-1"), b"-1", b"1" * 40):
        bad = client.get(f"/runs/{RUN}/events", headers=[(b"Last-Event-ID", value)])
        assert (bad.status_code, bad.json()["error"]) == (400, "bad_last_event_id"), value
    assert client.get(f"/runs/{RUN}/events?after=-1").status_code == 422
    # a run without a log yet: just the end
    assert collect(client, f"/runs/{RUN}/events")[-1]["event"] == "end"


def test_log_reader_keeps_partial_lines(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    reader = api_module._LogReader(path)
    assert reader.read() == []
    path.write_bytes(b'{"a": 1}\n{"b"')
    assert reader.read() == [b'{"a": 1}']
    with path.open("ab") as fh:
        fh.write(b": 2}\n")
    assert reader.read() == [b'{"b": 2}']


# =========================================================================== the UI


def test_ui_is_served(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "Showrunner studio" in page.text
    assert (
        client.get("/ui/app.js")
        .headers["content-type"]
        .startswith(("text/javascript", "application/javascript"))
    )
    assert client.get("/ui/style.css").status_code == 200
    assert client.get("/ui/../api.py").status_code == 404


def test_the_ui_calls_only_endpoints_that_exist(client: TestClient) -> None:
    script = (UI_DIR / "app.js").read_text()
    routes = dict(
        (name, (method, path))
        for name, method, path in re.findall(r'(\w+): \["(GET|POST)", "([^"]+)"\]', script)
    )
    assert len(routes) == 11
    served = {
        (method, route.path)
        for route in client.app.routes  # type: ignore[attr-defined]
        for method in getattr(route, "methods", None) or ()
    }
    for method, path in routes.values():
        assert (method, path) in served, (method, path)
    # every request goes through call() / url() with a known route name
    used = set(re.findall(r'\b(?:call|url)\("(\w+)"', script))
    assert used <= set(routes), used - set(routes)
    assert script.count("fetch(") == 1
    assert script.count('"/runs') == len(routes)  # no path outside ROUTES
    # the stream listens for every event type the kit defines
    union = get_args(get_args(AnyEvent)[0])
    kinds = {get_args(cls.model_fields["type"].annotation)[0] for cls in union}
    listed = re.search(r"EVENT_TYPES = \[(.*?)\];", script, re.S)
    assert listed is not None
    assert set(re.findall(r'"(\w+)"', listed.group(1))) == kinds


def test_the_ui_needs_nothing_from_the_network() -> None:
    for path in UI_DIR.iterdir():
        text = path.read_text()
        for marker in ("http://", "https://", "//cdn"):
            assert marker not in text, (path, marker)
    page = (UI_DIR / "index.html").read_text()
    assets = re.findall(r'(?:src|href)="([^"#]+)"', page)
    assert sorted(assets) == ["/ui/app.js", "/ui/style.css"]


# =========================================================================== the command


def test_is_local() -> None:
    for host in ("127.0.0.1", "localhost", "::1", "127.0.0.2"):
        assert is_local(host), host
    for host in ("0.0.0.0", "192.168.1.5", "example", "::"):
        assert not is_local(host), host


def test_serve_refuses_a_non_local_bind_without_the_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    served: list[dict[str, Any]] = []

    async def fake_serve(**kwargs: Any) -> None:
        served.append(kwargs)

    monkeypatch.setattr(api_module, "serve", fake_serve)
    refused = CliRunner().invoke(cli_app, ["serve", "-p", "offline", "--host", "0.0.0.0"])
    assert refused.exit_code == EXIT_CONFIG
    assert "--allow-remote" in refused.output
    assert not served

    args = ["serve", "-p", "offline", "--host", "0.0.0.0", "--allow-remote", "--port", "9"]
    allowed = CliRunner().invoke(cli_app, args)
    assert allowed.exit_code == 0, allowed.output
    assert "NO authentication" in allowed.output
    assert (served[0]["host"], served[0]["port"]) == ("0.0.0.0", 9)

    local = CliRunner().invoke(cli_app, ["serve", "-p", "offline"])
    assert local.exit_code == 0
    assert "WARNING" not in local.output
    assert served[1]["host"] == "127.0.0.1"
    assert served[1]["provider"] == "offline"


def test_serve_without_a_database_is_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SHOWRUNNER_DATABASE_URL", raising=False)
    out = CliRunner().invoke(cli_app, ["serve", "--provider", "offline"])
    assert out.exit_code == EXIT_CONFIG
    assert "cannot open the checkpoint database" in out.output
