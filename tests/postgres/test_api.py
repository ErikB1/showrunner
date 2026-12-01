"""The web API end to end on the Postgres checkpointer, with the offline provider.

* In process (FastAPI's test client, the real :class:`~serve.runs.RunService`): one run
  from the request through the interview (8 questions), the script gate (a revision,
  then approval), the storyboard gate and the keyframes, waiting on the event stream
  alone (each stretch is followed until ``end``, resumed with ``?after=``); the error
  cases on the real service (unknown run, no pause, stale pause, run busy in another
  process, finished run); two followers and a client that disconnects during the
  keyframes; then the keyframes, a keyframe image, the contact sheet and the run list.
  Every event of the log reaches the follower exactly once, in order.
* As a real server: ``showrunner serve --provider offline`` in a subprocess, driven over
  HTTP on localhost by two clients: one acts, the other follows the event stream across
  the whole run reconnecting with ``Last-Event-ID``; ends with a fetched keyframe.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql

from kit.runtime import postgres_checkpointer
from serve.api import build_app
from serve.cli import EXIT_INTERRUPTED
from serve.runs import JOB_SCHEMA_ENV, RunService, event_file
from studio.graph import hold_run
from studio.media.ffmpeg import has_ffmpeg
from tests.postgres.support import DATABASE_URL, requires_postgres
from tests.postgres.test_mcp_server import ANSWERS, NOTES, REQUEST, SHOTS, SHOWRUNNER
from tests.unit.serve.test_api import messages

pytestmark = [requires_postgres, pytest.mark.timeout(300)]
needs_ffmpeg = pytest.mark.skipif(
    not has_ffmpeg(), reason="the pipeline's clips and video need ffmpeg"
)


@pytest.fixture
def job_schema(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    schema = f"media_test_{uuid.uuid4().hex[:12]}"
    monkeypatch.setenv(JOB_SCHEMA_ENV, schema)
    yield schema
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def next_action(view: dict[str, Any], reviews: list[str]) -> tuple[str, dict[str, Any]] | None:
    """The client's next action for a settled run (None: finished)."""
    status, pause = view["status"], view["pause"]
    assert status in {"waiting_for_answer", "waiting_for_review", "finished"}, view
    if status == "waiting_for_answer":
        return "answer", {"pause_id": pause["pause_id"], "answer": ANSWERS[pause["field"]]}
    if status == "waiting_for_review":
        gate = pause["type"]
        decision = "revise" if gate == "script_approval" and gate not in reviews else "approve"
        reviews.append(gate)
        body = {"pause_id": pause["pause_id"], "decision": decision}
        return "review", {**body, "notes": NOTES} if decision == "revise" else body
    return None


def stretch(client: Any, run_id: str, after: int) -> tuple[list[int], dict[str, Any]]:
    """Follow the run's events after ``after`` until ``end``: (event ids, end)."""
    with client.stream("GET", f"/runs/{run_id}/events", params={"after": after}) as response:
        assert response.status_code == 200
        got = list(messages(response.iter_lines()))
    assert got[-1]["event"] == "end", got[-3:]
    for m in got[:-1]:
        if "id" in m:
            assert json.loads(m["data"])["type"] == m["event"]
    return [int(m["id"]) for m in got if "id" in m], json.loads(got[-1]["data"])


def log_lines(files: Path, run_id: str) -> int:
    return len(event_file(files, run_id).read_text().splitlines())


def check_artifacts(client: Any, run_id: str) -> dict[str, Any] | None:
    listing = client.get(f"/runs/{run_id}/keyframes").json()
    assert [s["status"] for s in listing["shots"]] == ["passed"] * SHOTS
    shot = listing["shots"][1]
    image = client.get(f"/runs/{run_id}/keyframes/{shot['id']}")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert image.content.startswith(b"\x89PNG")
    sheet = client.get(f"/runs/{run_id}/contact-sheet/")
    assert sheet.status_code == 200
    assert shot["id"] in sheet.text
    first = sheet.text.split('src="img/', 1)[1].split('"', 1)[0]
    assert client.get(f"/runs/{run_id}/contact-sheet/img/{first}").content.startswith(b"\x89PNG")
    finished = client.get(f"/runs/{run_id}").json()["result"]["video"]
    video = client.get(f"/runs/{run_id}/video")
    if finished is not None:  # the offline media tail assembles a short
        assert video.status_code == 200, video.text
        assert video.headers["content-type"] == "video/mp4"
        assert video.content == Path(finished["path"]).read_bytes()
        part = client.get(f"/runs/{run_id}/video", headers={"Range": "bytes=0-99"})
        assert (part.status_code, len(part.content)) == (206, 100)
    else:
        assert (video.status_code, video.json()["error"]) == (404, "no_video")
    return finished


# =========================================================================== in process


@needs_ffmpeg
async def test_the_full_path_in_process(tmp_path: Path, job_schema: str) -> None:
    files = tmp_path / "runs"
    app = build_app(lambda: RunService.open(provider="offline", files_dir=files))
    with TestClient(app) as client:
        assert client.get("/runs/run-0000000000000000").json()["error"] == "not_found"
        started = client.post("/runs", json={"request": REQUEST})
        assert started.status_code == 202, started.text
        run_id = started.json()["run_id"]

        seen: list[int] = []
        reviews: list[str] = []
        previous: tuple[str, dict[str, Any]] | None = None
        while True:
            got, end = stretch(client, run_id, seen[-1] if seen else 0)
            seen += got
            view = client.get(f"/runs/{run_id}").json()
            assert view["status"] == end["status"], (view, end)
            pause = view["pause"] or {}
            action = next_action(view, reviews)
            if action is None:
                break
            if pause.get("number") == 1:
                await wrong_actions_at_the_first_question(client, run_id, pause)
            if previous is not None and previous[0] == action[0]:
                # the call for the pause before this one: refused, never applied here
                stale = client.post(f"/runs/{run_id}/{previous[0]}", json=previous[1])
                assert (stale.status_code, stale.json()["error"]) == (409, "stale_pause")
                assert stale.json()["view"]["pause"]["pause_id"] == pause["pause_id"]
            if pause.get("type") == "storyboard_approval":
                keyframes_with_followers(client, run_id, action, seen)
                continue
            acted = client.post(f"/runs/{run_id}/{action[0]}", json=action[1])
            assert acted.status_code == 202, acted.text
            previous = action

        assert reviews == ["script_approval", "script_approval", "storyboard_approval"]
        assert view["result"]["keyframes"]["passed"] == SHOTS
        assert view["cost"]["complete"]
        # every logged event reached the follower once, in order
        assert seen == list(range(1, log_lines(files, run_id) + 1))
        assert len(seen) > 50
        done = client.post(f"/runs/{run_id}/continue")
        assert (done.status_code, done.json()["error"]) == (409, "conflict")
        assert check_artifacts(client, run_id) is not None  # the finished short
        runs = client.get("/runs").json()["runs"]
        assert [(r["run_id"], r["status"]) for r in runs] == [(run_id, "finished")]


async def wrong_actions_at_the_first_question(
    client: TestClient, run_id: str, pause: dict[str, Any]
) -> None:
    def error(response: Any) -> tuple[int, str]:
        return response.status_code, response.json()["error"]

    approve = {"pause_id": pause["pause_id"], "decision": "approve"}
    assert error(client.post(f"/runs/{run_id}/review", json=approve)) == (409, "no_pause")
    assert error(client.post(f"/runs/{run_id}/continue")) == (409, "conflict")
    other = "run-0000000000000000"
    answer = {"pause_id": pause["pause_id"], "answer": ANSWERS["audience"]}
    assert error(client.post(f"/runs/{other}/answer", json=answer)) == (404, "not_found")
    assert error(client.get(f"/runs/{run_id}/keyframes")) == (404, "no_keyframes")
    # another process holds the run: 409 busy, nothing applied
    async with postgres_checkpointer() as saver, hold_run(saver, run_id):
        assert client.get(f"/runs/{run_id}").json()["status"] == "busy"
        assert error(client.post(f"/runs/{run_id}/answer", json=answer)) == (409, "busy")
    view = client.get(f"/runs/{run_id}").json()
    assert view["status"] == "waiting_for_answer"
    assert view["pause"]["pause_id"] == pause["pause_id"]


def keyframes_with_followers(
    client: TestClient, run_id: str, approve: tuple[str, dict[str, Any]], seen: list[int]
) -> None:
    """Approve the storyboard (the keyframes run next) with two followers on the stream
    and a third client that drops after two events: the run finishes, both followers
    get the same events."""
    after = seen[-1]
    results: dict[str, list[int]] = {}
    ready = threading.Barrier(3, timeout=30)

    def follower(name: str) -> None:
        ready.wait()
        results[name] = stretch(client, run_id, after)[0]

    threads = [threading.Thread(target=follower, args=(n,)) for n in ("a", "b")]
    for t in threads:
        t.start()
    acted = client.post(f"/runs/{run_id}/{approve[0]}", json=approve[1])
    assert acted.status_code == 202, acted.text
    ready.wait()
    with client.stream("GET", f"/runs/{run_id}/events", params={"after": after}) as response:
        stream = messages(response.iter_lines())
        dropped = [next(stream) for _ in range(3)][1:]  # retry, then two events
    assert [int(m["id"]) for m in dropped] == [after + 1, after + 2]
    for t in threads:
        t.join(timeout=120)
    assert results["a"] == results["b"]
    assert results["a"][:2] == [after + 1, after + 2]
    assert len(results["a"]) > 20  # the keyframes stage's events
    seen += results["a"]


# =========================================================================== real server


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(tmp_path: Path, job_schema: str) -> Iterator[str]:
    port = _free_port()
    proc = subprocess.Popen(
        [
            str(SHOWRUNNER),
            "serve",
            "--provider",
            "offline",
            "--port",
            str(port),
            "--files",
            str(tmp_path / "runs"),
        ],
        cwd=tmp_path,
        env={**os.environ, "SHOWRUNNER_DATABASE_URL": DATABASE_URL, JOB_SCHEMA_ENV: job_schema},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30
    while True:
        try:
            if httpx.get(base + "/", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            pytest.fail(f"the server did not start: {proc.communicate()[1]}")
        time.sleep(0.2)
    yield base
    proc.send_signal(signal.SIGINT)  # Ctrl-C: uvicorn shuts down, then the service
    try:
        assert proc.wait(timeout=20) in (0, EXIT_INTERRUPTED)  # a clean stop
    finally:
        if proc.poll() is None:
            proc.kill()


@needs_ffmpeg
def test_a_real_server_over_http(server: str, tmp_path: Path) -> None:
    with httpx.Client(base_url=server, timeout=60) as actor:
        view = actor.post("/runs", json={"request": REQUEST}).json()
        run_id = view["run_id"]

        # the second client follows the whole run, reconnecting with Last-Event-ID
        follower_ids: list[int] = []
        ends: list[tuple[str, int]] = []  # (status, last_event_id) of each end
        stop = threading.Event()

        def follow() -> None:
            last = 0
            with httpx.Client(base_url=server, timeout=60) as reader:
                while not stop.is_set():
                    headers = {"Last-Event-ID": str(last)}
                    with reader.stream("GET", f"/runs/{run_id}/events", headers=headers) as r:
                        for m in messages(r.iter_lines()):
                            if "id" in m:
                                follower_ids.append(int(m["id"]))
                                last = int(m["id"])
                            elif m.get("event") == "end":
                                end = json.loads(m["data"])
                                ends.append((end["status"], end["last_event_id"]))
                    if ends and ends[-1][0] == "finished":
                        return
                    time.sleep(0.2)

        def wait_for_end(status: str, last_event_id: int) -> None:
            # The stream reports a pause only while the run still waits, so act after the
            # follower has seen it. Nothing is logged during a pause: (status, log length)
            # names this pause.
            deadline = time.monotonic() + 30
            while (status, last_event_id) not in ends:
                assert thread.is_alive(), "the follower stopped"
                assert time.monotonic() < deadline, (status, last_event_id, ends[-3:])
                time.sleep(0.02)

        thread = threading.Thread(target=follow)
        thread.start()
        reviews: list[str] = []
        pauses: set[tuple[str, int]] = set()
        for _ in range(60):
            view = actor.get(f"/runs/{run_id}", params={"wait_s": 25}).json()
            if view["status"] == "running":
                continue
            assert view["status"] in {"waiting_for_answer", "waiting_for_review", "finished"}, view
            action = next_action(view, reviews)
            if action is None:
                break
            pause = (view["status"], log_lines(tmp_path / "runs", run_id))
            assert pause not in pauses, pause  # each pause is told apart
            pauses.add(pause)
            wait_for_end(*pause)
            acted = actor.post(f"/runs/{run_id}/{action[0]}", json=action[1])
            assert acted.status_code == 202, acted.text
        assert view["status"] == "finished", view
        thread.join(timeout=60)
        stop.set()
        assert not thread.is_alive()
        total = log_lines(tmp_path / "runs", run_id)
        assert follower_ids == list(range(1, total + 1))
        assert ends[-1] == ("finished", total)
        assert pauses <= set(ends)  # every pause reached the follower
        assert {"waiting_for_answer", "waiting_for_review"} <= {s for s, _ in ends}
        check_artifacts(actor, run_id)


def test_without_ffmpeg_actions_are_a_setup_error(
    tmp_path: Path, job_schema: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every run opens the media tail, which needs ffmpeg: without it an action is refused
    at once with 503 ``setup`` (nothing started), not accepted and then failed."""
    monkeypatch.setattr("serve.runs.has_ffmpeg", lambda: False)
    app = build_app(lambda: RunService.open(provider="offline", files_dir=tmp_path / "runs"))
    with TestClient(app) as client:
        refused = client.post("/runs", json={"request": REQUEST})
        assert (refused.status_code, refused.json()["error"]) == (503, "setup")
        assert "ffmpeg" in refused.json()["detail"]
        assert client.get("/runs").json() == {"runs": []}
        unknown = client.post("/runs/run-0000000000000000/continue")
        assert (unknown.status_code, unknown.json()["error"]) == (404, "not_found")
