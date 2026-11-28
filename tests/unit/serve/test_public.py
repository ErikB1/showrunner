"""The public mode of the web API (``serve/public.py`` and ``build_app(public=...)``)
offline, on the fake service of ``test_api.py``:

* recordings only (no operator token): every route outside the public list is 404 for
  every method, nothing reaches a service, the labelling page is never mounted;
* with an operator token: the run routes need ``Authorization: Bearer <token>`` (401
  otherwise: wrong token, other scheme, token in the query string), the token never
  appears in a response;
* request bodies are capped (declared and chunked), security headers are on every
  response, path traversal finds nothing;
* the recordings over HTTP: labelled as recordings, the replay stream in order with
  ``Last-Event-ID`` / ``?after=`` resume on an injected clock, media, the stream limit;
* the ``serve --public`` command: a weak token is refused, live runs stay off without a
  token or a provider key, a non-loopback bind needs no ``--allow-remote``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import serve.api as api_module
from serve.api import UI_DIR, build_app, provider_ready
from serve.cli import EXIT_CONFIG
from serve.cli import app as cli_app
from serve.labelling import LabelSession
from serve.public import (
    OPERATOR_TOKEN_ENV,
    PublicSettings,
    TokenError,
    is_public_request,
    operator_token_from_env,
    token_matches,
)
from serve.recordings import DEFAULT_RECORDINGS_DIR, Pacing, load_library
from tests.unit.serve.test_api import RUN, FakeService, messages

TOKEN = "t0k3n-" + "a1b2c3d4" * 5
LIBRARY = load_library(DEFAULT_RECORDINGS_DIR)
REC = next(iter(LIBRARY))
SHOT = LIBRARY[REC].meta["keyframes"]["shots"][0]["id"]
SAMPLE = {"run_id": RUN, "shot_id": "sc01-sh01", "rec_id": REC, "name": "a" * 64 + ".png"}


class Clock:
    """The replay's injected sleep: records the delays, never waits."""

    def __init__(self) -> None:
        self.slept: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.slept.append(seconds)


@pytest.fixture
def fake(tmp_path: Path) -> FakeService:
    return FakeService(tmp_path / "runs")


@pytest.fixture
def clock() -> Clock:
    return Clock()


def public_app(
    fake: FakeService | None, clock: Clock, *, token: str | None = None, **settings: Any
) -> Any:
    opener = (lambda: nullcontext(fake)) if fake is not None else None
    return build_app(
        opener,  # type: ignore[arg-type]
        recordings=LIBRARY,
        public=PublicSettings(operator_token=token, **settings),
        sleep=clock,
    )


@pytest.fixture
def demo(clock: Clock) -> Iterator[TestClient]:
    with TestClient(public_app(None, clock)) as client:
        yield client


@pytest.fixture
def operator(fake: FakeService, clock: Clock) -> Iterator[TestClient]:
    with TestClient(public_app(fake, clock, token=TOKEN)) as client:
        yield client


def every_route() -> list[tuple[str, str]]:
    """(method, concrete path) of every route a local server has, labelling page included."""
    labels = MagicMock(spec=LabelSession)  # only its routes are wanted here
    app = build_app(lambda: nullcontext(None), labels=labels, recordings=LIBRARY)  # type: ignore[arg-type, return-value]
    found = []
    for route in app.routes:
        path = getattr(route, "path", "")
        concrete = re.sub(r"\{(\w+)(?::\w+)?\}", lambda m: SAMPLE.get(m.group(1), "x"), path)
        for method in getattr(route, "methods", None) or {"GET"}:
            found.append((method, concrete))
    return sorted(set(found))


def authorized(**kwargs: Any) -> dict[str, Any]:
    return {"headers": {"Authorization": f"Bearer {TOKEN}"}, **kwargs}


# =========================================================================== demo mode


def test_demo_mode_refuses_everything_but_reading_the_recordings(demo: TestClient) -> None:
    routes = every_route()
    assert ("POST", "/runs") in routes
    assert ("POST", "/labels/items/x") in routes
    assert any(p.startswith("/label") for _, p in routes)
    for method, path in routes:
        response = demo.request(method, path, json={"request": "spend money"})
        if is_public_request(method, path):
            assert path == "/" or path.startswith(("/ui", "/demo", "/recordings", "/healthz"))
            continue
        assert response.status_code == 404, (method, path, response.status_code)
        if method != "HEAD":
            assert response.json()["error"] == "not_found"
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        for path in ("/recordings", f"/recordings/{REC}", "/", "/runs", "/healthz"):
            assert demo.request(method, path).status_code == 404, (method, path)
    # a token sent to a server without one changes nothing
    assert demo.post("/runs", **authorized(json={"request": "x"})).status_code == 404
    assert demo.get("/openapi.json").status_code == 404
    assert demo.get("/healthz").json() == {
        "status": "ok",
        "mode": "public",
        "recordings": len(LIBRARY),
    }


def test_demo_mode_serves_the_replay_page_and_never_the_labelling_page(
    demo: TestClient,
) -> None:
    page = demo.get("/")
    assert page.status_code == 200
    assert "This is a recording" in page.text
    assert demo.get("/demo").text == page.text
    assert demo.get("/ui/demo.js").status_code == 200
    for path in ("/label", "/ui/label.html", "/ui/label.js", "/labels/items"):
        assert demo.get(path).status_code == 404, path
    for path in ("/ui/index.html", "/ui/app.js", "/ui/"):  # the studio UI is not public
        assert demo.get(path).status_code == 404, path
    for path in ("/ui/demo.js", "/ui/demo.css", "/ui/style.css"):
        assert demo.get(path).status_code == 200, path
    with pytest.raises(ValueError, match="never served in public"):
        build_app(None, labels=object(), public=PublicSettings())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no live service"):
        build_app(lambda: nullcontext(None), public=PublicSettings())  # type: ignore[arg-type, return-value]


def test_a_websocket_is_closed(demo: TestClient) -> None:
    from starlette.websockets import WebSocketDisconnect

    for path in ("/recordings", "/runs"):
        with pytest.raises(WebSocketDisconnect), demo.websocket_connect(path):
            pass


# =========================================================================== the token


def test_the_run_routes_need_the_operator_token(operator: TestClient, fake: FakeService) -> None:
    body = {"request": "a fox"}
    bad = [
        {},
        {"headers": {"Authorization": f"Bearer {TOKEN}x"}},
        {"headers": {"Authorization": f"Bearer {TOKEN[:-1]}"}},
        {"headers": {"Authorization": f"Basic {TOKEN}"}},
        {"headers": {"Authorization": TOKEN}},
        {"headers": {"X-Operator-Token": TOKEN}},
        {"headers": {"Cookie": f"token={TOKEN}"}},
        {"params": {"token": TOKEN}},
        {"params": {"access_token": TOKEN}},
    ]
    for kwargs in bad:
        response = operator.post("/runs", json=body, **kwargs)
        assert response.status_code == 401, kwargs
        assert response.headers["www-authenticate"].startswith("Bearer")
        assert TOKEN not in response.text
        assert TOKEN not in str(response.headers)
        assert operator.get(f"/runs/{RUN}", **kwargs).status_code == 401
        assert operator.get("/runs", **kwargs).status_code == 401
    assert fake.calls == []
    started = operator.post("/runs", **authorized(json=body))
    assert started.status_code == 202, started.text
    assert fake.calls == [("start", "a fox", None)]
    assert TOKEN not in started.text
    lower = operator.post("/runs", json=body, headers={"authorization": f"bearer {TOKEN}"})
    assert lower.status_code == 202
    assert operator.get("/runs", **authorized()).status_code == 200
    # the public routes stay open without it; the labelling page stays off with it
    assert operator.get("/recordings").status_code == 200
    assert operator.get("/label", **authorized()).status_code == 404
    assert operator.get("/healthz").json()["mode"] == "public+operator"


def test_token_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    assert token_matches(f"Bearer {TOKEN}", TOKEN)
    assert token_matches(f"  bearer   {TOKEN} ", TOKEN)
    for value in (None, "", "Bearer", f"Bearer {TOKEN} extra", f"Token {TOKEN}"):
        assert not token_matches(value, TOKEN), value
    assert operator_token_from_env({}) is None
    assert operator_token_from_env({OPERATOR_TOKEN_ENV: "  "}) is None
    assert operator_token_from_env({OPERATOR_TOKEN_ENV: TOKEN}) == TOKEN
    for weak in ("short", "x" * 31, "has space " + "x" * 40, "ünïcode" + "x" * 40):
        with pytest.raises(TokenError) as err:
            operator_token_from_env({OPERATOR_TOKEN_ENV: weak})
        assert weak not in str(err.value)
    settings = PublicSettings(operator_token=TOKEN)
    assert TOKEN not in repr(settings)
    assert TOKEN not in str(settings)


def test_provider_keys() -> None:
    assert provider_ready("offline", {}) is None
    assert provider_ready("ollama", {}) is None  # local: no key
    missing = provider_ready("anthropic", {})
    assert missing is not None
    assert "ANTHROPIC_API_KEY" in missing
    assert provider_ready("anthropic", {"ANTHROPIC_API_KEY": "k"}) is None
    assert provider_ready("nope", {}) is not None


# =========================================================================== hardening


def test_request_bodies_are_capped(operator: TestClient, fake: FakeService) -> None:
    big = {"request": "x" * 20_000}
    response = operator.post("/runs", **authorized(json=big))
    assert response.status_code == 413
    assert response.json()["error"] == "too_large"

    def chunks() -> Iterator[bytes]:  # no Content-Length: counted as it arrives
        yield b'{"request": "'
        for _ in range(40):
            yield b"y" * 1000
        yield b'"}'

    chunked = operator.post("/runs", content=chunks(), headers={"Authorization": f"Bearer {TOKEN}"})
    assert chunked.status_code == 413
    declared = operator.post(
        "/runs",
        content=b"{}",
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Length": "99999999"},
    )
    assert declared.status_code == 413
    assert fake.calls == []
    small = operator.post("/runs", **authorized(json={"request": "ok"}))
    assert small.status_code == 202


def test_security_headers_on_every_response(demo: TestClient) -> None:
    for path in ("/", f"/recordings/{REC}", "/runs", "/ui/style.css", "/nope"):
        headers = demo.get(path).headers
        assert headers["x-content-type-options"] == "nosniff", path
        assert headers["x-frame-options"] == "DENY"
        assert "default-src 'none'" in headers["content-security-policy"]
        assert "frame-ancestors 'none'" in headers["content-security-policy"]
        assert headers["referrer-policy"] == "no-referrer"


def test_path_traversal_finds_nothing(demo: TestClient, operator: TestClient) -> None:
    attempts = [
        f"/recordings/{REC}/keyframes/../recording.json",
        f"/recordings/{REC}/keyframes/..%2Frecording.json",
        f"/recordings/{REC}/keyframes/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
        f"/recordings/{REC}/keyframes/sc01-sh01.jpg",
        f"/recordings/{REC}/keyframes/sc99-sh99",
        f"/recordings/{REC}/../../serve/api.py",
        "/recordings/..%2F..%2Fpyproject.toml/video",
        "/recordings/run-7cbe4599c916427f%00/video",
        "/recordings/RUN-7CBE4599C916427F/video",
        "/recordings/run-0000000000000000/video",
        "/ui/../api.py",
        "/ui/%2e%2e/api.py",
        "/ui/..%2Fapi.py",
        "//etc/passwd",
        "/recordings//etc/passwd",
    ]
    for client in (demo, operator):
        for path in attempts:
            response = client.get(path)
            assert response.status_code in (400, 401, 404, 422), (path, response.status_code)
            assert b"import " not in response.content
            assert b"root:" not in response.content
    assert demo.get(f"/recordings/{REC}/keyframes/{SHOT}").status_code == 200


# =========================================================================== recordings


def test_recordings_are_labelled_as_recordings(demo: TestClient) -> None:
    listing = demo.get("/recordings").json()
    assert (listing["recording"], listing["live"]) == (True, False)
    (summary,) = listing["recordings"]
    assert summary["id"] == REC
    assert summary["recording"] is True
    assert summary["live"] is False
    response = demo.get(f"/recordings/{REC}")
    assert response.headers["x-showrunner-recording"] == "true"
    rec = response.json()
    assert (rec["recording"], rec["live"]) == (True, False)
    assert rec["recorded_at"].startswith("2026-")
    assert rec["models"]["llm"] == ["ollama/qwen3:8b"]
    assert rec["replay"]["replay_s"] < rec["duration_s"]
    assert "files" not in rec
    assert "/home/" not in response.text
    assert all("image" not in s for s in rec["keyframes"]["shots"])
    assert demo.get("/recordings/run-0000000000000000").json()["error"] == "not_found"


def test_recorded_media(demo: TestClient) -> None:
    image = demo.get(f"/recordings/{REC}/keyframes/{SHOT}")
    assert image.headers["content-type"] == "image/jpeg"
    assert image.content.startswith(b"\xff\xd8")
    video = demo.get(f"/recordings/{REC}/video")
    assert video.headers["content-type"] == "video/mp4"
    assert video.content == LIBRARY[REC].video.read_bytes()  # type: ignore[union-attr]
    part = demo.get(f"/recordings/{REC}/video", headers={"Range": "bytes=0-99"})
    assert (part.status_code, len(part.content)) == (206, 100)


def replayed(client: TestClient, **kwargs: Any) -> list[dict[str, str]]:
    with client.stream("GET", f"/recordings/{REC}/events", **kwargs) as response:
        assert response.status_code == 200, response.read()
        assert response.headers["x-showrunner-recording"] == "true"
        return list(messages(response.iter_lines()))


def test_the_replay_stream_in_order_paced_and_resumable(demo: TestClient, clock: Clock) -> None:
    rec = LIBRARY[REC]
    got = replayed(demo)
    ids = [int(m["id"]) for m in got if "id" in m]
    assert ids == list(range(1, rec.events + 1))
    for m in got[:-1]:
        if "id" in m:
            data = json.loads(m["data"])
            assert data["type"] == m["event"]
            assert data["recording"] is True
    assert got[-1]["event"] == "end"
    end = json.loads(got[-1]["data"])
    assert end == {"status": "finished", "last_event_id": rec.events, "recording": True}
    assert sum(clock.slept) == pytest.approx(rec.replay_seconds(Pacing()), abs=0.1)
    assert max(clock.slept) <= Pacing().max_gap_s

    resumed = replayed(demo, headers={"Last-Event-ID": "100"})
    assert [int(m["id"]) for m in resumed if "id" in m] == list(range(101, rec.events + 1))
    after = replayed(demo, params={"after": rec.events - 2})
    assert [int(m["id"]) for m in after if "id" in m] == [rec.events - 1, rec.events]
    bad = demo.get(f"/recordings/{REC}/events", headers={"Last-Event-ID": "abc"})
    assert (bad.status_code, bad.json()["error"]) == (400, "bad_last_event_id")


def test_too_many_replays_at_once(fake: FakeService, clock: Clock) -> None:
    with TestClient(public_app(None, clock, max_streams=0)) as client:
        response = client.get(f"/recordings/{REC}/events")
        assert (response.status_code, response.json()["error"]) == (503, "busy")
    with TestClient(public_app(None, clock, max_streams=1)) as client:
        replayed(client)
        replayed(client)  # a finished stream gives its place back


def test_the_replay_page_calls_only_recording_routes(demo: TestClient) -> None:
    script = (UI_DIR / "demo.js").read_text()
    routes = re.findall(r'(\w+): \["(GET|POST)", "([^"]+)"\]', script)
    assert {method for _, method, _ in routes} == {"GET"}
    served = {
        (method, route.path)
        for route in demo.app.routes  # type: ignore[attr-defined]
        for method in getattr(route, "methods", None) or ()
    }
    for _, method, path in routes:
        assert (method, path) in served, path
        assert path.startswith("/recordings")
    assert script.count("fetch(") == 1
    assert '"/runs' not in script
    assert "/label" not in script
    page = (UI_DIR / "demo.html").read_text()
    assert page.count("RECORDING") >= 2
    assert "not a live one" in page
    assets = re.findall(r'(?:src|href)="([^"#]+)"', page)
    assert sorted(assets) == ["/ui/demo.css", "/ui/demo.js", "/ui/style.css"]


# =========================================================================== the command


def fake_serve(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    served: list[dict[str, Any]] = []

    async def serve(**kwargs: Any) -> None:
        served.append(kwargs)

    monkeypatch.setattr(api_module, "serve", serve)
    return served


def test_serve_public_binds_any_host_and_reads_the_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    served = fake_serve(monkeypatch)
    monkeypatch.setenv("SHOWRUNNER_DAY_CAP_DOLLARS", "0.50")
    result = CliRunner().invoke(
        cli_app,
        ["serve", "-p", "offline", "--public", "--host", "0.0.0.0", "--total-cap", "2"],
    )
    assert result.exit_code == 0, result.output
    (kwargs,) = served
    assert kwargs["public"] is True
    assert kwargs["host"] == "0.0.0.0"
    caps = kwargs["caps"]
    assert (str(caps.day_dollars), str(caps.total_dollars), caps.max_live_runs) == (
        "0.50",
        "2",
        1,
    )
    result = CliRunner().invoke(cli_app, ["serve", "-p", "offline", "--host", "0.0.0.0"])
    assert result.exit_code == EXIT_CONFIG  # without --public: still needs --allow-remote


async def test_serve_refuses_a_weak_token_and_keeps_live_runs_off_without_keys(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from serve.runs import RunSetupError

    built: list[dict[str, Any]] = []

    def build(opener: Any, **kwargs: Any) -> Any:
        built.append({"opener": opener, **kwargs})
        raise SystemExit  # stop before uvicorn

    monkeypatch.setattr(api_module, "build_app", build)
    common: dict[str, Any] = {
        "model": None, "base_url": None, "max_dollars": None, "files_dir": None,
        "host": "0.0.0.0", "port": 1, "public": True,
    }  # fmt: skip
    monkeypatch.setenv(OPERATOR_TOKEN_ENV, "weak")
    with pytest.raises(RunSetupError, match="at least 32"):
        await api_module.serve(provider="offline", **common)
    monkeypatch.delenv(OPERATOR_TOKEN_ENV)
    with pytest.raises(SystemExit):
        await api_module.serve(provider="offline", **common)
    monkeypatch.setenv(OPERATOR_TOKEN_ENV, TOKEN)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        await api_module.serve(provider="anthropic", **common)
    # a token, but no database: the demo stays up with the recordings only
    monkeypatch.setenv("SHOWRUNNER_DATABASE_URL", "postgresql://nobody:x@127.0.0.1:1/none")
    with pytest.raises(SystemExit):
        await api_module.serve(provider="offline", **common)
    for call in built:
        assert call["opener"] is None
        assert call["labels"] is None
        assert call["public"].operator_token is None
        assert set(call["recordings"]) == {REC}
    err = capsys.readouterr().err
    assert "live runs off (no operator token)" in err
    assert "live runs off (no API key for anthropic" in err
    assert "live runs off (cannot open the checkpoint database" in err
    assert TOKEN not in err
