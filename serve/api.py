"""The studio as a web API (FastAPI) with a live event stream (SSE) and a small UI.

``showrunner serve --provider P`` serves it on ``http://127.0.0.1:8000``. It is a thin
layer over :class:`serve.runs.RunService`, the code the CLI and the MCP server share: the
same Postgres checkpoints, run lease, ledger and files, so a run started here can be
resumed in a terminal or driven through MCP, and the other way round. There is **no
authentication**: it binds to localhost unless told otherwise (``--allow-remote``).

Endpoints
---------
==========================================  ===============================================
``GET  /``                                  the UI (``serve/ui/``; static files under ``/ui``)
``POST /runs``                              start a run (202, the run's view)
``GET  /runs``                              runs kept in this server's files directory
``GET  /runs/{run_id}``                     the run's view (``?wait_s=`` ≤ 30: wait for a
                                            running step to settle)
``POST /runs/{run_id}/answer``              answer the interview question (by ``pause_id``)
``POST /runs/{run_id}/review``              approve / revise the script or storyboard (by
                                            ``pause_id``)
``POST /runs/{run_id}/continue``            re-run a step that did not finish (optionally
                                            with a new dollar ceiling)
``GET  /runs/{run_id}/events``              the run's typed events (SSE, see below)
``GET  /runs/{run_id}/keyframes``           shots: gate result, scores, image digest
``GET  /runs/{run_id}/keyframes/{shot_id}`` one shot's accepted keyframe image
``GET  /runs/{run_id}/contact-sheet/``      the keyframes contact sheet (HTML + its images)
``GET  /runs/{run_id}/video``               the finished video (404 until there is one)
``GET  /label``, ``/labels/...``            the keyframe labelling page and its API
                                            (:mod:`serve.labelling`), when the label set
                                            is present (never with ``--public``)
``GET  /demo``                              the replay page of the recordings
``GET  /recordings``                        the recorded demo runs (:mod:`serve.recordings`)
``GET  /recordings/{id}``                   one recording: interview, script, storyboard,
                                            keyframes and scores, cost, timings
``GET  /recordings/{id}/events``            its event log replayed (SSE, the shape below)
``GET  /recordings/{id}/keyframes/{shot}``  a recorded keyframe (JPEG)
``GET  /recordings/{id}/video``             the recorded finished video
``GET  /healthz``                           liveness (and the mode)
``GET  /spend``                             the global spend cap's state (operator, when
                                            a cap is configured)
==========================================  ===============================================

Public mode
-----------
``build_app(..., public=PublicSettings(...))`` (``showrunner serve --public``) puts the
app behind :class:`serve.public.PublicGate`: anonymous visitors can read the recordings
and nothing else; the run routes need the operator token (else 401), or do not exist
(404) when no token is configured; live actions then run under the global spend cap
(:mod:`serve.spend`; a refusal is 429 ``spend_cap`` / ``too_many_runs``). The labelling
page is not mounted. Recordings are always labelled as such (``"recording": true``,
``"live": false`` in every view and replayed event); see :mod:`serve.recordings`.

Actions return at once (``202``) with the run's view; the work runs in the background.
Errors are JSON ``{"error": <code>, "detail": <text>, "view": <the view or null>}``:
404 ``not_found`` (no such run) / ``no_keyframes`` / ``no_video``; 409 ``running`` (an
action of this server is working on the run), ``busy`` (another process holds the run),
``no_pause`` (the run does not wait for this kind of input), ``stale_pause`` (the
``pause_id`` names a pause the run has left: never applied to the next one),
``conflict`` (anything else that does not fit the run's state, e.g. no revisions left);
503 ``setup`` (configuration). Malformed input is FastAPI's 422.

The event stream
----------------
The single source is the run's event log (``runs/events/<run_id>.jsonl``): the typed
events of :mod:`kit.runtime.events` that every process of the run appends, the same
events the tracer receives. ``GET /runs/{id}/events`` sends each logged event as one SSE
message: ``id`` is the event's 1-based position in the log, ``event`` its type, ``data``
its JSON. A client gets the history first, then live events; to resume it sends the last
id it saw (``Last-Event-ID``, which a browser's ``EventSource`` sends by itself on
reconnecting, or ``?after=``) and receives exactly the events after it: the log is
append-only, so positions never change and nothing is skipped or repeated. Live events
wake the stream at once when this server runs the run (:meth:`RunService.changed`); a
run held by another process is polled every second. When the run settles (paused,
finished, stopped or failed) the stream sends ``event: end`` with ``{"status",
"last_event_id"}`` and closes: after acting, a client opens it again with ``?after=``.
``end`` reports where the run stands when the stream looks: a pause that another client
ends first gets no ``end``, and the stream goes on with the next events. Followers only
read the log, so a slow or vanished client never blocks or fails a run. (After a crash, a
resumed step re-emits its events: they appear again in the log with the same
``Event.key``; see "Delivery guarantees" in :mod:`kit.runtime.events`.)
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import re
import sys
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    nullcontext,
)
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from fastapi import FastAPI, Header, Query, Request
from fastapi import Path as PathParam
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from kit.artifacts import FilesystemArtifactStore
from serve.labelling import LabelSession, add_label_routes
from serve.public import PublicGate, PublicSettings
from serve.recordings import (
    DEFAULT_PACING,
    Pacing,
    Recording,
    Sleep,
    replay,
)
from serve.runs import (
    MAX_WAIT_S,
    RUNS_DIR,
    RunActionError,
    RunService,
    RunSetupError,
    Status,
    event_file,
)
from serve.spend import DEFAULT_CAPS, SpendCapError, SpendCaps, SpendGuard
from studio.graph import DEFAULT_RESEARCH_MODE

__all__ = [
    "UI_DIR",
    "build_app",
    "finished_video",
    "is_local",
    "serve",
]

UI_DIR = Path(__file__).with_name("ui")
RUN_ID = r"^run-[0-9a-f]{16}$"
SHOT_ID = r"^sc[0-9]{2}-sh[0-9]{2}$"
DIGEST = r"^[0-9a-f]{64}$"

PING_S = 15.0
"""A comment line this often keeps an idle stream (and its proxies) open."""
POLL_S = 1.0
"""How often a stream re-reads the log of a run another process holds."""
RETRY_MS = 2000
"""The reconnect delay the stream asks browsers for."""
LIST_LIMIT = 50


def finished_video(result: Mapping[str, Any] | None) -> str | None:
    """The finished video in a run's result (the one place that knows its shape):
    ``result["video"]`` is None until the short is assembled, then a mapping with the
    mp4's ``digest`` in the run's artifact store (and its ``path``, ``duration_s``, ...).
    Returns the digest (else the path); :func:`_video_file` serves only a digest of the
    run's store or a file inside the run's files."""
    video = (result or {}).get("video")
    if not isinstance(video, Mapping):
        return None
    for key in ("digest", "path"):
        value = video.get(key)
        if isinstance(value, str) and value:
            return value
    return None


# =========================================================================== models

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
PauseId = Annotated[str, StringConstraints(min_length=1, max_length=200)]
Dollars = Annotated[
    Decimal, Field(ge=0, le=20, allow_inf_nan=False, description="A dollar ceiling.")
]
RunId = Annotated[str, PathParam(pattern=RUN_ID, description="A run id (run-<16 hex>).")]


class StartRun(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request: Text = Field(description="What the video should be.")
    max_dollars: Dollars | None = Field(None, description="Default: the server's.")
    research: Literal["fixed", "agent"] = Field(
        DEFAULT_RESEARCH_MODE,
        description=(
            "Research mode: the fixed searches, or a tool-using agent that chooses its own "
            "searches (needs a model with tool calling)."
        ),
    )


class AnswerQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pause_id: PauseId = Field(description="pause.pause_id of the question answered.")
    answer: Text


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pause_id: PauseId = Field(description="pause.pause_id of the gate decided.")
    decision: Literal["approve", "revise"]
    notes: Text | None = Field(None, description="Required for revise: what should change.")

    @model_validator(mode="after")
    def _notes_for_revise(self) -> Review:
        if self.decision == "revise" and not self.notes:
            raise ValueError("a revise decision needs notes: say what should change")
        return self


class ContinueRun(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_dollars: Dollars | None = Field(
        None, description="A new dollar ceiling for this step (default: the run's own)."
    )


class Cost(BaseModel):
    dollars: str
    calls: int
    complete: bool


class PauseView(BaseModel):
    """What the run waits for; the other fields are the pause's payload (the question,
    or the script / storyboard under review)."""

    model_config = ConfigDict(extra="allow")
    type: str
    pause_id: str


class RunView(BaseModel):
    """Where a run stands (:meth:`serve.runs.RunService.view`)."""

    model_config = ConfigDict(extra="allow")
    run_id: str
    status: Status
    request: str
    model: str
    last_action: str | None
    error: str | None
    busy: str | None
    progress: list[str]
    pause: PauseView | None
    result: dict[str, Any] | None
    keyframes_pass: dict[str, Any] | None
    cost: Cost | None


class RunSummary(BaseModel):
    run_id: str
    status: Status
    request: str
    cost: Cost | None
    updated_at: datetime
    """When the run's event log last changed."""


class RunList(BaseModel):
    runs: list[RunSummary]


class Shot(BaseModel):
    id: str
    status: str
    attempt: int | None
    attempts: int
    digest: str | None
    prompt: str | None
    alignment: float | None
    aesthetic: float | None
    failures: list[str]


class Keyframes(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    run_id: str
    pass_number: int = Field(alias="pass")
    shots: list[Shot]
    generated: int
    cache_hits: int
    budget_trip: str | None


class ErrorBody(BaseModel):
    error: str
    detail: str
    view: RunView | None = None


class ApiError(Exception):
    def __init__(
        self, status: int, code: str, detail: str, view: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__(detail)
        self.status, self.code, self.detail, self.view = status, code, detail, view


ERRORS: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorBody, "description": "no such run (or no such artifact yet)"},
    409: {"model": ErrorBody, "description": "the action does not fit the run's state"},
    429: {"model": ErrorBody, "description": "refused by the server's global spend cap"},
    503: {"model": ErrorBody, "description": "configuration problem"},
}

_QUESTION = ("interview_question",)
_GATES = ("script_approval", "storyboard_approval")


# =========================================================================== the app

ServiceOpener = Callable[[], AbstractAsyncContextManager[RunService]]


def build_app(
    open_service: ServiceOpener | None,
    labels: LabelSession | None = None,
    *,
    recordings: Mapping[str, Recording] | None = None,
    public: PublicSettings | None = None,
    pacing: Pacing = DEFAULT_PACING,
    sleep: Sleep = asyncio.sleep,
) -> FastAPI:
    """The API on the service ``open_service()`` yields (entered for the app's lifetime,
    on the server's event loop; None: no live runs, only the recordings); with
    ``labels``, also the labelling page (:func:`serve.labelling.add_label_routes`); with
    ``recordings``, the replay routes (``pacing`` and ``sleep`` set the replay's pace);
    with ``public``, the public mode (see the module docstring)."""
    if public is not None and labels is not None:
        raise ValueError("the labelling page is never served in public mode")
    if public is not None and public.operator_token is None and open_service is not None:
        raise ValueError("a public server without an operator token has no live service")
    library: Mapping[str, Recording] = recordings or {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.streams = 0
        if open_service is None:
            app.state.service = None
            yield
            return
        async with open_service() as service:
            app.state.service = service
            yield

    app = FastAPI(
        title="Showrunner studio",
        version="0.1.0",
        summary="Drive pipeline runs: interview, approvals, keyframes; live events (SSE).",
        lifespan=lifespan,
        docs_url=None,  # Swagger UI and ReDoc load from a CDN; the schema is /openapi.json
        redoc_url=None,
    )

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
        body = {"error": exc.code, "detail": exc.detail, "view": exc.view}
        return JSONResponse(body, status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's own 422, except that inputs JSON cannot carry (NaN, 1e400) are text
        return JSONResponse({"detail": _json_safe(jsonable_encoder(exc.errors()))}, 422)

    def service_of(request: Request) -> RunService:
        service = request.app.state.service
        if service is None:
            raise ApiError(404, "no_live_runs", "this server only replays recordings")
        return cast(RunService, service)

    if public is not None:
        app.add_middleware(PublicGate, settings=public)

    # ------------------------------------------------------------------ UI

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        page = "demo.html" if public is not None else "index.html"
        return FileResponse(UI_DIR / page, headers={"Cache-Control": "no-cache"})

    @app.get("/demo", include_in_schema=False)
    async def demo_page() -> FileResponse:
        return FileResponse(UI_DIR / "demo.html", headers={"Cache-Control": "no-cache"})

    @app.get("/healthz", include_in_schema=False)
    async def healthz(request: Request) -> dict[str, Any]:
        live = request.app.state.service is not None
        mode = "local" if public is None else ("public+operator" if live else "public")
        return {"status": "ok", "mode": mode, "recordings": len(library)}

    app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")
    if labels is not None:
        add_label_routes(app, labels)
    _add_recording_routes(app, library, public, pacing, sleep)

    # ------------------------------------------------------------------ runs

    @app.post("/runs", status_code=202, response_model=RunView, responses=ERRORS)
    async def start_run(body: StartRun, request: Request) -> dict[str, Any]:
        """Start a run on a request; returns its view (status ``running``)."""
        service = service_of(request)
        try:
            return await service.start(
                body.request, max_dollars=body.max_dollars, research_mode=body.research
            )
        except RunSetupError as exc:
            raise ApiError(503, "setup", str(exc)) from exc
        except SpendCapError as exc:
            raise ApiError(429, exc.code, str(exc)) from exc
        except RunActionError as exc:
            raise ApiError(409, "conflict", str(exc)) from exc

    @app.get("/runs", response_model=RunList)
    async def list_runs(
        request: Request, limit: Annotated[int, Query(ge=1, le=200)] = LIST_LIMIT
    ) -> dict[str, Any]:
        """The runs whose files are in this server's files directory, newest first."""
        service = service_of(request)
        logs = _run_logs(service.files_dir / "events")[:limit]
        runs = []
        for run_id, mtime in logs:
            view = await service.view(run_id)
            if view["status"] == "not_found":
                continue
            runs.append(
                {
                    "run_id": run_id,
                    "status": view["status"],
                    "request": view["request"],
                    "cost": view["cost"],
                    "updated_at": datetime.fromtimestamp(mtime, UTC),
                }
            )
        return {"runs": runs}

    @app.get("/runs/{run_id}", response_model=RunView, responses=ERRORS)
    async def get_run(
        run_id: RunId,
        request: Request,
        wait_s: Annotated[float, Query(ge=0, le=MAX_WAIT_S)] = 0,
    ) -> dict[str, Any]:
        """Where the run stands: status, the pending pause, progress, result, cost."""
        view = await service_of(request).view(run_id, wait_s=wait_s)
        if view["status"] == "not_found":
            raise ApiError(404, "not_found", f"no run {run_id!r}")
        return view

    @app.post("/runs/{run_id}/answer", status_code=202, response_model=RunView, responses=ERRORS)
    async def answer(run_id: RunId, body: AnswerQuestion, request: Request) -> dict[str, Any]:
        """Answer the interview question the run waits at (``pause_id`` from its view)."""
        service = service_of(request)
        return await _act(
            service,
            run_id,
            service.answer(run_id, body.pause_id, body.answer),
            pause_id=body.pause_id,
            wanted=_QUESTION,
        )

    @app.post("/runs/{run_id}/review", status_code=202, response_model=RunView, responses=ERRORS)
    async def review(run_id: RunId, body: Review, request: Request) -> dict[str, Any]:
        """Approve, or send back with notes, the script or storyboard the run waits at."""
        service = service_of(request)
        return await _act(
            service,
            run_id,
            service.review(run_id, body.pause_id, body.decision, body.notes),
            pause_id=body.pause_id,
            wanted=_GATES,
        )

    @app.post("/runs/{run_id}/continue", status_code=202, response_model=RunView, responses=ERRORS)
    async def continue_run(
        run_id: RunId, request: Request, body: ContinueRun | None = None
    ) -> dict[str, Any]:
        """Run again the step of a run that did not finish (status stopped or failed),
        optionally with a new dollar ceiling (e.g. after a budget stop)."""
        service = service_of(request)
        ceiling = body.max_dollars if body is not None else None
        return await _act(service, run_id, service.proceed(run_id, max_dollars=ceiling))

    # ------------------------------------------------------------------ events

    @app.get(
        "/runs/{run_id}/events",
        responses={200: {"content": {"text/event-stream": {}}}, **ERRORS},
        response_class=StreamingResponse,
    )
    async def events(
        run_id: RunId,
        request: Request,
        after: Annotated[int | None, Query(ge=0, description="Resume after this id.")] = None,
        last_event_id: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        """The run's typed events as server-sent events (see the module docstring)."""
        service = service_of(request)
        start = after or 0
        if last_event_id is not None and last_event_id.strip():
            if not re.fullmatch(r"[0-9]{1,18}", last_event_id.strip()):
                raise ApiError(400, "bad_last_event_id", "Last-Event-ID must be an event id")
            start = int(last_event_id.strip())
        files = await service.files(run_id)
        if files is None:
            raise ApiError(404, "not_found", f"no run {run_id!r}")
        return StreamingResponse(
            follow(service, run_id, event_file(files, run_id), start),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------ artifacts

    @app.get("/runs/{run_id}/keyframes", response_model=Keyframes, responses=ERRORS)
    async def keyframes(run_id: RunId, request: Request) -> dict[str, Any]:
        """The run's shots: gate result, attempt, scores and image digest."""
        service = service_of(request)
        try:
            return await service.keyframes(run_id)
        except RunActionError as exc:
            raise await _missing(service, run_id, "no_keyframes", exc) from exc

    @app.get(
        "/runs/{run_id}/keyframes/{shot_id}",
        responses={200: {"content": {"image/png": {}}}, **ERRORS},
        response_class=Response,
    )
    async def keyframe(
        run_id: RunId,
        shot_id: Annotated[str, PathParam(pattern=SHOT_ID)],
        request: Request,
    ) -> Response:
        """One shot's accepted keyframe image."""
        service = service_of(request)
        try:
            data, media_type, _ = await service.keyframe_image(run_id, shot_id)
        except RunActionError as exc:
            raise await _missing(service, run_id, "no_keyframe", exc) from exc
        return Response(data, media_type=media_type, headers={"Cache-Control": "max-age=3600"})

    @app.get("/runs/{run_id}/contact-sheet", include_in_schema=False)
    async def contact_sheet_redirect(run_id: RunId) -> Response:
        # the page's images are relative (img/...): it lives at .../contact-sheet/
        return Response(status_code=307, headers={"Location": f"/runs/{run_id}/contact-sheet/"})

    @app.get(
        "/runs/{run_id}/contact-sheet/",
        responses={200: {"content": {"text/html": {}}}, **ERRORS},
        response_class=FileResponse,
    )
    async def contact_sheet(run_id: RunId, request: Request) -> FileResponse:
        """The contact sheet of the run's keyframes: every candidate, the gate's choices."""
        return FileResponse(await _sheet(service_of(request), run_id) / "index.html")

    @app.get(
        "/runs/{run_id}/contact-sheet/img/{name}",
        responses={200: {"content": {"image/png": {}}}, **ERRORS},
        response_class=FileResponse,
    )
    async def contact_sheet_image(
        run_id: RunId,
        name: Annotated[str, PathParam(pattern=r"^[0-9a-f]{64}\.png$")],
        request: Request,
    ) -> FileResponse:
        """An image of the contact sheet (by digest; nothing else is served)."""
        sheet = await _sheet(service_of(request), run_id)
        path = (sheet / "img" / name).resolve()
        if not path.is_relative_to(sheet.resolve()) or not path.is_file():
            raise ApiError(404, "no_image", f"the contact sheet has no image {name}")
        return FileResponse(path, media_type="image/png")

    @app.get(
        "/runs/{run_id}/video",
        responses={200: {"content": {"video/mp4": {}}}, **ERRORS},
        response_class=FileResponse,
    )
    async def video(run_id: RunId, request: Request) -> FileResponse:
        """The run's finished video (supports range requests for seeking)."""
        service = service_of(request)
        view = await service.view(run_id)
        if view["status"] == "not_found":
            raise ApiError(404, "not_found", f"no run {run_id!r}")
        ref = finished_video(view["result"])
        files = await service.files(run_id)
        if ref is None or files is None:
            raise ApiError(404, "no_video", f"run {run_id} has no finished video yet")
        return _video_file(files, ref)

    @app.get("/spend", include_in_schema=False)
    async def spend(request: Request) -> dict[str, Any]:
        guard: SpendGuard | None = getattr(service_of(request), "guard", None)
        if guard is None:
            raise ApiError(404, "no_cap", "this server has no global spend cap")
        return guard.status()

    return app


def _add_recording_routes(
    app: FastAPI,
    library: Mapping[str, Recording],
    public: PublicSettings | None,
    pacing: Pacing,
    sleep: Sleep,
) -> None:
    """The recordings' read-only routes (see :mod:`serve.recordings`): a recording is
    found by id and its files by shot id in what was loaded; no request path reaches the
    filesystem."""
    labelled = {"X-Showrunner-Recording": "true"}
    max_streams = public.max_streams if public is not None else 1000

    def find(rec_id: str) -> Recording:
        found = library.get(rec_id)
        if found is None:
            raise ApiError(404, "not_found", f"no recording {rec_id!r}")
        return found

    @app.get("/recordings")
    async def list_recordings() -> dict[str, Any]:
        """The recorded demo runs (replays of real runs; nothing here is live)."""
        return {
            "recording": True,
            "live": False,
            "recordings": [r.summary(pacing) for r in library.values()],
        }

    @app.get("/recordings/{rec_id}", responses=ERRORS)
    async def get_recording(rec_id: RunId) -> JSONResponse:
        """One recording: what the run was asked, its interview, script, storyboard,
        keyframes with their gate scores, cost ledger summary and real timings."""
        return JSONResponse(find(rec_id).view(pacing), headers=labelled)

    @app.get(
        "/recordings/{rec_id}/events",
        responses={200: {"content": {"text/event-stream": {}}}, **ERRORS},
        response_class=StreamingResponse,
    )
    async def recording_events(
        rec_id: RunId,
        request: Request,
        after: Annotated[int | None, Query(ge=0, description="Resume after this id.")] = None,
        last_event_id: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        """The recorded event log replayed at a readable pace, in the live stream's
        shape (ids, ``Last-Event-ID`` resume, a final ``end``); each event's data has
        ``"recording": true``."""
        recording = find(rec_id)
        start = after or 0
        if last_event_id is not None and last_event_id.strip():
            if not re.fullmatch(r"[0-9]{1,18}", last_event_id.strip()):
                raise ApiError(400, "bad_last_event_id", "Last-Event-ID must be an event id")
            start = int(last_event_id.strip())
        if request.app.state.streams >= max_streams:
            raise ApiError(503, "busy", "too many replays at once; try again shortly")
        request.app.state.streams += 1

        async def stream() -> AsyncIterator[str]:
            try:
                async for message in replay(recording, start, pacing=pacing, sleep=sleep):
                    yield message
            finally:
                request.app.state.streams -= 1

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **labelled},
        )

    @app.get(
        "/recordings/{rec_id}/keyframes/{shot_id}",
        responses={200: {"content": {"image/jpeg": {}}}, **ERRORS},
        response_class=FileResponse,
    )
    async def recording_keyframe(
        rec_id: RunId, shot_id: Annotated[str, PathParam(pattern=SHOT_ID)]
    ) -> FileResponse:
        """A recorded shot's accepted keyframe."""
        path = find(rec_id).keyframes.get(shot_id)
        if path is None:
            raise ApiError(404, "no_keyframe", f"recording {rec_id} has no keyframe {shot_id}")
        return FileResponse(
            path,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400", **labelled},
        )

    @app.get(
        "/recordings/{rec_id}/video",
        responses={200: {"content": {"video/mp4": {}}}, **ERRORS},
        response_class=FileResponse,
    )
    async def recording_video(rec_id: RunId) -> FileResponse:
        """The recorded run's finished video (range requests for seeking)."""
        path = find(rec_id).video
        if path is None:
            raise ApiError(404, "no_video", f"recording {rec_id} has no video")
        return FileResponse(
            path,
            media_type="video/mp4",
            headers={"Cache-Control": "public, max-age=86400", **labelled},
        )


# =========================================================================== helpers


async def _act(
    service: RunService,
    run_id: str,
    action: Any,
    *,
    pause_id: str | None = None,
    wanted: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Run an action; a refusal becomes the error its cause calls for (read from the
    run's view right after), a run another process holds a 409 ``busy``."""
    try:
        view = await action
    except RunSetupError as exc:
        raise ApiError(503, "setup", str(exc)) from exc
    except SpendCapError as exc:
        raise ApiError(429, exc.code, str(exc)) from exc
    except RunActionError as exc:
        raise await _refused(service, run_id, str(exc), pause_id, wanted) from exc
    if view["status"] == "busy":
        raise ApiError(409, "busy", view["busy"] or "another process holds the run", view)
    return view


async def _refused(
    service: RunService,
    run_id: str,
    detail: str,
    pause_id: str | None,
    wanted: tuple[str, ...],
) -> ApiError:
    view = await service.view(run_id)
    status = view["status"]
    if status == "not_found":
        return ApiError(404, "not_found", f"no run {run_id!r}")
    if status in ("running", "busy"):
        return ApiError(409, status, detail, view)
    pause = view["pause"]
    if wanted and (pause is None or pause["type"] not in wanted):
        return ApiError(409, "no_pause", detail, view)
    if pause_id is not None and pause is not None and pause["pause_id"] != pause_id:
        return ApiError(409, "stale_pause", detail, view)
    return ApiError(409, "conflict", detail, view)


async def _missing(service: RunService, run_id: str, code: str, exc: Exception) -> ApiError:
    if (await service.files(run_id)) is None:
        return ApiError(404, "not_found", f"no run {run_id!r}")
    return ApiError(404, code, str(exc))


async def _sheet(service: RunService, run_id: str) -> Path:
    try:
        return await service.contact_sheet(run_id)
    except RunActionError as exc:
        raise await _missing(service, run_id, "no_keyframes", exc) from exc


def _video_file(files: Path, ref: str) -> FileResponse:
    """The finished video: an artifact digest of the run's store, or a file inside the
    run's files directory; nothing else is served."""
    if re.fullmatch(DIGEST, ref):
        store = FilesystemArtifactStore(files / "artifacts")
        path = store.path(ref).resolve()
        if not path.is_relative_to(store.root.resolve()):
            raise ApiError(404, "no_video", "the run's video is outside its files")
        media_type = "video/mp4"
        manifest = path.with_name(ref + ".json")
        if manifest.is_file():
            media_type = json.loads(manifest.read_text()).get("media_type") or media_type
    else:
        path = (files / ref).resolve()
        if not path.is_relative_to(files.resolve()):
            raise ApiError(404, "no_video", "the run's video is outside its files")
        media_type = "video/mp4"
    if not path.is_file():
        raise ApiError(404, "no_video", f"the run's video file is missing ({path.name})")
    return FileResponse(path, media_type=media_type)


def _json_safe(value: Any) -> Any:
    """``value`` with the floats JSON cannot carry (NaN, infinities) as text."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in cast(dict[str, Any], value).items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in cast(list[Any], value)]
    return value


def _run_logs(directory: Path) -> list[tuple[str, float]]:
    """(run id, last change) of the event logs in ``directory``, newest first."""
    if not directory.is_dir():
        return []
    found = []
    for path in directory.glob("run-*.jsonl"):
        if re.fullmatch(RUN_ID, path.stem):
            try:
                found.append((path.stem, path.stat().st_mtime))
            except OSError:
                continue
    return sorted(found, key=lambda item: -item[1])


class _LogReader:
    """Reads the complete lines appended to a file since the last read."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.partial = b""

    def read(self) -> list[bytes]:
        try:
            with self.path.open("rb") as fh:
                fh.seek(self.offset)
                data = fh.read()
        except FileNotFoundError:
            return []
        self.offset += len(data)
        data = self.partial + data
        *lines, self.partial = data.split(b"\n")
        return [line for line in lines if line.strip()]


def _message(number: int, line: bytes) -> str | None:
    """One SSE message for the event in ``line`` (None: not a JSON event)."""
    try:
        event = json.loads(line)
        kind = str(event["type"])
    except (ValueError, KeyError, TypeError):
        return None
    if not re.fullmatch(r"[a-z_]+", kind):
        return None
    return f"id: {number}\nevent: {kind}\ndata: {line.decode()}\n\n"


async def follow(service: RunService, run_id: str, path: Path, after: int) -> AsyncIterator[str]:
    """The SSE stream of the run's event log ``path``: events after number ``after``,
    then live ones until the run settles (see the module docstring)."""
    yield f"retry: {RETRY_MS}\n\n"
    reader = _LogReader(path)
    number = 0
    loop = asyncio.get_running_loop()
    quiet_since = loop.time()
    while True:
        pulse = service.changed(run_id)  # before reading: a later event sets it
        active = service.running(run_id)
        for line in reader.read():
            number += 1
            if number > after and (message := _message(number, line)) is not None:
                quiet_since = loop.time()
                yield message
        if not active:
            status = (await service.view(run_id))["status"]
            if status not in ("running", "busy"):
                # settled: what another process wrote before letting go is in the log now
                for line in reader.read():
                    number += 1
                    if number > after and (message := _message(number, line)) is not None:
                        yield message
                end = {"status": status, "last_event_id": max(number, after)}
                yield f"event: end\ndata: {json.dumps(end)}\n\n"
                return
        try:
            await asyncio.wait_for(pulse.wait(), PING_S if active else POLL_S)
        except TimeoutError:
            if loop.time() - quiet_since >= PING_S:
                quiet_since = loop.time()
                yield ": ping\n\n"


# =========================================================================== serving


def is_local(host: str) -> bool:
    """Whether ``host`` is a loopback address (or ``localhost``)."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _label_session() -> LabelSession | None:
    """The labelling page's session (labeller ``author``) when the label set is in the
    repository, else None (the page is then not served)."""
    from evals.labelset import MANIFEST_PATH

    if not MANIFEST_PATH.is_file():
        return None
    try:
        return LabelSession.default()
    except (OSError, ValueError) as exc:
        _stderr(f"labelling page off: {exc}")
        return None


def _stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def provider_ready(provider: str, env: Mapping[str, str]) -> str | None:
    """Why live runs on ``provider`` cannot spend anything yet (None: they can): a hosted
    provider needs its API key in the environment; offline and local ones need none."""
    from kit.llm.factory import PROVIDERS
    from serve.offline import OFFLINE_PROVIDER

    if provider == OFFLINE_PROVIDER:
        return None
    spec = PROVIDERS.get(provider)
    if spec is None:
        return f"unknown provider {provider!r}"
    if spec.local or not spec.api_key_env or spec.api_key(env):
        return None
    return f"no API key for {provider} (set {' or '.join(spec.api_key_env)})"


async def serve(
    *,
    provider: str,
    model: str | None,
    base_url: str | None,
    max_dollars: Decimal | None,
    files_dir: Path | None,
    host: str,
    port: int,
    recordings_dir: Path | None = None,
    public: bool = False,
    caps: SpendCaps | None = None,
) -> None:
    """Serve until the process is stopped (Ctrl-C). The service (and its database) is
    opened first, so a configuration problem raises :class:`RunSetupError` before the
    server starts; progress lines go to stderr. ``recordings_dir``: the recorded demo
    runs (default: the committed ones, when present). ``public``: the public mode (see
    the module docstring): live runs only with an operator token in the environment and
    the provider's key, under ``caps``."""
    import os

    import uvicorn

    from serve.cli import _Shown
    from serve.public import TokenError, operator_token_from_env
    from serve.recordings import DEFAULT_RECORDINGS_DIR, RecordingError, load_library

    try:
        library = load_library(recordings_dir or DEFAULT_RECORDINGS_DIR)
    except (RecordingError, OSError) as exc:
        raise RunSetupError(f"cannot load the recordings: {exc}") from exc
    settings: PublicSettings | None = None
    live = True
    if public:
        try:
            token = operator_token_from_env()
        except TokenError as exc:
            raise RunSetupError(str(exc)) from exc
        why = "no operator token" if token is None else provider_ready(provider, os.environ)
        if why is not None:
            token, live = None, False
            _stderr(f"live runs off ({why}): serving the recordings only")
        settings = PublicSettings(operator_token=token)
    async with AsyncExitStack() as stack:
        opener: ServiceOpener | None = None
        if live:
            files = (files_dir or RUNS_DIR).resolve()
            guard = None
            if public:
                guard = SpendGuard(files / "ledger", caps or DEFAULT_CAPS)
            opened = RunService.open(
                provider=provider,
                model=model,
                base_url=base_url,
                max_dollars=max_dollars,
                files_dir=files_dir,
                progress=lambda echo: _Shown(echo).update,  # the CLI's progress lines
                log=_stderr,
                guard=guard,
            )
            try:
                service = await stack.enter_async_context(opened)
            except RunSetupError as exc:
                if not public:
                    raise
                # the public demo stays up: recordings only until the database is back
                _stderr(f"live runs off ({exc}): serving the recordings only")
                live = False
                settings = PublicSettings(operator_token=None)
            else:
                opener = lambda: nullcontext(service)  # noqa: E731
        app = build_app(
            opener,
            labels=None if public else _label_session(),
            recordings=library,
            public=settings,
        )
        shown = f"[{host}]" if ":" in host else host
        if settings is None:
            mode = "no authentication"
        elif live:
            spend = caps or DEFAULT_CAPS
            mode = (
                f"public: recordings, live runs with the operator token under a cap of "
                f"${spend.day_dollars}/day, ${spend.total_dollars} in total"
            )
        else:
            mode = "public: recordings only"
        _stderr(f"showrunner studio on http://{shown}:{port}/  ({mode})")
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level="warning",
            access_log=False,
            server_header=False,
            limit_concurrency=200 if public else None,
            timeout_graceful_shutdown=2,
        )
        await uvicorn.Server(config).serve()
