"""The studio as an MCP server: a client (a desktop app, an agent) drives pipeline runs.

``showrunner mcp --provider P`` serves these tools over stdio (default) or streamable
HTTP on ``127.0.0.1`` (``--transport http --port N``), built on the official ``mcp``
Python SDK (v2, ``MCPServer``; protocol revision 2026-07-28, older clients through the
``initialize`` handshake). The runs are the same as ``showrunner run``'s: the same
Postgres checkpoints, lease, ledger and files (:mod:`serve.runs` is the shared code), so
a run started here can be resumed in a terminal and the other way round.

Tools (narrow, typed arguments; there is no free-form "execute" tool):

=====================  ========================================================  ==========
tool                   what it does                                              effect
=====================  ========================================================  ==========
``start_run``          start a run on a request (and an optional dollar cap)     starts
``get_run``            where a run stands: status, the pending question or the   read
                       script / storyboard to review, progress, result, cost;
                       ``wait_s`` (≤ 30) waits for a running step to settle
``answer_question``    answer the interview question the run waits at (by its    resumes
                       ``pause_id``)
``review``             ``approve`` / ``revise`` (+ notes) at the script or       resumes
                       storyboard gate (by its ``pause_id``)
``continue_run``       re-run a step that did not finish (a killed process)      resumes
``run_keyframes_pass`` a further keyframes pass of a finished run (replays the   runs
                       first; with unchanged inputs every image is a cache hit)
``list_keyframes``     a finished run's shots: gate result, scores, image digest read
``get_keyframe``       one shot's accepted keyframe as an image                  read
=====================  ========================================================  ==========

How a client waits: every tool that runs the pipeline returns at once with the run's
view (``status: running``); the stage runs in a background task of the server. The
client then calls ``get_run`` (with ``wait_s`` up to 30 seconds, so each call stays
well under a client's request timeout) until the status is ``waiting_for_answer``,
``waiting_for_review``, ``finished``, ``stopped``, ``failed`` or ``busy``. One process
holds a run at a time (the run's lease): a run another process holds is reported as
``busy`` and left alone; a second action on a run that is running here is refused.
"""

from __future__ import annotations

import sys
from collections.abc import Awaitable
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from serve.cli import _Shown
from serve.runs import MAX_WAIT_S, RunActionError, RunService, RunSetupError

__all__ = ["INSTRUCTIONS", "build_server", "serve"]

INSTRUCTIONS = """\
Showrunner makes short videos (5 to 60 seconds): an interview until a creative brief
is complete, then research, plot, a script (you approve it or ask for a revision), a
storyboard (the same), keyframe images for every shot, and the finished video
(narration, music, clips, subtitles).

1. start_run(request) returns a run_id with status "running".
2. Call get_run(run_id, wait_s=25) until the status changes:
   - "waiting_for_answer": pause.question is the interview's question;
     answer_question(run_id, pause.pause_id, answer).
   - "waiting_for_review": pause.type is script_approval or storyboard_approval;
     review(run_id, pause.pause_id, "approve") or (..., "revise", notes=...).
   An answer or decision names the pause it answers (pause_id): one for a pause the run
   has left is refused, never applied to the next one.
   - "finished": result.video is the finished short (path, manifest, duration_s);
     list_keyframes, then get_keyframe(run_id, shot_id) for an image.
   - "stopped" / "failed": continue_run retries the step; "busy": another process
     holds the run.
Every action returns at once; the work happens in the background.
"""

RunId = Annotated[
    str,
    Field(pattern=r"^run-[0-9a-f]{16}$", description="The run id start_run returned."),
]
PauseId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=200,
        description="pause.pause_id from get_run: the pause this call answers.",
    ),
]
ShotId = Annotated[
    str,
    Field(pattern=r"^sc[0-9]{2}-sh[0-9]{2}$", description="A shot id, e.g. sc01-sh02."),
]

READ = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
ACT = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)


def build_server(service: RunService) -> MCPServer:
    """The MCP server whose tools drive ``service``'s runs."""
    server = MCPServer(
        "showrunner",
        title="Showrunner studio",
        instructions=INSTRUCTIONS,
        version="0.1.0",
    )

    @server.tool(annotations=ACT)
    async def start_run(
        request: Annotated[
            str,
            Field(min_length=1, max_length=2000, description="What the video should be."),
        ],
        max_dollars: Annotated[
            float | None,
            Field(ge=0, le=20, description="The run's dollar ceiling (default: the server's)."),
        ] = None,
    ) -> dict[str, Any]:
        """Start a pipeline run on a request; returns its view (status "running")."""
        ceiling = Decimal(str(max_dollars)) if max_dollars is not None else None
        return await _call(service.start(request, max_dollars=ceiling))

    @server.tool(annotations=READ)
    async def get_run(
        run_id: RunId,
        wait_s: Annotated[
            float,
            Field(
                ge=0,
                le=MAX_WAIT_S,
                description="Wait up to this many seconds for a running step to settle.",
            ),
        ] = 0,
    ) -> dict[str, Any]:
        """Where a run stands: status, pending question or review, progress, result, cost."""
        return await _call(service.view(run_id, wait_s=wait_s))

    @server.tool(annotations=ACT)
    async def answer_question(
        run_id: RunId,
        pause_id: PauseId,
        answer: Annotated[
            str, Field(min_length=1, max_length=2000, description="The answer, in words.")
        ],
    ) -> dict[str, Any]:
        """Answer the interview question the run waits at (pause_id from get_run)."""
        return await _call(service.answer(run_id, pause_id, answer))

    @server.tool(annotations=ACT)
    async def review(
        run_id: RunId,
        pause_id: PauseId,
        decision: Literal["approve", "revise"],
        notes: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=2000,
                description="Required for revise: what should change.",
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Approve the script or storyboard the run waits at (pause_id from get_run), or
        send it back with notes."""
        return await _call(service.review(run_id, pause_id, decision, notes))

    @server.tool(annotations=ACT)
    async def continue_run(run_id: RunId) -> dict[str, Any]:
        """Run again the step of a run that did not finish (status stopped or failed)."""
        return await _call(service.proceed(run_id))

    @server.tool(annotations=ACT)
    async def run_keyframes_pass(run_id: RunId) -> dict[str, Any]:
        """A further keyframes pass over a finished run (unchanged inputs: all cache hits)."""
        return await _call(service.keyframes_pass(run_id))

    @server.tool(annotations=READ)
    async def list_keyframes(run_id: RunId) -> dict[str, Any]:
        """A finished run's shots: gate result, attempt, scores and image digest."""
        return await _call(service.keyframes(run_id))

    @server.tool(annotations=READ, structured_output=False)
    async def get_keyframe(run_id: RunId, shot_id: ShotId) -> list[Any]:
        """One shot's accepted keyframe, as an image, with its prompt and scores."""
        data, media_type, shot = await _call(service.keyframe_image(run_id, shot_id))
        caption = (
            f"{shot['id']} ({shot['status']}, attempt {shot['attempt']}): {shot['prompt']}; "
            f"alignment {shot['alignment']}, aesthetic {shot['aesthetic']}"
        )
        return [Image(data=data, format=media_type.removeprefix("image/")), caption]

    return server


async def _call[T](action: Awaitable[T]) -> T:
    """Await a service call; its expected failures become tool errors for the client."""
    try:
        return await action
    except (RunActionError, RunSetupError) as exc:
        raise ToolError(str(exc)) from exc


def _stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


async def serve(
    *,
    provider: str,
    model: str | None,
    base_url: str | None,
    max_dollars: Decimal | None,
    files_dir: Path | None,
    transport: Literal["stdio", "http"],
    port: int,
) -> None:
    """Serve until the client disconnects (stdio) or the process is stopped (HTTP).
    Progress goes to stderr (stdout is the stdio transport's)."""
    async with RunService.open(
        provider=provider,
        model=model,
        base_url=base_url,
        max_dollars=max_dollars,
        files_dir=files_dir,
        progress=lambda echo: _Shown(echo).update,  # the CLI's progress lines
        log=_stderr,
    ) as service:
        server = build_server(service)
        if transport == "stdio":
            await server.run_stdio_async()
        else:
            _stderr(f"showrunner MCP server on http://127.0.0.1:{port}/mcp")
            await server.run_streamable_http_async(host="127.0.0.1", port=port)
