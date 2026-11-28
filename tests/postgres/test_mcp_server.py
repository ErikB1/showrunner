"""The MCP server end to end (the check "an MCP client can drive the pipeline").

``showrunner mcp --provider offline`` runs as a real subprocess on the Postgres
checkpointer; a client connects over stdio and drives one run from the request through
the interview (8 questions), the script gate (a revision, then approval), the
storyboard gate, the keyframes, a second keyframes pass ($0, all cache hits), and
fetches a keyframe as an image. Twice:

* with the official SDK's ``Client`` (the way a desktop app connects), which also checks
  that a run another process holds is reported ``busy`` and left alone, and that wrong
  actions are tool errors;
* with the kit's own client: the server mounted as a toolset (``kit.tools.mcp``) of a
  ``ScriptedModel`` agent that decides each call from the last result: an agent driving
  the pipeline through MCP, with ``start_run`` under the mount's approval policy.
"""

from __future__ import annotations

import base64
import json
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from mcp import Client, StdioServerParameters
from mcp_types import CallToolResult, ImageContent, TextContent
from psycopg import sql

from kit.agents import Agent
from kit.llm.types import ImageBlock, Request, TextBlock, ToolResultBlock
from kit.runtime import Budget, postgres_checkpointer
from kit.testing import ScriptedModel, reply, tool_call
from kit.tools import SideEffect, ToolExecution, ToolExecutor, ToolOutcome, ToolPolicy
from kit.tools.mcp import MCPMount, StdioServer
from serve.runs import JOB_SCHEMA_ENV
from studio.graph import hold_run
from studio.media.ffmpeg import has_ffmpeg
from tests.postgres.support import DATABASE_URL, requires_postgres

pytestmark = [
    requires_postgres,
    pytest.mark.skipif(not has_ffmpeg(), reason="the pipeline's clips and video need ffmpeg"),
    pytest.mark.timeout(300),
]

SHOWRUNNER = Path(sys.executable).with_name("showrunner")
REQUEST = "A short film about a fox in winter."
ANSWERS = {
    "audience": "kids aged 6-9",
    "tone": "playful",
    "style_references": "Studio Ghibli, paper cut-out",
    "duration_s": "30 seconds",
    "aspect_ratio": "16:9",
    "characters": "Pip: a small red fox with a blue scarf",
    "must_have": "a snowy forest",
    "must_avoid": "none",
}
NOTES = "make the ending happier"
SHOTS = 6
"""The offline storyboard of a 30-second brief: three scenes, two shots each."""
IMAGES = 3 + 2 * SHOTS + 2 * 3
"""References, two candidates per shot, two more per revised shot (one per scene)."""
SETTLED = {"waiting_for_answer", "waiting_for_review", "finished", "stopped", "failed", "busy"}


@pytest.fixture
def job_schema() -> Iterator[str]:
    schema = f"media_test_{uuid.uuid4().hex[:12]}"
    yield schema
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def server_env(schema: str) -> dict[str, str]:
    return {"SHOWRUNNER_DATABASE_URL": DATABASE_URL, JOB_SCHEMA_ENV: schema}


def server_args(tmp: Path) -> list[str]:
    return ["mcp", "--provider", "offline", "--files", str(tmp / "runs")]


def next_call(view: dict[str, Any], reviews: list[str]) -> tuple[str, dict[str, Any]] | None:
    """The client's next tool call for a run's view (None: the run is finished)."""
    run_id, status = view["run_id"], view["status"]
    assert status not in {"failed", "stopped", "busy", "not_found"}, view
    if status == "running":
        return "get_run", {"run_id": run_id, "wait_s": 25}
    if status == "waiting_for_answer":
        pause = view["pause"]
        args = {"run_id": run_id, "pause_id": pause["pause_id"], "answer": ANSWERS[pause["field"]]}
        return "answer_question", args
    if status == "waiting_for_review":
        pause = view["pause"]
        gate, at = pause["type"], {"run_id": run_id, "pause_id": pause["pause_id"]}
        if gate == "script_approval" and "script_approval" not in reviews:
            reviews.append(gate)
            return "review", {**at, "decision": "revise", "notes": NOTES}
        reviews.append(gate)
        return "review", {**at, "decision": "approve"}
    assert status == "finished", view
    return None


def exists(path: str | Path) -> bool:
    return Path(path).exists()


def view_of(result: CallToolResult) -> dict[str, Any]:
    assert not result.is_error, result.content
    assert isinstance(result.structured_content, dict)
    return result.structured_content


def check_finished(view: dict[str, Any], reviews: list[str]) -> None:
    assert reviews == ["script_approval", "script_approval", "storyboard_approval"]
    result = view["result"]
    assert result["interview_complete"]
    assert result["brief"]["duration_s"] == 30
    assert result["shots"] == SHOTS
    assert result["keyframes"]["passed"] == SHOTS
    video = result["video"]  # the finished short
    assert exists(video["path"])
    assert exists(video["manifest"])
    assert abs(video["duration_s"] - 30) < 0.1
    assert video["pass"] == 1
    assert view["cost"]["calls"] > IMAGES
    assert view["cost"]["complete"]


# --------------------------------------------------------------------------- SDK client


async def test_the_official_client_drives_a_run_to_a_keyframe(
    tmp_path: Path, job_schema: str
) -> None:
    params = StdioServerParameters(
        command=str(SHOWRUNNER),
        args=server_args(tmp_path),
        env=server_env(job_schema),
        cwd=tmp_path,
    )
    async with Client(params, read_timeout_seconds=60) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == {
            "start_run",
            "get_run",
            "answer_question",
            "review",
            "continue_run",
            "run_keyframes_pass",
            "list_keyframes",
            "get_keyframe",
        }
        assert tools["review"].input_schema["properties"]["decision"]["enum"] == [
            "approve",
            "revise",
        ]

        view = view_of(await client.call_tool("start_run", {"request": REQUEST}))
        run_id = view["run_id"]
        assert view["status"] in {"running", "waiting_for_answer"}

        # a wrong action is a tool error, not a crash
        bad = await client.call_tool(
            "review", {"run_id": run_id, "pause_id": "x", "decision": "approve"}
        )
        assert bad.is_error
        assert "does not wait for a review" in str(bad.content) or "is running" in str(bad.content)
        malformed = await client.call_tool("get_run", {"run_id": "not-a-run"})
        assert malformed.is_error

        view = view_of(await client.call_tool("get_run", {"run_id": run_id, "wait_s": 25}))
        assert view["status"] == "waiting_for_answer", view
        assert view["pause"]["number"] == 1

        # another process holds the run: reported busy, nothing done
        async with postgres_checkpointer() as saver, hold_run(saver, run_id):
            busy = view_of(await client.call_tool("get_run", {"run_id": run_id}))
            assert busy["status"] == "busy"
            refused = view_of(
                await client.call_tool(
                    "answer_question",
                    {
                        "run_id": run_id,
                        "pause_id": view["pause"]["pause_id"],
                        "answer": ANSWERS["audience"],
                    },
                )
            )
            assert refused["status"] == "busy", refused
        view = view_of(await client.call_tool("get_run", {"run_id": run_id, "wait_s": 5}))
        assert view["status"] == "waiting_for_answer"
        assert view["pause"]["number"] == 1  # the refused answer was not applied

        reviews: list[str] = []
        calls = 0
        sent: list[tuple[str, dict[str, Any]]] = []  # answers and decisions, in order
        stale_checked: set[str] = set()
        while (step := next_call(view, reviews)) is not None:
            calls += 1
            assert calls < 100, view
            if step[0] == "review" and step[1]["decision"] == "revise":
                no_notes = {**step[1], "notes": None}
                refused = await client.call_tool("review", no_notes)
                assert refused.is_error
                assert "needs notes" in str(refused.content)
            if step[0] != "get_run" and sent:
                # a repeated or late call for the pause before this one is refused (the
                # second question; the storyboard gate after the script's approval)
                previous = sent[-1]
                gate = view["pause"]["type"]
                if (
                    previous[0] == step[0]
                    and gate not in stale_checked
                    and (gate == "storyboard_approval" or view["pause"].get("number") == 2)
                ):
                    stale_checked.add(gate)
                    stale = await client.call_tool(*previous)
                    assert stale.is_error, (previous, view["pause"])
                    assert "the run moved on" in str(stale.content)
                    again = view_of(await client.call_tool("get_run", {"run_id": run_id}))
                    assert again["pause"]["pause_id"] == view["pause"]["pause_id"]
            if step[0] != "get_run":
                sent.append(step)
            view = view_of(await client.call_tool(*step))
        assert stale_checked == {"interview_question", "storyboard_approval"}
        check_finished(view, reviews)

        listing = view_of(await client.call_tool("list_keyframes", {"run_id": run_id}))
        assert [s["status"] for s in listing["shots"]] == ["passed"] * SHOTS
        shot = listing["shots"][1]
        image = await client.call_tool("get_keyframe", {"run_id": run_id, "shot_id": shot["id"]})
        assert not image.is_error
        png = next(c for c in image.content if isinstance(c, ImageContent))
        assert png.mime_type == "image/png"
        data = base64.b64decode(png.data)
        assert data.startswith(b"\x89PNG")
        artifact = tmp_path / "runs" / "artifacts"
        assert any(artifact.rglob(f"*{shot['digest'].removeprefix('sha256:')}*"))
        caption = next(c for c in image.content if isinstance(c, TextContent))
        assert caption.text.startswith(shot["id"])

        # a second keyframes pass: every image from the job table, $0
        view = view_of(await client.call_tool("run_keyframes_pass", {"run_id": run_id}))
        while view["status"] == "running":
            view = view_of(await client.call_tool("get_run", {"run_id": run_id, "wait_s": 25}))
        summary = view["keyframes_pass"]
        assert view["status"] == "finished", view
        assert summary["pass"] == 2
        assert summary["generated"] == 0
        assert summary["cache_hits"] == IMAGES
        assert summary["dollars"] == "0"
        assert exists(summary["contact_sheet"])
        assert summary["media_dollars"] == "0"  # narration, music, clips, video: cache hits
        assert summary["video"]["pass"] == 2
        assert exists(summary["video"]["path"])


# --------------------------------------------------------------------------- kit client


class Driver:
    """The scripted model's policy: read the last tool result, choose the next call."""

    def __init__(self) -> None:
        self.reviews: list[str] = []
        self.run_id: str | None = None
        self.shot: str | None = None
        self.image: ImageBlock | None = None

    def __call__(self, request: Request) -> Any:
        last = request.messages[-1]
        results = [b for b in last.content if isinstance(b, ToolResultBlock)]
        if not results:
            return reply(tool_calls=[tool_call("studio__start_run", {"request": REQUEST})])
        result = results[-1]
        assert not result.is_error, result
        if result.name == "studio__get_keyframe":
            self.image = next(b for b in result.content if isinstance(b, ImageBlock))
            return reply(f"Keyframe {self.shot} fetched.")
        text = next(b.text for b in result.content if isinstance(b, TextBlock))
        data = json.loads(text)
        if result.name == "studio__list_keyframes":
            self.shot = data["shots"][0]["id"]
            args = {"run_id": self.run_id, "shot_id": self.shot}
            return reply(tool_calls=[tool_call("studio__get_keyframe", args)])
        self.run_id = data["run_id"]
        step = next_call(data, self.reviews)
        if step is None:
            self.finished = data
            args = {"run_id": self.run_id}
            return reply(tool_calls=[tool_call("studio__list_keyframes", args)])
        name, args = step
        return reply(tool_calls=[tool_call(f"studio__{name}", args)])


async def test_a_kit_agent_drives_a_run_through_the_mounted_server(
    tmp_path: Path, job_schema: str
) -> None:
    server = StdioServer(
        str(SHOWRUNNER), server_args(tmp_path), env=server_env(job_schema), cwd=tmp_path
    )
    read = ToolPolicy(side_effect=SideEffect.READ)
    act = ToolPolicy(side_effect=SideEffect.WRITE)
    policies = {
        "get_run": ToolPolicy(side_effect=SideEffect.READ, repeatable=True),
        "list_keyframes": read,
        "get_keyframe": read,
        "answer_question": act,
        "review": act,
    }
    async with MCPMount(server, prefix="studio", policies=policies, timeout_s=90) as mount:
        assert mount.toolset["studio__start_run"].policy.requires_approval  # the default
        records: list[ToolExecution] = []
        driver = Driver()
        agent = Agent(
            name="studio-driver",
            model=ScriptedModel([driver] * 200),
            executor=ToolExecutor(mount.toolset, observer=records.append, default_timeout_s=90),
            budget=Budget(max_turns=200),
        )
        app = agent.compile()
        paused = await app.run("Make a short video about a fox in winter.")
        assert [r.tool for r in paused.approval_requests] == ["studio__start_run"]
        result = await app.resume(paused.thread_id, paused.approve_all())
        assert result.completed, (result.stop, records[-3:])
        assert result.text == f"Keyframe {driver.shot} fetched."
        assert driver.image is not None
        assert driver.image.bytes().startswith(b"\x89PNG")
        check_finished(driver.finished, driver.reviews)
        assert all(r.outcome is ToolOutcome.OK for r in records)
        answers = [r for r in records if r.tool == "studio__answer_question"]
        assert len(answers) == len(ANSWERS)
        # structured views went to the application as items, not to the model
        start = next(r for r in records if r.tool == "studio__start_run")
        assert start.items[0]["structured"]["run_id"] == driver.run_id
    assert exists(tmp_path / "runs" / "ledger")
