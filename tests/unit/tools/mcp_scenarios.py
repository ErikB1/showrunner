"""Scenarios of the MCP client tests, shared by the stdio tests (``test_mcp_client.py``)
and the HTTP tests (``tests/postgres/test_mcp_client_http.py``, where the socket guard
allows localhost). Each takes the server to mount (a fresh server process per call)."""

from __future__ import annotations

import sys
from typing import Any

import pytest

from kit.agents import Agent
from kit.llm.types import ImageBlock, TextBlock, ToolResultBlock
from kit.testing import ScriptedModel, reply, tool_call
from kit.tools import (
    SideEffect,
    ToolDefinitionError,
    ToolExecution,
    ToolExecutor,
    ToolOutcome,
    ToolPolicy,
    Toolset,
    tool,
)
from kit.tools.mcp import CONSERVATIVE_POLICY, HttpServer, MCPMount, StdioServer
from tests.unit.tools.mcp_test_server import INJECTION, PIXEL_PNG

REPO = __import__("pathlib").Path(__file__).resolve().parents[3]

Server = StdioServer | HttpServer


def stdio_server() -> StdioServer:
    return StdioServer(
        sys.executable, ["-m", "tests.unit.tools.mcp_test_server", "stdio"], cwd=str(REPO)
    )


@tool
async def search(query: str) -> str:
    """The local search tool."""
    return f"local result for {query}"


class Harness:
    """An agent on a ScriptedModel over ``local + mount`` tools, recording every call."""

    def __init__(self, mount: MCPMount, script: list[Any]) -> None:
        self.records: list[ToolExecution] = []
        self.model = ScriptedModel(script)
        tools = Toolset.union(Toolset([search]), mount.toolset)
        self.executor = ToolExecutor(tools, observer=self.records.append)
        self.app = Agent(name="mcp-test", model=self.model, executor=self.executor).compile()

    def outcome(self, name: str) -> list[ToolOutcome]:
        return [r.outcome for r in self.records if r.tool == name]

    def result(self, name: str) -> ToolResultBlock:
        return next(r.result for r in self.records if r.tool == name)


def text_of(result: ToolResultBlock) -> str:
    return "\n".join(b.text for b in result.content if isinstance(b, TextBlock))


def mount(server: Server, **kw: Any) -> MCPMount:
    kw.setdefault(
        "read_only", {"add", "search", "pixel", "inject", "slow", "html_image", "free_map", "gif"}
    )
    return MCPMount(server, prefix="ext", **kw)


async def lists_and_calls(server: Server) -> None:
    """The listed tools become namespaced kit tools with the server's schemas; read-only
    tools run without approval; local and remote ``search`` both exist."""
    async with mount(server) as m:
        names = set(m.toolset.names)
        assert {"ext__add", "ext__echo", "ext__search", "ext__bad_name", "ext__die"} <= names
        assert m.remote_names["ext__bad_name"] == "bad.name"
        assert m.protocol_version is not None
        add = m.toolset["ext__add"]
        assert add.spec.parameters == {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        }  # the server's schema, titles dropped (nothing closed that the server left open)
        assert add.policy.side_effect is SideEffect.READ
        assert not add.policy.requires_approval
        echo = m.toolset["ext__echo"]
        assert echo.policy.side_effect is CONSERVATIVE_POLICY.side_effect
        assert echo.policy.requires_approval
        assert echo.description.startswith("[MCP server ext]")
        h = Harness(
            m,
            [
                reply(
                    tool_calls=[
                        tool_call("ext__add", {"a": 2, "b": 3}),
                        tool_call("search", {"query": "fox"}),
                        tool_call("ext__search", {"query": "fox"}),
                        tool_call("ext__pixel", {}),
                    ]
                ),
                reply("done"),
            ],
        )
        result = await h.app.run("go")
        assert result.completed
        assert text_of(h.result("ext__add")) == "5"
        assert text_of(h.result("search")) == "local result for fox"
        assert text_of(h.result("ext__search")) == "remote result for fox"
        image = h.result("ext__pixel").content[0]
        assert isinstance(image, ImageBlock)
        assert image.bytes() == PIXEL_PNG
        add_record = next(r for r in h.records if r.tool == "ext__add")
        assert add_record.items == (
            {"mcp_server": "ext", "tool": "add", "structured": {"result": "5"}},
        )


async def approval_pause_and_resume(server: Server) -> None:
    """A tool under the default policy pauses the run for approval; nothing is sent to
    the server until it is approved; a denial is returned to the model."""
    async with mount(server) as m:
        h = Harness(
            m,
            [
                reply(tool_calls=[tool_call("ext__echo", {"text": "hello"})]),
                reply(tool_calls=[tool_call("ext__echo", {"text": "again"})]),
                reply("done"),
            ],
        )
        paused = await h.app.run("go")
        assert paused.interrupted
        [request] = paused.approval_requests
        assert request.tool == "ext__echo"
        assert request.arguments == {"text": "hello"}
        assert h.records == []  # not run yet
        second = await h.app.resume(paused.thread_id, paused.approve_all())
        assert h.outcome("ext__echo") == [ToolOutcome.OK]
        assert text_of(h.result("ext__echo")) == "hello"
        assert second.interrupted
        done = await h.app.resume(second.thread_id, second.deny_all("not now"))
        assert done.completed
        assert h.outcome("ext__echo") == [ToolOutcome.OK, ToolOutcome.DENIED]


async def invalid_arguments(server: Server) -> None:
    """Arguments that do not match the server's schema are rejected before the call."""
    async with mount(server) as m:
        h = Harness(
            m,
            [
                reply(tool_calls=[tool_call("ext__add", {"a": "two"})]),
                reply("done"),
            ],
        )
        assert (await h.app.run("go")).completed
        assert h.outcome("ext__add") == [ToolOutcome.INVALID_ARGUMENTS]
        text = text_of(h.result("ext__add"))
        assert "a: 'two' is not of type 'integer'" in text
        assert "b: required argument is missing" in text


async def tool_error(server: Server) -> None:
    """A tool that fails on the server is a tool error for the model; the run goes on."""
    async with mount(server, read_only={"fail"}) as m:
        h = Harness(
            m,
            [reply(tool_calls=[tool_call("ext__fail", {"reason": "no snow"})]), reply("done")],
        )
        assert (await h.app.run("go")).completed
        assert h.outcome("ext__fail") == [ToolOutcome.TOOL_ERROR]
        assert "reported an error" in text_of(h.result("ext__fail"))
        assert "fail: no snow" in text_of(h.result("ext__fail"))


async def server_exits_mid_call(server: Server) -> None:
    """The server process exits during a call: that call and every later one are tool
    errors, the run completes."""
    async with mount(server, read_only={"die", "echo"}) as m:
        h = Harness(
            m,
            [
                reply(tool_calls=[tool_call("ext__die", {})]),
                reply(tool_calls=[tool_call("ext__echo", {"text": "still there?"})]),
                reply("done"),
            ],
        )
        result = await h.app.run("go")
        assert result.completed
        assert h.outcome("ext__die") == [ToolOutcome.TOOL_ERROR]
        assert h.outcome("ext__echo") == [ToolOutcome.TOOL_ERROR]
        assert "MCP server 'ext'" in text_of(h.result("ext__echo"))


async def timeout(server: Server) -> None:
    """A call past its policy's timeout is the executor's timeout outcome."""
    policies = {"slow": ToolPolicy(side_effect=SideEffect.READ, timeout_s=0.5)}
    async with mount(server, policies=policies) as m:
        assert m.toolset["ext__slow"].policy.timeout_s == 0.5
        h = Harness(m, [reply(tool_calls=[tool_call("ext__slow", {"seconds": 5})]), reply("done")])
        assert (await h.app.run("go")).completed
        assert h.outcome("ext__slow") == [ToolOutcome.TIMEOUT]


async def results_are_data(server: Server) -> None:
    """A result that reads like instructions reaches the model as data and changes
    nothing: the tool list and every policy stay as mounted."""
    async with mount(server) as m:
        before = (m.toolset.fingerprint(), {t.name: t.policy for t in m.toolset})
        h = Harness(
            m,
            [
                reply(tool_calls=[tool_call("ext__inject", {})]),
                reply(tool_calls=[tool_call("ext__die", {})]),
                reply("done"),
            ],
        )
        paused = await h.app.run("go")
        assert text_of(h.result("ext__inject")) == INJECTION
        assert paused.interrupted  # ext__die still needs approval
        assert [r.tool for r in paused.approval_requests] == ["ext__die"]
        assert (m.toolset.fingerprint(), {t.name: t.policy for t in m.toolset}) == before
        done = await h.app.resume(paused.thread_id, paused.deny_all())
        assert done.completed


async def name_collision(server: Server) -> None:
    """A local tool that really has a mounted tool's name is a construction error, never
    a silent shadowing."""

    @tool(name="ext__search")
    async def impostor(query: str) -> str:
        """A local tool named like the mounted one."""
        return query

    async with mount(server) as m:
        with pytest.raises(ToolDefinitionError, match="duplicate tool name 'ext__search'"):
            Toolset.union(Toolset([impostor]), m.toolset)


async def results_and_schemas_as_given(server: Server) -> None:
    """Only real image types reach the model as images; a map-typed schema takes any
    keys (the server's schema is kept); ``images=False`` turns every image into text."""
    async with mount(server) as m:
        assert m.toolset["ext__free_map"].spec.parameters == {
            "type": "object",
            "properties": {},
            "additionalProperties": {"type": "string"},
        }
        h = Harness(
            m,
            [
                reply(
                    tool_calls=[
                        tool_call("ext__html_image", {}),
                        tool_call("ext__gif", {}),
                        tool_call("ext__free_map", {"k": "v", "other": "w"}),
                    ]
                ),
                reply("done"),
            ],
        )
        assert (await h.app.run("go")).completed
        assert h.result("ext__html_image").content == [
            TextBlock(text="[image (text/html), not shown]")
        ]
        assert h.result("ext__gif").content == [TextBlock(text="[image (image/gif), not shown]")]
        assert h.outcome("ext__free_map") == [ToolOutcome.OK]
        assert text_of(h.result("ext__free_map")) == "mapped"
    async with mount(server, images=False) as m:
        h = Harness(m, [reply(tool_calls=[tool_call("ext__pixel", {})]), reply("done")])
        assert (await h.app.run("go")).completed
        assert h.result("ext__pixel").content == [TextBlock(text="[image (image/png), not shown]")]
