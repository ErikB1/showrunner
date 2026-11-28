"""The MCP client (``kit/tools/mcp.py``) against a real MCP server subprocess over stdio.

Every test starts ``tests/unit/tools/mcp_test_server.py`` as a subprocess (pipes only,
no network) and drives the mounted tools with an agent on ``ScriptedModel``. The same
scenarios run over streamable HTTP on localhost in
``tests/postgres/test_mcp_client_http.py`` (that directory's conftest lifts the socket
guard)."""

from __future__ import annotations

import sys

import pytest

from kit.tools import SideEffect, ToolPolicy
from kit.tools.mcp import MCPMount, MCPMountError, StdioServer
from tests.unit.tools import mcp_scenarios as scenarios

pytestmark = pytest.mark.timeout(60)


async def test_lists_and_calls() -> None:
    await scenarios.lists_and_calls(scenarios.stdio_server())


async def test_approval_pause_and_resume() -> None:
    await scenarios.approval_pause_and_resume(scenarios.stdio_server())


async def test_invalid_arguments() -> None:
    await scenarios.invalid_arguments(scenarios.stdio_server())


async def test_tool_error() -> None:
    await scenarios.tool_error(scenarios.stdio_server())


async def test_server_exits_mid_call() -> None:
    await scenarios.server_exits_mid_call(scenarios.stdio_server())


async def test_timeout() -> None:
    await scenarios.timeout(scenarios.stdio_server())


async def test_results_are_data() -> None:
    await scenarios.results_are_data(scenarios.stdio_server())


async def test_results_and_schemas_as_given() -> None:
    await scenarios.results_and_schemas_as_given(scenarios.stdio_server())


async def test_unusable_schemas_are_skipped_not_fatal() -> None:
    """A schema too deep to inline, or not a valid JSON Schema, skips that tool only."""
    from mcp_types import Tool as RemoteTool

    deep: dict[str, object] = {"type": "string"}
    for _ in range(3000):
        deep = {"type": "object", "properties": {"x": deep}}
    listed = [
        RemoteTool(name="deep", input_schema=deep),
        RemoteTool(name="bad", input_schema={"type": "object", "properties": {"x": {"type": 5}}}),
        RemoteTool(name="fine", input_schema={"type": "object"}),
    ]
    m = MCPMount(scenarios.stdio_server(), prefix="ext")
    m._build(listed)
    assert m.toolset.names == ("ext__fine",)
    assert set(m.skipped) == {"deep", "bad"}
    assert all(r.startswith("unusable argument schema") for r in m.skipped.values())


async def test_name_collision() -> None:
    await scenarios.name_collision(scenarios.stdio_server())


async def test_include_and_unknown_names() -> None:
    server = scenarios.stdio_server()
    async with MCPMount(server, prefix="ext", include={"echo", "add"}) as m:
        assert m.toolset.names == ("ext__add", "ext__echo")
        assert m.skipped["die"] == "not included by the mount"
    with pytest.raises(MCPMountError, match=r"has no tool\(s\) \['serach'\]"):
        async with MCPMount(server, prefix="ext", read_only={"serach"}):
            pass
    policies = {"nope": ToolPolicy(side_effect=SideEffect.READ)}
    with pytest.raises(MCPMountError, match="no tool"):
        async with MCPMount(server, prefix="ext", policies=policies):
            pass


async def test_closed_mount_is_a_tool_error() -> None:
    async with MCPMount(scenarios.stdio_server(), prefix="ext", read_only={"echo"}) as m:
        echo = m.toolset["ext__echo"]
        assert (await echo.invoke({"text": "hi"})).blocks[0].model_dump()["text"] == "hi"
    from kit.tools import ToolError

    with pytest.raises(ToolError, match="not connected"):
        await echo.invoke({"text": "hi"})


async def test_server_that_does_not_start() -> None:
    dead = StdioServer(sys.executable, ["-c", "import sys; sys.exit(1)"])
    with pytest.raises(MCPMountError):
        async with MCPMount(dead, prefix="ext", connect_timeout_s=10):
            pass


def test_prefix_rules() -> None:
    for bad in ("", "1ext", "e_x", "ext__", "e-x"):
        with pytest.raises(ValueError, match="prefix"):
            MCPMount(scenarios.stdio_server(), prefix=bad)


async def test_tool_from_a_json_schema() -> None:
    """The kit side of a mounted tool: a tool defined by a JSON Schema alone."""
    from kit.tools import Tool, ToolArgumentError, ToolCallContext, ToolDefinitionError

    seen: list[tuple[dict[str, object], ToolCallContext]] = []

    async def fn(arguments: dict[str, object], context: ToolCallContext) -> str:
        seen.append((arguments, context))
        return "ok"

    schema = {
        "type": "object",
        "title": "Args",
        "properties": {"n": {"type": "integer", "title": "N"}, "opt": {"$ref": "#/$defs/Opt"}},
        "required": ["n"],
        "$defs": {
            "Opt": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "additionalProperties": False,
            }
        },
    }
    policy = ToolPolicy(side_effect=SideEffect.WRITE)
    t = Tool.from_json_schema(fn, name="ext__t", description="d", parameters=schema, policy=policy)
    assert t.spec.parameters == {
        "type": "object",
        "properties": {
            "n": {"type": "integer"},
            "opt": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "additionalProperties": False,
            },
        },
        "required": ["n"],
    }  # kept as given: only what the schema itself closes is closed
    assert (await t.invoke({"n": 2, "opt": {"x": "y"}})).blocks[0].model_dump()["text"] == "ok"
    arguments, context = seen[0]
    assert arguments == {"n": 2, "opt": {"x": "y"}}
    assert context.tool_name == "ext__t"
    assert context.idempotency_key == t.idempotency_key(t.validate({"n": 2, "opt": {"x": "y"}}))
    with pytest.raises(ToolArgumentError, match=r"opt\.z: unexpected argument"):
        t.validate({"n": 1, "opt": {"z": 1}})
    assert t.with_policy(needs_approval=True).spec == t.spec
    loop = {
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/A"}},
        "$defs": {"A": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}}},
    }
    for bad_name, bad_schema in [
        ("ext.t", schema),
        ("ext__t", {"type": "array"}),
        ("ext__t", loop),
    ]:
        with pytest.raises(ToolDefinitionError):
            Tool.from_json_schema(
                fn, name=bad_name, description="", parameters=bad_schema, policy=policy
            )
