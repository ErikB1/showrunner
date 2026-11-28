"""Mount an external MCP server as a kit toolset (the client side of MCP).

::

    from kit.tools import Toolset
    from kit.tools.mcp import MCPMount, StdioServer, ToolPolicy

    server = StdioServer("uvx", ["some-mcp-server"])
    async with MCPMount(server, prefix="ext", read_only={"search"}) as mount:
        agent = Agent(name="a", model=model, tools=Toolset.union(local_tools, mount.toolset))
        ...                                  # the tools work while the block is open

Each tool the server lists becomes a :class:`~kit.tools.Tool` built from the server's
JSON Schema (:meth:`Tool.from_json_schema`), called through the ordinary
:class:`~kit.tools.ToolExecutor`: arguments are validated against the schema before
anything is sent, the tool's policy (side-effect class, approval, timeout) is enforced
the same way as for local tools, and failures come back to the model as tool errors.
Transports: :class:`StdioServer` (the server runs as a subprocess, talking over its
stdin / stdout) and :class:`HttpServer` (streamable HTTP at a URL). Built on the
official ``mcp`` Python SDK (v2): its ``Client`` negotiates the protocol revision
(2026-07-28, falling back to the ``initialize`` handshake of older servers).

Trust model: the server is untrusted input
------------------------------------------
* **Conservative policy by default.** Every mounted tool is treated as having
  irreversible side effects and needing approval (:data:`CONSERVATIVE_POLICY`), whatever
  the server says about it: MCP's ``readOnlyHint`` / ``destructiveHint`` annotations
  are the server's own claims and are ignored. Only the code that mounts the server can
  loosen that, per tool: ``read_only={"name", ...}`` (no approval, reads run
  concurrently and may be repeated) or ``policies={"name": ToolPolicy(...)}``.
* **Namespaced names.** A tool ``x`` of the mount with ``prefix="ext"`` is called
  ``ext__x`` (characters other providers reject are replaced by ``_``), so a server
  cannot shadow a local tool; a clash that remains (a local tool really called
  ``ext__x``) makes :meth:`Toolset.union` raise instead of silently picking one. Tools
  whose names cannot be mapped (too long, colliding after the replacement) or whose
  schema is unusable are left out and listed in :attr:`MCPMount.skipped`.
* **Results are data.** The tool list is read once, when the mount opens; nothing a
  server sends later (a result, a ``tools/list_changed`` notification, its
  ``instructions``) changes the tool list or any policy. Result text and images go to
  the model as the tool's result, like any tool output; images only as PNG, JPEG or
  WebP (any other declared type, and every image with ``images=False``, e.g. for a
  model without image input, becomes a text placeholder, so a result can never make
  the provider refuse the request). Structured content goes to the application as an
  item; the model sees it (as JSON text) only when the result has no other content.
  Descriptions are cut to :data:`MAX_DESCRIPTION` characters and marked with the
  server's prefix. A tool's argument schema is kept as the server gives it (refs
  inlined, titles dropped).
* **Failures are tool errors.** A server-reported error (``isError``) becomes a
  :class:`~kit.tools.ToolError` with the server's text; a protocol error, a server that
  exits or a broken connection becomes a ToolError saying so (for a tool with side
  effects: "may or may not have happened"); a call past its timeout is the executor's
  ``timeout`` outcome. None of them ends the agent's run. After the connection is lost
  every later call fails the same way at once.

Lifetime: :class:`MCPMount` is an async context manager; the connection (and a stdio
server's process) lives for the ``async with`` block, and calling a tool after it has
closed is a tool error.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TextIO

import anyio
from mcp import Client, StdioServerParameters
from mcp.shared.exceptions import MCPError
from mcp_types import (
    CONNECTION_CLOSED,
    AudioContent,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    Implementation,
    ResourceLink,
    TextContent,
)
from mcp_types import Tool as RemoteTool
from pydantic import ValidationError

from kit.llm.types import ImageBlock, TextBlock, dumps_json
from kit.tools.policy import SideEffect, ToolPolicy
from kit.tools.result import ToolError, ToolOutput
from kit.tools.schema import TOOL_NAME_PATTERN, ToolDefinitionError
from kit.tools.tool import Tool, ToolCallContext
from kit.tools.toolset import Toolset

__all__ = [
    "CONSERVATIVE_POLICY",
    "IMAGE_TYPES",
    "MAX_DESCRIPTION",
    "READ_ONLY_POLICY",
    "HttpServer",
    "MCPMount",
    "MCPMountError",
    "StdioServer",
]

CONSERVATIVE_POLICY = ToolPolicy(side_effect=SideEffect.IRREVERSIBLE, needs_approval=True)
"""The policy of every mounted tool the mount does not name: side effects that may not
be undone, approval before each call, never concurrent, never deduplicated."""

READ_ONLY_POLICY = ToolPolicy(side_effect=SideEffect.READ)
"""The policy for tools the mount lists in ``read_only``."""

MAX_DESCRIPTION = 1024
"""Characters of a server's tool description passed on to the model."""

MAX_ERROR_TEXT = 2000
"""Characters of a server's error text passed on to the model."""

_log = logging.getLogger(__name__)
_PREFIX = re.compile(r"^[A-Za-z][A-Za-z0-9]{0,23}$")
_INVALID_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_LIST_PAGE_CAP = 100


@dataclass(frozen=True)
class StdioServer:
    """An MCP server started as a subprocess (``command args...``), spoken to over its
    stdin / stdout. ``env`` is added to a minimal default environment (the SDK's: PATH,
    HOME, ...), not to this process's whole environment."""

    command: str
    args: Sequence[str] = ()
    env: Mapping[str, str] | None = None
    cwd: str | Path | None = None


@dataclass(frozen=True)
class HttpServer:
    """An MCP server at a streamable-HTTP endpoint, e.g. ``http://127.0.0.1:8000/mcp``."""

    url: str


class MCPMountError(RuntimeError):
    """The server could not be mounted: it did not start, did not answer in time, or the
    mount names tools the server does not have."""


@dataclass
class _Connection:
    """The live client, shared by the mounted tools. The client lives in its own task
    (``owner``): a transport failure cancels the task that opened the client (the SDK's
    task groups do), and that must be this task, never the agent's."""

    client: Client | None = None
    owner: asyncio.Task[None] | None = None
    lost: str | None = None
    """Why the connection is unusable (set on the first transport failure)."""


@dataclass
class MCPMount:
    """A connection to one MCP server whose tools form :attr:`toolset` (see the module
    docstring). Use as ``async with MCPMount(...) as mount``.

    ``prefix``: the namespace (letters and digits, at most 24, starting with a letter):
    the server's tool ``x`` becomes ``<prefix>__x``. ``read_only``: names (the server's)
    of tools to run under :data:`READ_ONLY_POLICY`. ``policies``: explicit policies by the
    server's tool name (wins over ``read_only``). ``default_policy``: every other tool's
    policy. ``include``: if given, only these of the server's tools are mounted.
    ``timeout_s``: each call's limit unless its policy sets a shorter one.
    ``connect_timeout_s``: limit for starting, connecting and listing the tools.
    ``errlog``: where a stdio server's stderr goes (default: this process's stderr).
    ``images``: pass images in results on to the model (False: a text placeholder
    instead, for a model without image input).
    """

    server: StdioServer | HttpServer
    prefix: str
    read_only: Iterable[str] = ()
    policies: Mapping[str, ToolPolicy] = field(default_factory=lambda: {})
    default_policy: ToolPolicy = CONSERVATIVE_POLICY
    include: Iterable[str] | None = None
    timeout_s: float = 60.0
    connect_timeout_s: float = 30.0
    errlog: TextIO | None = None
    images: bool = True

    toolset: Toolset = field(init=False, default_factory=Toolset)
    """The mounted tools (empty until the mount is open)."""
    remote_names: dict[str, str] = field(init=False, default_factory=lambda: {})
    """Kit tool name → the server's tool name."""
    skipped: dict[str, str] = field(init=False, default_factory=lambda: {})
    """The server's tools that were not mounted → why."""
    server_name: str | None = field(init=False, default=None)
    """The name the server gave itself (untrusted, for display)."""
    protocol_version: str | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if not _PREFIX.match(self.prefix):
            raise ValueError(
                f"prefix {self.prefix!r} must be letters and digits (at most 24, starting "
                "with a letter), so '<prefix>__<tool>' stays unambiguous"
            )
        if self.timeout_s <= 0 or self.connect_timeout_s <= 0:
            raise ValueError("timeouts must be positive")
        self.read_only = frozenset(self.read_only)
        self.policies = dict(self.policies)
        self.include = frozenset(self.include) if self.include is not None else None
        self._connection = _Connection()
        self._stop: asyncio.Event | None = None

    # ------------------------------------------------------------------ lifetime

    async def __aenter__(self) -> MCPMount:
        if self._stop is not None:
            raise RuntimeError("this MCPMount is already open")
        stop = self._stop = asyncio.Event()
        ready: asyncio.Future[tuple[Client, list[RemoteTool]]] = (
            asyncio.get_running_loop().create_future()
        )
        ready.add_done_callback(lambda f: f.cancelled() or f.exception())  # never unretrieved
        owner = asyncio.create_task(self._own(ready, stop), name=f"mcp-{self.prefix}")
        try:
            async with asyncio.timeout(self.connect_timeout_s):
                client, listed = await asyncio.shield(ready)
            self._build(listed)
        except BaseException as exc:
            stop.set()
            await _settle(owner)
            self._stop = None
            if isinstance(exc, TimeoutError):
                raise MCPMountError(
                    f"MCP server {self.prefix!r} did not start and list its tools within "
                    f"{self.connect_timeout_s:g}s"
                ) from exc
            if isinstance(exc, Exception) and not isinstance(exc, MCPMountError):
                raise MCPMountError(
                    f"cannot connect to MCP server {self.prefix!r}: {_first_error(exc)}"
                ) from exc
            raise
        self._connection.client = client
        self._connection.owner = owner
        self.server_name = client.server_info.name if client.server_info else None
        self.protocol_version = client.protocol_version
        return self

    async def __aexit__(self, *exc: object) -> None:
        connection, stop = self._connection, self._stop
        connection.client = None
        if stop is None:
            return
        stop.set()
        if connection.owner is not None:
            await _settle(connection.owner)
        self._stop = None

    async def _own(
        self, ready: asyncio.Future[tuple[Client, list[RemoteTool]]], stop: asyncio.Event
    ) -> None:
        """The connection's task: opens the client, lists the tools, keeps the client
        open until ``stop``; records why it ended if that was not ``stop``."""
        try:
            async with self._client() as client:
                listed = await self._list(client)
                if not ready.done():
                    ready.set_result((client, listed))
                await stop.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc if isinstance(exc, Exception) else MCPMountError(str(exc)))
            elif not stop.is_set():
                self._connection.lost = f"the connection failed: {_first_error(exc)}"
                _log.warning("MCP server %r: %s", self.prefix, self._connection.lost)
            if not isinstance(exc, Exception):
                raise
        finally:
            if not stop.is_set() and self._connection.lost is None and ready.done():
                self._connection.lost = "the connection closed"

    def _client(self) -> Client:
        info = Implementation(name="showrunner-kit", version="0.1")
        if isinstance(self.server, HttpServer):
            return Client(self.server.url, client_info=info)
        params = StdioServerParameters(
            command=self.server.command,
            args=list(self.server.args),
            env=dict(self.server.env) if self.server.env is not None else None,
            cwd=self.server.cwd,
        )
        if self.errlog is None:
            return Client(params, client_info=info)
        from mcp.client.stdio import stdio_client

        return Client(stdio_client(params, errlog=self.errlog), client_info=info)

    async def _list(self, client: Client) -> list[RemoteTool]:
        tools: list[RemoteTool] = []
        cursor: str | None = None
        for _ in range(_LIST_PAGE_CAP):
            page = await client.list_tools(cursor=cursor)
            tools.extend(page.tools)
            cursor = page.next_cursor
            if cursor is None:
                break
        return tools

    # ------------------------------------------------------------------ the tools

    def _build(self, listed: list[RemoteTool]) -> None:
        offered = {t.name for t in listed}
        named = set(self.read_only) | set(self.policies)
        if self.include is not None:
            named |= set(self.include)
        unknown = sorted(named - offered)
        if unknown:
            raise MCPMountError(
                f"MCP server {self.prefix!r} has no tool(s) {unknown} (it offers: "
                f"{sorted(offered)})"
            )
        tools: list[Tool] = []
        taken: dict[str, str] = {}
        for remote in sorted(listed, key=lambda t: t.name):
            if self.include is not None and remote.name not in self.include:
                self.skipped[remote.name] = "not included by the mount"
                continue
            name = f"{self.prefix}__{_INVALID_CHARS.sub('_', remote.name)}"
            if not TOOL_NAME_PATTERN.match(name):
                self.skipped[remote.name] = f"the name {name!r} is too long for every provider"
                continue
            if name in taken:
                self.skipped[remote.name] = f"{name!r} is already the name of {taken[name]!r}"
                continue
            try:
                tool = Tool.from_json_schema(
                    self._caller(remote.name),
                    name=name,
                    description=self._description(remote),
                    parameters=remote.input_schema,
                    policy=self._policy(remote.name),
                )
            except (ToolDefinitionError, RecursionError) as exc:
                self.skipped[remote.name] = f"unusable argument schema: {exc}"
                continue
            taken[name] = remote.name
            self.remote_names[name] = remote.name
            tools.append(tool)
        self.toolset = Toolset(tools)

    def _policy(self, remote: str) -> ToolPolicy:
        if remote in self.policies:
            policy = self.policies[remote]
        elif remote in self.read_only:
            policy = READ_ONLY_POLICY
        else:
            policy = self.default_policy
        timeout = (
            self.timeout_s if policy.timeout_s is None else min(policy.timeout_s, self.timeout_s)
        )
        return replace(policy, timeout_s=timeout)

    def _description(self, remote: RemoteTool) -> str:
        text = (remote.description or remote.title or "").strip()
        if len(text) > MAX_DESCRIPTION:
            text = text[: MAX_DESCRIPTION - 3] + "..."
        return f"[MCP server {self.prefix}] {text}".rstrip()

    def _caller(self, remote: str) -> Any:
        connection = self._connection
        prefix = self.prefix
        timeout = self.timeout_s
        images = self.images

        async def call(arguments: dict[str, Any], context: ToolCallContext) -> ToolOutput:
            maybe = (
                ""
                if context.side_effect is SideEffect.READ
                else " Its effect may or may not have happened."
            )
            client = connection.client
            if client is None:
                raise ToolError(
                    f"The MCP server {prefix!r} is not connected (the mount is closed)."
                )
            if connection.lost is not None:
                raise ToolError(f"The MCP server {prefix!r} is unavailable ({connection.lost}).")
            try:
                # the executor enforces the policy's timeout; this one bounds direct calls
                result = await _unless_lost(
                    connection,
                    client.call_tool(remote, arguments, read_timeout_seconds=timeout + _GRACE_S),
                )
            except _Lost as exc:
                raise ToolError(
                    f"The MCP server {prefix!r} is unreachable ({connection.lost}) during the "
                    "call." + maybe
                ) from exc
            except MCPError as exc:
                if exc.code == CONNECTION_CLOSED and exc.message == "Connection closed":
                    connection.lost = "the connection closed"
                    raise ToolError(
                        f"The MCP server {prefix!r} closed the connection during the call." + maybe
                    ) from exc
                raise ToolError(
                    f"The MCP server {prefix!r} returned an error: {_cut(exc.message)}" + maybe
                ) from exc
            except TimeoutError as exc:
                raise ToolError(
                    f"The MCP server {prefix!r} did not answer in time." + maybe
                ) from exc
            except (anyio.ClosedResourceError, anyio.BrokenResourceError, OSError) as exc:
                connection.lost = "the connection broke"
                raise ToolError(
                    f"The MCP server {prefix!r} is unreachable: the connection broke." + maybe
                ) from exc
            except ValidationError as exc:
                raise ToolError(
                    f"The MCP server {prefix!r} sent a malformed result." + maybe
                ) from exc
            return _output(result, prefix=prefix, remote=remote, images=images)

        return call


_GRACE_S = 5.0


class _Lost(Exception):
    """The connection's task ended while a call was waiting."""


async def _unless_lost[T](connection: _Connection, call: Coroutine[Any, Any, T]) -> T:
    """Await ``call``, unless the connection's task ends first (then raise :class:`_Lost`):
    a request in flight when the transport fails may otherwise wait for its timeout."""
    owner = connection.owner
    task = asyncio.ensure_future(call)
    if owner is None:
        return await task
    try:
        await asyncio.wait({task, owner}, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        task.cancel()
        raise
    if task.done():
        return task.result()
    task.cancel()
    await _settle(task)
    if connection.lost is None:
        connection.lost = "the connection closed"
    raise _Lost(connection.lost)


async def _settle(task: asyncio.Future[Any]) -> None:
    """Wait for ``task`` to end, ignoring how it ended (cancellation of the caller still
    propagates)."""
    await asyncio.wait({task})
    if not task.cancelled():
        task.exception()


def _cut(text: str) -> str:
    return text if len(text) <= MAX_ERROR_TEXT else text[: MAX_ERROR_TEXT - 3] + "..."


IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
"""Image types passed on to the model: the ones every adapter takes in a tool result
(Gemini's tool results take no GIF, ``kit.llm.adapters.gemini.TOOL_RESULT_IMAGE_TYPES``)."""


def _output(result: CallToolResult, *, prefix: str, remote: str, images: bool) -> ToolOutput:
    """The model-visible content of a result (text and images; other kinds named, not
    inlined) and, as an application item, its structured content."""
    blocks: list[TextBlock | ImageBlock] = []
    for item in result.content:
        if isinstance(item, TextContent):
            blocks.append(TextBlock(text=item.text))
        elif isinstance(item, ImageContent):
            if not images or item.mime_type not in IMAGE_TYPES:
                blocks.append(TextBlock(text=f"[image ({item.mime_type[:40]}), not shown]"))
                continue
            try:
                blocks.append(ImageBlock(data=item.data, media_type=item.mime_type))
            except ValidationError:
                blocks.append(TextBlock(text="[an image that was not valid base64, left out]"))
        elif isinstance(item, AudioContent):
            blocks.append(TextBlock(text=f"[audio ({item.mime_type}), not shown]"))
        elif isinstance(item, ResourceLink):
            blocks.append(TextBlock(text=f"[resource link: {item.uri}]"))
        elif isinstance(item, EmbeddedResource):
            blocks.append(TextBlock(text=f"[embedded resource: {item.resource.uri}]"))
    if result.is_error:
        text = "\n".join(b.text for b in blocks if isinstance(b, TextBlock)) or "(no details)"
        raise ToolError(f"The MCP server {prefix!r} reported an error: {_cut(text)}")
    items: list[Any] = []
    if result.structured_content is not None:
        items.append(
            {"mcp_server": prefix, "tool": remote, "structured": result.structured_content}
        )
        if not blocks:
            blocks.append(TextBlock(text=dumps_json(result.structured_content)))
    return ToolOutput(blocks, items)


def _first_error(exc: BaseException) -> str:
    """The innermost first error of a (possibly nested) exception group, as text."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return str(exc) or type(exc).__name__
