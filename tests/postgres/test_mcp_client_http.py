"""The MCP client (``kit/tools/mcp.py``) over streamable HTTP on localhost.

The same scenarios as ``tests/unit/tools/test_mcp_client.py`` (stdio), against the test
server run as a subprocess listening on ``127.0.0.1``. They live in this directory only
because its conftest lifts the test-wide socket guard (which blocks every non-Unix
socket, localhost included); they need no database and are not skipped without one.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Iterator

import pytest

from kit.tools.mcp import HttpServer
from tests.unit.tools import mcp_scenarios as scenarios

pytestmark = pytest.mark.timeout(90)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def http_server() -> Iterator[Callable[[], HttpServer]]:
    """Starts a fresh test server per call (``die`` ends it), all stopped afterwards."""
    procs: list[subprocess.Popen[bytes]] = []

    def start() -> HttpServer:
        port = _free_port()
        proc = subprocess.Popen(
            [sys.executable, "-m", "tests.unit.tools.mcp_test_server", "http", str(port)],
            cwd=scenarios.REPO,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(proc)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    return HttpServer(f"http://127.0.0.1:{port}/mcp")
            except OSError:
                if proc.poll() is not None:
                    pytest.fail(f"the test server exited ({proc.returncode})")
                time.sleep(0.1)
        pytest.fail("the test server did not listen within 20 s")

    yield start
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


SCENARIOS: list[Callable[[HttpServer], Awaitable[None]]] = [
    scenarios.lists_and_calls,
    scenarios.approval_pause_and_resume,
    scenarios.invalid_arguments,
    scenarios.tool_error,
    scenarios.server_exits_mid_call,
    scenarios.timeout,
    scenarios.results_are_data,
    scenarios.name_collision,
    scenarios.results_and_schemas_as_given,
]


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.__name__ for s in SCENARIOS])
async def test_over_http(
    scenario: Callable[[HttpServer], Awaitable[None]],
    http_server: Callable[[], HttpServer],
) -> None:
    await scenario(http_server())
