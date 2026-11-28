"""Test-wide setup: the suite must run fully offline.

Outbound socket connections fail loudly unless cassettes are being recorded
(``SHOWRUNNER_CASSETTES=record``) or ``SHOWRUNNER_ALLOW_NETWORK=1`` is set.
Local (AF_UNIX) sockets are allowed.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from typing import Any

import pytest

_NETWORK_ALLOWED = (
    os.environ.get("SHOWRUNNER_ALLOW_NETWORK") == "1"
    or os.environ.get("SHOWRUNNER_CASSETTES", "").strip().lower() == "record"
)


class NetworkBlockedError(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    if _NETWORK_ALLOWED:
        yield
        return
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def guard(sock: socket.socket, address: Any) -> None:
        if sock.family != socket.AF_UNIX:
            raise NetworkBlockedError(f"network access in tests is disabled (tried {address!r})")

    def connect(self: socket.socket, address: Any) -> None:
        guard(self, address)
        real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        guard(self, address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    yield


#: Per-test timeout for the opt-in live tests in tests/live/ (real model calls), applied
#: unless a test sets its own ``@pytest.mark.timeout``. Everything else uses the 60 s
#: default from pyproject.toml.
LIVE_TEST_TIMEOUT_S = 600


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        parts = item.path.parts
        if "tests" in parts and "live" in parts and item.get_closest_marker("timeout") is None:
            item.add_marker(pytest.mark.timeout(LIVE_TEST_TIMEOUT_S))
