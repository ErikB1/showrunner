from __future__ import annotations

from collections.abc import Iterator

import pytest

from tests.unit.agents.helpers import RAN


@pytest.fixture(autouse=True)
def _reset_counters() -> Iterator[None]:
    RAN.clear()
    yield
    RAN.clear()
