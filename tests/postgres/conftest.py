"""Postgres-backed tests (checkpoints across processes, the run lease).

Skipped unless ``SHOWRUNNER_DATABASE_URL`` is set (each module carries
``pytestmark = requires_postgres``); the default ``pytest`` run stays offline. The
test-wide network guard (``_block_network`` in ``tests/conftest.py``) is overridden for
the tests in this directory only, so they can reach the database::

    docker compose up -d db
    SHOWRUNNER_DATABASE_URL=postgresql://showrunner:showrunner@localhost:5433/showrunner \\
        uv run pytest tests/postgres -v
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _block_network() -> None:
    """Database access allowed here (the tests are skipped without a database URL)."""
