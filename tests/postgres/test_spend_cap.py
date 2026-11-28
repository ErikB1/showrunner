"""The global spend cap on a real :class:`~serve.runs.RunService` (Postgres, the offline
provider, whose fictional prices make every call cost something), through the public
API with the operator token:

* a live run stops at the cap: the action that would pass it is cut by the run's
  ceiling (the guard's grant) before the next model call, the run is ``stopped`` at its
  last checkpoint, and the ledgers' spend is within the cap plus one call;
* the next action is refused with 429 ``spend_cap`` and spends nothing;
* after a "restart" (a new service and guard on the same files) the cap still holds;
* parallel starts: only ``max_live_runs`` actions run, the others get 429.
"""

from __future__ import annotations

import concurrent.futures
import uuid
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql

from kit.llm.ledger import JsonlSink
from serve.api import build_app
from serve.public import PublicSettings
from serve.runs import JOB_SCHEMA_ENV, RunService
from serve.spend import SpendCaps, SpendGuard
from studio.media.ffmpeg import has_ffmpeg
from tests.postgres.support import DATABASE_URL, requires_postgres
from tests.postgres.test_mcp_server import ANSWERS, REQUEST
from tests.unit.serve.test_api import messages

pytestmark = [
    requires_postgres,
    pytest.mark.timeout(300),
    pytest.mark.skipif(not has_ffmpeg(), reason="every run opens the media tail: ffmpeg"),
]

TOKEN = "op-" + uuid.uuid4().hex + uuid.uuid4().hex
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def job_schema(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    schema = f"media_test_{uuid.uuid4().hex[:12]}"
    monkeypatch.setenv(JOB_SCHEMA_ENV, schema)
    yield schema
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def server(files: Path, caps: SpendCaps) -> Any:
    guard = SpendGuard(files / "ledger", caps)

    def opener() -> Any:
        return RunService.open(provider="offline", files_dir=files, guard=guard)

    return build_app(opener, public=PublicSettings(operator_token=TOKEN)), guard


def settle(client: TestClient, run_id: str) -> dict[str, Any]:
    """Follow the run's events until ``end``; its view."""
    with client.stream("GET", f"/runs/{run_id}/events", headers=AUTH) as response:
        assert response.status_code == 200
        got = list(messages(response.iter_lines()))
    assert got[-1]["event"] == "end"
    return client.get(f"/runs/{run_id}", headers=AUTH).json()


def call_costs(files: Path) -> list[Decimal]:
    return [
        e.cost_total
        for path in sorted((files / "ledger").glob("*.jsonl"))
        for e in JsonlSink(path).load()
        if e.cost_total is not None
    ]


async def test_the_cap_stops_a_live_run_and_survives_a_restart(
    tmp_path: Path, job_schema: str
) -> None:
    files = tmp_path / "runs"
    cap = Decimal("0.03")
    caps = SpendCaps(day_dollars=cap, total_dollars=Decimal(10), max_live_runs=1)
    app, guard = server(files, caps)
    with TestClient(app) as client:
        assert client.post("/runs", json={"request": REQUEST}).status_code == 401
        started = client.post("/runs", json={"request": REQUEST}, headers=AUTH)
        assert started.status_code == 202, started.text
        run_id = started.json()["run_id"]
        view = settle(client, run_id)
        answers = 0
        refused = None
        while view["status"] == "waiting_for_answer":
            body = {
                "pause_id": view["pause"]["pause_id"],
                "answer": ANSWERS[view["pause"]["field"]],
            }
            acted = client.post(f"/runs/{run_id}/answer", json=body, headers=AUTH)
            if acted.status_code == 429:
                refused = acted.json()
                break
            assert acted.status_code == 202, acted.text
            answers += 1
            view = settle(client, run_id)
        spent = guard.spent().total
        costs = call_costs(files)
        assert costs, "the offline model's calls are priced"
        # stopped by the run's ceiling mid-action, or refused before the next action
        # the action that reached the cap was cut by the run's ceiling (the guard's grant)
        # before its next model call (the service reports the BudgetStopped as failed;
        # the run keeps its last checkpoint), or the next action was refused up front
        if refused is None:
            assert view["status"] in ("failed", "stopped"), view
            assert "BudgetStopped" in (view["error"] or ""), view["error"]
            assert "scope 'run'" in view["error"]
        else:
            assert refused["error"] == "spend_cap"
        assert spent <= cap + max(costs), (spent, cap, max(costs))
        assert answers >= 1  # the cap allowed some work first
        again = client.post(f"/runs/{run_id}/continue", headers=AUTH)
        assert (again.status_code, again.json()["error"]) == (429, "spend_cap")
        status = client.get("/spend", headers=AUTH).json()
        assert Decimal(status["spent_today"]) == spent
        assert status["live_actions"] == 0
    before = len(call_costs(files))

    # a restart: a new service and guard on the same files
    app, guard = server(files, caps)
    with TestClient(app) as client:
        fresh = client.post("/runs", json={"request": REQUEST}, headers=AUTH)
        assert (fresh.status_code, fresh.json()["error"]) == (429, "spend_cap")
        assert "spend cap is reached" in fresh.json()["detail"]
    assert len(call_costs(files)) == before  # nothing spent after the cap


async def test_parallel_starts_run_one_at_a_time(tmp_path: Path, job_schema: str) -> None:
    files = tmp_path / "runs"
    caps = SpendCaps(day_dollars=Decimal(5), total_dollars=Decimal(5), max_live_runs=1)
    app, guard = server(files, caps)
    with TestClient(app) as client:

        def start(_: int) -> Any:
            return client.post("/runs", json={"request": REQUEST}, headers=AUTH)

        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            responses = list(pool.map(start, range(6)))
        codes = sorted(r.status_code for r in responses)
        assert codes.count(202) == 1, codes  # the first holds the only live slot
        refused = [r.json()["error"] for r in responses if r.status_code == 429]
        assert set(refused) <= {"too_many_runs"}
        assert codes.count(202) + len(refused) == 6
        for r in responses:
            if r.status_code == 202:
                settle(client, r.json()["run_id"])
        assert guard.status()["live_actions"] == 0
