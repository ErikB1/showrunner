"""The media job table in Postgres, across real processes: one provider call per key,
reclaim after SIGKILL without duplicate charges, and a second run that costs $0.

Each test gets its own throwaway schema (dropped afterwards)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from psycopg import Connection, sql

from kit.artifacts import FilesystemArtifactStore
from kit.llm.ledger import JsonlSink, Ledger, LedgerEntry
from kit.llm.pricing import PriceTable
from kit.runtime import DATABASE_URL_ENV
from studio.media import (
    FakeImageProvider,
    JobRunner,
    JobStatus,
    JobStore,
    MediaRequest,
    PostgresJobStore,
    open_job_store,
)
from tests.postgres.media_worker import PRICE, request
from tests.postgres.support import DATABASE_URL, LINE_TIMEOUT_S, REPO, Worker, requires_postgres

pytestmark = [requires_postgres, pytest.mark.timeout(120)]


@pytest.fixture
def schema() -> Iterator[str]:
    name = f"media_test_{uuid.uuid4().hex[:12]}"
    yield name
    with Connection.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(name)))


@pytest.fixture
async def store(schema: str) -> AsyncIterator[PostgresJobStore]:
    async with open_job_store(DATABASE_URL, schema=schema) as opened:
        yield opened


class Batch:
    """Worker processes sharing one job schema, artifact store and provider-call log."""

    def __init__(self, tmp: Path, schema: str) -> None:
        self.tmp = tmp
        self.schema = schema
        self.artifacts = tmp / "artifacts"
        self.calls = tmp / "calls.txt"

    def popen(self, *, ledger: str = "ledger.jsonl", **args: Any) -> subprocess.Popen[str]:
        payload = {
            "schema": self.schema,
            "artifacts": str(self.artifacts),
            "calls": str(self.calls),
            "ledger": str(self.tmp / ledger),
            **args,
        }
        return subprocess.Popen(
            [sys.executable, "-m", "tests.postgres.media_worker", json.dumps(payload)],
            cwd=REPO,
            env={**os.environ, DATABASE_URL_ENV: DATABASE_URL},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def finish(self, worker: Worker) -> dict[str, Any]:
        line = worker.wait_for("STATUS ")
        assert worker.proc.wait(timeout=LINE_TIMEOUT_S) == 0
        return json.loads(line.removeprefix("STATUS "))

    def run(self, **args: Any) -> dict[str, Any]:
        return self.finish(Worker(self.popen(**args)))

    def provider_calls(self) -> Counter[str]:
        if not self.calls.exists():
            return Counter()
        return Counter(self.calls.read_text().splitlines())

    def entries(self, ledger: str = "ledger.jsonl") -> list[LedgerEntry]:
        return JsonlSink(self.tmp / ledger).load()


def media_charges(entries: list[LedgerEntry]) -> Counter[str]:
    return Counter(e.media.job_key for e in entries if e.media and e.purpose == "media")


# ---------------------------------------------------------------------- in one process


async def test_store_implements_the_protocol_and_round_trips(store: PostgresJobStore) -> None:
    assert isinstance(store, JobStore)
    req = request("roundtrip")
    assert await store.get(req.key) is None
    async with store.exclusive(req.key):
        row = await store.begin(req)
        assert (row.status, row.attempts, row.request) == (
            JobStatus.RUNNING,
            1,
            req.canonical(),
        )
        failed = await store.fail(req.key, error="boom")
        assert (failed.status, failed.error) == (JobStatus.FAILED, "boom")
        again = await store.begin(req)
        assert (again.attempts, again.error) == (2, None)
        done = await store.succeed(
            req.key,
            artifact="a" * 64,
            media_type="image/png",
            cost=Decimal("0.01"),
            metadata={"seed": 3},
        )
    assert (done.status, done.cost, dict(done.metadata)) == (
        JobStatus.SUCCEEDED,
        Decimal("0.01"),
        {"seed": 3},
    )
    assert await store.get(req.key) == done


async def test_exclusive_waits_for_the_holder(store: PostgresJobStore, schema: str) -> None:
    key = request("hold").key
    order: list[str] = []
    async with open_job_store(DATABASE_URL, schema=schema) as other:
        async with store.exclusive(key):
            waiter = asyncio.create_task(_take(other, key, order))
            await asyncio.sleep(0.3)
            assert not waiter.done()
            order.append("holder done")
        await asyncio.wait_for(waiter, 10)
    assert order == ["holder done", "waiter in"]


async def _take(store: PostgresJobStore, key: str, order: list[str]) -> None:
    async with store.exclusive(key):
        order.append("waiter in")


async def test_concurrent_tasks_on_postgres_make_one_call(
    store: PostgresJobStore, tmp_path: Path
) -> None:
    release = asyncio.Event()

    async def hold(_: MediaRequest) -> None:
        await release.wait()

    fake = FakeImageProvider(price_per_image=PRICE, on_call=hold)
    ledger = Ledger(table=PriceTable())
    runner = JobRunner(store, FilesystemArtifactStore(tmp_path / "a"), ledger)
    req = request("tasks")
    tasks = [asyncio.create_task(runner.run(req, fake, labels={"run_id": "r"})) for _ in range(4)]
    await asyncio.sleep(0.5)
    assert fake.calls == 1
    release.set()
    results = await asyncio.gather(*tasks)
    assert fake.calls == 1
    assert sorted(r.cache_hit for r in results) == [False, True, True, True]
    assert ledger.totals(run_id="r").cost_total == PRICE


# ---------------------------------------------------------------------- across processes


def test_concurrent_processes_with_the_same_key_make_one_provider_call(
    tmp_path: Path, schema: str
) -> None:
    batch = Batch(tmp_path, schema)
    go = tmp_path / "go"
    workers = [
        Worker(
            batch.popen(
                ledger=f"ledger-{i}.jsonl",
                run_id=f"run-{i}",
                prompts=["shared shot"],
                delay_s=0.5,
                go_file=str(go),
            )
        )
        for i in range(4)
    ]
    for w in workers:
        w.wait_for("READY")
    go.touch()  # all four call run() for the same key at once
    statuses = [batch.finish(w) for w in workers]

    assert batch.provider_calls() == {"shared shot": 1}
    assert sum(s["provider_calls"] for s in statuses) == 1
    assert len({s["results"][0]["artifact"] for s in statuses}) == 1
    hits = sorted(s["results"][0]["cache_hit"] for s in statuses)
    assert hits == [False, True, True, True]
    all_entries = [e for i in range(4) for e in batch.entries(f"ledger-{i}.jsonl")]
    assert sum(media_charges(all_entries).values()) == 1
    assert sum(e.cache_hit for e in all_entries) == 3
    assert sum(Decimal(s["run_cost"]) for s in statuses) == PRICE


def test_killed_worker_is_reclaimed_without_duplicate_charges_then_all_cache_hits(
    tmp_path: Path, schema: str
) -> None:
    batch = Batch(tmp_path, schema)
    prompts = ["shot 1", "shot 2", "shot 3"]

    # Run 1: shot 1 completes, the worker is SIGKILLed inside the provider call for shot 2.
    first = Worker(batch.popen(run_id="run-1", prompts=prompts, block="shot 2"))
    first.wait_for("DONE shot 1")
    first.wait_for("BLOCKED shot 2")
    first.kill()

    # Resume (a new process, same run and ledger file): shot 1 is a hit, shot 2 is
    # reclaimed from the dead holder and re-run, shot 3 runs.
    resumed = batch.run(run_id="run-1", prompts=prompts)
    assert [r["cache_hit"] for r in resumed["results"]] == [True, False, False]
    assert [r["attempts"] for r in resumed["results"]] == [1, 2, 1]
    assert resumed["start_reasons"] == ["reclaimed", "new"]
    assert batch.provider_calls() == {"shot 1": 1, "shot 2": 2, "shot 3": 1}

    entries = batch.entries()
    charges = media_charges(entries)
    keys = [request(p).key for p in prompts]
    assert [charges[k] for k in keys] == [1, 1, 1]  # completed jobs charged exactly once
    run1 = [e for e in entries if e.run_id == "run-1"]
    assert sum(e.cost_total or 0 for e in run1) == PRICE * 3

    # Run 2 of the same requests: all cache hits, no provider call, $0.
    second = batch.run(run_id="run-2", prompts=prompts)
    assert second["provider_calls"] == 0
    assert [r["cache_hit"] for r in second["results"]] == [True, True, True]
    assert (second["run_calls"], second["run_cache_hits"], second["run_cost"]) == (0, 3, "0")
    assert batch.provider_calls() == {"shot 1": 1, "shot 2": 2, "shot 3": 1}
    with Ledger.restore(JsonlSink(tmp_path / "ledger.jsonl"), table=PriceTable()) as ledger:
        assert ledger.totals(run_id="run-2").cost_total == 0
        assert ledger.totals(run_id="run-2").cache_hits == 3
        assert "3 cache hit(s)" in ledger.render_summary("run-2")


def test_parallel_batch_in_one_process_then_second_run_is_free(tmp_path: Path, schema: str) -> None:
    batch = Batch(tmp_path, schema)
    prompts = [f"shot {i}" for i in range(6)]
    first = batch.run(run_id="a", prompts=prompts, parallel=True, delay_s=0.1)
    assert first["provider_calls"] == 6
    assert Decimal(first["run_cost"]) == PRICE * 6
    second = batch.run(run_id="b", prompts=prompts, parallel=True)
    assert (second["provider_calls"], second["run_cost"], second["run_cache_hits"]) == (0, "0", 6)
