"""The media job runner on the in-memory job store (offline)."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from kit.artifacts import FilesystemArtifactStore, digest_of
from kit.llm.ledger import Ledger, MemorySink
from kit.llm.pricing import PriceNotFoundError, PriceTable
from kit.runtime import (
    Budget,
    BudgetScope,
    BudgetTripped,
    EventEmitter,
    MediaJobCacheHit,
    MediaJobFailed,
    MediaJobFinished,
    MediaJobStarted,
    MemoryEventSink,
    ledger_meter,
    parse_event,
)
from studio.media import (
    FakeImageProvider,
    JobRunner,
    JobStatus,
    JobStore,
    MediaBudgetExceeded,
    MediaRequest,
    MemoryJobStore,
)

PRICE = Decimal("0.004")


def image(prompt: str = "a fox", **overrides: Any) -> MediaRequest:
    fields: dict[str, Any] = {
        "kind": "image",
        "provider": "fake",
        "model": "fake-image",
        "model_version": "v1",
        "prompt": prompt,
        "seed": 1,
    }
    fields.update(overrides)
    return MediaRequest(**fields)


class Rig:
    def __init__(self, tmp: Path, **fake: Any) -> None:
        self.store = MemoryJobStore()
        self.artifacts = FilesystemArtifactStore(tmp / "artifacts")
        self.sink = MemorySink()
        self.ledger = Ledger(table=PriceTable(), sinks=[self.sink])
        self.fake = FakeImageProvider(price_per_image=PRICE, **fake)
        self.runner = JobRunner(self.store, self.artifacts, self.ledger)
        self.events = MemoryEventSink()
        self.emitter = EventEmitter(
            envelope={
                "run_id": "r1",
                "invocation_id": "stage-keyframes",
                "root_invocation_id": "stage-keyframes",
                "agent": "keyframes",
                "stage": "keyframes",
            },
            seq=0,
            sinks=[self.events],
        )

    async def run(self, request: MediaRequest, run_id: str = "r1", **kw: Any) -> Any:
        return await self.runner.run(
            request,
            self.fake,
            labels={"run_id": run_id, "stage": "keyframes"},
            events=self.emitter,
            parent_span_id="stage-keyframes",
            **kw,
        )


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


def test_memory_store_is_a_job_store() -> None:
    assert isinstance(MemoryJobStore(), JobStore)


async def test_first_run_calls_and_charges_then_stores_output_and_manifest(rig: Rig) -> None:
    req = image()
    result = await rig.run(req)
    assert rig.fake.calls == 1
    assert rig.fake.idempotency_keys == [req.key]
    assert (result.cache_hit, result.cost, result.charged, result.attempts) == (
        False,
        PRICE,
        PRICE,
        1,
    )
    data = await rig.artifacts.get(result.artifact.digest)
    assert digest_of(data) == result.artifact.digest
    assert result.artifact.media_type == "image/png"

    (entry,) = rig.ledger.entries
    assert entry.purpose == "media"
    assert entry.cost_total == PRICE
    assert entry.media is not None
    assert (entry.media.kind, entry.media.job_key, entry.media.artifact) == (
        "image",
        req.key,
        result.artifact.digest,
    )
    assert (entry.run_id, entry.stage) == ("r1", "keyframes")
    assert rig.sink.entries == [entry]

    manifest = await rig.artifacts.manifest(result.artifact.digest)
    prov = manifest.provenance
    assert (prov["model"], prov["model_version"], prov["seed"], prov["prompt"]) == (
        "fake-image",
        "v1",
        1,
        "a fox",
    )
    assert (prov["cost"], prov["job_key"]) == ("0.004", req.key)
    assert prov["request"] == req.canonical()

    row = await rig.store.get(req.key)
    assert row is not None
    assert (row.status, row.artifact, row.cost, row.attempts) == (
        JobStatus.SUCCEEDED,
        result.artifact.digest,
        PRICE,
        1,
    )
    assert [type(e) for e in rig.events.events] == [MediaJobStarted, MediaJobFinished]
    started, finished = rig.events.events
    assert isinstance(started, MediaJobStarted)
    assert isinstance(finished, MediaJobFinished)
    assert (started.reason, started.attempt, started.job_key) == ("new", 1, req.key)
    assert (finished.cost, finished.artifact) == (PRICE, result.artifact.digest)
    assert started.span_id == f"job/{req.key[:16]}"
    assert started.parent_span_id == "stage-keyframes"
    assert [e.seq for e in rig.events.events] == [0, 1]


async def test_second_run_is_all_cache_hits_and_costs_nothing(rig: Rig) -> None:
    requests = [image(f"shot {i}") for i in range(3)]
    first = [await rig.run(r, run_id="run-1") for r in requests]
    second = [await rig.run(r, run_id="run-2") for r in requests]
    assert rig.fake.calls == 3
    assert all(r.cache_hit and r.charged == 0 for r in second)
    assert [r.artifact for r in second] == [r.artifact for r in first]
    assert [r.cost for r in second] == [PRICE] * 3  # what it cost when it ran

    run1, run2 = rig.ledger.totals(run_id="run-1"), rig.ledger.totals(run_id="run-2")
    assert (run1.calls, run1.media_calls, run1.cache_hits, run1.cost_total) == (
        3,
        3,
        0,
        PRICE * 3,
    )
    assert (run2.calls, run2.media_calls, run2.cache_hits, run2.cost_total) == (0, 0, 3, 0)
    assert all(e.cache_hit and e.cost_total == 0 for e in rig.ledger.entries[3:])
    hits = rig.events.of_type(MediaJobCacheHit)
    assert len(hits) == 3
    assert all(h.original_cost == PRICE for h in hits)
    text = rig.ledger.render_summary("run-2")
    assert "3 cache hit(s)" in text
    assert "cache_hit" in text
    assert "$0.000000" in text


async def test_concurrent_callers_of_one_key_cause_one_provider_call(tmp_path: Path) -> None:
    release, entered = asyncio.Event(), asyncio.Event()

    async def hold(_: MediaRequest) -> None:
        entered.set()
        await release.wait()

    rig = Rig(tmp_path, on_call=hold)
    req = image()
    tasks = [asyncio.create_task(rig.run(req)) for _ in range(5)]
    await entered.wait()
    await asyncio.sleep(0.01)
    assert rig.fake.calls == 1  # the others wait for the key
    release.set()
    results = await asyncio.gather(*tasks)
    assert rig.fake.calls == 1
    assert len({r.artifact.digest for r in results}) == 1
    assert sorted(r.cache_hit for r in results) == [False, True, True, True, True]
    charges = [e for e in rig.ledger.entries if e.purpose == "media"]
    assert len(charges) == 1
    assert rig.ledger.totals().cost_total == PRICE


async def test_different_keys_run_concurrently(tmp_path: Path) -> None:
    release, all_in = asyncio.Event(), asyncio.Event()

    async def hold(_: MediaRequest) -> None:
        if rig.fake.calls == 3:
            all_in.set()
        await release.wait()

    rig = Rig(tmp_path, on_call=hold)
    tasks = [asyncio.create_task(rig.run(image(f"p{i}"))) for i in range(3)]
    await asyncio.wait_for(all_in.wait(), 5)  # all three are inside the provider at once
    release.set()
    await asyncio.gather(*tasks)
    assert rig.fake.calls == 3


async def test_failed_job_is_recorded_and_retried(tmp_path: Path) -> None:
    failures = [RuntimeError("provider down")]

    def flaky(_: MediaRequest) -> None:
        if failures:
            raise failures.pop()

    rig = Rig(tmp_path, on_call=flaky)
    req = image()
    with pytest.raises(RuntimeError, match="provider down"):
        await rig.run(req)
    row = await rig.store.get(req.key)
    assert row is not None
    assert (row.status, row.attempts) == (JobStatus.FAILED, 1)
    assert row.error is not None
    assert "provider down" in row.error
    assert rig.ledger.entries == ()  # a provider that raised did not charge
    (failed,) = rig.events.of_type(MediaJobFailed)
    assert (failed.error.type, failed.attempt) == ("RuntimeError", 1)

    result = await rig.run(req)
    assert (result.cache_hit, result.attempts, rig.fake.calls) == (False, 2, 2)
    assert rig.events.of_type(MediaJobStarted)[-1].reason == "retry_failed"
    assert len(rig.ledger.entries) == 1


async def test_cancelled_job_stays_running_and_is_reclaimed(tmp_path: Path) -> None:
    entered = asyncio.Event()

    async def hang(_: MediaRequest) -> None:
        entered.set()
        await asyncio.Event().wait()

    rig = Rig(tmp_path, on_call=hang)
    req = image()
    task = asyncio.create_task(rig.run(req))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    row = await rig.store.get(req.key)
    assert row is not None
    assert row.status is JobStatus.RUNNING
    assert rig.events.of_type(MediaJobFailed) == []

    rig.fake.on_call = None
    result = await rig.run(req)
    assert (result.cache_hit, result.attempts) == (False, 2)
    assert rig.events.of_type(MediaJobStarted)[-1].reason == "reclaimed"
    assert len([e for e in rig.ledger.entries if e.purpose == "media"]) == 1


async def test_missing_artifact_is_regenerated(rig: Rig) -> None:
    req = image()
    first = await rig.run(req)
    rig.artifacts.path(first.artifact.digest).unlink()
    again = await rig.run(req)
    assert (again.cache_hit, again.attempts, rig.fake.calls) == (False, 2, 2)
    assert again.artifact.digest == first.artifact.digest
    assert rig.events.of_type(MediaJobStarted)[-1].reason == "artifact_missing"


async def test_budget_is_checked_before_spending_but_not_for_cache_hits(rig: Rig) -> None:
    scope = BudgetScope(
        Budget(max_dollars=PRICE * 2), name="run", dollars=ledger_meter(rig.ledger, run_id="r1")
    )
    done = [await rig.run(image(f"p{i}"), budget=scope) for i in range(2)]
    with pytest.raises(MediaBudgetExceeded) as caught:
        await rig.run(image("p2"), budget=scope)
    assert caught.value.trip.scope == "run"
    assert rig.fake.calls == 2  # nothing spent on the refused job
    assert await rig.store.get(image("p2").key) is None
    (tripped,) = rig.events.of_type(BudgetTripped)
    assert tripped.where == "before_media"
    assert len(rig.events.of_type(MediaJobStarted)) == 2

    hit = await rig.run(image("p0"), budget=scope)  # costs nothing: allowed
    assert hit.cache_hit
    assert hit.artifact == done[0].artifact


async def test_unpriced_model_fails_before_any_charge(rig: Rig) -> None:
    req = image(model="unpriced-model")
    with pytest.raises(PriceNotFoundError):
        await rig.run(req)
    assert rig.ledger.entries == ()
    assert rig.fake.calls == 0
    row = await rig.store.get(req.key)
    assert row is not None
    assert row.status is JobStatus.FAILED


async def test_provider_name_must_match_the_request(rig: Rig) -> None:
    with pytest.raises(ValueError, match="provider"):
        await rig.runner.run(image(provider="elsewhere"), rig.fake)


async def test_runs_without_events_or_labels(rig: Rig) -> None:
    result = await rig.runner.run(image(), rig.fake)
    assert not result.cache_hit
    assert rig.ledger.entries[0].run_id is None


async def test_job_events_round_trip_as_json(rig: Rig) -> None:
    await rig.run(image())
    await rig.run(image())
    for event in rig.events.events:
        assert parse_event(event.model_dump(mode="json")) == event


class SlowPut(FilesystemArtifactStore):
    """An artifact store whose put signals and then waits (to cancel the job there)."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.in_put = asyncio.Event()

    async def put(self, data: bytes, **kw: Any) -> Any:
        self.in_put.set()
        await asyncio.sleep(0.05)
        return await super().put(data, **kw)


@pytest.mark.parametrize("how", ["cancel", "timeout"])
async def test_cancellation_after_the_provider_returned_keeps_the_paid_result(
    tmp_path: Path, how: str
) -> None:
    rig = Rig(tmp_path)
    slow = SlowPut(tmp_path / "slow")
    rig.runner = JobRunner(rig.store, slow, rig.ledger)
    rig.artifacts = slow
    req = image()
    if how == "cancel":
        task = asyncio.create_task(rig.run(req))
        await slow.in_put.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01):
                await rig.run(req)
    row = await rig.store.get(req.key)
    assert row is not None
    assert row.status is JobStatus.SUCCEEDED  # the commit finished despite the cancellation
    assert len(rig.events.of_type(MediaJobFinished)) == 1

    again = await rig.run(req)
    assert again.cache_hit
    assert rig.fake.calls == 1
    charges = [e for e in rig.ledger.entries if e.purpose == "media"]
    assert len(charges) == 1
    assert rig.ledger.totals().cost_total == PRICE


async def test_cancellation_in_a_task_group_keeps_paid_siblings(tmp_path: Path) -> None:
    """A fan-out where one shot fails cancels the others: a sibling whose provider call
    already returned still commits, so the rerun pays only for unfinished shots."""
    rig = Rig(tmp_path)
    slow = SlowPut(tmp_path / "slow")
    rig.runner = JobRunner(rig.store, slow, rig.ledger)

    async def failing() -> None:
        await slow.in_put.wait()
        raise RuntimeError("one shot failed")

    async def fan_out() -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(rig.run(image("paid sibling")))
            group.create_task(failing())

    with pytest.raises(ExceptionGroup):
        await fan_out()
    again = await rig.run(image("paid sibling"))
    assert again.cache_hit
    assert rig.fake.calls == 1
