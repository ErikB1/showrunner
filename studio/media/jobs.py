"""Media calls as idempotent jobs: retries and resumes never pay twice for the same output.

::

    async with open_job_store() as jobs:                      # Postgres (url: env if None)
        runner = JobRunner(jobs, FilesystemArtifactStore("runs/artifacts"), ledger)
        result = await runner.run(request, provider, labels={"run_id": run, "stage": "keyframes"},
                                  budget=run_scope, events=emitter, parent_span_id=span)
        png = await runner.artifacts.get(result.artifact.digest)

The job **key** is :attr:`MediaRequest.key` (sha256 of the canonical request). The job
table holds one row per key: ``running`` / ``succeeded`` / ``failed``, the attempt
count, and for a success the output's artifact digest, media type, cost and provider
metadata. Outputs live in the content-addressed artifact store (:mod:`kit.artifacts`),
with a manifest holding the provenance (request fields, cost, job key).

What :meth:`JobRunner.run` does
-------------------------------
1. A **succeeded** job whose artifact is in the store is a **cache hit**: the provider is
   not called and nothing is charged; the runner records a zero-cost ``cache_hit`` entry
   in the ledger under the caller's labels and emits :class:`MediaJobCacheHit`, so a
   second run of the same requests shows N hits and $0 in its own ledger.
2. Otherwise it takes the key's **exclusive hold** (:meth:`JobStore.exclusive`), waiting
   while another caller (task or process) has it, and looks again: if that caller
   succeeded meanwhile, this is a cache hit too. So concurrent callers of one key cause
   exactly one provider call; the others wait and get its result.
3. Holding the key, it checks the run's **dollar budget** (``budget.check`` on dollars;
   a reached ceiling raises :class:`MediaBudgetExceeded` after a ``BudgetTripped`` event
   with ``where="before_media"``, before anything is spent), marks the job ``running``
   (attempt + 1), emits :class:`MediaJobStarted` and calls
   ``provider.generate(request, idempotency_key=key)``.
4. On success: the charge is recorded in the ledger (:meth:`Ledger.record_media`, once
   per provider call), the bytes go to the artifact store, the job becomes
   ``succeeded``, :class:`MediaJobFinished` is emitted. On an exception: the job becomes
   ``failed`` with the error, :class:`MediaJobFailed` is emitted and the exception
   propagates (a provider that raised is taken not to have charged).

Status rules: a ``failed`` job is retried by the next ``run`` of its key (reason
``retry_failed``). A job found ``running`` while holding its key was left by a holder that
is gone (a killed process, a cancelled task): it is **reclaimed** and re-run (reason
``reclaimed``). A ``succeeded`` job whose artifact has disappeared from the store is
re-run (reason ``artifact_missing``). Cancellation *during* the provider call leaves the
job ``running`` (reclaimable); it is not a failure. Cancellation *after* the provider
returned does not lose the paid result: the runner finishes recording it (ledger,
artifact, job row; shielded from the cancellation), then re-raises ``CancelledError``.

Where a double payment is still possible
----------------------------------------
The provider call and the commit cannot be one transaction. If the process dies after
the provider returned but before the ledger entry is written, the provider has been paid
and nothing records it; the next run calls it again. The runner keeps that window as
small as it can (the ledger entry is written first, right after the call returns, then
the artifact and the job row), and passes the job key as the provider's
**idempotency key**, so a provider whose API deduplicates by key returns the first
result without charging again. For a provider without one the window remains; the
ledger then shows the second call (it was paid), never a phantom. If the process dies
after the ledger entry but before the job row is committed, the next run re-runs the job
and the ledger shows both calls, both paid. Jobs that committed are never paid or
charged again.

The other cases where the provider can be paid twice (the idempotency key is the only
mitigation for each):

* **Cancelled or timed out inside ``generate``** (``asyncio.timeout``, a fan-out sibling
  failing): handled like a kill, the job stays ``running`` and the next run reclaims it
  and calls again, although the provider may already have charged for the first call;
  that first call is not in the ledger.
* **A provider that raises after it charged** (e.g. a read timeout after the server
  accepted the request): the job is ``failed`` with no ledger entry, and the
  ``retry_failed`` run pays again.
* **Storing fails after the charge** (the artifact store or the job-row write raises):
  the charge is in the ledger, the job is marked ``failed``, and the next run pays (and
  records) again.

Budget limit: the check is "ceiling reached?" before each call, as for model calls in
:mod:`kit.runtime.budgets`; a call's cost is only known after it, so concurrent jobs
that pass the check together can overshoot the ceiling by up to one job each.

Stores
------
:class:`JobStore` has two implementations with the same behaviour:
:class:`PostgresJobStore` (cross-process; open with :func:`open_job_store`) and
:class:`MemoryJobStore` (one process, for offline tests). Only the holder of a key's
exclusive hold writes that key's row (``begin`` / ``succeed`` / ``fail``).

Postgres: table ``<schema>.jobs`` (default schema ``media``, created on open). The
exclusive hold is a **session advisory lock** on a 64-bit hash of the key, taken with
``pg_try_advisory_lock`` (polled, so waiting is cancellable) on a dedicated connection
held for the job and closed after it; Postgres drops a dead client's session and with it
the lock, so a killed process never blocks the key, and TCP keepalives (about a minute)
cover a vanished peer. A hash collision between two keys only makes one wait for the
other. Limits, as for the thread lease in :mod:`kit.runtime.checkpoint`: exclusion is
checked when the lock is taken, so a lost lock connection while its holder still runs
lets a second caller in; each running or waiting job holds one connection outside the
pool, so concurrent jobs are bounded by the server's ``max_connections``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from psycopg import AsyncConnection, sql
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from pydantic import JsonValue

from kit.artifacts import ArtifactRef, ArtifactStore, digest_of
from kit.llm.ledger import Ledger, LedgerEntry
from kit.runtime import (
    DATABASE_URL_ENV,
    BudgetKind,
    BudgetScope,
    BudgetTrip,
    BudgetTripped,
    ErrorInfo,
    EventEmitter,
    MediaJobCacheHit,
    MediaJobFailed,
    MediaJobFinished,
    MediaJobStarted,
)
from studio.media.types import GeneratedMedia, MediaProvider, MediaRequest

__all__ = [
    "JobRecord",
    "JobResult",
    "JobRunner",
    "JobStateError",
    "JobStatus",
    "JobStore",
    "MediaBudgetExceeded",
    "MemoryJobStore",
    "PostgresJobStore",
    "open_job_store",
]

log = logging.getLogger(__name__)

StartReason = Literal["new", "retry_failed", "reclaimed", "artifact_missing"]


class JobStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class JobStateError(RuntimeError):
    """A job row was not in the state its holder expected (a lost exclusive hold)."""


class MediaBudgetExceeded(RuntimeError):
    """The run's dollar budget is used up: the job was not started (nothing spent)."""

    def __init__(self, trip: BudgetTrip, key: str) -> None:
        self.trip = trip
        self.key = key
        super().__init__(f"media job {key[:16]} not started: {trip}")


@dataclass(frozen=True)
class JobRecord:
    """One row of the job table."""

    key: str
    status: JobStatus
    kind: str
    provider: str
    model: str
    request: Mapping[str, Any]
    """The canonical request (JSON)."""
    attempts: int
    """Provider calls started for this key so far (across processes)."""
    artifact: str | None = None
    media_type: str | None = None
    cost: Decimal | None = None
    """Dollars the successful call cost."""
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    error: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True)
class JobResult:
    """What :meth:`JobRunner.run` returns."""

    key: str
    artifact: ArtifactRef
    cost: Decimal
    """What generating the output cost when it ran."""
    charged: Decimal
    """What this call charged: ``cost`` for a provider call, 0 for a cache hit."""
    cache_hit: bool
    attempts: int
    metadata: Mapping[str, Any]
    """Provider metadata of the call that produced the output."""
    ledger_entry: LedgerEntry
    """The ledger entry this call wrote (the charge, or the zero-cost cache hit)."""


# =========================================================================== stores


@runtime_checkable
class JobStore(Protocol):
    """The job table (see the module docstring). Writes only under :meth:`exclusive`."""

    async def get(self, key: str) -> JobRecord | None: ...

    def exclusive(self, key: str) -> AbstractAsyncContextManager[None]:
        """Hold ``key`` for the block, waiting while another holder (a task or a process)
        has it. A holder that dies releases it."""
        ...

    async def begin(self, request: MediaRequest) -> JobRecord:
        """Insert the job as ``running`` (attempt 1) or set an existing one ``running``
        with ``attempts + 1`` (clearing a previous result or error)."""
        ...

    async def succeed(
        self,
        key: str,
        *,
        artifact: str,
        media_type: str,
        cost: Decimal,
        metadata: Mapping[str, Any],
    ) -> JobRecord: ...

    async def fail(self, key: str, *, error: str) -> JobRecord: ...


class MemoryJobStore:
    """:class:`JobStore` in this process's memory (offline tests). ``exclusive`` is an
    ``asyncio.Lock`` per key (bound to one event loop)."""

    def __init__(self) -> None:
        self.rows: dict[str, JobRecord] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def get(self, key: str) -> JobRecord | None:
        return self.rows.get(key)

    @asynccontextmanager
    async def exclusive(self, key: str) -> AsyncIterator[None]:
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            yield

    async def begin(self, request: MediaRequest) -> JobRecord:
        now = datetime.now(UTC)
        old = self.rows.get(request.key)
        row = JobRecord(
            key=request.key,
            status=JobStatus.RUNNING,
            kind=request.kind,
            provider=request.provider,
            model=request.model,
            request=request.canonical(),
            attempts=(old.attempts if old else 0) + 1,
            created_at=old.created_at if old else now,
            updated_at=now,
        )
        self.rows[request.key] = row
        return row

    def _running(self, key: str) -> JobRecord:
        row = self.rows.get(key)
        if row is None or row.status is not JobStatus.RUNNING:
            raise JobStateError(f"job {key[:16]} is not running ({row and row.status})")
        return row

    async def succeed(
        self,
        key: str,
        *,
        artifact: str,
        media_type: str,
        cost: Decimal,
        metadata: Mapping[str, Any],
    ) -> JobRecord:
        row = replace(
            self._running(key),
            status=JobStatus.SUCCEEDED,
            artifact=artifact,
            media_type=media_type,
            cost=cost,
            metadata=MappingProxyType(dict(metadata)),
            error=None,
            updated_at=datetime.now(UTC),
        )
        self.rows[key] = row
        return row

    async def fail(self, key: str, *, error: str) -> JobRecord:
        row = replace(
            self._running(key), status=JobStatus.FAILED, error=error, updated_at=datetime.now(UTC)
        )
        self.rows[key] = row
        return row


_SETUP_LOCK_KEY = 0x5352_0003
"""Advisory lock serialising table creation across processes."""
_POLL_MIN_S, _POLL_MAX_S = 0.02, 0.5
_KEEPALIVE_IDLE_S, _KEEPALIVE_INTERVAL_S, _KEEPALIVE_COUNT = 30, 10, 3

_SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS {schema};
CREATE TABLE IF NOT EXISTS {schema}.jobs (
    key         text        PRIMARY KEY,   -- sha256 of the canonical request
    status      text        NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
    kind        text        NOT NULL,
    provider    text        NOT NULL,
    model       text        NOT NULL,
    request     jsonb       NOT NULL,      -- the canonical request
    attempts    integer     NOT NULL,      -- provider calls started for this key
    artifact    text,                      -- sha256 of the output (succeeded)
    media_type  text,
    cost        numeric,                   -- dollars of the successful call
    metadata    jsonb       NOT NULL DEFAULT '{{}}',
    error       text,                      -- last failure
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now(),
    CHECK (status <> 'succeeded'
           OR (artifact IS NOT NULL AND media_type IS NOT NULL AND cost IS NOT NULL))
);
"""


def job_lock_key(schema: str, key: str) -> int:
    """The advisory-lock key (signed 64-bit) of a job."""
    digest = hashlib.blake2b(f"showrunner:media-job:{schema}:{key}".encode(), digest_size=8)
    return int.from_bytes(digest.digest(), "big", signed=True)


def _record(row: Mapping[str, Any]) -> JobRecord:
    return JobRecord(
        key=row["key"],
        status=JobStatus(row["status"]),
        kind=row["kind"],
        provider=row["provider"],
        model=row["model"],
        request=MappingProxyType(dict(row["request"])),
        attempts=row["attempts"],
        artifact=row["artifact"],
        media_type=row["media_type"],
        cost=row["cost"],
        metadata=MappingProxyType(dict(row["metadata"] or {})),
        error=row["error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class PostgresJobStore:
    """:class:`JobStore` in Postgres (see the module docstring). Open it with
    :func:`open_job_store`."""

    def __init__(
        self, pool: AsyncConnectionPool[AsyncConnection[DictRow]], *, url: str, schema: str
    ) -> None:
        self.pool = pool
        self.url = url
        self.schema = schema
        self._table = sql.SQL("{}.jobs").format(sql.Identifier(schema))

    async def _one(self, query: sql.Composed, params: tuple[Any, ...]) -> JobRecord | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(query, params)
            row = await cur.fetchone()
        return _record(row) if row is not None else None

    async def get(self, key: str) -> JobRecord | None:
        return await self._one(
            sql.SQL("SELECT * FROM {} WHERE key = %s").format(self._table), (key,)
        )

    @asynccontextmanager
    async def exclusive(self, key: str) -> AsyncIterator[None]:
        conn = await AsyncConnection.connect(
            self.url,
            autocommit=True,
            keepalives=1,
            keepalives_idle=_KEEPALIVE_IDLE_S,
            keepalives_interval=_KEEPALIVE_INTERVAL_S,
            keepalives_count=_KEEPALIVE_COUNT,
            options=f"-c tcp_keepalives_idle={_KEEPALIVE_IDLE_S} "
            f"-c tcp_keepalives_interval={_KEEPALIVE_INTERVAL_S} "
            f"-c tcp_keepalives_count={_KEEPALIVE_COUNT}",
        )
        async with conn:  # closing the connection releases the lock
            lock_key = job_lock_key(self.schema, key)
            delay = _POLL_MIN_S
            while True:
                cur = await conn.execute("SELECT pg_try_advisory_lock(%s)", (lock_key,))
                row = await cur.fetchone()
                if row and row[0]:
                    break
                await asyncio.sleep(delay)
                delay = min(_POLL_MAX_S, delay * 2)
            yield

    async def begin(self, request: MediaRequest) -> JobRecord:
        row = await self._one(
            sql.SQL(
                "INSERT INTO {t} (key, status, kind, provider, model, request, attempts) "
                "VALUES (%s, 'running', %s, %s, %s, %s, 1) "
                "ON CONFLICT (key) DO UPDATE SET status = 'running', "
                "attempts = {t}.attempts + 1, artifact = NULL, media_type = NULL, "
                "cost = NULL, metadata = '{{}}', error = NULL, updated_at = now() "
                "RETURNING *"
            ).format(t=self._table),
            (
                request.key,
                request.kind,
                request.provider,
                request.model,
                Jsonb(request.canonical()),
            ),
        )
        assert row is not None
        return row

    async def succeed(
        self,
        key: str,
        *,
        artifact: str,
        media_type: str,
        cost: Decimal,
        metadata: Mapping[str, Any],
    ) -> JobRecord:
        row = await self._one(
            sql.SQL(
                "UPDATE {} SET status = 'succeeded', artifact = %s, media_type = %s, "
                "cost = %s, metadata = %s, error = NULL, updated_at = now() "
                "WHERE key = %s AND status = 'running' RETURNING *"
            ).format(self._table),
            (artifact, media_type, cost, Jsonb(dict(metadata)), key),
        )
        if row is None:
            raise JobStateError(f"job {key[:16]} is not running: cannot record its success")
        return row

    async def fail(self, key: str, *, error: str) -> JobRecord:
        row = await self._one(
            sql.SQL(
                "UPDATE {} SET status = 'failed', error = %s, updated_at = now() "
                "WHERE key = %s AND status = 'running' RETURNING *"
            ).format(self._table),
            (error, key),
        )
        if row is None:
            raise JobStateError(f"job {key[:16]} is not running: cannot record its failure")
        return row


@asynccontextmanager
async def open_job_store(
    url: str | None = None, *, schema: str = "media"
) -> AsyncIterator[PostgresJobStore]:
    """Create ``<schema>.jobs`` if needed (serialised across processes) and yield the
    store on a connection pool (``url``, or ``SHOWRUNNER_DATABASE_URL``), closed on exit."""
    url = url or os.environ.get(DATABASE_URL_ENV)
    if not url:
        raise ValueError(f"no database URL: pass url= or set {DATABASE_URL_ENV}")
    async with await AsyncConnection.connect(url) as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SETUP_LOCK_KEY,))
        await conn.execute(sql.SQL(_SCHEMA_SQL).format(schema=sql.Identifier(schema)))
    pool = AsyncConnectionPool(
        url,
        connection_class=AsyncConnection[DictRow],
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    )
    async with pool:
        yield PostgresJobStore(pool, url=url, schema=schema)


# =========================================================================== the runner


class JobRunner:
    """Runs media requests as idempotent jobs (see the module docstring)."""

    def __init__(self, jobs: JobStore, artifacts: ArtifactStore, ledger: Ledger) -> None:
        self.jobs = jobs
        self.artifacts = artifacts
        self.ledger = ledger

    async def run(
        self,
        request: MediaRequest,
        provider: MediaProvider,
        *,
        labels: Mapping[str, str] | None = None,
        budget: BudgetScope | None = None,
        events: EventEmitter | None = None,
        parent_span_id: str | None = None,
    ) -> JobResult:
        """The output of ``request``: from the job table if it already succeeded, else
        from one call of ``provider``.

        ``labels`` label the ledger entry (``run_id`` and ``stage`` at least, so the
        run's totals and a :func:`~kit.runtime.ledger_meter` budget see the charge).
        ``budget``: the scope whose dollar ceilings (and its ancestors') are checked
        before the provider is called. ``events``: the emitter for the job events, with
        span ``job/<key[:16]>`` under ``parent_span_id``.
        """
        if request.provider != provider.name:
            raise ValueError(
                f"request is for provider {request.provider!r}, given {provider.name!r}"
            )
        key = request.key
        job = _Job(self, request, provider, dict(labels or {}), events, parent_span_id)
        row = await self.jobs.get(key)
        if row is not None and row.status is JobStatus.SUCCEEDED:
            hit = await job.cache_hit(row)
            if hit is not None:
                return hit
        async with self.jobs.exclusive(key):
            row = await self.jobs.get(key)
            reason: StartReason = "new"
            if row is not None:
                if row.status is JobStatus.SUCCEEDED:
                    hit = await job.cache_hit(row)
                    if hit is not None:
                        return hit
                    reason = "artifact_missing"
                elif row.status is JobStatus.RUNNING:
                    reason = "reclaimed"
                else:
                    reason = "retry_failed"
            if budget is not None:
                trip = budget.check(frozenset({BudgetKind.DOLLARS}))
                if trip is not None:
                    job.emit(BudgetTripped, trip=trip, where="before_media", job_fields=False)
                    raise MediaBudgetExceeded(trip, key)
            return await job.call(reason)


class _Job:
    """One ``run`` call's state (keeps :meth:`JobRunner.run` readable)."""

    def __init__(
        self,
        runner: JobRunner,
        request: MediaRequest,
        provider: MediaProvider,
        labels: dict[str, str],
        events: EventEmitter | None,
        parent_span_id: str | None,
    ) -> None:
        self.runner = runner
        self.request = request
        self.provider = provider
        self.labels = labels
        self.events = events
        self.parent_span_id = parent_span_id
        self.key = request.key

    def emit(self, cls: type[Any], *, job_fields: bool = True, **fields: Any) -> None:
        if self.events is None:
            return
        if job_fields:
            fields = {
                "job_key": self.key,
                "kind": self.request.kind,
                "provider": self.request.provider,
                "model": self.request.model,
                **fields,
            }
        self.events.emit(
            cls, span_id=f"job/{self.key[:16]}", parent_span_id=self.parent_span_id, **fields
        )

    async def cache_hit(self, row: JobRecord) -> JobResult | None:
        """The stored result (and its zero-cost ledger entry), or None if its artifact is
        gone."""
        assert row.artifact is not None
        assert row.media_type is not None
        assert row.cost is not None
        if not await self.runner.artifacts.exists(row.artifact):
            log.warning(
                "media job %s succeeded but its artifact %s is missing: re-running it",
                self.key[:16],
                row.artifact,
            )
            return None
        manifest = await self.runner.artifacts.manifest(row.artifact)
        entry = self.runner.ledger.record_media(
            provider=self.request.provider,
            model=self.request.model,
            model_version=self.request.model_version,
            kind=self.request.kind,
            job_key=self.key,
            cost=Decimal(0),
            cache_hit=True,
            artifact=row.artifact,
            labels=self.labels,
        )
        self.emit(
            MediaJobCacheHit,
            artifact=row.artifact,
            media_type=row.media_type,
            original_cost=row.cost,
        )
        return JobResult(
            key=self.key,
            artifact=manifest.ref,
            cost=row.cost,
            charged=Decimal(0),
            cache_hit=True,
            attempts=row.attempts,
            metadata=row.metadata,
            ledger_entry=entry,
        )

    async def call(self, reason: StartReason) -> JobResult:
        """Call the provider (the caller holds the key)."""
        jobs = self.runner.jobs
        row = await jobs.begin(self.request)
        self.emit(MediaJobStarted, attempt=row.attempts, reason=reason)
        started = time.monotonic()
        try:
            out = await self.provider.generate(self.request, idempotency_key=self.key)
            if not isinstance(out, GeneratedMedia):
                raise TypeError(f"{self.provider.name}.generate returned {type(out).__name__}")
        except Exception as exc:
            latency = (time.monotonic() - started) * 1000
            try:
                await jobs.fail(self.key, error=f"{type(exc).__name__}: {exc}")
            except Exception:
                log.exception("could not record the failure of media job %s", self.key[:16])
            self.emit(
                MediaJobFailed, attempt=row.attempts, error=ErrorInfo.of(exc), latency_ms=latency
            )
            raise
        latency = (time.monotonic() - started) * 1000
        # The call is paid: finish recording it even if this task is cancelled now (a
        # fan-out sibling failing, a timeout), else the next run would pay again.
        commit = asyncio.ensure_future(self._commit(out, latency, row.attempts))
        try:
            return await asyncio.shield(commit)
        except asyncio.CancelledError:
            while not commit.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.shield(commit)
            if not commit.cancelled() and commit.exception() is not None:
                log.error(
                    "media job %s: storing a paid result failed during cancellation: %r",
                    self.key[:16],
                    commit.exception(),
                )
            raise

    async def _commit(self, out: GeneratedMedia, latency: float, attempt: int) -> JobResult:
        """Record the charge, store the output, mark the job succeeded (in that order)."""
        jobs = self.runner.jobs
        digest = digest_of(out.data)
        # The charge first: from here on the call is paid (see the module docstring).
        entry = self.runner.ledger.record_media(
            provider=self.request.provider,
            model=self.request.model,
            model_version=self.request.model_version,
            kind=self.request.kind,
            job_key=self.key,
            cost=out.cost,
            artifact=digest,
            labels=self.labels,
            latency_ms=latency,
            request_id=_request_id(out),
        )
        try:
            ref = await self.runner.artifacts.put(
                out.data, media_type=out.media_type, provenance=self._provenance(out)
            )
            await jobs.succeed(
                self.key,
                artifact=ref.digest,
                media_type=out.media_type,
                cost=out.cost,
                metadata=out.metadata,
            )
        except Exception as exc:
            with contextlib.suppress(Exception):
                await jobs.fail(self.key, error=f"storing the result: {type(exc).__name__}: {exc}")
            self.emit(MediaJobFailed, attempt=attempt, error=ErrorInfo.of(exc), latency_ms=latency)
            raise
        self.emit(
            MediaJobFinished,
            attempt=attempt,
            artifact=ref.digest,
            media_type=out.media_type,
            cost=out.cost,
            latency_ms=latency,
        )
        return JobResult(
            key=self.key,
            artifact=ref,
            cost=out.cost,
            charged=out.cost,
            cache_hit=False,
            attempts=attempt,
            metadata=out.metadata,
            ledger_entry=entry,
        )

    def _provenance(self, out: GeneratedMedia) -> dict[str, JsonValue]:
        r = self.request
        canonical = r.canonical()
        return {
            "kind": r.kind,
            "provider": r.provider,
            "model": r.model,
            "model_version": r.model_version,
            "seed": r.seed,
            "prompt": r.prompt,
            "negative_prompt": r.negative_prompt,
            "cost": format(out.cost, "f"),
            "currency": self.runner.ledger.currency,
            "job_key": self.key,
            "request": json.loads(json.dumps(canonical)),
            "provider_metadata": dict(out.metadata),
        }


def _request_id(out: GeneratedMedia) -> str | None:
    value = out.metadata.get("request_id")
    return value if isinstance(value, str) else None
