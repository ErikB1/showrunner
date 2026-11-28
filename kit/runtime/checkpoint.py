"""Durable checkpoints in Postgres, and a per-thread run lease across processes.

:func:`postgres_checkpointer` opens LangGraph's async Postgres checkpointer on a
connection pool, creates / migrates its tables (``setup()``), and closes the pool on
exit::

    async with postgres_checkpointer(url) as saver:   # url: SHOWRUNNER_DATABASE_URL if None
        app = agent.compile(saver)
        result = await app.run("task", thread_id="t-1")
    # later, in any process (e.g. after a kill):
    async with postgres_checkpointer(url) as saver:
        result = await agent.compile(saver).resume("t-1", answer)

Serializer
----------
Checkpoints are written and read with LangGraph's JSON-plus serializer in **strict**
mode (:func:`strict_serializer`: no pickle, and msgpack extension types only from
LangGraph's own safe list), so loading a checkpoint never constructs an arbitrary
Python class. The agent loop keeps its whole state as plain JSON, which this serializer
round-trips exactly.

The run lease
-------------
Runs on one thread must be serial. In one process the agent app refuses a second runner
(:class:`ThreadBusyError`); across processes :func:`thread_lease` does it. A run holds a
Postgres **session advisory lock** keyed by a 64-bit hash of the thread id, taken with
``pg_try_advisory_lock`` on a dedicated connection that stays open for the whole run
(:meth:`PostgresCheckpointer.try_thread_lease`). A second runner (another process, or
this process through another checkpointer) does not get the lock and is refused with
``ThreadBusyError``; it never waits. The lock is released when the run ends (the
connection is closed) or when the holding process dies: Postgres drops a dead client's
session and with it its locks, so a killed run never blocks the thread. TCP keepalives
on the lease connection (both ends, about a minute) make a vanished client's session,
and so its lock, go away without waiting for the server's default keepalive (hours). A
hash collision between two thread ids can only refuse a run, never let two run at once.

**Limits.** The lease is checked when it is taken, not continuously: if the lease
connection is lost while its holder is still running (``pg_terminate_backend``,
``idle_session_timeout``, a proxy dropping an idle connection), exclusion is lost and a
second runner can take the thread. Each active run, and each sub-agent child run on a
leasing checkpointer, holds one dedicated connection outside the pool, so concurrent
runs are bounded by the server's ``max_connections``.

The agent app takes the lease automatically (through :func:`thread_lease`); other
runners of a graph on this checkpointer, such as a plain LangGraph pipeline, wrap their
run in ``async with thread_lease(checkpointer, thread_id):``. For a checkpointer without
lease support (``InMemorySaver``) it does nothing.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any, Protocol, runtime_checkable

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

__all__ = [
    "DATABASE_URL_ENV",
    "PostgresCheckpointer",
    "ThreadBusyError",
    "ThreadLeasing",
    "postgres_checkpointer",
    "strict_serializer",
    "thread_lease",
    "thread_lease_key",
]

DATABASE_URL_ENV = "SHOWRUNNER_DATABASE_URL"
"""Environment variable holding the database URL (``postgresql://user:pw@host:port/db``)."""

_SETUP_LOCK_KEY = 0x5352_0001
"""Advisory lock serialising ``setup()`` (table creation / migrations) across processes
that open the checkpointer at the same time."""

_SETUP_POLL_S = 0.05

_KEEPALIVE_IDLE_S, _KEEPALIVE_INTERVAL_S, _KEEPALIVE_COUNT = 30, 10, 3
"""TCP keepalives of a lease connection: a vanished peer is noticed in about a minute."""


class ThreadBusyError(RuntimeError):
    """Another run / resume is already active on this thread: in this process, or (with a
    leasing checkpointer such as the Postgres one) in another process. Runs on one thread
    must be serial."""


@runtime_checkable
class ThreadLeasing(Protocol):
    """A checkpointer that can lease a thread to one runner at a time."""

    def try_thread_lease(self, thread_id: str) -> AbstractAsyncContextManager[bool]:
        """Hold the thread for the ``async with`` block; yields False (holding nothing)
        when another runner has it."""
        ...


@asynccontextmanager
async def thread_lease(checkpointer: object, thread_id: str) -> AsyncIterator[None]:
    """Hold ``checkpointer``'s cross-process run lease on the thread for the block, or
    raise :class:`ThreadBusyError` if another runner holds it. Does nothing for a
    checkpointer without lease support (not :class:`ThreadLeasing`)."""
    if not isinstance(checkpointer, ThreadLeasing):
        yield
        return
    async with checkpointer.try_thread_lease(thread_id) as held:
        if not held:
            raise ThreadBusyError(
                f"thread {thread_id!r} already has an active run in another process (or "
                "through another checkpointer); wait for it to finish (a second runner "
                "could act on stale state)"
            )
        yield


def strict_serializer() -> JsonPlusSerializer:
    """LangGraph's serializer without pickle and with only its safe msgpack types."""
    return JsonPlusSerializer(allowed_msgpack_modules=None)


def thread_lease_key(thread_id: str) -> int:
    """The advisory-lock key (signed 64-bit) of a thread."""
    digest = hashlib.blake2b(f"showrunner:thread:{thread_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


async def _try_lock(conn: AsyncConnection[Any], key: int) -> bool:
    cur = await conn.execute("SELECT pg_try_advisory_lock(%s)", (key,))
    row = await cur.fetchone()
    return bool(row and row[0])


class PostgresCheckpointer(AsyncPostgresSaver):
    """LangGraph's :class:`AsyncPostgresSaver` plus a per-thread run lease
    (:meth:`try_thread_lease`; use it through :func:`thread_lease`). Open it with
    :func:`postgres_checkpointer`."""

    def __init__(self, pool: AsyncConnectionPool[AsyncConnection[DictRow]], url: str) -> None:
        super().__init__(pool, serde=strict_serializer())
        self.url = url

    @asynccontextmanager
    async def try_thread_lease(self, thread_id: str) -> AsyncIterator[bool]:
        """Try to take the thread's advisory lock on a dedicated connection (with TCP
        keepalives), held until the block exits (closing the connection releases it).
        Never waits: yields False when another session holds the lock."""
        conn = await AsyncConnection.connect(
            self.url,
            autocommit=True,
            # client side (libpq) ...
            keepalives=1,
            keepalives_idle=_KEEPALIVE_IDLE_S,
            keepalives_interval=_KEEPALIVE_INTERVAL_S,
            keepalives_count=_KEEPALIVE_COUNT,
            # ... and server side, which is what drops a vanished client's session (and
            # with it the lock) instead of after the server default (hours)
            options=f"-c tcp_keepalives_idle={_KEEPALIVE_IDLE_S} "
            f"-c tcp_keepalives_interval={_KEEPALIVE_INTERVAL_S} "
            f"-c tcp_keepalives_count={_KEEPALIVE_COUNT}",
        )
        async with conn:
            yield await _try_lock(conn, thread_lease_key(thread_id))


@asynccontextmanager
async def postgres_checkpointer(url: str | None = None) -> AsyncIterator[PostgresCheckpointer]:
    """Open the checkpointer on a connection pool (``url``, or the
    ``SHOWRUNNER_DATABASE_URL`` environment variable), run ``setup()`` once (serialised
    across processes), and close the pool on exit."""
    url = url or os.environ.get(DATABASE_URL_ENV)
    if not url:
        raise ValueError(f"no database URL: pass url= or set {DATABASE_URL_ENV}")
    pool = AsyncConnectionPool(
        url,
        connection_class=AsyncConnection[DictRow],
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    )
    async with pool:
        saver = PostgresCheckpointer(pool, url)
        # A session lock on its own connection, taken by polling: the migrations include
        # CREATE INDEX CONCURRENTLY, which waits for every open transaction, and a
        # blocking pg_advisory_lock() is one (an undetectable deadlock with the holder).
        async with await AsyncConnection.connect(url, autocommit=True) as lock:
            while not await _try_lock(lock, _SETUP_LOCK_KEY):  # noqa: ASYNC110 (a DB lock)
                await asyncio.sleep(_SETUP_POLL_S)
            await saver.setup()  # closing the connection releases the lock
        yield saver
