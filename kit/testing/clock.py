"""``ManualClock``: deterministic virtual time for tests and simulations.

Implements :class:`kit.llm.clock.Clock`; never sleeps for real.

``autojump=True`` (default): whenever every task on the event loop is
blocked, time jumps to the earliest pending ``sleep`` deadline and wakes it
(like ``trio``'s autojump clock). Sequential and concurrent code then runs at
full speed with exact virtual timings; a test moves time itself with
``await clock.advance(dt)`` (equivalent to sleeping ``dt``).

``autojump=False``: time moves only through ``await clock.advance(dt)``, which
wakes due sleepers in deadline order, letting each settle before the next. Use
it to inspect state "between" instants (who is still waiting).

``sleeps`` records every duration passed to :meth:`ManualClock.sleep` (not
``advance``).

Limits (it is a test helper, not production code):

* "Blocked" means the event loop's ready queue is empty after a yield. It reads
  CPython's private ``loop._ready``; on loops without it (uvloop) it falls back
  to yielding a fixed 200 times, and it also gives up waiting after 10,000
  yields (a busy loop), so in those cases time may jump while tasks are still
  runnable.
* Waiting on anything outside the loop's ready queue (a real ``asyncio.sleep``,
  e.g. ``ScriptedModel(delay_s=...)``, threads, real I/O) counts as blocked:
  virtual time jumps past it.
* A deadline is always at least one float step after ``now``, so sub-resolution
  sleeps at large clock values (e.g. an epoch-like start) still move time.
"""

from __future__ import annotations

import asyncio
import heapq
import math
from typing import Any

__all__ = ["ManualClock"]


class ManualClock:
    """Deterministic virtual clock; see the module docstring."""

    _SETTLE_LIMIT = 10_000
    _SETTLE_FALLBACK = 200

    def __init__(self, start: float = 0.0, *, autojump: bool = True) -> None:
        self._now = float(start)
        self.autojump = autojump
        self.sleeps: list[float] = []
        self._heap: list[tuple[float, int, asyncio.Future[None]]] = []
        self._seq = 0
        self._driver: asyncio.Task[None] | None = None

    def __repr__(self) -> str:
        return f"ManualClock(now={self._now!r}, autojump={self.autojump})"

    def now(self) -> float:
        return self._now

    @property
    def pending(self) -> int:
        """Number of sleepers not yet woken."""
        return sum(1 for _, _, f in self._heap if not f.done())

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        await self._sleep(seconds)

    async def advance(self, seconds: float) -> None:
        """Move virtual time forward by ``seconds``, waking due sleepers in order."""
        if seconds < 0:
            raise ValueError("cannot move time backwards")
        if self.autojump:
            await self._sleep(seconds)
            return
        target = self._now + seconds
        while True:
            await self._settle()
            self._drop_done()
            if not self._heap or self._heap[0][0] > target:
                break
            self._wake_due(self._heap[0][0])
        self._now = max(self._now, target)
        await self._settle()

    async def _sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._seq += 1
        due = max(self._now + seconds, math.nextafter(self._now, math.inf))
        heapq.heappush(self._heap, (due, self._seq, future))
        if self.autojump and (self._driver is None or self._driver.done()):
            self._driver = asyncio.ensure_future(self._drive())
        await future  # a cancelled sleeper cancels the future; it is skipped on wake

    def _drop_done(self) -> None:
        while self._heap and self._heap[0][2].done():
            heapq.heappop(self._heap)

    def _wake_due(self, at: float) -> None:
        self._now = max(self._now, at)
        while self._heap and self._heap[0][0] <= self._now:
            _, _, future = heapq.heappop(self._heap)
            if not future.done():
                future.set_result(None)

    async def _drive(self) -> None:
        while True:
            await self._settle()
            self._drop_done()
            if not self._heap:
                return
            self._wake_due(self._heap[0][0])

    async def _settle(self) -> None:
        """Yield until no other task is runnable (the loop's ready queue is empty)."""
        ready: Any = getattr(asyncio.get_running_loop(), "_ready", None)
        limit = self._SETTLE_LIMIT if ready is not None else self._SETTLE_FALLBACK
        for _ in range(limit):
            await asyncio.sleep(0)
            if ready is not None and not ready:
                return
