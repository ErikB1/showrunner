"""Time for the reliability layer: an injectable clock, plus call-scoped context.

:class:`Clock` (``now()`` + ``async sleep()``) is injected into the retry
wrapper, the rate limiter and the circuit breaker, so tests and simulations can
run on virtual time (``kit.testing.clock.ManualClock``). :class:`SystemClock`
is the real one. All components of one stack must share one clock: deadlines
and pauses are absolute times on it.

Call scopes
-----------
Two facts travel down the wrapper stack with a call, in context variables:

* :func:`deadline_scope` / :func:`current_deadline`: the absolute clock time by
  which the call must finish (nested scopes only tighten it). ``RetryingModel``
  sets it from its policy's ``deadline``; ``RateLimitedModel`` bounds its queue
  wait by it and re-clamps ``timeout_s`` after queueing.
* :func:`fallback_scope` / :func:`fallback_available`: whether a route has
  another model to fall back to if this one gives up. ``FallbackRoute`` sets it
  for every model but its last; ``RateLimitedModel`` applies its
  ``fallback_max_wait`` (a short queue bound meant to trigger failover) only
  then.

Both are **bound to the task that opened them**: a task spawned during the call
(which copies the context) does not see them, so nothing leaks into
long-lived background work. Set and reset them within one task step: in an
async generator, do not ``yield`` inside the block.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol

__all__ = [
    "SYSTEM_CLOCK",
    "Clock",
    "SystemClock",
    "current_deadline",
    "deadline_scope",
    "fallback_available",
    "fallback_scope",
]


class Clock(Protocol):
    """Time source for the reliability layer. ``now()`` is monotonic seconds."""

    def now(self) -> float: ...

    async def sleep(self, seconds: float) -> None: ...


class SystemClock:
    """The real clock: ``time.monotonic`` and ``asyncio.sleep``."""

    def now(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds))

    def __repr__(self) -> str:
        return "SystemClock()"


SYSTEM_CLOCK = SystemClock()


def _task() -> object:
    try:
        return asyncio.current_task()
    except RuntimeError:  # no running loop
        return None


_DEADLINE: ContextVar[tuple[float, object] | None] = ContextVar("kit_llm_deadline", default=None)
_FALLBACK: ContextVar[object | None] = ContextVar("kit_llm_fallback", default=None)


def current_deadline() -> float | None:
    """Absolute clock time by which the current call must finish, if one is set."""
    value = _DEADLINE.get()
    return value[0] if value is not None and value[1] is _task() else None


@contextmanager
def deadline_scope(at: float | None) -> Iterator[None]:
    """Set the call deadline to ``at`` (or keep an earlier enclosing one) for the block."""
    outer = current_deadline()
    effective = at if outer is None else (outer if at is None else min(outer, at))
    token = _DEADLINE.set(None if effective is None else (effective, _task()))
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def fallback_available() -> bool:
    """True inside a route call whose current model has another model to fall back to."""
    return _FALLBACK.get() is not None and _FALLBACK.get() is _task()


@contextmanager
def fallback_scope(available: bool) -> Iterator[None]:
    """Declare for the block whether a fallback exists (an enclosing route's fallback
    still counts)."""
    owner = _task() if available or fallback_available() else None
    token = _FALLBACK.set(owner)
    try:
        yield
    finally:
        _FALLBACK.reset(token)
