"""Client-side token-bucket rate limiting per provider (and optionally per model).

Why client-side
---------------
Providers enforce requests-per-minute (RPM) and tokens-per-minute (TPM) limits
with token buckets and answer 429 when exceeded. Staying under them ourselves
turns bursts of concurrent calls (parallel storyboard subagents, eval runs)
into short, fair queues instead of a storm of 429s and backoff sleeps.

The bucket
----------
Each :class:`RateLimiter` has up to two buckets, one for requests (each call
costs 1) and one for tokens (each call costs its estimated tokens). A bucket
refills continuously at ``per_minute / 60`` units per second up to its
capacity (``burst``, default = the per-minute limit, i.e. a full minute's
worth may be spent at once, which is how providers document their buckets).
A call proceeds when **both** buckets can pay for it, and takes from both
atomically.

* A call costing more than a bucket's capacity proceeds once the bucket is
  full and drives it negative ("debt"), so oversized requests are possible
  but pay for themselves before anything else runs.
* **Fair FIFO waiting**: callers are served strictly in arrival order; only
  the head of the queue checks the buckets and sleeps until it can be paid.
  A large request therefore delays the small ones behind it, but can never be
  starved by them. The head is woken early when capacity comes back (a
  refund) or the situation changes (a pause). Waiters behind the head just
  wait for their turn: they cost nothing while queued.
* **Cancellation-safe**: capacity is taken synchronously at the moment a
  waiter is admitted, never before; a waiter cancelled while queued (or
  while sleeping at the head) is removed and wakes the next one, having
  consumed nothing. If a caller holding several limiters is cancelled while
  waiting for a later one, the earlier reservations are refunded.
* **Pause**: :meth:`RateLimiter.pause` blocks admissions until a point in
  time. :class:`RateLimitedModel` calls it when the provider answers
  ``RateLimitError`` (with ``retry_after``, capped by ``max_pause``), so every
  concurrent caller of that provider stops sending, not just the one that got
  the 429.
* Time comes from an injectable :class:`~kit.llm.clock.Clock`.

Token estimate and reconciliation
---------------------------------
The token cost must be known *before* the call, so it is estimated with a
``TokenEstimator`` (``Callable[[Request], int]``). The default,
:func:`estimate_request_tokens`, is the chars/4 heuristic over the system
prompt, message text, tool-call arguments, tool results, tool definitions and
output schema, plus a flat 1,600 tokens per image (about a 1-megapixel image;
counting base64 characters would overcharge by orders of magnitude). It
estimates **input only**: output length is unknown up front. Real token
counting arrives with ``kit/context``; pass it as ``estimator=``.

After the call the reservation is **reconciled** with actual usage
(``usage_cost(response.usage)``, default ``Usage.total_tokens`` = input incl.
cache + output): an over-estimate is refunded, an under-estimate (always the
case for output tokens) is charged as debt that later callers wait out. So
the bucket converges on real usage even though the estimate is crude. A
structured-output repair call is charged as an extra request. A stream that
breaks or is abandoned is reconciled with the last usage snapshot it
reported; a call that fails before any usage is known keeps its estimate
(the provider may have counted it), except an ``UnsupportedCapability``
refusal, which is refunded (nothing was sent).

Capability checks first
-----------------------
:class:`RateLimitedModel` runs the adapter's ``check()`` (capabilities and
provider-specific combinations, via :func:`kit.llm.retry.preflight`) **before**
acquiring, so a request the model cannot serve neither queues nor consumes
capacity, and always surfaces as ``UnsupportedCapability``.

Bounded waiting
---------------
``acquire(max_wait=...)`` bounds the time a caller may spend queued,
**wherever it is in the queue**:

* a call whose predicted wait (queue ahead, bucket levels, pause) already
  exceeds it fails at once with :class:`RateLimitWaitError` (an O(1)
  prediction from running queue totals);
* when the outlook worsens (a pause, or reconciliation debt larger than the
  smallest slack any bounded waiter had) one pass over the queue, with a
  running sum of the demand ahead, fails the waiters that can no longer make
  it; others are not woken;
* in any case a waiter fails when its own ``max_wait`` has elapsed (one timer
  per bounded waiter, armed once).

:class:`RateLimitedModel` decides the bound per call: ``max_wait`` always;
``fallback_max_wait`` only when the call's route has another model to fall
back to (:func:`kit.llm.clock.fallback_available`), since a short queue bound
exists to trigger failover; and always the call deadline
(:func:`kit.llm.clock.current_deadline`, set by ``RetryingModel``). The bound
covers the total time across all of a call's limiters (provider and model).
A call whose deadline passed while it queued is refused, not sent; otherwise
the request's ``timeout_s`` is re-clamped to the time left. The error is
not retryable, is ``fallback_ok`` and never trips a breaker: waiting is not a
provider failure.

Observability
-------------
An optional ``LimiterObserver`` receives :class:`LimiterEvent` s:
``admitted`` (with the time ``waited``), ``gave_up`` and ``cancelled`` (time
waited until then), ``paused`` (``until``) and ``pause_ended`` (``at`` = the
end of the pause; reported at the limiter's next acquire or pause after it
ended). Observers are called through :func:`kit.llm.retry.notify`: one that
raises is logged and never fails a call or loses capacity.

Sharing
-------
:class:`RateLimiterRegistry` hands every model of a provider the same
limiter (provider limits are per organisation/key, not per adapter object),
plus an optional per-model limiter where the provider limits per model; a
call then acquires both, provider first.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from kit.llm.adapters.base import ChatModel
from kit.llm.clock import SYSTEM_CLOCK, Clock, current_deadline, fallback_available
from kit.llm.errors import LLMError, RateLimitError, UnsupportedCapability
from kit.llm.retry import Wrapper, next_event, notify, preflight
from kit.llm.streaming import MessageEnd, StreamEvent, StreamRestart, UsageUpdate
from kit.llm.types import (
    ImageBlock,
    ReasoningBlock,
    Request,
    Response,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    Usage,
    dumps_json,
)

__all__ = [
    "DEFAULT_MAX_PAUSE",
    "LimiterEvent",
    "LimiterObserver",
    "RateLimitWaitError",
    "RateLimitedModel",
    "RateLimiter",
    "RateLimiterRegistry",
    "RateLimits",
    "Reservation",
    "TokenEstimator",
    "UsageCost",
    "chars_per_token_estimator",
    "estimate_request_tokens",
    "total_tokens",
]

_EPS = 1e-9
_DEBT_TOLERANCE = 0.01
"""Seconds of reconciliation debt the slack floor may go below zero before a re-check:
small debts don't rescan a saturated queue (each waiter's own timer still enforces its
bound, so a fast-fail is at most this late)."""

DEFAULT_MAX_PAUSE = 60.0
"""Default cap on a pause triggered by a provider 429 (= ``RetryPolicy.max_retry_after``)."""

TokenEstimator = Callable[[Request], int]
"""Up-front token estimate for a request (charged to the TPM bucket before the call)."""

UsageCost = Callable[[Usage], int]
"""Tokens a finished call actually cost against the TPM limit."""


def total_tokens(usage: Usage) -> int:
    """Default :data:`UsageCost`: all input (incl. cache reads/writes) plus output."""
    return usage.total_tokens


def chars_per_token_estimator(
    chars_per_token: float = 4.0, *, image_tokens: int = 1_600
) -> TokenEstimator:
    """A :data:`TokenEstimator` using a characters-per-token ratio (see module doc)."""
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be > 0")

    def estimate(request: Request) -> int:
        chars = len(request.system or "")
        images = 0
        for tool in request.tools:
            chars += len(tool.name) + len(tool.description) + len(dumps_json(tool.parameters))
        if request.output_schema is not None:
            chars += len(dumps_json(request.output_schema.json_schema))
        for message in request.messages:
            for block in message.content:
                if isinstance(block, TextBlock | ReasoningBlock):
                    chars += len(block.text)
                elif isinstance(block, ToolCallBlock):
                    chars += len(block.name)
                    chars += len(block.arguments_text or dumps_json(block.arguments))
                elif isinstance(block, ToolResultBlock):
                    for part in block.content:
                        if isinstance(part, TextBlock):
                            chars += len(part.text)
                        else:
                            images += 1
                elif isinstance(block, ImageBlock):
                    images += 1
        return math.ceil(chars / chars_per_token) + images * image_tokens

    return estimate


estimate_request_tokens: TokenEstimator = chars_per_token_estimator()
"""Default estimator: chars/4 over the request's text, 1,600 tokens per image."""


class RateLimitWaitError(LLMError):
    """The rate-limit wait would exceed ``max_wait`` (or the call deadline). Raised
    locally, before any provider call.

    ``waited``: seconds already spent queued; ``needed``: predicted further wait (an
    upper bound when a queued caller's time ran out; also ``retry_after``);
    ``max_wait``: the bound that was applied.
    """

    retryable = False
    fallback_ok = True
    trips_breaker = False

    def __init__(
        self,
        message: str = "",
        *,
        waited: float = 0.0,
        needed: float = 0.0,
        max_wait: float = 0.0,
        **kw: Any,
    ) -> None:
        kw.setdefault("retry_after", needed)
        super().__init__(message, **kw)
        self.waited = waited
        self.needed = needed
        self.max_wait = max_wait


# =========================================================================== buckets


class _Bucket:
    def __init__(self, per_minute: float, burst: float | None, now: float) -> None:
        self.rate = per_minute / 60.0
        self.capacity = float(burst if burst is not None else per_minute)
        self.level = self.capacity
        self.updated = now

    def refill(self, now: float) -> None:
        if now > self.updated:
            self.level = min(self.capacity, self.level + (now - self.updated) * self.rate)
            self.updated = now

    def predicted_wait(self, demand_ahead: float, cost: float, paused: float = 0.0) -> float:
        """Seconds until the queue ahead and then ``cost`` have been paid, if nothing is
        admitted for the first ``paused`` seconds (the bucket refills only to capacity
        meanwhile)."""
        level = min(self.capacity, self.level + paused * self.rate) if paused > 0 else self.level
        deficit = demand_ahead + min(cost, self.capacity) - level
        return paused + (0.0 if deficit <= _EPS else deficit / self.rate)

    def adjust(self, delta: float) -> None:
        """Give back (``delta > 0``) or charge more (``delta < 0``)."""
        self.level = min(self.capacity, self.level + delta)


@dataclass(frozen=True)
class RateLimits:
    """Limits for one provider or model. ``None`` = not limited on that axis."""

    requests_per_minute: float | None = None
    tokens_per_minute: float | None = None
    request_burst: float | None = None
    """Bucket capacity for requests (default: ``requests_per_minute``)."""
    token_burst: float | None = None
    """Bucket capacity for tokens (default: ``tokens_per_minute``)."""

    def __post_init__(self) -> None:
        for rate, burst, name in (
            (self.requests_per_minute, self.request_burst, "request"),
            (self.tokens_per_minute, self.token_burst, "token"),
        ):
            if rate is not None and rate <= 0:
                raise ValueError(f"{name}s_per_minute must be > 0")
            if burst is not None and rate is None:
                raise ValueError(f"{name}_burst needs {name}s_per_minute")
            if burst is not None and burst <= 0:
                raise ValueError(f"{name}_burst must be > 0")


@dataclass(frozen=True)
class LimiterEvent:
    """What a limiter did; see the module docstring ("Observability")."""

    action: Literal["admitted", "gave_up", "cancelled", "paused", "pause_ended"]
    limiter: str
    at: float
    """Clock time of the event (for ``pause_ended``: when the pause ended)."""
    waited: float = 0.0
    """Seconds the caller spent queued (``admitted`` / ``gave_up`` / ``cancelled``)."""
    tokens: float = 0.0
    """Token cost of the call."""
    queued: int = 0
    """Callers still queued after this event."""
    until: float | None = None
    """End of the pause (``paused``)."""


LimiterObserver = Callable[[LimiterEvent], None]


@dataclass(eq=False)
class _Waiter:
    cost: float
    give_up_at: float | None
    wake: asyncio.Future[None]
    doomed: float | None = None
    """Set by a re-check: the predicted further wait that no longer fits."""
    expired: bool = False
    """Set by the waiter's give-up timer."""
    timer: asyncio.Task[None] | None = None


@dataclass
class Reservation:
    """Capacity taken from one limiter for one call; settle it once with :meth:`reconcile`."""

    limiter: RateLimiter
    tokens: float
    requests: float = 1.0
    settled: bool = field(default=False)

    def reconcile(self, *, tokens: float | None = None, requests: float | None = None) -> None:
        """Replace the reserved amounts by actual ones (None = keep the reservation)."""
        if self.settled:
            return
        self.settled = True
        self.limiter._adjust(
            requests=self.requests - (self.requests if requests is None else requests),
            tokens=self.tokens - (self.tokens if tokens is None else tokens),
        )

    def refund(self) -> None:
        """The call never happened: give everything back."""
        self.reconcile(tokens=0, requests=0)


# =========================================================================== limiter


class RateLimiter:
    """Async token-bucket limiter with RPM and TPM buckets; see the module docstring."""

    def __init__(
        self,
        limits: RateLimits | None = None,
        *,
        clock: Clock | None = None,
        name: str = "",
        observer: LimiterObserver | None = None,
    ) -> None:
        self.limits = limits or RateLimits()
        self.clock: Clock = clock or SYSTEM_CLOCK
        self.name = name
        self.observer = observer
        now = self.clock.now()
        lim = self.limits
        self._requests = (
            _Bucket(lim.requests_per_minute, lim.request_burst, now)
            if lim.requests_per_minute is not None
            else None
        )
        self._tokens = (
            _Bucket(lim.tokens_per_minute, lim.token_burst, now)
            if lim.tokens_per_minute is not None
            else None
        )
        self._queue: deque[_Waiter] = deque()
        self._queued_cost = 0.0
        self._slack_floor = math.inf
        """Lower bound on any bounded waiter's slack (seconds it could still afford to
        lose); debt smaller than this cannot fail anyone, so no re-check is needed."""
        self._paused_until = -math.inf
        self._pause_reported = True  # no pause outstanding

    def __repr__(self) -> str:
        return f"RateLimiter({self.name!r}, {self.limits!r})"

    # -- introspection
    @property
    def waiting(self) -> int:
        """Callers queued (including the head that is sleeping for capacity)."""
        return len(self._queue)

    @property
    def paused_until(self) -> float | None:
        """End of the current pause, or None if not paused."""
        return self._paused_until if self._paused_until > self.clock.now() else None

    def available(self) -> tuple[float | None, float | None]:
        """Current ``(requests, tokens)`` levels (None = unlimited axis). May be negative."""
        now = self.clock.now()
        out: list[float | None] = []
        for bucket in (self._requests, self._tokens):
            if bucket is None:
                out.append(None)
            else:
                bucket.refill(now)
                out.append(bucket.level)
        return out[0], out[1]

    # -- events
    def _emit(self, action: Any, **kw: Any) -> None:
        if self.observer is not None:
            kw.setdefault("at", self.clock.now())
            notify(
                self.observer,
                LimiterEvent(action=action, limiter=self.name, queued=len(self._queue), **kw),
            )

    def _note_pause_end(self, now: float) -> None:
        if not self._pause_reported and now >= self._paused_until:
            self._pause_reported = True
            self._emit("pause_ended", at=self._paused_until)

    # -- control
    def pause(self, seconds: float) -> None:
        """Admit nothing for ``seconds`` from now (extends, never shortens, a pause).
        Bounded waiters that can no longer make it fail at once."""
        if seconds <= 0:
            return
        now = self.clock.now()
        self._note_pause_end(now)
        until = now + seconds
        if until <= self._paused_until:
            return
        self._paused_until = until
        self._pause_reported = False
        self._emit("paused", until=until)
        self._recheck()

    # -- prediction
    def _refill(self, now: float) -> None:
        for bucket in (self._requests, self._tokens):
            if bucket is not None:
                bucket.refill(now)

    def _predict(self, n_ahead: int, cost_ahead: float, cost: float, paused: float) -> float:
        """Predicted wait behind ``n_ahead`` callers costing ``cost_ahead`` tokens in total
        (buckets already refilled; ``paused`` = remaining pause). With nobody ahead this is
        the head's exact wait."""
        wait = paused
        if self._requests is not None:
            wait = max(wait, self._requests.predicted_wait(float(n_ahead), 1.0, paused))
        if self._tokens is not None:
            wait = max(wait, self._tokens.predicted_wait(cost_ahead, cost, paused))
        return wait

    def _recheck(self) -> None:
        """One pass over the queue: fail (wake) bounded waiters that can no longer make
        it, recompute the slack floor, wake the head."""
        now = self.clock.now()
        self._refill(now)
        paused = max(0.0, self._paused_until - now)
        floor = math.inf
        n = 0
        demand = 0.0
        for w in self._queue:
            if w.doomed is not None:
                continue  # leaving: its demand no longer counts
            if w.give_up_at is not None:
                predicted = self._predict(n, demand, w.cost, paused)
                slack = (w.give_up_at - now) - predicted
                if slack < -_EPS:
                    w.doomed = predicted
                    self._wake(w)
                    continue
                floor = min(floor, slack)
            n += 1
            demand += w.cost
        self._slack_floor = floor
        self._wake_head()

    # -- capacity
    def _take(self, cost: float) -> None:
        if self._requests is not None:
            self._requests.level -= 1.0
        if self._tokens is not None:
            self._tokens.level -= cost

    def _adjust(self, *, requests: float, tokens: float) -> None:
        """Give back (positive) or charge more (negative) requests / tokens."""
        now = self.clock.now()
        debt = 0.0  # seconds every waiter's predicted wait may have grown by
        for bucket, delta in ((self._requests, requests), (self._tokens, tokens)):
            if bucket is None or not delta:
                continue
            bucket.refill(now)
            bucket.adjust(delta)
            if delta < 0:
                debt = max(debt, -delta / bucket.rate)
        if debt:
            self._slack_floor -= debt
            if self._slack_floor < -_DEBT_TOLERANCE:
                self._recheck()
        else:
            self._wake_head()  # a refund: the head may go sooner

    # -- waking
    def _wake(self, waiter: _Waiter) -> None:
        if not waiter.wake.done():
            waiter.wake.set_result(None)

    def _wake_head(self) -> None:
        if self._queue:
            self._wake(self._queue[0])

    async def _park(self, waiter: _Waiter, seconds: float | None) -> None:
        """Wait until woken, or (head only) until ``seconds`` elapse on the clock."""
        waiter.wake = asyncio.get_running_loop().create_future()
        if seconds is None:
            await waiter.wake
            return
        timer = asyncio.ensure_future(self.clock.sleep(seconds))
        try:
            await asyncio.wait({timer, waiter.wake}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not timer.done():
                timer.cancel()

    async def _expire(self, waiter: _Waiter, seconds: float) -> None:
        await self.clock.sleep(seconds)
        waiter.expired = True
        self._wake(waiter)

    # -- queue
    def _enqueue(self, waiter: _Waiter) -> None:
        self._queue.append(waiter)
        self._queued_cost += waiter.cost

    def _remove(self, waiter: _Waiter) -> None:
        if self._queue and self._queue[0] is waiter:
            self._queue.popleft()
        else:
            try:
                self._queue.remove(waiter)  # identity comparison (eq=False)
            except ValueError:
                return  # already removed
        self._queued_cost -= waiter.cost
        if not self._queue:
            self._queued_cost = 0.0
            self._slack_floor = math.inf
        self._wake_head()

    # -- acquire
    async def acquire(self, tokens: float = 0, *, max_wait: float | None = None) -> Reservation:
        """Wait (FIFO) until one request costing ``tokens`` may be sent, then take it.

        Raises :class:`RateLimitWaitError` if the wait would exceed ``max_wait``.
        """
        cost = max(0.0, float(tokens))
        start = self.clock.now()
        self._note_pause_end(start)
        give_up_at = None
        if max_wait is not None:
            max_wait = max(0.0, max_wait)
            self._refill(start)
            predicted = self._predict(
                len(self._queue), self._queued_cost, cost, max(0.0, self._paused_until - start)
            )
            if predicted > max_wait + _EPS:
                raise self._give_up(None, cost, start, predicted, max_wait)
            give_up_at = start + max_wait
            self._slack_floor = min(self._slack_floor, max_wait - predicted)
        waiter = _Waiter(
            cost=cost,
            give_up_at=give_up_at,
            wake=asyncio.get_running_loop().create_future(),
        )
        self._enqueue(waiter)
        if max_wait is not None:
            waiter.timer = asyncio.ensure_future(self._expire(waiter, max_wait))
        try:
            while True:
                now = self.clock.now()
                if waiter.doomed is not None:
                    assert max_wait is not None
                    raise self._give_up(waiter, cost, start, waiter.doomed, max_wait)
                if self._queue[0] is waiter:
                    self._note_pause_end(now)
                    self._refill(now)
                    wait = self._predict(0, 0.0, cost, max(0.0, self._paused_until - now))
                    if wait <= _EPS:
                        self._take(cost)
                        self._remove(waiter)
                        self._emit("admitted", waited=now - start, tokens=cost)
                        return Reservation(self, tokens=cost)
                    if give_up_at is not None and (
                        waiter.expired or now + wait > give_up_at + _EPS
                    ):
                        assert max_wait is not None
                        raise self._give_up(waiter, cost, start, wait, max_wait)
                    await self._park(waiter, wait)
                elif waiter.expired:  # needed: as if everyone else were ahead (an upper bound)
                    assert max_wait is not None
                    self._refill(now)
                    needed = self._predict(
                        len(self._queue) - 1,
                        self._queued_cost - cost,
                        cost,
                        max(0.0, self._paused_until - now),
                    )
                    raise self._give_up(waiter, cost, start, needed, max_wait)
                else:
                    await self._park(waiter, None)
        except BaseException as exc:
            self._remove(waiter)
            if not isinstance(exc, RateLimitWaitError):
                self._emit("cancelled", waited=self.clock.now() - start, tokens=cost)
            raise
        finally:
            if waiter.timer is not None:
                waiter.timer.cancel()

    def _give_up(
        self, waiter: _Waiter | None, cost: float, start: float, needed: float, max_wait: float
    ) -> RateLimitWaitError:
        now = self.clock.now()
        waited = now - start
        if waiter is not None:
            self._remove(waiter)
        self._emit("gave_up", waited=waited, tokens=cost)
        label = f" {self.name!r}" if self.name else ""
        return RateLimitWaitError(
            f"rate limiter{label}: needs {needed:.2f}s more after waiting {waited:.2f}s, "
            f"exceeding max_wait {max_wait:.2f}s",
            waited=waited,
            needed=needed,
            max_wait=max_wait,
        )


# =========================================================================== registry


class RateLimiterRegistry:
    """One shared limiter per provider (and per model where configured).

    >>> registry = RateLimiterRegistry(
    ...     {"anthropic": RateLimits(requests_per_minute=50, tokens_per_minute=40_000)},
    ...     models={("openai", "gpt-x"): RateLimits(requests_per_minute=500)},
    ... )
    """

    def __init__(
        self,
        providers: Mapping[str, RateLimits] | None = None,
        *,
        models: Mapping[tuple[str, str], RateLimits] | None = None,
        clock: Clock | None = None,
        observer: LimiterObserver | None = None,
    ) -> None:
        self.clock: Clock = clock or SYSTEM_CLOCK
        self.observer = observer
        self._provider_limits = dict(providers or {})
        self._model_limits = dict(models or {})
        self._limiters: dict[tuple[str, str | None], RateLimiter] = {}

    def _get(self, key: tuple[str, str | None], limits: RateLimits, name: str) -> RateLimiter:
        if key not in self._limiters:
            self._limiters[key] = RateLimiter(
                limits, clock=self.clock, name=name, observer=self.observer
            )
        return self._limiters[key]

    def for_provider(self, provider: str) -> RateLimiter | None:
        limits = self._provider_limits.get(provider)
        return None if limits is None else self._get((provider, None), limits, provider)

    def for_model(self, provider: str, model: str) -> RateLimiter | None:
        limits = self._model_limits.get((provider, model))
        if limits is None:
            return None
        return self._get((provider, model), limits, f"{provider}/{model}")

    def limiters_for(self, provider: str, model: str) -> list[RateLimiter]:
        """Provider limiter first, then the model's own (either may be absent)."""
        return [
            lim
            for lim in (self.for_provider(provider), self.for_model(provider, model))
            if lim is not None
        ]

    def wrap(self, model: ChatModel, **options: Any) -> ChatModel:
        """``model`` behind its shared limiters (``options`` as for
        :class:`RateLimitedModel`), or unchanged if none are configured."""
        limiters = self.limiters_for(model.provider, model.model)
        if not limiters:
            return model
        return RateLimitedModel(model, limiters, **options)


# =========================================================================== wrapper


class RateLimitedModel(Wrapper):
    """``ChatModel`` wrapper: check capabilities, acquire from the limiters before each
    provider call, reconcile with actual usage after it, pause the limiters on a 429."""

    def __init__(
        self,
        inner: ChatModel,
        limiters: RateLimiter | Sequence[RateLimiter],
        *,
        estimator: TokenEstimator = estimate_request_tokens,
        usage_cost: UsageCost = total_tokens,
        max_wait: float | None = None,
        fallback_max_wait: float | None = None,
        max_pause: float | None = DEFAULT_MAX_PAUSE,
        default_429_pause: float | None = None,
    ) -> None:
        super().__init__(inner)
        self.limiters: tuple[RateLimiter, ...] = (
            (limiters,) if isinstance(limiters, RateLimiter) else tuple(limiters)
        )
        self.estimator = estimator
        self.usage_cost = usage_cost
        self.max_wait = max_wait
        """Longest time a call may queue, always (None = unbounded)."""
        self.fallback_max_wait = fallback_max_wait
        """Longest time a call may queue when its route has a fallback for it."""
        self.max_pause = max_pause
        """Cap on a pause triggered by a 429's ``retry_after`` (None = uncapped)."""
        self.default_429_pause = default_429_pause
        """Pause applied on a ``RateLimitError`` that carries no ``retry_after``."""

    @property
    def clock(self) -> Clock:
        return self.limiters[0].clock if self.limiters else SYSTEM_CLOCK

    # -- helpers
    def _max_wait(self) -> float | None:
        bounds = [self.max_wait]
        if fallback_available():
            bounds.append(self.fallback_max_wait)
        deadline = current_deadline()
        if deadline is not None:
            bounds.append(max(0.0, deadline - self.clock.now()))
        return min((b for b in bounds if b is not None), default=None)

    def _clamped(self, request: Request) -> Request:
        """After queueing: ``timeout_s`` no longer than the time left before the deadline
        (``_acquire`` guarantees some is left)."""
        deadline = current_deadline()
        if deadline is None:
            return request
        left = deadline - self.clock.now()
        if request.timeout_s is not None and request.timeout_s <= left:
            return request
        return request.model_copy(update={"timeout_s": left})

    async def _acquire(self, request: Request, *, streaming: bool) -> list[Reservation]:
        """Capacity from every limiter in turn, within one shared bound; refused (nothing
        sent, everything refunded) if the call deadline has passed meanwhile."""
        preflight(self._inner, request, streaming=streaming)
        cost = max(0, int(self.estimator(request)))
        bound = self._max_wait()
        start = self.clock.now()
        held: list[Reservation] = []
        try:
            for limiter in self.limiters:
                left = None if bound is None else max(0.0, bound - (self.clock.now() - start))
                held.append(await limiter.acquire(cost, max_wait=left))
            deadline = current_deadline()
            if deadline is not None and self.clock.now() >= deadline:
                waited = self.clock.now() - start
                raise RateLimitWaitError(
                    f"call deadline passed after queueing {waited:.2f}s", waited=waited
                )
        except BaseException as exc:
            for reservation in held:
                reservation.refund()
            if isinstance(exc, LLMError):
                exc.provider = exc.provider or self.provider
                exc.model = exc.model or self.model
            raise
        return held

    def _settle(self, held: list[Reservation], usage: Usage | None, requests: int) -> None:
        tokens = self.usage_cost(usage) if usage is not None else None
        for reservation in held:
            reservation.reconcile(tokens=tokens, requests=requests)

    def _on_error(self, err: LLMError, held: list[Reservation]) -> None:
        if isinstance(err, UnsupportedCapability):
            for reservation in held:  # refused before sending (inner had no check())
                reservation.refund()
            return
        if not isinstance(err, RateLimitError):
            return
        pause = err.retry_after if err.retry_after is not None else self.default_429_pause
        if pause and self.max_pause is not None:
            pause = min(pause, self.max_pause)
        if pause:
            for limiter in self.limiters:
                limiter.pause(pause)

    # -- calls
    async def complete(self, request: Request) -> Response:
        held = await self._acquire(request, streaming=False)
        try:
            response = await self._inner.complete(self._clamped(request))
        except LLMError as err:
            self._on_error(err, held)
            self._settle(held, None, 1)
            raise
        except BaseException:
            self._settle(held, None, 1)  # may have been sent: keep the reservation
            raise
        self._settle(held, response.usage, 1 + response.repair_attempts)
        return response

    async def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
        held = await self._acquire(request, streaming=True)
        attempts = 1
        done: Usage = Usage()  # usage of attempts that ended in a StreamRestart
        current: Usage | None = None  # latest snapshot of the running attempt
        final: Response | None = None
        events = self._inner.stream(self._clamped(request))
        try:
            while True:
                try:
                    event = await next_event(events)
                except LLMError as err:
                    self._on_error(err, held)
                    raise
                if event is None:
                    break
                if isinstance(event, UsageUpdate):
                    current = event.usage
                elif isinstance(event, StreamRestart):
                    attempts += 1
                    done = done + (current or Usage())
                    current = None
                elif isinstance(event, MessageEnd):
                    final = event.response
                    self._settle(held, final.usage, 1 + final.repair_attempts)
                    yield event
                    return
                yield event
        finally:
            await events.aclose()
            if final is None:
                seen = done + (current or Usage())
                self._settle(held, seen if seen.total_tokens else None, attempts)
