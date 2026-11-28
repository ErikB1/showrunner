"""Circuit breaker, primary → fallback routes, tiers, and the standard reliability stack.

Composition order
-----------------
:class:`StackBuilder` (and :func:`build_route`) assemble, outermost first::

    FallbackRoute ─┬─ RetryingModel → CircuitBreakerModel → RateLimitedModel → adapter  (primary)
                   └─ RetryingModel → CircuitBreakerModel → RateLimitedModel → adapter  (fallback)

Why this order:

* **Capability checks before anything is consumed.** The breaker and limiter
  wrappers run the adapter's ``check()`` (capabilities plus provider-specific
  combinations) before taking a breaker permit or limiter capacity, so a
  request a model cannot serve costs nothing and always surfaces as
  ``UnsupportedCapability`` (``NoCapableModelError`` from a route), never
  masked by a queue or circuit error.
* **Route outermost.** A route falls back only once a model is given up on:
  its retries are exhausted, the error is not retryable, or its breaker is
  open. Falling back on the first transient blip would spread load to a
  (usually pricier or weaker) fallback for no reason.
* **Retry outside the rate limiter.** Every attempt is a real provider request
  that counts against RPM/TPM, so each retry re-acquires capacity and queues
  fairly behind other callers. A 429's ``retry_after`` pauses the shared
  limiter (all callers back off; the pause is capped at the retry policy's
  ``max_retry_after``) and is also the retry's minimum sleep.
* **Retry outside the breaker** (the breaker sees every *attempt*, not every
  logical call). Each failed attempt is real evidence about provider health.
  Before sleeping a backoff, the retry asks the breaker whether it would admit
  the next attempt (``admits()``); if the breaker has opened, the retry gives
  up at once (reason ``"circuit_open"``) and raises the **provider error** it
  got, so the route fails over without sleeping and records the real cause.
  A caller already sleeping when the breaker opens checks again before its
  next attempt and gives up the same way, without calling the provider.
  Thresholds are counted in attempts: with ``max_attempts=4`` a single call
  can trip a ``failure_threshold=4`` breaker.
* **Breaker outside the rate limiter.** An open breaker refuses without
  queueing, and time spent waiting for capacity is never a failure: the
  breaker only sees what the provider (or the adapter) said.
* **Bounded queueing only where it buys a failover.** Per call, the route
  marks a model as having a fallback (:func:`kit.llm.clock.fallback_scope`)
  only if some later model could serve this request now: its breaker admits
  it and it supports the request. Only then does the limiter apply
  ``max_queue_wait`` (default 30 s). A wait that cannot fit raises
  ``RateLimitWaitError`` at once (not retried, no breaker trip,
  ``fallback_ok``), so a saturated or paused provider sends traffic to the
  fallback instead of blocking it. Any other model (the last, or one whose
  later models are down or can't serve the request) queues as long as it
  takes, bounded only by a retry ``deadline`` if one is set: a burst succeeds
  by waiting.
* **Adapter innermost.** It alone reports usage (once per provider call), so
  the ledger sees every billed attempt, retried or failed over, exactly once;
  no wrapper reports usage. ``add_usage_hook`` on any wrapper, route or
  :class:`TierRegistry` attaches to each distinct adapter underneath once.

Circuit breaker
---------------
States: **closed** (calls flow) → **open** after ``failure_threshold``
failures whose instance flag ``err.trips_breaker`` is set (server errors,
overload, timeouts, connection failures, unclassified provider errors; 429s
only if ``count_rate_limits``): consecutive failures by default (a success
resets the count), or, with ``window_s``, failures within a sliding window
(successes do not reset it, catching a provider that fails intermittently).
**Open** refuses every call with :class:`CircuitOpenError` until
``cooldown_s`` has passed, then becomes **half-open**: at most
``half_open_max_calls`` probes hold a slot at a time (other calls are refused
at once); ``success_threshold`` probe successes close it, a probe failure
re-opens it for a fresh cool-down. A probe still running after
``probe_timeout_s`` (renewed by every stream event) gives up its slot, so
another probe may start and a hung call cannot keep the breaker half-open
forever; this is not a failure, and the slow probe's result still counts when
it arrives (a late success closes the breaker), so a model whose calls take
longer than the lease can still recover. Against a provider whose calls hang,
probes in flight can therefore grow by up to ``half_open_max_calls`` per
``probe_timeout_s`` (bounded by the calls' own timeouts).

For streams, success is ``MessageEnd``: a consumer may stop right after it.
Errors that do not trip the breaker (bad requests, auth, unusable answers,
local refusals such as ``UnsupportedCapability``), cancellations and streams
abandoned before ``MessageEnd`` are *neutral*: they neither count as failures
nor as successes, and a probe that ends neutrally just frees its probe slot.
Results of calls admitted under an earlier state (e.g. a slow call that
started before the breaker opened) are ignored.

Fallback route
--------------
:class:`FallbackRoute` tries its models in order with the **same request**
(each adapter's ``prepare()`` strips other providers' ``raw`` and reasoning,
so history produced by the primary is valid for a fallback, and the primary's
own ``raw`` is still intact when traffic returns to it). On an ``LLMError``
with ``err.fallback_ok`` it records the failure and moves on; an error with
``fallback_ok=False`` (malformed request, adapter bug, refusal) is raised
immediately, since another model would only hide it; the failures of models
tried before it stay attached (``route_failures(err)`` and a note). If every
model fails: when only one model was actually tried (a single-model route, or
the others were skipped: breaker open, request unsupported, rate-limit wait too
long), that model's own error is raised unchanged, with the history attached
the same way, so a caller's typed handling (e.g. ``ContextLengthError``) still
applies; otherwise :class:`AllModelsFailedError` lists each failure, or
:class:`NoCapableModelError` when every model refused the request as
unsupported (capability differences are never silently degraded).

The route's ``provider`` / ``model`` / ``capabilities`` are its primary's:
callers build requests for the primary, and fallbacks that can't serve them
raise ``UnsupportedCapability`` (recorded, next model). ``Response.provider``
/ ``model`` tell who actually answered.

Streaming fallback follows the retry semantics: a model that fails before
yielding anything is skipped silently; one that fails after yielding events
is followed by a :class:`~kit.llm.streaming.StreamRestart` before the next
model's events, so a consumer never sees two models' partial output merged.

The route observer gets one ``fallback`` event per model given up on and
exactly one final event per call: ``served``, ``failed`` (an ``LLMError`` is
raised), ``cancelled``, ``abandoned`` (stream closed before ``MessageEnd``) or
``aborted`` (another exception). Route, breaker (transition) and retry
observers are called through :func:`kit.llm.retry.notify`: one that raises is
logged and never fails or alters the call.

Tiers
-----
:class:`TierRegistry` maps caller-chosen tier names (``"cheap"``,
``"writing"``, ...) to routes, so callers ask for a tier, not a model.
"""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import AsyncGenerator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from kit.llm.adapters.base import ChatModel, UsageHook
from kit.llm.capabilities import ModelCapabilities
from kit.llm.clock import SYSTEM_CLOCK, Clock, fallback_scope
from kit.llm.errors import LLMError, RateLimitError, UnsupportedCapability
from kit.llm.ratelimit import (
    DEFAULT_MAX_PAUSE,
    RateLimiterRegistry,
    RateLimitWaitError,
    TokenEstimator,
    UsageCost,
    estimate_request_tokens,
    total_tokens,
)
from kit.llm.retry import (
    RetryingModel,
    RetryObserver,
    RetryPolicy,
    Wrapper,
    admits,
    attach_usage_hook,
    next_event,
    notify,
    outcome_of,
    preflight,
)
from kit.llm.streaming import MessageEnd, StreamEvent, StreamRestart
from kit.llm.types import Request, Response

__all__ = [
    "DEFAULT_MAX_QUEUE_WAIT",
    "AllModelsFailedError",
    "BreakerObserver",
    "BreakerPolicy",
    "BreakerState",
    "BreakerTransition",
    "CircuitBreaker",
    "CircuitBreakerModel",
    "CircuitOpenError",
    "FallbackRoute",
    "NoCapableModelError",
    "RouteAction",
    "RouteEvent",
    "RouteFailure",
    "RouteObserver",
    "StackBuilder",
    "TierRegistry",
    "UnknownTierError",
    "build_route",
    "route_failures",
]

DEFAULT_MAX_QUEUE_WAIT = 30.0
"""Default bound on rate-limit queueing in the standard stack (seconds)."""


# =========================================================================== errors


class CircuitOpenError(LLMError):
    """Refused locally because the model's circuit breaker is open (or half-open with
    its probe slots taken). ``retry_after`` is the remaining cool-down, if known."""

    retryable = False
    fallback_ok = True
    trips_breaker = False


@dataclass(frozen=True)
class RouteFailure:
    """One model's failure within a route call."""

    index: int
    provider: str
    model: str
    error: LLMError


def route_failures(err: BaseException) -> list[RouteFailure]:
    """Failures a route recorded for the call that raised ``err``, in order.

    For :class:`AllModelsFailedError` that is ``err.failures``; for an error raised
    with ``fallback_ok=False`` after other models failed, those earlier failures
    followed by ``err`` itself; otherwise empty.
    """
    if isinstance(err, AllModelsFailedError):
        return list(err.failures)
    return list(getattr(err, "route_failures", []))


def _describe(failures: Sequence[RouteFailure]) -> str:
    """``provider/model: ErrorClass: message`` per failure, each location named once."""

    def text(err: LLMError) -> str:
        parts = [err.message or type(err).__name__]
        if err.status_code is not None:
            parts.append(f"status={err.status_code}")
        if err.request_id:
            parts.append(f"request_id={err.request_id}")
        return " ".join(parts)

    return "; ".join(
        f"[{f.index}] {f.provider}/{f.model}: {type(f.error).__name__}: {text(f.error)}"
        for f in failures
    )


class AllModelsFailedError(LLMError):
    """Two or more models of a route were tried and all failed with ``fallback_ok``
    errors (a route that tried only one model raises that model's own error).

    ``failures`` lists each one in order (``errors`` / ``error_types`` give the
    underlying errors and their classes, e.g. to see that every model hit
    ``ContextLengthError``); ``__cause__`` is the last. ``retry_after`` is the
    smallest one any failure carried. Its text names each failure's location once
    (no trailing `` at provider/model``).
    """

    retryable = False
    fallback_ok = True
    trips_breaker = False

    def __init__(self, failures: Sequence[RouteFailure], *, route: str = "") -> None:
        self.failures = list(failures)
        self.route = route
        waits = [f.error.retry_after for f in self.failures if f.error.retry_after is not None]
        super().__init__(
            f"all {len(self.failures)} model(s) of route {route!r} failed: "
            + _describe(self.failures),
            retry_after=min(waits) if waits else None,
        )

    def __str__(self) -> str:
        return self.message

    @property
    def errors(self) -> list[LLMError]:
        return [f.error for f in self.failures]

    @property
    def error_types(self) -> list[type[LLMError]]:
        return [type(f.error) for f in self.failures]


class NoCapableModelError(AllModelsFailedError, UnsupportedCapability):
    """No model of the route supports the request (each raised ``UnsupportedCapability``).
    ``capability`` lists the offending capabilities."""

    def __init__(self, failures: Sequence[RouteFailure], *, route: str = "") -> None:
        super().__init__(failures, route=route)
        caps = [getattr(f.error, "capability", "") for f in self.failures]
        self.capability = ",".join(dict.fromkeys(c for c in caps if c))


_SKIPPED = (CircuitOpenError, UnsupportedCapability, RateLimitWaitError)
"""Failures that never reached the provider: the model was skipped, not tried."""


class UnknownTierError(LookupError):
    """No route is registered under the requested tier name."""


# =========================================================================== breaker


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class BreakerPolicy:
    """Circuit-breaker settings; see the module docstring."""

    failure_threshold: int = 5
    window_s: float | None = None
    """None: consecutive failures. Set: failures within this many seconds."""
    cooldown_s: float = 30.0
    half_open_max_calls: int = 1
    success_threshold: int = 1
    probe_timeout_s: float | None = 60.0
    """Lease of a half-open probe's slot (renewed by stream events); when it expires the
    slot is freed for another probe, the probe's result still counts. None = never."""
    count_rate_limits: bool = False
    """Also count ``RateLimitError`` as a failure (off: a 429 is not ill health)."""

    def __post_init__(self) -> None:
        if self.failure_threshold < 1 or self.half_open_max_calls < 1:
            raise ValueError("failure_threshold and half_open_max_calls must be >= 1")
        if self.success_threshold < 1:
            raise ValueError("success_threshold must be >= 1")
        if self.cooldown_s < 0 or (self.window_s is not None and self.window_s <= 0):
            raise ValueError("cooldown_s must be >= 0 and window_s > 0")
        if self.probe_timeout_s is not None and self.probe_timeout_s <= 0:
            raise ValueError("probe_timeout_s must be > 0")


@dataclass(frozen=True)
class BreakerTransition:
    name: str
    from_state: BreakerState
    to_state: BreakerState
    at: float
    error: LLMError | None = None
    """The failure that opened the breaker, if any."""


BreakerObserver = Callable[[BreakerTransition], None]


@dataclass(eq=False)
class _Permit:
    generation: int
    probe: bool
    done: bool = field(default=False)
    lease_until: float = field(default=math.inf)


class CircuitBreaker:
    """Closed → open → half-open state machine on an injectable clock.

    Usage: ``permit = breaker.acquire()`` (raises :class:`CircuitOpenError`),
    then exactly one of ``record_success(permit)``, ``record_error(permit, err)``
    or ``release(permit)`` (neutral outcome).
    """

    def __init__(
        self,
        policy: BreakerPolicy | None = None,
        *,
        clock: Clock | None = None,
        name: str = "",
        observer: BreakerObserver | None = None,
    ) -> None:
        self.policy = policy or BreakerPolicy()
        self.clock: Clock = clock or SYSTEM_CLOCK
        self.name = name
        self.observer = observer
        self._state = BreakerState.CLOSED
        self._generation = 0
        self._failures: deque[float] = deque()
        self._opened_at = 0.0
        self._probe_permits: list[_Permit] = []
        """Half-open probes holding a slot (at most ``half_open_max_calls``)."""
        self._probe_successes = 0

    def __repr__(self) -> str:
        return f"CircuitBreaker({self.name!r}, state={self.state.value})"

    @property
    def state(self) -> BreakerState:
        self._refresh()
        return self._state

    @property
    def failures(self) -> int:
        """Failures currently counted toward the threshold (closed state)."""
        self._expire(self.clock.now())
        return len(self._failures)

    def _transition(
        self, to: BreakerState, error: LLMError | None = None, *, at: float | None = None
    ) -> None:
        before = self._state
        now = self.clock.now() if at is None else at
        self._state = to
        self._generation += 1
        self._failures.clear()
        self._probe_permits.clear()
        self._probe_successes = 0
        if to is BreakerState.OPEN:
            self._opened_at = now
        notify(self.observer, BreakerTransition(self.name, before, to, now, error))

    def _refresh(self) -> None:
        """Apply time: cool-down over (open → half-open, dated at its end), and probes
        whose lease expired stop holding their slot (their result still counts)."""
        now = self.clock.now()
        if self._state is BreakerState.OPEN and now >= self._opened_at + self.policy.cooldown_s:
            self._transition(BreakerState.HALF_OPEN, at=self._opened_at + self.policy.cooldown_s)
        if self._state is BreakerState.HALF_OPEN and self._probe_permits:
            for permit in [p for p in self._probe_permits if now >= p.lease_until]:
                self._free_slot(permit)

    @property
    def _probes(self) -> int:
        """Half-open probe slots in use."""
        return len(self._probe_permits)

    def _free_slot(self, permit: _Permit) -> None:
        if permit in self._probe_permits:  # identity (eq=False)
            self._probe_permits.remove(permit)

    def renew(self, permit: _Permit) -> None:
        """Extend a probe's lease (the call is making progress, e.g. a stream event)."""
        lease = self.policy.probe_timeout_s
        if lease is not None and permit in self._probe_permits:
            permit.lease_until = self.clock.now() + lease

    def _expire(self, now: float) -> None:
        window = self.policy.window_s
        if window is None:
            return
        while self._failures and self._failures[0] <= now - window:
            self._failures.popleft()

    def admits(self, delay: float = 0.0) -> bool:
        """Might a call started ``delay`` seconds from now be admitted? Closed: yes.
        Open: only if the cool-down has ended by then. Half-open: if a probe slot is free
        now, or, for ``delay > 0``, maybe (the probe in flight may close the breaker by
        then; the caller asks again right before calling). Does not take a permit."""
        self._refresh()
        if self._state is BreakerState.CLOSED:
            return True
        if self._state is BreakerState.OPEN:
            return self.clock.now() + delay >= self._opened_at + self.policy.cooldown_s
        return delay > 0 or self._probes < self.policy.half_open_max_calls

    def acquire(self) -> _Permit:
        """Admit a call or raise :class:`CircuitOpenError`."""
        self._refresh()
        if self._state is BreakerState.CLOSED:
            return _Permit(self._generation, probe=False)
        if self._state is BreakerState.HALF_OPEN and self._probes < self.policy.half_open_max_calls:
            permit = _Permit(self._generation, probe=True)
            self._probe_permits.append(permit)
            self.renew(permit)
            return permit
        remaining = None
        if self._state is BreakerState.OPEN:
            remaining = max(0.0, self._opened_at + self.policy.cooldown_s - self.clock.now())
        raise CircuitOpenError(
            f"circuit breaker {self.name!r} is {self._state.value}", retry_after=remaining
        )

    def _trips(self, err: LLMError) -> bool:
        return err.trips_breaker or (
            self.policy.count_rate_limits and isinstance(err, RateLimitError)
        )

    def _current(self, permit: _Permit) -> bool:
        """Mark the permit used; True if its outcome still applies to the current state."""
        if permit.done:
            return False
        permit.done = True
        if permit.generation != self._generation:
            return False
        self._free_slot(permit)
        return True

    def record_success(self, permit: _Permit) -> None:
        self._refresh()
        if not self._current(permit):
            return
        if permit.probe:
            self._probe_successes += 1
            if self._probe_successes >= self.policy.success_threshold:
                self._transition(BreakerState.CLOSED)
        elif self.policy.window_s is None:
            self._failures.clear()

    def record_error(self, permit: _Permit, err: LLMError) -> None:
        if not self._trips(err):
            self.release(permit)
            return
        self._refresh()
        if not self._current(permit):
            return
        if permit.probe:
            self._transition(BreakerState.OPEN, err)
            return
        now = self.clock.now()
        self._failures.append(now)
        self._expire(now)
        if len(self._failures) >= self.policy.failure_threshold:
            self._transition(BreakerState.OPEN, err)

    def release(self, permit: _Permit) -> None:
        """Neutral outcome (cancelled, abandoned, or an error that says nothing about health)."""
        self._current(permit)


class CircuitBreakerModel(Wrapper):
    """``ChatModel`` wrapper guarding ``inner`` with a :class:`CircuitBreaker`."""

    def __init__(self, inner: ChatModel, breaker: CircuitBreaker) -> None:
        super().__init__(inner)
        self.breaker = breaker

    def admits(self, delay: float = 0.0) -> bool:
        return self.breaker.admits(delay) and super().admits(delay)

    def _permit(self, request: Request, *, streaming: bool) -> _Permit:
        preflight(self._inner, request, streaming=streaming)
        try:
            return self.breaker.acquire()
        except CircuitOpenError as err:
            err.provider, err.model = self.provider, self.model
            raise

    async def complete(self, request: Request) -> Response:
        permit = self._permit(request, streaming=False)
        try:
            response = await self._inner.complete(request)
        except LLMError as err:
            self.breaker.record_error(permit, err)
            raise
        except BaseException:
            self.breaker.release(permit)
            raise
        self.breaker.record_success(permit)
        return response

    async def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
        permit = self._permit(request, streaming=True)
        events = self._inner.stream(request)
        try:
            while True:
                try:
                    event = await next_event(events)
                except LLMError as err:
                    self.breaker.record_error(permit, err)
                    raise
                if event is None:
                    break
                self.breaker.renew(permit)  # progress: a streaming probe is alive
                if isinstance(event, MessageEnd):
                    self.breaker.record_success(permit)
                    yield event
                    return
                yield event
            self.breaker.record_success(permit)  # ended without MessageEnd (not an adapter)
        finally:
            await events.aclose()
            self.breaker.release(permit)  # no-op if an outcome was recorded


# =========================================================================== route

RouteAction = Literal["fallback", "served", "failed", "cancelled", "abandoned", "aborted"]


@dataclass(frozen=True)
class RouteEvent:
    """What a route did: ``fallback`` (model ``index`` failed, trying the next), or the
    call's final outcome: ``served`` (model ``index`` answered), ``failed`` (the call
    raised ``error``), ``cancelled`` / ``abandoned`` / ``aborted`` (while model
    ``index`` was being tried; ``exception`` holds what ended it)."""

    action: RouteAction
    route: str
    index: int
    provider: str
    model: str
    error: LLMError | None = None
    streamed: bool = False
    exception: BaseException | None = None


RouteObserver = Callable[[RouteEvent], None]


class _RouteCall:
    def __init__(self, route: FallbackRoute, streamed: bool) -> None:
        self.route = route
        self.streamed = streamed
        self.failures: list[RouteFailure] = []
        self.index = 0
        self.finished = False

    def emit(
        self,
        action: RouteAction,
        index: int,
        error: LLMError | None = None,
        exception: BaseException | None = None,
    ) -> None:
        if action != "fallback":
            self.finished = True
        if self.route.observer is None:
            return
        m = self.route.models[index]
        notify(
            self.route.observer,
            RouteEvent(
                action, self.route.name, index, m.provider, m.model, error, self.streamed, exception
            ),
        )

    def failed(self, err: LLMError) -> bool:
        """Record model ``index``'s failure; True if the route should try the next model."""
        m = self.route.models[self.index]
        self.failures.append(RouteFailure(self.index, m.provider, m.model, err))
        if not err.fallback_ok:
            self._attach(err)
            self.emit("failed", self.index, err)
            return False
        if self.index + 1 < len(self.route.models):
            self.emit("fallback", self.index, err)
        return True

    def _attach(self, err: LLMError) -> None:
        """Keep the route's failure history on an error raised as itself."""
        setattr(err, "route_failures", list(self.failures))  # noqa: B010
        others = [f for f in self.failures if f.error is not err]
        if others:
            err.add_note(f"route {self.route.name!r} also tried: {_describe(others)}")

    def exhausted(self) -> LLMError:
        """The error for a call on which every model failed: the model's own error when
        only one model was actually tried (a single-model route, or every other model
        skipped as unusable: breaker open, request unsupported, rate-limit wait too long),
        else :class:`AllModelsFailedError` (:class:`NoCapableModelError` when no model
        supports the request)."""
        route = self.route
        failures = self.failures
        tried = [f for f in failures if not isinstance(f.error, _SKIPPED)]
        unsupported = all(isinstance(f.error, UnsupportedCapability) for f in failures)
        if len(tried) == 1 or (len(failures) == 1 and not unsupported):
            own = tried[0] if tried else failures[0]
            err = own.error
            self._attach(err)
            self.emit("failed", own.index, err)
            return err
        else:
            cls = NoCapableModelError if unsupported else AllModelsFailedError
            err = cls(failures, route=route.name)
            err.provider, err.model = route.provider, route.model
            err.__cause__ = failures[-1].error
        self.emit("failed", len(route.models) - 1, err)
        return err

    def interrupted(self, exc: BaseException) -> None:
        if not self.finished:
            self.emit(outcome_of(exc), self.index, exception=exc)


class FallbackRoute:
    """Ordered primary → fallback chain that is itself a ``ChatModel``."""

    def __init__(
        self,
        models: Sequence[ChatModel],
        *,
        name: str = "",
        observer: RouteObserver | None = None,
    ) -> None:
        if not models:
            raise ValueError("a route needs at least one model")
        self.models: tuple[ChatModel, ...] = tuple(models)
        self.name = name or " > ".join(f"{m.provider}/{m.model}" for m in self.models)
        self.observer = observer

    @property
    def provider(self) -> str:
        return self.models[0].provider

    @property
    def model(self) -> str:
        return self.models[0].model

    @property
    def capabilities(self) -> ModelCapabilities:
        return self.models[0].capabilities

    def wrapped_models(self) -> Sequence[ChatModel]:
        return self.models

    def add_usage_hook(self, hook: UsageHook) -> Callable[[], None]:
        return attach_usage_hook(self, hook)

    def check(self, request: Request, *, streaming: bool = False) -> None:
        """Raise :class:`NoCapableModelError` if no model of the route can serve the request."""
        failures: list[RouteFailure] = []
        for index, m in enumerate(self.models):
            try:
                preflight(m, request, streaming=streaming)
            except UnsupportedCapability as err:
                failures.append(RouteFailure(index, m.provider, m.model, err))
            else:
                return
        err = NoCapableModelError(failures, route=self.name)
        err.provider, err.model = self.provider, self.model
        raise err

    def admits(self, delay: float = 0.0) -> bool:
        return any(admits(m, delay) for m in self.models)

    def _has_fallback(self, index: int, request: Request, *, streaming: bool) -> bool:
        """Could a model after ``index`` serve this request now (its breaker admits and it
        supports the request)? Only then is model ``index``'s queue wait bounded."""
        for later in self.models[index + 1 :]:
            if not admits(later):
                continue
            try:
                preflight(later, request, streaming=streaming)
            except LLMError:  # unsupported (or a broken check): not a usable fallback
                continue
            return True
        return False

    def __repr__(self) -> str:
        return f"FallbackRoute({self.name!r})"

    async def complete(self, request: Request) -> Response:
        call = _RouteCall(self, streamed=False)
        try:
            for index, model in enumerate(self.models):
                call.index = index
                try:
                    with fallback_scope(self._has_fallback(index, request, streaming=False)):
                        response = await model.complete(request)
                except LLMError as err:
                    if call.failed(err):
                        continue
                    raise
                call.emit("served", index)
                return response
            raise call.exhausted()
        except BaseException as exc:
            call.interrupted(exc)
            raise

    async def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
        call = _RouteCall(self, streamed=True)
        try:
            dirty = False  # events yielded since the last StreamRestart
            for index, model in enumerate(self.models):
                call.index = index
                failure: LLMError | None = None
                events = model.stream(request)
                has_fallback = self._has_fallback(index, request, streaming=True)
                try:
                    while True:
                        try:
                            with fallback_scope(has_fallback):
                                event = await next_event(events)
                        except LLMError as err:
                            failure = err
                            break
                        if event is None:
                            break
                        if isinstance(event, MessageEnd):
                            call.emit("served", index)
                            yield event
                            return
                        dirty = not isinstance(event, StreamRestart)
                        yield event
                finally:
                    await events.aclose()
                if failure is None:  # ended without MessageEnd (not an adapter)
                    call.emit("served", index)
                    return
                if not call.failed(failure):
                    raise failure
                if dirty and index + 1 < len(self.models):
                    nxt = self.models[index + 1]
                    yield StreamRestart(
                        reason=f"falling back from {model.provider}/{model.model} to "
                        f"{nxt.provider}/{nxt.model} after {type(failure).__name__}: {failure}"
                    )
                    dirty = False
            raise call.exhausted()
        except BaseException as exc:
            call.interrupted(exc)
            raise


# =========================================================================== tiers


class TierRegistry:
    """Caller-defined tier names → routes (or any ``ChatModel``)."""

    def __init__(self, tiers: Mapping[str, ChatModel] | None = None) -> None:
        self._tiers: dict[str, ChatModel] = {}
        for name, model in (tiers or {}).items():
            self.register(name, model)

    def register(self, name: str, model: ChatModel, *, replace: bool = False) -> None:
        if not name:
            raise ValueError("tier name must be non-empty")
        if name in self._tiers and not replace:
            raise ValueError(f"tier {name!r} is already registered (pass replace=True)")
        self._tiers[name] = model

    def get(self, name: str) -> ChatModel:
        try:
            return self._tiers[name]
        except KeyError:
            known = ", ".join(sorted(self._tiers)) or "none"
            raise UnknownTierError(f"unknown tier {name!r} (known: {known})") from None

    def __getitem__(self, name: str) -> ChatModel:
        return self.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._tiers

    def __iter__(self) -> Iterator[str]:
        return iter(self._tiers)

    def __len__(self) -> int:
        return len(self._tiers)

    @property
    def names(self) -> list[str]:
        return list(self._tiers)

    def wrapped_models(self) -> Sequence[ChatModel]:
        return tuple(self._tiers.values())

    def add_usage_hook(self, hook: UsageHook) -> Callable[[], None]:
        """Attach ``hook`` once to every distinct adapter under every tier."""
        return attach_usage_hook(self, hook)


# =========================================================================== assembly


class StackBuilder:
    """Assembles the standard per-model stack (see "Composition order") and routes.

    Stacks are memoised per adapter object, and breakers per ``(provider,
    model)``, so an adapter used by several routes/tiers shares one breaker
    (and, through ``rate_limits``, one limiter per provider). ``use_retry`` /
    ``use_breaker`` = False leaves that layer out.

    One clock for everything: without ``clock`` the builder uses the
    registry's; passing a different one than the registry's raises.
    Rate-limit pauses are capped at the retry policy's ``max_retry_after``;
    ``max_queue_wait`` applies only to models that have a fallback in the route.
    """

    def __init__(
        self,
        *,
        retry: RetryPolicy | None = None,
        breaker: BreakerPolicy | None = None,
        rate_limits: RateLimiterRegistry | None = None,
        clock: Clock | None = None,
        rng: random.Random | None = None,
        estimator: TokenEstimator = estimate_request_tokens,
        usage_cost: UsageCost = total_tokens,
        max_queue_wait: float | None = DEFAULT_MAX_QUEUE_WAIT,
        default_429_pause: float | None = None,
        retry_observer: RetryObserver | None = None,
        breaker_observer: BreakerObserver | None = None,
        route_observer: RouteObserver | None = None,
        use_retry: bool = True,
        use_breaker: bool = True,
    ) -> None:
        if rate_limits is not None:
            if clock is None:
                clock = rate_limits.clock
            elif rate_limits.clock is not clock:
                raise ValueError(
                    "StackBuilder and its RateLimiterRegistry must share one clock "
                    f"(got {clock!r} and {rate_limits.clock!r})"
                )
        self.retry = (retry or RetryPolicy()) if use_retry else None
        self.breaker_policy = (breaker or BreakerPolicy()) if use_breaker else None
        self.rate_limits = rate_limits
        self.clock: Clock = clock or SYSTEM_CLOCK
        self.rng = rng or random.Random()
        self.estimator = estimator
        self.usage_cost = usage_cost
        self.max_queue_wait = max_queue_wait
        self.max_pause = self.retry.max_retry_after if self.retry else DEFAULT_MAX_PAUSE
        self.default_429_pause = default_429_pause
        self.retry_observer = retry_observer
        self.breaker_observer = breaker_observer
        self.route_observer = route_observer
        self._stacks: dict[int, tuple[ChatModel, ChatModel]] = {}
        self._breakers: dict[tuple[str, str], CircuitBreaker] = {}

    def breaker_for(self, provider: str, model: str) -> CircuitBreaker | None:
        if self.breaker_policy is None:
            return None
        key = (provider, model)
        if key not in self._breakers:
            self._breakers[key] = CircuitBreaker(
                self.breaker_policy,
                clock=self.clock,
                name=f"{provider}/{model}",
                observer=self.breaker_observer,
            )
        return self._breakers[key]

    def model(self, adapter: ChatModel) -> ChatModel:
        """``adapter`` wrapped as retry → breaker → rate limit → adapter."""
        cached = self._stacks.get(id(adapter))
        if cached is not None and cached[0] is adapter:
            return cached[1]
        stack: ChatModel = adapter
        if self.rate_limits is not None:
            stack = self.rate_limits.wrap(
                stack,
                estimator=self.estimator,
                usage_cost=self.usage_cost,
                fallback_max_wait=self.max_queue_wait,
                max_pause=self.max_pause,
                default_429_pause=self.default_429_pause,
            )
        breaker = self.breaker_for(adapter.provider, adapter.model)
        if breaker is not None:
            stack = CircuitBreakerModel(stack, breaker)
        if self.retry is not None:
            stack = RetryingModel(
                stack, self.retry, clock=self.clock, rng=self.rng, observer=self.retry_observer
            )
        self._stacks[id(adapter)] = (adapter, stack)
        return stack

    def route(self, adapters: Sequence[ChatModel], *, name: str = "") -> FallbackRoute:
        return FallbackRoute(
            [self.model(a) for a in adapters], name=name, observer=self.route_observer
        )

    def tiers(self, tiers: Mapping[str, Sequence[ChatModel]]) -> TierRegistry:
        """A registry with one route per tier, e.g. ``{"cheap": [haiku, flash_lite]}``."""
        return TierRegistry({name: self.route(chain, name=name) for name, chain in tiers.items()})


def build_route(adapters: Sequence[ChatModel], *, name: str = "", **options: Any) -> FallbackRoute:
    """The standard stack for ``adapters`` (primary first) as one ``ChatModel``;
    ``options`` are :class:`StackBuilder`'s. Use a ``StackBuilder`` directly to share
    breakers across several routes."""
    return StackBuilder(**options).route(adapters, name=name)
