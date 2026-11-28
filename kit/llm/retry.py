"""Retry with exponential backoff and jitter, as a :class:`~kit.llm.adapters.base.ChatModel`
wrapper, plus the small helpers every reliability wrapper shares.

What is retried
---------------
Only errors whose **instance** flag ``err.retryable`` is true (see
:mod:`kit.llm.errors`): 429 rate limits, 5xx / overload, 409, timeouts,
connection failures, interrupted streams. Everything else (caller errors,
unusable answers, adapter bugs, unclassified provider errors, local refusals
such as ``UnsupportedCapability`` / ``CircuitOpenError`` /
``RateLimitWaitError``) surfaces after the first attempt.
``asyncio.CancelledError`` and other non-``LLMError`` exceptions (e.g.
``AssertionError`` from a test double) are never caught: they propagate
immediately, including out of a backoff sleep.

When the policy gives up, the **original provider error** of the last attempt
is raised unchanged (no wrapping), so callers and the router keep switching on
its class and flags.

Backoff
-------
Retry *n* (0 = the first retry) waits ``min(max_delay, base_delay *
multiplier**n)`` shaped by the jitter strategy:

* ``"full"`` (default): uniform in ``[0, cap]``. Spreads synchronized clients
  best (the AWS "full jitter" result); occasionally retries almost at once.
* ``"equal"``: ``cap/2 + uniform(0, cap/2)``: never shorter than half the cap.
* ``"decorrelated"``: ``min(max_delay, uniform(base_delay, 3 * previous))``;
  grows from the previous delay instead of the attempt number (ignores
  ``multiplier``).
* ``"none"``: exactly the cap (deterministic; for tests and debugging).

Server-requested waits (``err.retry_after``, from ``retry-after`` headers or a
Gemini ``RetryInfo``) are a floor: the delay is ``max(backoff, retry_after)``,
never less than the server asked. A ``retry_after`` above
``max_retry_after`` means "come back much later": we give up at once (and the
router can fall back) instead of hammering or blocking for minutes.

Circuit breaker awareness
-------------------------
Before sleeping a backoff, and again before the next attempt, the wrapper asks
the stack below whether it would admit a call (``admits(delay)``, implemented
by ``CircuitBreakerModel`` and forwarded by the other wrappers). If the
breaker is (or will still be) open, it gives up at once with reason
``"circuit_open"`` and raises the provider error it actually got, so a route
fails over without sleeping and records the real cause.

Deadline
--------
Optional overall ``deadline`` (seconds on the injected clock, from the start
of the call). What it guarantees:

* no retry is started whose backoff sleep would end at or past the deadline;
* each attempt's ``Request.timeout_s`` is clamped to the time left. The
  adapter enforces ``timeout_s`` on the provider call: the whole call for
  ``complete()``, but for ``stream()`` only the time spent *waiting on the
  provider* (time the consumer spends between events is not counted);
* the deadline is published with :func:`kit.llm.clock.deadline_scope`;
  ``RateLimitedModel`` bounds its total queue wait (across its limiters) by
  it, refuses with ``RateLimitWaitError`` rather than send a call whose
  deadline passed while queueing, and otherwise clamps ``timeout_s`` again to
  the time then left.

So ``complete()`` finishes by the deadline (plus adapter and event-loop
overhead); a stream whose consumer is slow can outlive it, since consumer time
is not provider wait time.

Streams
-------
``stream()`` retries too, with these semantics:

* failure **before any event was yielded**: retried transparently; the
  consumer sees only the successful attempt's events;
* failure **after events were yielded** (mid-stream overload, dropped
  connection): if ``policy.restart_streams`` (default) and the error is
  retryable, the wrapper yields a :class:`~kit.llm.streaming.StreamRestart`
  *before* sleeping and re-running the request; the consumer must discard
  everything shown so far (``StreamAccumulator`` does this automatically).
  With ``restart_streams=False`` such a failure is raised instead (give-up
  reason ``"output_already_streamed"``);
* a ``StreamRestart`` emitted by the adapter itself (structured-output repair)
  passes through and resets the "has output" state;
* ``MessageEnd`` is the success point: the call counts as successful when it
  is yielded, and the wrapper ends right after it, so a consumer that stops
  at ``MessageEnd`` (without draining) is a success, not an abandonment.

Restarting is safe for tool calls: deltas never execute tools; a tool runs only
after ``MessageEnd`` delivers the complete response.

So a consumer never sees duplicated partial output without being told.
Closing the wrapper's generator (``aclose``) closes the inner stream, so the
adapter reports partial usage.

Usage accounting
----------------
Wrappers never report usage. Every provider call (each retry attempt, each
broken stream) is reported exactly once by the adapter's own usage hooks; the
retry layer only re-issues calls. :meth:`RetryingModel.add_usage_hook` is a
convenience that forwards to the wrapped adapter (see :func:`attach_usage_hook`).

Observability
-------------
An optional observer ``Callable[[RetryEvent], None]`` receives one ``"retry"``
event per failed attempt that will be retried, and **exactly one final event
per call**:

* ``"success"``: a response (or ``MessageEnd``) was produced;
* ``"give_up"``: an ``LLMError`` is raised; ``reason`` says why;
* ``"cancelled"``: the call was cancelled (``asyncio.CancelledError``);
* ``"abandoned"``: a stream consumer closed the stream before ``MessageEnd``;
* ``"aborted"``: any other exception propagated (``exception`` holds it).

It is a plain typed callback for the future event stream / tracing. Like every
reliability observer it is called through :func:`notify`: an observer that
raises is logged (logger ``kit.llm.reliability``) and never fails or alters
the call.

Shared helpers
--------------
:class:`Wrapper` (base class of the single-model wrappers: identity, usage
hooks, ``check`` and ``admits`` delegate to the wrapped model),
:func:`next_event` (pull one event from an inner stream), :func:`notify`,
:func:`leaf_models` / :func:`attach_usage_hook` (usage hooks through
wrappers), :func:`preflight` (run the adapter's capability check through
wrappers) and :func:`admits` (ask a stack whether it would admit a call).
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

from kit.llm.adapters.base import ChatModel, UsageHook
from kit.llm.capabilities import ModelCapabilities
from kit.llm.clock import SYSTEM_CLOCK, Clock, deadline_scope
from kit.llm.errors import LLMError
from kit.llm.streaming import MessageEnd, StreamEvent, StreamRestart
from kit.llm.types import Request, Response

__all__ = [
    "NO_RETRY",
    "GiveUpReason",
    "Jitter",
    "RetryAction",
    "RetryEvent",
    "RetryObserver",
    "RetryPolicy",
    "RetryingModel",
    "Wrapper",
    "admits",
    "attach_usage_hook",
    "leaf_models",
    "next_event",
    "notify",
    "outcome_of",
    "preflight",
]

_log = logging.getLogger("kit.llm.reliability")


# =========================================================================== shared helpers


def leaf_models(model: object) -> list[Any]:
    """The distinct innermost models (adapters) under a wrapper / route / tier registry.

    Composite objects expose ``wrapped_models()``; anything without it is a
    leaf. Order is first-seen, duplicates (the same adapter in two routes) are
    returned once.
    """
    seen: dict[int, Any] = {}
    stack: list[object] = [model]
    while stack:
        current = stack.pop()
        children = getattr(current, "wrapped_models", None)
        if children is None:
            seen.setdefault(id(current), current)
            continue
        stack.extend(reversed(list(children())))
    return list(seen.values())


def attach_usage_hook(model: object, hook: UsageHook) -> Callable[[], None]:
    """Register ``hook`` once on every distinct adapter under ``model``.

    Usage is only ever reported by adapters (one record per provider call), so
    attaching here, rather than to each adapter by hand, can't double-count
    an adapter shared by several routes or tiers. Do not *also* attach the same
    hook to those adapters directly. Returns a function that unregisters it.
    """
    leaves = leaf_models(model)
    missing = [leaf for leaf in leaves if not callable(getattr(leaf, "add_usage_hook", None))]
    if missing:
        raise TypeError(f"cannot attach a usage hook: {missing!r} have no add_usage_hook")
    removers: list[Callable[[], None]] = [leaf.add_usage_hook(hook) for leaf in leaves]

    def remove() -> None:
        for r in removers:
            r()

    return remove


def preflight(model: object, request: Request, *, streaming: bool = False) -> None:
    """Run ``model.check(request, streaming=...)`` if it has one (adapters and the
    reliability wrappers do): raises ``UnsupportedCapability`` before anything is
    consumed. Models without ``check`` are assumed capable."""
    check = getattr(model, "check", None)
    if callable(check):
        check(request, streaming=streaming)


def admits(model: object, delay: float = 0.0) -> bool:
    """Would ``model`` admit a call started ``delay`` seconds from now? Asks its
    ``admits()`` (circuit breakers, forwarded by wrappers); True if it has none."""
    fn = getattr(model, "admits", None)
    return bool(fn(delay)) if callable(fn) else True


def outcome_of(exc: BaseException) -> Literal["cancelled", "abandoned", "aborted"]:
    """Classify a non-``LLMError`` exception that ends a call (for observers)."""
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    if isinstance(exc, GeneratorExit):
        return "abandoned"
    return "aborted"


def notify[E](observer: Callable[[E], None] | None, event: E) -> None:
    """Deliver ``event`` to an observer. An observer that raises is logged and ignored:
    reporting never fails or alters a call (which may already have been billed)."""
    if observer is None:
        return
    try:
        observer(event)
    except Exception:  # noqa: BLE001 - observers must not break calls
        _log.exception("reliability observer %r failed on %r", observer, event)


async def next_event(events: AsyncIterator[StreamEvent]) -> StreamEvent | None:
    """The next event of an inner stream, or None once it is exhausted. ``LLMError`` s
    from the inner stream propagate."""
    try:
        return await anext(events)
    except StopAsyncIteration:
        return None


class Wrapper:
    """Base of the single-model wrappers: identity (``provider`` / ``model`` /
    ``capabilities``), usage hooks, ``check`` and ``admits`` delegate to ``wrapped``."""

    def __init__(self, inner: ChatModel) -> None:
        self._inner = inner

    @property
    def provider(self) -> str:
        return self._inner.provider

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._inner.capabilities

    @property
    def wrapped(self) -> ChatModel:
        return self._inner

    def wrapped_models(self) -> Sequence[ChatModel]:
        return (self._inner,)

    def add_usage_hook(self, hook: UsageHook) -> Callable[[], None]:
        return attach_usage_hook(self._inner, hook)

    def check(self, request: Request, *, streaming: bool = False) -> None:
        """The wrapped adapter's capability check (see :func:`preflight`)."""
        preflight(self._inner, request, streaming=streaming)

    def admits(self, delay: float = 0.0) -> bool:
        """Would the stack below admit a call ``delay`` seconds from now?"""
        return admits(self._inner, delay)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._inner!r})"


# =========================================================================== policy

Jitter = Literal["full", "equal", "decorrelated", "none"]

GiveUpReason = Literal[
    "not_retryable",
    "attempts_exhausted",
    "retry_after_too_long",
    "deadline",
    "output_already_streamed",
    "circuit_open",
]

_MIN_ATTEMPT_TIMEOUT = 0.001


@dataclass(frozen=True)
class RetryPolicy:
    """How often and how patiently to retry. See the module docstring."""

    max_attempts: int = 4
    """Total attempts including the first (1 = never retry)."""
    base_delay: float = 1.0
    multiplier: float = 2.0
    max_delay: float = 30.0
    """Cap on the backoff (not on a server-requested ``retry_after``)."""
    jitter: Jitter = "full"
    max_retry_after: float = 60.0
    """Longest server-requested wait we honour; a longer ``retry_after`` gives up. The
    standard stack also caps rate-limiter pauses at this value."""
    deadline: float | None = None
    """Overall budget in seconds for the call; None = unlimited. See the module doc."""
    restart_streams: bool = True
    """Retry a stream that fails after output was yielded (with ``StreamRestart``)."""

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay < 0 or self.max_delay < 0 or self.max_retry_after < 0:
            raise ValueError("delays must be >= 0")
        if self.multiplier < 1:
            raise ValueError("multiplier must be >= 1")
        if self.deadline is not None and self.deadline <= 0:
            raise ValueError("deadline must be > 0")
        if self.jitter not in get_args(Jitter):
            raise ValueError(f"jitter must be one of {get_args(Jitter)}, not {self.jitter!r}")

    def cap(self, retry: int) -> float:
        """Un-jittered backoff for retry number ``retry`` (0 = first retry)."""
        if self.base_delay == 0:
            return 0.0
        try:
            raw = self.base_delay * self.multiplier**retry
        except OverflowError:
            return self.max_delay
        return min(self.max_delay, raw)

    def backoff(self, retry: int, rng: random.Random, previous: float | None = None) -> float:
        """Jittered delay before retry number ``retry``, before applying ``retry_after``.

        ``previous`` is the last backoff of this call (decorrelated jitter only).
        """
        if self.jitter == "none":
            return self.cap(retry)
        if self.jitter == "full":
            return rng.uniform(0.0, self.cap(retry))
        if self.jitter == "equal":
            cap = self.cap(retry)
            return cap / 2 + rng.uniform(0.0, cap / 2)
        prev = self.base_delay if previous is None else previous
        return min(self.max_delay, rng.uniform(self.base_delay, max(self.base_delay, prev * 3)))


NO_RETRY = RetryPolicy(max_attempts=1)


# =========================================================================== observer

RetryAction = Literal["retry", "success", "give_up", "cancelled", "abandoned", "aborted"]


@dataclass(frozen=True)
class RetryEvent:
    """What the retry layer did; see the module docstring ("Observability")."""

    action: RetryAction
    provider: str
    model: str
    attempt: int
    """1-based number of the last attempt started."""
    error: LLMError | None
    """The attempt's error (``retry``), the error being raised (``give_up``), else None."""
    delay: float
    """Sleep before the next attempt (``retry``); 0.0 otherwise."""
    delays: tuple[float, ...]
    """Every sleep of this call so far, including ``delay``."""
    elapsed: float
    """Seconds since the call started, on the injected clock."""
    reason: GiveUpReason | None = None
    streamed: bool = False
    restarted: bool = False
    """A ``StreamRestart`` was emitted: partial output from a failed attempt was voided."""
    exception: BaseException | None = None
    """The exception that ended the call for ``cancelled`` / ``abandoned`` / ``aborted``."""


RetryObserver = Callable[[RetryEvent], None]


class _Run:
    """Book-keeping for one logical call (all its attempts)."""

    def __init__(self, owner: RetryingModel, *, streamed: bool) -> None:
        self.owner = owner
        self.policy = owner.policy
        self.clock = owner.clock
        self.streamed = streamed
        self.started = self.clock.now()
        self.deadline_at = (
            None if self.policy.deadline is None else self.started + self.policy.deadline
        )
        self.attempt = 0
        self.delays: list[float] = []
        self.previous: float | None = None
        self.restarted = False
        self.finished = False
        self.last_error: LLMError | None = None

    def next_request(self, request: Request) -> Request:
        self.attempt += 1
        if self.deadline_at is None:
            return request
        remaining = max(_MIN_ATTEMPT_TIMEOUT, self.deadline_at - self.clock.now())
        if request.timeout_s is not None and request.timeout_s <= remaining:
            return request
        return request.model_copy(update={"timeout_s": remaining})

    def blocked(self) -> bool:
        """Before a retry attempt: True (and the give-up event emitted) if the stack
        below no longer admits calls (its breaker opened while we slept)."""
        if self.attempt == 0 or admits(self.owner.wrapped, 0.0):
            return False
        self._finish("give_up", self.last_error, reason="circuit_open")
        return True

    def on_failure(self, err: LLMError, *, output_streamed: bool) -> float | None:
        """Delay before the next attempt, or None to give up (event emitted either way)."""
        self.last_error = err
        p = self.policy
        elapsed = self.clock.now() - self.started
        reason: GiveUpReason | None = None
        delay = 0.0
        if not err.retryable:
            reason = "not_retryable"
        elif output_streamed and not p.restart_streams:
            reason = "output_already_streamed"
        elif self.attempt >= p.max_attempts:
            reason = "attempts_exhausted"
        else:
            delay = p.backoff(len(self.delays), self.owner.rng, self.previous)
            self.previous = delay
            if err.retry_after is not None:
                if err.retry_after > p.max_retry_after:
                    reason = "retry_after_too_long"
                else:
                    delay = max(delay, err.retry_after)
            if reason is None and p.deadline is not None and elapsed + delay >= p.deadline:
                reason = "deadline"
            if reason is None and not admits(self.owner.wrapped, delay):
                reason = "circuit_open"
        if reason is not None:
            self._finish("give_up", err, reason=reason)
            return None
        self.delays.append(delay)
        self._emit("retry", err, delay)
        return delay

    def succeeded(self) -> None:
        self._finish("success", None)

    def interrupted(self, exc: BaseException) -> None:
        """A non-retry exit (cancelled, abandoned, unexpected exception)."""
        if not self.finished:
            self._finish(outcome_of(exc), None, exception=exc)

    def _finish(
        self,
        action: RetryAction,
        err: LLMError | None,
        *,
        reason: GiveUpReason | None = None,
        exception: BaseException | None = None,
    ) -> None:
        self.finished = True
        self._emit(action, err, 0.0, reason=reason, exception=exception)

    def _emit(
        self,
        action: RetryAction,
        err: LLMError | None,
        delay: float,
        *,
        reason: GiveUpReason | None = None,
        exception: BaseException | None = None,
    ) -> None:
        if self.owner.observer is None:
            return
        notify(
            self.owner.observer,
            RetryEvent(
                action=action,
                provider=self.owner.provider,
                model=self.owner.model,
                attempt=self.attempt,
                error=err,
                delay=delay,
                delays=tuple(self.delays),
                elapsed=self.clock.now() - self.started,
                reason=reason,
                streamed=self.streamed,
                restarted=self.restarted,
                exception=exception,
            ),
        )


# =========================================================================== wrapper


class RetryingModel(Wrapper):
    """``ChatModel`` wrapper that retries retryable errors per :class:`RetryPolicy`."""

    def __init__(
        self,
        inner: ChatModel,
        policy: RetryPolicy | None = None,
        *,
        clock: Clock | None = None,
        rng: random.Random | None = None,
        observer: RetryObserver | None = None,
    ) -> None:
        super().__init__(inner)
        self.policy = policy or RetryPolicy()
        self.clock: Clock = clock or SYSTEM_CLOCK
        self.rng = rng or random.Random()
        self.observer = observer

    async def complete(self, request: Request) -> Response:
        run = _Run(self, streamed=False)
        try:
            while True:
                if run.blocked():
                    assert run.last_error is not None
                    raise run.last_error
                try:
                    with deadline_scope(run.deadline_at):
                        response = await self._inner.complete(run.next_request(request))
                except LLMError as err:
                    delay = run.on_failure(err, output_streamed=False)
                    if delay is None:
                        raise
                else:
                    run.succeeded()
                    return response
                await self.clock.sleep(delay)
        except BaseException as exc:
            run.interrupted(exc)
            raise

    async def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
        run = _Run(self, streamed=True)
        try:
            while True:
                if run.blocked():
                    assert run.last_error is not None
                    raise run.last_error
                dirty = False  # events yielded since the last StreamRestart
                failure: LLMError | None = None
                events = self._inner.stream(run.next_request(request))
                try:
                    while True:
                        try:
                            with deadline_scope(run.deadline_at):
                                event = await next_event(events)
                        except LLMError as err:
                            failure = err
                            break
                        if event is None:
                            break
                        if isinstance(event, MessageEnd):
                            run.succeeded()
                            yield event
                            return
                        dirty = not isinstance(event, StreamRestart)
                        yield event
                finally:
                    await events.aclose()
                if failure is None:  # ended without MessageEnd (not an adapter)
                    run.succeeded()
                    return
                delay = run.on_failure(failure, output_streamed=dirty)
                if delay is None:
                    raise failure
                if dirty:
                    run.restarted = True
                    yield StreamRestart(
                        reason=f"retrying after {type(failure).__name__} "
                        f"(attempt {run.attempt} of {self.policy.max_attempts}): {failure}"
                    )
                await self.clock.sleep(delay)
        except BaseException as exc:
            run.interrupted(exc)
            raise
