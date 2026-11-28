"""RetryingModel / RetryPolicy / clocks, on ScriptedModel with virtual (and briefly real) time."""

from __future__ import annotations

import asyncio
import contextlib
import random
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable
from typing import Any

import pytest

from kit.llm.adapters.base import ChatModel, UsageRecord
from kit.llm.clock import SystemClock, current_deadline, deadline_scope
from kit.llm.errors import (
    AdapterError,
    AuthError,
    BadRequestError,
    LLMError,
    OverloadedError,
    ProviderError,
    QuotaExhaustedError,
    RateLimitError,
    ServerError,
    StreamInterruptedError,
    UnsupportedCapability,
)
from kit.llm.retry import (
    RetryEvent,
    RetryingModel,
    RetryPolicy,
    attach_usage_hook,
    leaf_models,
)
from kit.llm.router import BreakerPolicy, CircuitBreaker, CircuitBreakerModel
from kit.llm.streaming import MessageEnd, StreamEvent, StreamRestart, TextDelta, accumulate
from kit.llm.types import Message, Request, Response, StopReason
from kit.testing import SCRIPTED_CAPABILITIES, ScriptedModel, ScriptExhausted, http_error, reply
from kit.testing.clock import ManualClock


def ask(text: str = "hi", **kw: Any) -> Request:
    return Request(messages=[Message.user(text)], **kw)


def make(
    script: list[Any],
    policy: RetryPolicy | None = None,
    *,
    clock: ManualClock | None = None,
    seed: int = 0,
) -> tuple[RetryingModel, ScriptedModel, ManualClock, list[RetryEvent]]:
    inner = ScriptedModel(script)
    clock = clock or ManualClock()
    events: list[RetryEvent] = []
    model = RetryingModel(
        inner,
        policy or RetryPolicy(jitter="none"),
        clock=clock,
        rng=random.Random(seed),
        observer=events.append,
    )
    return model, inner, clock, events


# --------------------------------------------------------------------------- policy


class TestPolicy:
    def test_exponential_schedule_is_capped(self) -> None:
        p = RetryPolicy(base_delay=1, multiplier=2, max_delay=5, jitter="none")
        rng = random.Random(0)
        assert [p.backoff(n, rng) for n in range(5)] == [1, 2, 4, 5, 5]

    def test_zero_base_delay_stays_zero_at_huge_retry_index(self) -> None:
        p = RetryPolicy(base_delay=0, multiplier=10, max_delay=7, jitter="none")
        assert p.cap(10_000) == 0

    def test_huge_retry_index_does_not_overflow(self) -> None:
        p = RetryPolicy(base_delay=1, multiplier=10, max_delay=7, jitter="none")
        assert p.cap(10_000) == 7

    @pytest.mark.parametrize("seed", range(25))
    def test_full_jitter_bounds_and_determinism(self, seed: int) -> None:
        p = RetryPolicy(base_delay=1, multiplier=2, max_delay=10)  # full jitter by default
        a = [p.backoff(n, random.Random(seed)) for n in range(6)]
        b = [p.backoff(n, random.Random(seed)) for n in range(6)]
        assert a == b
        for n, d in enumerate(a):
            assert 0 <= d <= p.cap(n)

    def test_full_jitter_actually_varies(self) -> None:
        p = RetryPolicy(base_delay=1, multiplier=2, max_delay=10)
        assert len({round(p.backoff(3, random.Random(s)), 9) for s in range(20)}) > 10

    @pytest.mark.parametrize("seed", range(10))
    def test_equal_jitter_bounds(self, seed: int) -> None:
        p = RetryPolicy(base_delay=2, multiplier=3, max_delay=50, jitter="equal")
        rng = random.Random(seed)
        for n in range(5):
            d = p.backoff(n, rng)
            assert p.cap(n) / 2 <= d <= p.cap(n)

    @pytest.mark.parametrize("seed", range(10))
    def test_decorrelated_jitter_bounds(self, seed: int) -> None:
        p = RetryPolicy(base_delay=1, max_delay=20, jitter="decorrelated")
        rng = random.Random(seed)
        prev = None
        for n in range(8):
            d = p.backoff(n, rng, prev)
            upper = min(20, 3 * (prev if prev is not None else 1))
            assert 1 <= d <= max(1, upper)
            prev = d

    @pytest.mark.parametrize(
        "kw",
        [
            {"max_attempts": 0},
            {"base_delay": -1},
            {"multiplier": 0.5},
            {"deadline": 0},
            {"max_retry_after": -1},
            {"jitter": "ful"},  # a typo must not silently pick another strategy
        ],
    )
    def test_invalid_policies_rejected(self, kw: dict[str, Any]) -> None:
        with pytest.raises(ValueError):  # noqa: PT011 - any of several messages
            RetryPolicy(**kw)


# --------------------------------------------------------------------------- complete


async def test_is_a_chat_model_and_delegates_identity() -> None:
    model, inner, _, _ = make([])
    assert isinstance(model, ChatModel)
    assert (model.provider, model.model, model.capabilities) == (
        inner.provider,
        inner.model,
        inner.capabilities,
    )
    assert leaf_models(model) == [inner]


async def test_retries_retryable_errors_with_backoff_then_succeeds() -> None:
    model, inner, clock, events = make(
        [http_error(529), http_error(503), reply("ok")],
        RetryPolicy(base_delay=1, multiplier=2, jitter="none"),
    )
    response = await model.complete(ask())
    assert response.text == "ok"
    assert inner.calls == 3
    assert clock.sleeps == [1, 2]
    assert clock.now() == 3
    assert [e.action for e in events] == ["retry", "retry", "success"]
    assert [type(e.error) for e in events[:2]] == [OverloadedError, OverloadedError]
    assert events[-1].attempt == 3
    assert events[-1].delays == (1, 2)
    assert events[-1].elapsed == 3


async def test_first_attempt_success_reports_one_success_event() -> None:
    model, _, clock, events = make([reply("ok")])
    await model.complete(ask())
    assert clock.sleeps == []
    assert [(e.action, e.attempt, e.delays) for e in events] == [("success", 1, ())]


async def test_seeded_full_jitter_sleeps_are_bounded_and_reproducible() -> None:
    async def sleeps_for(seed: int) -> list[float]:
        model, _, clock, _ = make(
            [http_error(500)] * 4 + [reply("ok")],
            RetryPolicy(max_attempts=5, base_delay=1, multiplier=2, max_delay=6),
            seed=seed,
        )
        await model.complete(ask())
        return clock.sleeps

    a, b, other = await sleeps_for(7), await sleeps_for(7), await sleeps_for(8)
    assert a == b
    assert a != other
    assert len(a) == 4
    for n, d in enumerate(a):
        assert 0 <= d <= min(6, 2**n)


async def test_attempts_exhausted_raises_the_original_error() -> None:
    errors = [OverloadedError("busy 1"), OverloadedError("busy 2"), OverloadedError("busy 3")]
    model, inner, clock, events = make(list(errors), RetryPolicy(max_attempts=3, jitter="none"))
    with pytest.raises(OverloadedError) as info:
        await model.complete(ask())
    assert info.value is errors[-1]
    assert inner.calls == 3
    assert len(clock.sleeps) == 2
    assert events[-1].action == "give_up"
    assert events[-1].reason == "attempts_exhausted"
    assert events[-1].error is errors[-1]
    assert events[-1].attempt == 3


@pytest.mark.parametrize(
    "error",
    [
        BadRequestError("bad"),
        AuthError("no key"),
        QuotaExhaustedError("out of credit"),
        UnsupportedCapability("no images", capability="input_modalities.image"),
        AdapterError("bug"),
        ProviderError("???"),
        ServerError("x-should-retry: false", retryable=False),  # instance override wins
    ],
    ids=lambda e: type(e).__name__,
)
async def test_non_retryable_errors_are_not_retried(error: LLMError) -> None:
    model, inner, clock, events = make([error, reply("never")])
    with pytest.raises(type(error)) as info:
        await model.complete(ask())
    assert info.value is error
    assert inner.calls == 1
    assert clock.sleeps == []
    assert [(e.action, e.reason) for e in events] == [("give_up", "not_retryable")]


async def test_instance_override_can_make_an_error_retryable() -> None:
    model, inner, _, _ = make([ProviderError("transient", retryable=True), reply("ok")])
    assert (await model.complete(ask())).text == "ok"
    assert inner.calls == 2


async def test_unsupported_capability_raised_before_network_is_not_retried() -> None:
    from kit.llm.capabilities import ModelCapabilities

    inner = ScriptedModel(
        [reply("never")],
        capabilities=ModelCapabilities(context_window=1000, max_output_tokens=100),
    )
    model = RetryingModel(inner, RetryPolicy(jitter="none"), clock=ManualClock())
    with pytest.raises(UnsupportedCapability):
        await model.complete(ask(effort="high"))
    assert inner.calls == 0


# --------------------------------------------------------------------------- retry-after


async def test_retry_after_is_a_floor_on_the_delay() -> None:
    model, _, clock, events = make(
        [http_error(429, headers={"retry-after": "7"}), reply("ok")],
        RetryPolicy(base_delay=1),  # full jitter: backoff <= 1
    )
    await model.complete(ask())
    assert clock.sleeps == [7]
    assert isinstance(events[0].error, RateLimitError)


async def test_backoff_wins_when_longer_than_retry_after() -> None:
    model, _, clock, _ = make(
        [http_error(503, headers={"retry-after": "2"}), reply("ok")],
        RetryPolicy(base_delay=10, jitter="none"),
    )
    await model.complete(ask())
    assert clock.sleeps == [10]


async def test_retry_after_may_exceed_max_delay_up_to_max_retry_after() -> None:
    model, _, clock, _ = make(
        [RateLimitError("slow down", retry_after=45), reply("ok")],
        RetryPolicy(max_delay=5, max_retry_after=60, jitter="none"),
    )
    await model.complete(ask())
    assert clock.sleeps == [45]


async def test_retry_after_above_cap_gives_up_immediately() -> None:
    err = RateLimitError("come back in two minutes", retry_after=120)
    model, inner, clock, events = make([err, reply("never")], RetryPolicy(max_retry_after=60))
    with pytest.raises(RateLimitError) as info:
        await model.complete(ask())
    assert info.value is err
    assert inner.calls == 1
    assert clock.sleeps == []
    assert events[-1].reason == "retry_after_too_long"


# --------------------------------------------------------------------------- deadline


async def test_deadline_stops_retrying_and_clamps_attempt_timeouts() -> None:
    model, inner, clock, events = make(
        [http_error(500), http_error(500), reply("never")],
        RetryPolicy(base_delay=2, multiplier=2, jitter="none", deadline=5),
    )
    with pytest.raises(ServerError):
        await model.complete(ask(timeout_s=60))
    # attempt 1 at t=0 (timeout clamped 60 -> 5), sleep 2, attempt 2 at t=2 (clamped to 3),
    # next sleep would be 4: 2 + 4 >= 5 -> give up.
    assert inner.calls == 2
    assert clock.sleeps == [2]
    assert [r.timeout_s for r in inner.original_requests] == [5, 3]
    assert events[-1].reason == "deadline"


async def test_deadline_keeps_a_shorter_request_timeout() -> None:
    model, inner, _, _ = make([reply("ok")], RetryPolicy(deadline=30))
    await model.complete(ask(timeout_s=4))
    assert inner.original_requests[0].timeout_s == 4


async def test_retry_after_past_the_deadline_gives_up() -> None:
    model, inner, clock, events = make(
        [RateLimitError("wait", retry_after=20), reply("never")],
        RetryPolicy(deadline=10, max_retry_after=60),
    )
    with pytest.raises(RateLimitError):
        await model.complete(ask())
    assert inner.calls == 1
    assert clock.sleeps == []
    assert events[-1].reason == "deadline"


# --------------------------------------------------------------------------- cancellation


async def test_cancellation_inside_the_call_is_never_retried() -> None:
    model, inner, clock, events = make([asyncio.CancelledError(), reply("never")])
    with pytest.raises(asyncio.CancelledError):
        await model.complete(ask())
    assert inner.calls == 1
    assert clock.sleeps == []
    assert [e.action for e in events] == ["cancelled"]


async def test_cancellation_during_backoff_propagates_and_stops() -> None:
    clock = ManualClock(autojump=False)
    model, inner, _, events = make(
        [http_error(500), reply("never")], RetryPolicy(base_delay=10, jitter="none"), clock=clock
    )
    task = asyncio.ensure_future(model.complete(ask()))
    await clock.advance(1)  # first attempt fails; now sleeping until t=10
    assert inner.calls == 1
    assert clock.pending == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await clock.advance(100)
    assert inner.calls == 1
    assert clock.pending == 0
    assert [e.action for e in events] == ["retry", "cancelled"]


# --------------------------------------------------------------------------- streams


async def collect(model: ChatModel, request: Request) -> list[Any]:
    return [e async for e in model.stream(request)]


async def test_stream_failure_before_output_is_retried_transparently() -> None:
    model, inner, clock, _ = make([http_error(529), reply("hello there")])
    events = await collect(model, ask())
    assert not any(isinstance(e, StreamRestart) for e in events)
    assert isinstance(events[-1], MessageEnd)
    assert events[-1].response.text == "hello there"
    assert inner.calls == 2
    assert clock.sleeps == [1]


@pytest.mark.parametrize(
    "broken",
    [
        reply("partial output that breaks", interrupt_after=5),
        reply(
            "partial output that breaks",
            interrupt_after=5,
            interrupt_with=http_error(200, overloaded=True),
        ),
    ],
    ids=["dropped", "in-stream-overload"],
)
async def test_stream_failure_after_output_emits_restart_then_retries(broken: Any) -> None:
    records: list[UsageRecord] = []
    model, inner, _, retry_events = make([broken, reply("second answer")])
    inner.add_usage_hook(records.append)
    events = await collect(model, ask())
    restarts = [i for i, e in enumerate(events) if isinstance(e, StreamRestart)]
    assert len(restarts) == 1
    before = "".join(e.text for e in events[: restarts[0]] if isinstance(e, TextDelta))
    after = "".join(e.text for e in events[restarts[0] :] if isinstance(e, TextDelta))
    assert before
    assert "partial output that breaks".startswith(before)
    assert after == "second answer"
    # A consumer folding events gets exactly the successful answer.
    assert (await accumulate(_aiter(events))).text == "second answer"
    # Each billed call reported exactly once: the broken one as partial.
    assert [r.partial for r in records] == [True, False]
    assert retry_events[-1].action == "success"
    assert retry_events[-1].restarted is True


async def _aiter(items: list[Any]) -> AsyncIterator[Any]:
    for item in items:
        yield item


async def drain(stream: AsyncIterator[Any], into: list[Any]) -> None:
    async for event in stream:
        into.append(event)


async def test_stream_restart_disabled_raises_after_output() -> None:
    model, inner, _, events = make(
        [reply("partial", interrupt_after=4), reply("never")],
        RetryPolicy(restart_streams=False, jitter="none"),
    )
    seen: list[Any] = []
    with pytest.raises(StreamInterruptedError):
        await drain(model.stream(ask()), seen)
    assert seen
    assert not any(isinstance(e, StreamRestart) for e in seen)
    assert inner.calls == 1
    assert events[-1].reason == "output_already_streamed"


async def test_stream_failure_before_output_retries_even_without_restarts() -> None:
    model, inner, _, _ = make(
        [http_error(500), reply("ok")], RetryPolicy(restart_streams=False, jitter="none")
    )
    events = await collect(model, ask())
    assert events[-1].response.text == "ok"
    assert inner.calls == 2


async def test_stream_non_retryable_error_mid_stream_is_raised_without_restart() -> None:
    model, inner, _, _ = make(
        [
            reply("partial", interrupt_after=4, interrupt_with=AuthError("revoked")),
            reply("never"),
        ]
    )
    seen: list[Any] = []
    with pytest.raises(AuthError):
        await drain(model.stream(ask()), seen)
    assert not any(isinstance(e, StreamRestart) for e in seen)
    assert inner.calls == 1


async def test_stream_exhaustion_raises_original_error() -> None:
    errors = [StreamInterruptedError("drop 1"), StreamInterruptedError("drop 2")]
    model, inner, _, _ = make(list(errors), RetryPolicy(max_attempts=2, jitter="none"))
    with pytest.raises(StreamInterruptedError) as info:
        await collect(model, ask())
    assert info.value is errors[-1]
    assert inner.calls == 2


async def test_abandoned_stream_closes_the_inner_stream() -> None:
    records: list[UsageRecord] = []
    model, inner, _, events = make([reply("a long answer that we stop reading")])
    inner.add_usage_hook(records.append)
    async with contextlib.aclosing(model.stream(ask())) as stream:
        async for e in stream:
            if isinstance(e, TextDelta):
                break
    assert [r.partial for r in records] == [True]
    assert [e.action for e in events] == ["abandoned"]  # the consumer walked away


async def test_cancelled_stream_consumer_is_not_retried() -> None:
    clock = ManualClock(autojump=False)
    inner = ScriptedModel([http_error(500), reply("never")])
    model = RetryingModel(inner, RetryPolicy(base_delay=5, jitter="none"), clock=clock)

    async def consume() -> list[Any]:
        return [e async for e in model.stream(ask())]

    task = asyncio.ensure_future(consume())
    await clock.advance(1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await clock.advance(10)
    assert inner.calls == 1


# --------------------------------------------------------------------------- usage hooks


async def test_usage_hook_forwarding_reports_each_attempt_once() -> None:
    model, inner, _, _ = make([http_error(529), reply("ok")])
    records: list[UsageRecord] = []
    remove = model.add_usage_hook(records.append)
    await model.complete(ask())
    assert len(records) == 1  # the 529 billed nothing; the success once
    remove()
    inner.add(reply("again"))
    await model.complete(ask())
    assert len(records) == 1


def test_attach_usage_hook_requires_adapters_with_hooks() -> None:
    class Bare:
        provider = "x"
        model = "y"

    with pytest.raises(TypeError, match="add_usage_hook"):
        attach_usage_hook(Bare(), lambda r: None)


# --------------------------------------------------------------------------- clock


async def test_manual_clock_autojump_wakes_concurrent_sleepers_in_order() -> None:
    clock = ManualClock()
    woke: list[tuple[str, float]] = []

    async def sleeper(name: str, d: float) -> None:
        await clock.sleep(d)
        woke.append((name, clock.now()))

    await asyncio.gather(sleeper("c", 3), sleeper("a", 1), sleeper("b", 2), sleeper("a2", 1))
    assert woke == [("a", 1), ("a2", 1), ("b", 2), ("c", 3)]
    assert clock.now() == 3


async def test_manual_clock_without_autojump_moves_only_on_advance() -> None:
    clock = ManualClock(autojump=False)
    done: list[float] = []

    async def sleeper(d: float) -> None:
        await clock.sleep(d)
        done.append(clock.now())

    tasks = [asyncio.ensure_future(sleeper(d)) for d in (1, 5)]
    await clock.advance(0.5)
    assert done == []
    await clock.advance(1)
    assert done == [1]
    assert clock.now() == 1.5
    await clock.advance(10)
    assert done == [1, 5]
    await asyncio.gather(*tasks)


async def test_manual_clock_skips_cancelled_sleepers() -> None:
    clock = ManualClock(autojump=False)
    task = asyncio.ensure_future(clock.sleep(5))
    await clock.advance(1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert clock.pending == 0
    await clock.advance(10)
    assert clock.now() == 11


# --------------------------------------------------------------------------- decorrelated


@pytest.mark.parametrize("seed", range(5))
async def test_decorrelated_jitter_threads_the_previous_delay_through_calls(seed: int) -> None:
    policy = RetryPolicy(max_attempts=6, base_delay=1, max_delay=100, jitter="decorrelated")
    model, _, clock, _ = make([http_error(500)] * 5 + [reply("ok")], policy, seed=seed)
    await model.complete(ask())
    rng, prev, expected = random.Random(seed), None, []
    for n in range(5):
        prev = policy.backoff(n, rng, prev)
        expected.append(prev)
    assert clock.sleeps == expected
    bound = 1.0
    for d in clock.sleeps:
        assert 1 <= d <= max(1, 3 * bound)
        bound = d


# --------------------------------------------------------------------------- breaker awareness


async def bounded[T](aw: Awaitable[T], seconds: float = 5.0) -> T:
    """Fail (TimeoutError) instead of hanging when a regression leaves a task sleeping on
    a clock that never moves."""
    return await asyncio.wait_for(aw, seconds)


def guarded(
    script: list[Any], *, threshold: int = 1, autojump: bool = False
) -> tuple[RetryingModel, ScriptedModel, ManualClock, CircuitBreaker, list[RetryEvent]]:
    clock = ManualClock(autojump=autojump)
    inner = ScriptedModel(script)
    breaker = CircuitBreaker(BreakerPolicy(failure_threshold=threshold, cooldown_s=60), clock=clock)
    events: list[RetryEvent] = []
    model = RetryingModel(
        CircuitBreakerModel(inner, breaker),
        RetryPolicy(base_delay=10, jitter="none"),
        clock=clock,
        observer=events.append,
    )
    return model, inner, clock, breaker, events


async def test_gives_up_before_sleeping_when_the_breaker_opened() -> None:
    err = OverloadedError("503", retry_after=30)
    model, inner, clock, _, events = guarded([err, reply("never")])
    with pytest.raises(OverloadedError) as info:
        await bounded(model.complete(ask()))  # a regression would sleep on a frozen clock
    assert info.value is err  # the provider's error, not CircuitOpenError
    assert clock.now() == 0
    assert clock.sleeps == []
    assert inner.calls == 1
    assert (events[-1].action, events[-1].reason) == ("give_up", "circuit_open")


async def test_stream_gives_up_before_sleeping_when_the_breaker_opened() -> None:
    model, inner, clock, _, events = guarded([reply("partial", interrupt_after=4)])
    seen: list[Any] = []
    with pytest.raises(StreamInterruptedError):
        await bounded(drain(model.stream(ask()), seen))
    assert inner.calls == 1
    assert clock.sleeps == []
    assert not any(isinstance(e, StreamRestart) for e in seen)
    assert events[-1].reason == "circuit_open"


async def test_caller_in_backoff_gives_up_when_the_breaker_opens_meanwhile() -> None:
    first, second = ServerError("first 500"), ServerError("second 500")
    model, inner, clock, _, events = guarded([first, second, reply("never")], threshold=2)
    a = asyncio.ensure_future(model.complete(ask()))
    await clock.advance(1)  # a: attempt 1 failed (1 failure), sleeping until t=10
    with pytest.raises(ServerError) as b_info:
        await bounded(model.complete(ask()))  # b: 2nd failure opens the breaker; gives up
    assert b_info.value is second
    await clock.advance(10)  # a wakes, sees the open breaker, does not call the provider
    with pytest.raises(ServerError) as a_info:
        await bounded(a)
    assert a_info.value is first
    assert inner.calls == 2
    assert [e.reason for e in events if e.action == "give_up"] == ["circuit_open"] * 2


async def test_retries_continue_while_the_breaker_stays_closed() -> None:
    model, inner, _, _, events = guarded([http_error(500), reply("ok")], threshold=5, autojump=True)
    await model.complete(ask())
    assert inner.calls == 2
    assert [e.action for e in events] == ["retry", "success"]


# --------------------------------------------------------------------------- final events


async def test_stream_consumer_stopping_at_message_end_is_a_success() -> None:
    model, _, _, events = make([reply("done")])
    async with contextlib.aclosing(model.stream(ask())) as stream:
        async for e in stream:
            if isinstance(e, MessageEnd):
                break
    assert [e.action for e in events] == ["success"]


async def test_unexpected_exception_is_reported_as_aborted() -> None:
    model, _, _, events = make([])
    with pytest.raises(ScriptExhausted):
        await model.complete(ask())
    assert [e.action for e in events] == ["aborted"]
    assert isinstance(events[0].exception, ScriptExhausted)


async def test_every_call_gets_exactly_one_final_event() -> None:
    model, _, _, events = make(
        [reply("a"), BadRequestError("bad"), reply("b, abandoned"), reply("c")]
    )
    await model.complete(ask())
    with pytest.raises(BadRequestError):
        await model.complete(ask())
    async with contextlib.aclosing(model.stream(ask())) as stream:
        async for e in stream:
            if isinstance(e, TextDelta):
                break
    await collect(model, ask())
    finals = [e.action for e in events if e.action != "retry"]
    assert finals == ["success", "give_up", "abandoned", "success"]


# --------------------------------------------------------------------------- deadline scope


async def test_deadline_is_published_for_inner_layers() -> None:
    clock = ManualClock(start=100)
    seen: list[float | None] = []

    def step(_: Request) -> Any:
        seen.append(current_deadline())
        return reply("ok")

    model = RetryingModel(ScriptedModel([step, step]), RetryPolicy(deadline=5), clock=clock)
    await model.complete(ask())
    _ = [e async for e in model.stream(ask())]
    assert seen == [105, 105]
    assert current_deadline() is None


def test_deadline_scopes_only_tighten() -> None:
    with deadline_scope(10):
        with deadline_scope(20):
            assert current_deadline() == 10
        with deadline_scope(5):
            assert current_deadline() == 5
        with deadline_scope(None):
            assert current_deadline() == 10
    assert current_deadline() is None


# --------------------------------------------------------------------------- real clock


async def test_retry_backoff_on_the_real_clock() -> None:
    inner = ScriptedModel([http_error(500), http_error(500), reply("ok")])
    model = RetryingModel(
        inner, RetryPolicy(base_delay=0.01, multiplier=1, jitter="none"), clock=SystemClock()
    )
    started = time.monotonic()
    assert (await model.complete(ask())).text == "ok"
    elapsed = time.monotonic() - started
    assert elapsed >= 0.02  # two real backoff sleeps (no upper bound: CI may stall)
    assert inner.calls == 3


async def test_system_clock_basics() -> None:
    clock = SystemClock()
    a = clock.now()
    await clock.sleep(-1)  # negative sleeps are a no-op, not an error
    await clock.sleep(0.005)
    assert clock.now() - a >= 0.005


async def test_manual_clock_moves_at_epoch_scale() -> None:
    clock = ManualClock(start=1.7e9)
    await clock.sleep(1e-12)  # far below the float resolution at 1.7e9
    assert clock.now() > 1.7e9


# --------------------------------------------------------------------------- review 2


async def test_retry_waits_out_a_probe_in_flight_instead_of_giving_up() -> None:
    """A call admitted before an outage fails while the half-open probe is in flight;
    its backoff ends after the probe closed the breaker, so it must retry, not give up."""
    clock = ManualClock()
    breaker = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=5), clock=clock)
    calls = {"n": 0}

    class Inner:
        provider = "p"
        model = "pm"
        capabilities = SCRIPTED_CAPABILITIES

        async def complete(self, request: Request) -> Response:
            calls["n"] += 1
            n = calls["n"]
            if n == 1:  # A: admitted while closed, slow, fails at t=7 (stale permit)
                await clock.sleep(7)
                raise OverloadedError("blip")
            if n == 2:  # B: opens the breaker at t=0
                raise OverloadedError("down")
            if n == 3:  # P: the half-open probe from t=5.5 to t=8.5, succeeds
                await clock.sleep(3)
            return Response(message=Message.assistant("ok"), stop_reason=StopReason.END_TURN)

        async def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
            raise NotImplementedError
            yield  # pragma: no cover

    guarded_model = CircuitBreakerModel(Inner(), breaker)
    retrying = RetryingModel(
        guarded_model, RetryPolicy(max_attempts=3, base_delay=2, jitter="none"), clock=clock
    )
    single = RetryingModel(guarded_model, RetryPolicy(max_attempts=1), clock=clock)
    a = asyncio.ensure_future(retrying.complete(ask()))
    await asyncio.sleep(0)
    with pytest.raises(OverloadedError):
        await single.complete(ask())  # B
    await clock.sleep(5.5)
    probe = asyncio.ensure_future(single.complete(ask()))
    assert (await a).text == "ok"  # retried at t=9, after the probe closed the breaker
    assert clock.now() == 9
    await probe


async def test_deadline_does_not_leak_into_tasks_spawned_during_the_call() -> None:
    clock = ManualClock()
    spawned: list[float | None] = []
    tasks: list[asyncio.Task[None]] = []

    def step(_: Request) -> Any:
        async def background() -> None:
            await asyncio.sleep(0)
            spawned.append(current_deadline())

        tasks.append(asyncio.ensure_future(background()))
        return reply("ok")

    model = RetryingModel(ScriptedModel([step]), RetryPolicy(deadline=10), clock=clock)
    await model.complete(ask())
    await asyncio.gather(*tasks)
    assert spawned == [None]


async def test_a_raising_observer_does_not_fail_the_call(caplog: pytest.LogCaptureFixture) -> None:
    def broken(_: RetryEvent) -> None:
        raise RuntimeError("tracing backend down")

    inner = ScriptedModel([http_error(500), reply("ok")])
    model = RetryingModel(inner, RetryPolicy(jitter="none"), clock=ManualClock(), observer=broken)
    with caplog.at_level("ERROR", logger="kit.llm.reliability"):
        assert (await model.complete(ask())).text == "ok"
    assert inner.calls == 2
    assert "tracing backend down" in caplog.text
