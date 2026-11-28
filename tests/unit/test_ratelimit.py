"""Token-bucket RateLimiter, RateLimitedModel and RateLimiterRegistry on virtual time."""

from __future__ import annotations

import asyncio
import contextlib
import random
import time
from collections.abc import AsyncGenerator
from typing import Any

import pytest

from kit.llm.adapters.base import ChatModel
from kit.llm.capabilities import Modality
from kit.llm.clock import SystemClock, deadline_scope, fallback_scope
from kit.llm.errors import OverloadedError, RateLimitError, ServerError, UnsupportedCapability
from kit.llm.ratelimit import (
    LimiterEvent,
    RateLimitedModel,
    RateLimiter,
    RateLimiterRegistry,
    RateLimits,
    RateLimitWaitError,
    chars_per_token_estimator,
    estimate_request_tokens,
)
from kit.llm.router import BreakerPolicy, CircuitBreaker, CircuitBreakerModel
from kit.llm.streaming import MessageEnd, StreamEvent, TextDelta
from kit.llm.types import (
    ImageBlock,
    Message,
    Request,
    Response,
    StopReason,
    ToolCallBlock,
    ToolResultBlock,
    ToolSpec,
    Usage,
)
from kit.testing import SCRIPTED_CAPABILITIES, ScriptedModel, http_error, reply
from kit.testing.clock import ManualClock


def ask(text: str = "hi", **kw: Any) -> Request:
    return Request(messages=[Message.user(text)], **kw)


def rpm(n: float, burst: float | None = None) -> RateLimits:
    return RateLimits(requests_per_minute=n, request_burst=burst)


def tpm(n: float, burst: float | None = None) -> RateLimits:
    return RateLimits(tokens_per_minute=n, token_burst=burst)


# ------------------------------------------------------------------------------------- bucket math


async def test_burst_then_steady_refill() -> None:
    clock = ManualClock(autojump=False)
    limiter = RateLimiter(rpm(60, burst=5), clock=clock)  # 1 request / second
    for _ in range(5):
        await limiter.acquire()
    assert limiter.available() == (0, None)
    sixth = asyncio.ensure_future(limiter.acquire())
    await clock.advance(0.5)
    assert not sixth.done()
    assert limiter.waiting == 1
    await clock.advance(0.5)
    assert sixth.done()
    assert limiter.waiting == 0


async def test_refill_is_continuous_and_capped_at_burst() -> None:
    clock = ManualClock(autojump=False)
    limiter = RateLimiter(rpm(120, burst=4), clock=clock)  # 2 / second
    for _ in range(4):
        await limiter.acquire()
    await clock.advance(1.25)
    assert limiter.available()[0] == pytest.approx(2.5)
    await clock.advance(100)
    assert limiter.available()[0] == 4


async def test_default_burst_is_the_per_minute_limit() -> None:
    limiter = RateLimiter(RateLimits(requests_per_minute=30, tokens_per_minute=9000))
    assert limiter.available() == (30, 9000)


async def test_token_bucket_waits_for_enough_tokens() -> None:
    clock = ManualClock()
    limiter = RateLimiter(tpm(600), clock=clock)  # 10 tokens / second, capacity 600
    await limiter.acquire(500)
    await limiter.acquire(200)  # 100 left, needs 100 more -> 10 s
    assert clock.now() == pytest.approx(10)


async def test_both_buckets_must_allow_the_call() -> None:
    clock = ManualClock()
    limiter = RateLimiter(
        RateLimits(requests_per_minute=60, tokens_per_minute=60, request_burst=10, token_burst=10),
        clock=clock,
    )
    await limiter.acquire(10)  # tokens exhausted, requests plentiful
    await limiter.acquire(5)  # waits for tokens: 5 s at 1 token/s
    assert clock.now() == pytest.approx(5)


async def test_oversized_request_proceeds_when_full_and_leaves_debt() -> None:
    clock = ManualClock()
    limiter = RateLimiter(tpm(600), clock=clock)  # capacity 600, 10 / s
    await limiter.acquire(1000)  # bigger than the bucket: admitted because it is full
    assert clock.now() == 0
    assert limiter.available()[1] == -400
    await limiter.acquire(10)  # must wait out the debt: (400 + 10) / 10
    assert clock.now() == pytest.approx(41)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"requests_per_minute": 0}, "> 0"),
        ({"tokens_per_minute": -5}, "> 0"),
        ({"tokens_per_minute": 100, "token_burst": 0}, "> 0"),
        ({"request_burst": 5}, "request_burst needs requests_per_minute"),
        ({"token_burst": 5}, "token_burst needs tokens_per_minute"),
    ],
)
def test_invalid_limits_rejected(kw: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RateLimits(**kw)


async def test_unlimited_limiter_never_waits() -> None:
    limiter = RateLimiter(clock=ManualClock(autojump=False))
    for _ in range(100):
        await limiter.acquire(10**9)
    assert limiter.available() == (None, None)


# ---------------------------------------------------------------------------------- reconciliation


async def test_reconcile_refunds_an_overestimate() -> None:
    limiter = RateLimiter(tpm(600), clock=ManualClock(autojump=False))
    reservation = await limiter.acquire(500)
    assert limiter.available()[1] == 100
    reservation.reconcile(tokens=120)
    assert limiter.available()[1] == 480
    reservation.reconcile(tokens=0)  # settles only once
    assert limiter.available()[1] == 480


async def test_reconcile_charges_an_underestimate_as_debt() -> None:
    clock = ManualClock()
    limiter = RateLimiter(tpm(600), clock=clock)
    reservation = await limiter.acquire(500)
    reservation.reconcile(tokens=900)
    assert limiter.available()[1] == -300
    await limiter.acquire(100)
    assert clock.now() == pytest.approx(40)


async def test_refund_returns_requests_and_tokens_capped_at_capacity() -> None:
    limiter = RateLimiter(
        RateLimits(requests_per_minute=10, tokens_per_minute=100), clock=ManualClock()
    )
    reservation = await limiter.acquire(30)
    assert limiter.available() == (9, 70)
    reservation.refund()
    assert limiter.available() == (10, 100)


# ---------------------------------------------------------------------------------------- fairness


async def test_waiters_are_served_fifo_even_when_later_ones_are_smaller() -> None:
    clock = ManualClock()
    limiter = RateLimiter(tpm(600, burst=100), clock=clock)  # 10 tokens / s
    await limiter.acquire(100)  # drain
    served: list[tuple[str, float]] = []

    async def call(name: str, tokens: int) -> None:
        await limiter.acquire(tokens)
        served.append((name, round(clock.now(), 6)))

    await asyncio.gather(call("big", 80), call("small1", 1), call("small2", 1))
    assert served == [("big", 8.0), ("small1", 8.1), ("small2", 8.2)]


async def test_many_concurrent_callers_respect_rate_and_order() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(60, burst=10), clock=clock)
    served: list[tuple[int, float]] = []

    async def call(i: int) -> None:
        await limiter.acquire()
        served.append((i, round(clock.now(), 6)))

    await asyncio.gather(*(call(i) for i in range(40)))
    assert [i for i, _ in served] == list(range(40))
    times = [t for _, t in served]
    assert times[:10] == [0.0] * 10
    assert times[10:] == [float(n) for n in range(1, 31)]
    # Never more than burst + rate * t admitted by time t.
    for k, t in enumerate(times):
        assert k + 1 <= 10 + t + 1e-9


# ------------------------------------------------------------------------------------ cancellation


async def test_cancelled_queued_waiter_consumes_nothing() -> None:
    clock = ManualClock(autojump=False)
    limiter = RateLimiter(tpm(600, burst=50), clock=clock)  # 10 / s
    await limiter.acquire(50)
    a = asyncio.ensure_future(limiter.acquire(50))
    b = asyncio.ensure_future(limiter.acquire(50))
    c = asyncio.ensure_future(limiter.acquire(50))
    await clock.advance(1)
    assert limiter.waiting == 3
    b.cancel()
    with pytest.raises(asyncio.CancelledError):
        await b
    assert limiter.waiting == 2
    await clock.advance(4)  # t = 5
    assert a.done()
    assert not c.done()
    await clock.advance(5)  # t = 10: c served right after a, b took nothing
    assert c.done()
    assert limiter.available()[1] == pytest.approx(0)
    assert limiter.waiting == 0


async def test_cancelled_head_hands_over_to_the_next_waiter() -> None:
    clock = ManualClock(autojump=False)
    limiter = RateLimiter(tpm(600, burst=50), clock=clock)
    await limiter.acquire(50)
    head = asyncio.ensure_future(limiter.acquire(50))
    nxt = asyncio.ensure_future(limiter.acquire(20))
    await clock.advance(1)
    head.cancel()  # cancelled while sleeping for capacity
    with pytest.raises(asyncio.CancelledError):
        await head
    await clock.advance(1)  # t = 2: 20 tokens refilled, next one served
    assert nxt.done()
    assert limiter.waiting == 0
    assert clock.pending == 0


async def test_cancelling_after_partial_acquisition_refunds_earlier_limiters() -> None:
    clock = ManualClock(autojump=False)
    provider = RateLimiter(rpm(60, burst=5), clock=clock)
    per_model = RateLimiter(rpm(60, burst=1), clock=clock)
    await per_model.acquire()  # drained
    model = RateLimitedModel(ScriptedModel([reply("never")]), [provider, per_model])
    task = asyncio.ensure_future(model.complete(ask()))
    await clock.advance(0.5)
    # One request taken from the provider bucket (then 0.5 s of refill) while the call
    # waits on the per-model limiter.
    assert provider.available()[0] == pytest.approx(4.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.available()[0] == pytest.approx(5)
    assert per_model.waiting == 0


# -------------------------------------------------------------------------------- pause / max wait


async def test_pause_blocks_admissions_until_it_ends() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(600), clock=clock)
    limiter.pause(10)
    limiter.pause(3)  # never shortens
    assert limiter.paused_until == 10
    await limiter.acquire()
    assert clock.now() == 10
    assert limiter.paused_until is None


async def test_pause_extended_while_head_is_sleeping_is_honoured() -> None:
    clock = ManualClock(autojump=False)
    limiter = RateLimiter(rpm(600), clock=clock)
    limiter.pause(5)
    task = asyncio.ensure_future(limiter.acquire())
    await clock.advance(1)
    limiter.pause(10)  # until t = 11
    await clock.advance(6)  # t = 7: original sleep ended, re-checks, sleeps again
    assert not task.done()
    await clock.advance(4)
    assert task.done()


async def test_max_wait_rejects_immediately_when_the_queue_is_too_long() -> None:
    clock = ManualClock(autojump=False)
    limiter = RateLimiter(rpm(60, burst=1), clock=clock)
    await limiter.acquire()
    queued = [asyncio.ensure_future(limiter.acquire()) for _ in range(3)]
    await clock.advance(0)
    with pytest.raises(RateLimitWaitError) as info:
        await limiter.acquire(max_wait=2)
    assert info.value.retry_after == pytest.approx(4)
    assert limiter.waiting == 3  # the rejected call never queued
    assert not info.value.retryable
    assert info.value.fallback_ok
    assert not info.value.trips_breaker
    await clock.advance(10)
    await asyncio.gather(*queued)


async def test_max_wait_is_rechecked_at_the_head() -> None:
    clock = ManualClock(autojump=False)
    limiter = RateLimiter(rpm(60, burst=1), clock=clock)
    await limiter.acquire()
    task = asyncio.ensure_future(limiter.acquire(max_wait=3))  # predicted 1 s: admitted
    await clock.advance(0.5)
    limiter.pause(30)  # a 429 elsewhere
    await clock.advance(1)
    with pytest.raises(RateLimitWaitError):
        await task
    assert limiter.waiting == 0


async def test_max_wait_satisfied_returns_normally() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(60, burst=1), clock=clock)
    await limiter.acquire()
    await limiter.acquire(max_wait=1)
    assert clock.now() == pytest.approx(1)


# --------------------------------------------------------------------------------------- estimator


def test_chars_per_token_estimate() -> None:
    call = ToolCallBlock(id="c1", name="look", arguments={"q": "x"}, arguments_text='{"q":"x"}')
    request = Request(
        system="s" * 40,
        messages=[
            Message.user("u" * 400, ImageBlock(url="https://example.com/a.png")),
            Message.assistant("a" * 4, call),
            Message.tool(ToolResultBlock.of(call, "r" * 8)),
        ],
        tools=[ToolSpec(name="look", description="d" * 10)],
    )
    tool_chars = 4 + 10 + len('{"properties":{},"type":"object"}')
    chars = 40 + 400 + 4 + 4 + len('{"q":"x"}') + 8 + tool_chars
    expected = -(-chars // 4) + 1600
    assert estimate_request_tokens(request) == expected
    assert chars_per_token_estimator(2, image_tokens=0)(request) == -(-chars // 2)


def test_estimator_rejects_bad_ratio() -> None:
    with pytest.raises(ValueError, match="chars_per_token"):
        chars_per_token_estimator(0)


# ----------------------------------------------------------------------------------------- wrapper


async def test_wrapper_is_a_chat_model_and_reconciles_with_actual_usage() -> None:
    limiter = RateLimiter(
        RateLimits(requests_per_minute=10, tokens_per_minute=1000), clock=ManualClock()
    )
    inner = ScriptedModel([reply("ok", usage=Usage(input_tokens=30, output_tokens=20))])
    model = RateLimitedModel(inner, limiter, estimator=lambda r: 400)
    assert isinstance(model, ChatModel)
    await model.complete(ask())
    assert limiter.available() == (9, 950)  # charged 50 actual, not 400 estimated


async def test_wrapper_keeps_the_estimate_when_the_call_fails_without_usage() -> None:
    limiter = RateLimiter(
        RateLimits(requests_per_minute=10, tokens_per_minute=1000), clock=ManualClock()
    )
    model = RateLimitedModel(ScriptedModel([http_error(500)]), limiter, estimator=lambda r: 400)
    with pytest.raises(ServerError):
        await model.complete(ask())
    assert limiter.available() == (9, 600)


async def test_structured_repair_is_charged_as_an_extra_request() -> None:
    from kit.llm.types import OutputSchema
    from kit.testing import json_reply

    limiter = RateLimiter(rpm(10), clock=ManualClock())
    inner = ScriptedModel([reply("not json"), json_reply({"a": 1})])
    model = RateLimitedModel(inner, limiter)
    schema = OutputSchema.from_json_schema({"type": "object"})
    response = await model.complete(ask(output_schema=schema))
    assert response.repair_attempts == 1
    assert limiter.available()[0] == 8


async def test_rate_limit_error_pauses_every_caller_of_the_provider() -> None:
    clock = ManualClock()
    registry = RateLimiterRegistry({"acme": rpm(600)}, clock=clock)
    started: list[float] = []

    def ok(_: Request) -> Any:
        started.append(clock.now())
        return reply("ok")

    a = registry.wrap(
        ScriptedModel([http_error(429, headers={"retry-after": "10"})], provider="acme", model="a")
    )
    b = registry.wrap(ScriptedModel([ok], provider="acme", model="b"))
    with pytest.raises(RateLimitError):
        await a.complete(ask())
    await b.complete(ask())  # other model, same provider: waits out the pause
    assert started == [10]


async def test_default_pause_applies_to_429_without_retry_after() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(600), clock=clock)
    model = RateLimitedModel(
        ScriptedModel([http_error(429), reply("ok")]), limiter, default_429_pause=3
    )
    with pytest.raises(RateLimitError):
        await model.complete(ask())
    await model.complete(ask())
    assert clock.now() == 3


async def test_wrapper_max_wait_error_names_the_model() -> None:
    clock = ManualClock(autojump=False)
    limiter = RateLimiter(rpm(60, burst=1), clock=clock)
    await limiter.acquire()
    model = RateLimitedModel(ScriptedModel([], provider="acme", model="m"), limiter, max_wait=0.5)
    with pytest.raises(RateLimitWaitError) as info:
        await model.complete(ask())
    assert (info.value.provider, info.value.model) == ("acme", "m")


async def test_stream_reconciles_with_final_usage() -> None:
    limiter = RateLimiter(tpm(1000), clock=ManualClock())
    inner = ScriptedModel([reply("streamed", usage=Usage(input_tokens=7, output_tokens=3))])
    model = RateLimitedModel(inner, limiter, estimator=lambda r: 500)
    events = [e async for e in model.stream(ask())]
    final = events[-1]
    assert isinstance(final, MessageEnd)
    assert final.response.text == "streamed"
    assert limiter.available()[1] == 990


async def test_abandoned_stream_reconciles_with_the_last_usage_snapshot() -> None:
    limiter = RateLimiter(tpm(1000), clock=ManualClock())
    inner = ScriptedModel([reply("a long streamed answer", usage=Usage(input_tokens=40))])
    model = RateLimitedModel(inner, limiter, estimator=lambda r: 500)
    async with contextlib.aclosing(model.stream(ask())) as stream:
        async for e in stream:
            if isinstance(e, TextDelta):
                break
    assert limiter.available()[1] == 960  # the input snapshot sent before the text


async def test_stream_429_mid_call_pauses_the_limiter() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(600), clock=clock)
    model = RateLimitedModel(
        ScriptedModel([http_error(429, headers={"retry-after": "4"})]), limiter
    )
    with pytest.raises(RateLimitError):
        _ = [e async for e in model.stream(ask())]
    assert limiter.paused_until == 4


# ---------------------------------------------------------------------------------------- registry


def test_registry_shares_one_limiter_per_provider() -> None:
    registry = RateLimiterRegistry(
        {"acme": rpm(60)}, models={("acme", "big"): rpm(10), ("other", "x"): rpm(5)}
    )
    small = registry.limiters_for("acme", "small")
    big = registry.limiters_for("acme", "big")
    assert len(small) == 1
    assert len(big) == 2
    assert small[0] is big[0] is registry.for_provider("acme")
    assert big[1] is registry.for_model("acme", "big")
    assert registry.limiters_for("other", "x") == [registry.for_model("other", "x")]
    assert registry.limiters_for("nobody", "m") == []


def test_registry_wrap_leaves_unlimited_models_alone() -> None:
    registry = RateLimiterRegistry({"acme": rpm(60)})
    plain = ScriptedModel(provider="free")
    assert registry.wrap(plain) is plain
    wrapped = registry.wrap(ScriptedModel(provider="acme"))
    assert isinstance(wrapped, RateLimitedModel)
    assert wrapped.limiters == (registry.for_provider("acme"),)


# ----------------------------------------------------------------------------- pause cap (major 1)


async def test_a_429_pause_is_capped() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(600), clock=clock)
    model = RateLimitedModel(
        ScriptedModel([http_error(429, headers={"retry-after": "3600"})]), limiter
    )
    with pytest.raises(RateLimitError):
        await model.complete(ask())
    assert limiter.paused_until == 60  # DEFAULT_MAX_PAUSE, not an hour


async def test_pause_cap_is_configurable() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(600), clock=clock)
    model = RateLimitedModel(
        ScriptedModel([http_error(429, headers={"retry-after": "3600"})]), limiter, max_pause=None
    )
    with pytest.raises(RateLimitError):
        await model.complete(ask())
    assert limiter.paused_until == 3600


async def test_paused_limiter_fails_bounded_callers_fast() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(600), clock=clock)
    limiter.pause(50)
    with pytest.raises(RateLimitWaitError) as info:
        await limiter.acquire(max_wait=5)
    assert clock.now() == 0
    assert info.value.needed == pytest.approx(50)
    assert info.value.waited == 0
    assert info.value.max_wait == 5


# ------------------------------------------------------------------------- bounded waits (major 2)


async def test_queued_bounded_waiter_fails_fast_when_a_pause_arrives() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(60, burst=1), clock=clock, name="acme")
    await limiter.acquire()
    head = asyncio.ensure_future(limiter.acquire())  # unbounded, waits 1 s for refill
    await asyncio.sleep(0)
    bounded = asyncio.ensure_future(limiter.acquire(max_wait=5))  # predicted 2 s: queued
    await asyncio.sleep(0)
    assert limiter.waiting == 2
    limiter.pause(300)  # a 429 elsewhere
    with pytest.raises(RateLimitWaitError) as info:
        await bounded
    assert clock.now() == 0  # failed at once, not after 300 s
    err = info.value
    assert err.needed == pytest.approx(301)
    assert err.waited == 0
    assert str(err) == (
        "rate limiter 'acme': needs 301.00s more after waiting 0.00s, exceeding max_wait 5.00s"
    )
    head.cancel()
    with pytest.raises(asyncio.CancelledError):
        await head


async def test_queued_bounded_waiter_fails_fast_on_debt_ahead() -> None:
    clock = ManualClock()
    limiter = RateLimiter(tpm(600, burst=100), clock=clock)  # 10 tokens / s
    first = await limiter.acquire(100)
    head = asyncio.ensure_future(limiter.acquire(10))  # 1 s
    await asyncio.sleep(0)
    bounded = asyncio.ensure_future(limiter.acquire(10, max_wait=3))  # predicted 2 s
    await asyncio.sleep(0)
    first.reconcile(tokens=1000)  # the call used far more than estimated: 90 s of debt
    with pytest.raises(RateLimitWaitError):
        await bounded
    assert clock.now() == 0
    head.cancel()
    with pytest.raises(asyncio.CancelledError):
        await head


class Optimistic(RateLimiter):
    """A limiter whose predictions for queued callers are too rosy (to exercise the hard
    bound); the head's own wait (nobody ahead) stays exact."""

    def _predict(self, n_ahead: int, cost_ahead: float, cost: float, paused: float) -> float:
        return super()._predict(n_ahead, cost_ahead, cost, paused) if n_ahead == 0 else 0.0


async def test_max_wait_is_a_hard_bound_even_if_the_prediction_is_wrong() -> None:
    clock = ManualClock()
    limiter = Optimistic(rpm(60, burst=1), clock=clock)
    await limiter.acquire()
    head = asyncio.ensure_future(limiter.acquire())
    second = asyncio.ensure_future(limiter.acquire())
    await asyncio.sleep(0)
    with pytest.raises(RateLimitWaitError) as info:
        await limiter.acquire(max_wait=0.5)  # third in line: really needs 3 s
    assert clock.now() == pytest.approx(0.5)
    assert info.value.waited == pytest.approx(0.5)
    await asyncio.gather(head, second)


# ------------------------------------------------------------------------------ wake-ups (minor 7)


async def test_refund_wakes_the_head_waiter() -> None:
    clock = ManualClock()
    limiter = RateLimiter(tpm(600), clock=clock)  # 10 tokens / s, capacity 600
    first = await limiter.acquire(600)
    admitted: list[float] = []

    async def second() -> None:
        await limiter.acquire(300)
        admitted.append(clock.now())

    task = asyncio.ensure_future(second())
    await asyncio.sleep(0)
    first.reconcile(tokens=10)  # the call actually used 10 tokens
    await task
    assert admitted == [0]


# --------------------------------------------------------------------------- epoch clock (minor 8)


async def test_no_livelock_at_epoch_scale_clock_values() -> None:
    clock = ManualClock(start=1.7e9)
    limiter = RateLimiter(tpm(3_000_000, burst=1000), clock=clock)

    async def run() -> None:
        for _ in range(300):
            await limiter.acquire(997)

    await asyncio.wait_for(run(), timeout=10)  # real seconds: a livelock would hang
    # Within 0.1 % of the ideal schedule: no busy loop and no coarse overshoot.
    assert clock.now() - 1.7e9 == pytest.approx(299 * 997 / 50_000, rel=1e-3)


# ---------------------------------------------------------------------- capability first (major 3)

NO_IMAGES = SCRIPTED_CAPABILITIES.model_copy(
    update={"input_modalities": frozenset({Modality.TEXT})}
)


def image_request() -> Request:
    return Request(messages=[Message.user("?", ImageBlock(url="https://example.com/x.png"))])


async def test_unsupported_request_consumes_nothing_and_is_not_masked() -> None:
    clock = ManualClock()
    limiter = RateLimiter(
        RateLimits(requests_per_minute=60, request_burst=1, tokens_per_minute=10_000),
        clock=clock,
    )
    await limiter.acquire()  # someone else used the request slot
    text_only = ScriptedModel([], capabilities=NO_IMAGES)
    model = RateLimitedModel(text_only, limiter, max_wait=0.5)
    with pytest.raises(UnsupportedCapability):
        await model.complete(image_request())
    with pytest.raises(UnsupportedCapability):
        _ = [e async for e in model.stream(image_request())]
    assert clock.now() == 0
    assert limiter.available() == (0, 10_000)
    assert limiter.waiting == 0


class NoCheck:
    """A ChatModel without check(): refuses only when called."""

    provider = "nocheck"
    model = "m"
    capabilities = SCRIPTED_CAPABILITIES

    async def complete(self, request: Request) -> Response:
        raise UnsupportedCapability("no", capability="x")

    async def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
        raise UnsupportedCapability("no", capability="x")
        yield  # pragma: no cover


async def test_unsupported_from_an_inner_without_check_is_refunded() -> None:
    limiter = RateLimiter(
        RateLimits(requests_per_minute=10, tokens_per_minute=100), clock=ManualClock()
    )
    model = RateLimitedModel(NoCheck(), limiter, estimator=lambda r: 40)
    with pytest.raises(UnsupportedCapability):
        await model.complete(ask())
    with pytest.raises(UnsupportedCapability):
        _ = [e async for e in model.stream(ask())]
    assert limiter.available() == (10, 100)


# ---------------------------------------------------------------------------------------- deadline


async def test_queue_wait_is_bounded_by_the_call_deadline() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(600), clock=clock)
    limiter.pause(10)
    model = RateLimitedModel(ScriptedModel([reply("never")]), limiter)  # no max_wait
    with deadline_scope(clock.now() + 2), pytest.raises(RateLimitWaitError):
        await model.complete(ask())
    assert clock.now() == 0


# ----------------------------------------------------------------------------- observer (minor 10)


async def test_limiter_observer_reports_waits_and_pauses() -> None:
    clock = ManualClock()
    seen: list[LimiterEvent] = []
    limiter = RateLimiter(rpm(60, burst=1), clock=clock, name="acme", observer=seen.append)
    await limiter.acquire(5)
    await limiter.acquire(5)  # waits 1 s
    limiter.pause(3)
    with pytest.raises(RateLimitWaitError):
        await limiter.acquire(max_wait=1)
    task = asyncio.ensure_future(limiter.acquire())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await clock.advance(10)
    await limiter.acquire()
    assert [(e.action, e.at, e.waited) for e in seen] == [
        ("admitted", 0, 0),
        ("admitted", 1, 1),
        ("paused", 1, 0),
        ("gave_up", 1, 0),
        ("cancelled", 1, 0),
        ("pause_ended", 4, 0),
        ("admitted", 11, 0),
    ]
    assert seen[2].until == 4
    assert seen[0].tokens == 5
    assert {e.limiter for e in seen} == {"acme"}


def test_registry_passes_its_observer_to_limiters() -> None:
    seen: list[LimiterEvent] = []
    registry = RateLimiterRegistry({"acme": rpm(60)}, observer=seen.append)
    limiter = registry.for_provider("acme")
    assert limiter is not None
    assert limiter.observer is not None


# ----------------------------------------------------------------------- fuzz (bounded port of f1)


class Audited(RateLimiter):
    """Checks every admission against the bucket rules."""

    def __init__(self, *args: Any, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.violations: list[str] = []
        self.admitted = 0

    def _take(self, cost: float) -> None:
        now = self.clock.now()
        if self._paused_until > now + 1e-6:
            self.violations.append(f"admitted while paused at {now}")
        for name, bucket, c in (("req", self._requests, 1.0), ("tok", self._tokens, cost)):
            if bucket is not None and bucket.level < min(c, bucket.capacity) - 1e-6:
                self.violations.append(f"{name} admitted at level {bucket.level} for {c}")
        self.admitted += 1
        super()._take(cost)


@pytest.mark.parametrize("seed", range(6))
async def test_fuzz_limiter_invariants(seed: int) -> None:
    rng = random.Random(seed)
    clock = ManualClock()
    limiter = Audited(
        RateLimits(
            requests_per_minute=600, tokens_per_minute=60_000, request_burst=5, token_burst=3_000
        ),
        clock=clock,
    )
    arrival: list[int] = []
    admitted: list[int] = []
    problems: list[str] = []  # collected: an assert inside a gathered task would be lost

    async def caller(i: int) -> None:
        cost = rng.choice([0, 10, 500, 2_000, 5_000])  # 5_000 > capacity: the debt path
        max_wait = rng.choice([None, None, 0.5, 3.0])
        arrival.append(i)
        start = clock.now()
        try:
            reservation = await limiter.acquire(cost, max_wait=max_wait)
        except RateLimitWaitError:
            if max_wait is None:
                problems.append(f"{i}: unbounded caller gave up")
            elif clock.now() - start > max_wait + 1e-6:
                problems.append(f"{i}: gave up after {clock.now() - start} > {max_wait}")
            return
        if max_wait is not None and clock.now() - start > max_wait + 1e-6:
            problems.append(f"{i}: admitted after {clock.now() - start} > {max_wait}")
        admitted.append(i)
        await clock.sleep(rng.random() * 0.2)
        r = rng.random()
        if r < 0.3:
            reservation.refund()
        elif r < 0.7:
            reservation.reconcile(tokens=rng.choice([0, 100, 4_000, 8_000]))

    tasks = []
    for i in range(120):
        tasks.append(asyncio.ensure_future(caller(i)))
        await clock.sleep(rng.random() * 0.05)
        if rng.random() < 0.25:
            rng.choice(tasks).cancel()
        if rng.random() < 0.02:
            limiter.pause(rng.random() * 2)
        queued = sum(w.cost for w in limiter._queue)
        if abs(limiter._queued_cost - queued) > 1e-6:  # the O(1) prediction's running total
            problems.append(f"queued cost {limiter._queued_cost} != {queued}")
    results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=30)
    unexpected = [r for r in results if isinstance(r, BaseException)]
    assert all(isinstance(r, asyncio.CancelledError) for r in unexpected), unexpected
    assert problems == []
    admitted_set = set(admitted)
    assert [a for a in arrival if a in admitted_set] == admitted  # FIFO
    assert limiter.violations == []
    assert limiter.admitted == len(admitted)
    assert limiter.waiting == 0


# ---------------------------------------------------------------- review 2: work grows linearly


class Counting(RateLimiter):
    """Counts the limiter's work: wake-ups, waiters scanned by re-checks, timers."""

    def __init__(self, *args: Any, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.wakes = 0
        self.scanned = 0

    def _wake(self, waiter: Any) -> None:
        self.wakes += 1
        super()._wake(waiter)

    def _recheck(self) -> None:
        self.scanned += len(self._queue)
        super()._recheck()


async def limiter_work(n: int, *, pauses: int = 0) -> int:
    """n bounded callers queued at once; each admitted call is reconciled with output
    tokens it never estimated (debt), as in the standard stack. Returns the work done."""
    clock = ManualClock()
    limiter = Counting(
        RateLimits(requests_per_minute=n / 2 * 60, request_burst=1, tokens_per_minute=10**9),
        clock=clock,
    )

    async def caller() -> None:
        reservation = await limiter.acquire(100, max_wait=600)
        reservation.reconcile(tokens=150)

    tasks = [asyncio.ensure_future(caller()) for _ in range(n)]
    for _ in range(pauses):
        await clock.sleep(0.1)
        limiter.pause(0.05)
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=30)
    return limiter.wakes + limiter.scanned + len(clock.sleeps)


async def test_limiter_work_grows_linearly_with_the_queue() -> None:
    small, large = await limiter_work(100), await limiter_work(400)
    assert large <= 4 * small * 1.25  # linear (x4), not quadratic (x16)


async def test_pauses_rescan_the_queue_once_each() -> None:
    small, large = await limiter_work(100, pauses=5), await limiter_work(400, pauses=5)
    assert large <= 4 * small * 1.25


# ---------------------------------------------------------------- review 2: real clock


async def test_limiter_on_the_real_clock() -> None:
    clock = SystemClock()
    limiter = RateLimiter(rpm(6000, burst=1), clock=clock)  # one request every 10 ms
    started = time.monotonic()
    for _ in range(4):
        await limiter.acquire()
    assert time.monotonic() - started >= 0.025  # spaced by the bucket (no upper bound)

    optimistic = Optimistic(rpm(600, burst=1), clock=clock)  # one every 100 ms
    await optimistic.acquire()
    head = asyncio.ensure_future(optimistic.acquire())
    await asyncio.sleep(0)  # the head queues first
    started = time.monotonic()
    with pytest.raises(RateLimitWaitError):
        await optimistic.acquire(max_wait=0.02)  # the hard timer fires on real time
    assert time.monotonic() - started >= 0.015  # gave up by its own timer, not at once
    await head


# ---------------------------------------------------------------- review 2: deadline re-clamp


class TimeoutRecorder:
    provider = "p"
    model = "pm"
    capabilities = SCRIPTED_CAPABILITIES

    def __init__(self) -> None:
        self.timeouts: list[float | None] = []

    async def complete(self, request: Request) -> Response:
        self.timeouts.append(request.timeout_s)
        return Response(message=Message.assistant("ok"), stop_reason=StopReason.END_TURN)

    async def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
        self.timeouts.append(request.timeout_s)
        yield MessageEnd(
            response=Response(message=Message.assistant("ok"), stop_reason=StopReason.END_TURN)
        )


async def test_timeout_is_reclamped_after_queueing() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(600), clock=clock)
    inner = TimeoutRecorder()
    model = RateLimitedModel(inner, limiter)
    limiter.pause(6)
    with deadline_scope(clock.now() + 10):
        await model.complete(ask(timeout_s=10))
    limiter.pause(6)
    with deadline_scope(clock.now() + 10):
        _ = [e async for e in model.stream(ask())]
    assert inner.timeouts == [pytest.approx(4), pytest.approx(4)]


# ---------------------------------------------------------------- review 2: observers


async def test_raising_limiter_observer_neither_fails_nor_leaks_capacity() -> None:
    def broken(_: LimiterEvent) -> None:
        raise RuntimeError("tracing backend down")

    limiter = RateLimiter(rpm(600), clock=ManualClock(), observer=broken)
    inner = ScriptedModel([reply("ok")])
    model = RateLimitedModel(inner, limiter)
    limiter.pause(1)
    assert (await model.complete(ask())).text == "ok"
    assert inner.calls == 1
    assert limiter.available()[0] == 599  # one request, taken once, for one provider call


def test_reading_paused_until_has_no_side_effect() -> None:
    clock = ManualClock()
    seen: list[LimiterEvent] = []
    limiter = RateLimiter(rpm(600), clock=clock, observer=seen.append)
    limiter.pause(1)
    clock._now = 5  # move time without running the loop
    assert limiter.paused_until is None
    assert [e.action for e in seen] == ["paused"]


# ---------------------------------------------------------------- review 2: per-call bound


async def test_fallback_max_wait_applies_only_when_a_fallback_exists() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(600), clock=clock)
    model = RateLimitedModel(ScriptedModel([reply("waited")]), limiter, fallback_max_wait=1)
    limiter.pause(5)
    with fallback_scope(True), pytest.raises(RateLimitWaitError):
        await model.complete(ask())
    assert clock.now() == 0
    with fallback_scope(False):
        assert (await model.complete(ask())).text == "waited"  # nothing to fall back to
    assert clock.now() == 5


async def test_max_wait_applies_always() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(600), clock=clock)
    model = RateLimitedModel(ScriptedModel([]), limiter, max_wait=1)
    limiter.pause(5)
    with pytest.raises(RateLimitWaitError):
        await model.complete(ask())


# ---------------------------------------------------------------- review 2: admits forwarding


async def test_rate_limited_model_forwards_admits() -> None:
    breaker = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=30))
    limiter = RateLimiter(rpm(600), clock=ManualClock())
    model = RateLimitedModel(CircuitBreakerModel(ScriptedModel(), breaker), limiter)
    assert model.admits()
    breaker.record_error(breaker.acquire(), OverloadedError())
    assert not model.admits()
    assert RateLimitedModel(ScriptedModel(), limiter).admits()  # nothing to ask: yes


# ---------------------------------------------------------------- review 3


async def test_queued_cost_follows_waiters_that_leave() -> None:
    clock = ManualClock(autojump=False)
    limiter = RateLimiter(tpm(600, burst=100), clock=clock)
    await limiter.acquire(100)
    waiters = [asyncio.ensure_future(limiter.acquire(c)) for c in (10, 20, 30)]
    await clock.advance(0)
    waiters[1].cancel()  # a queued caller leaves while others stay queued
    with pytest.raises(asyncio.CancelledError):
        await waiters[1]
    assert limiter._queued_cost == 40
    for w in (waiters[0], waiters[2]):
        w.cancel()
    await asyncio.gather(*waiters, return_exceptions=True)


async def test_give_up_timer_is_cancelled_on_admission() -> None:
    clock = ManualClock(autojump=False)
    limiter = RateLimiter(rpm(600), clock=clock)
    await limiter.acquire(max_wait=30)  # admitted at once
    await clock.advance(0)  # let any leftover timer task start
    assert clock.pending == 0  # no timer left sleeping for 30 s


async def test_recheck_ignores_the_demand_of_waiters_already_failing() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(60, burst=1), clock=clock)  # one request per second
    await limiter.acquire()
    head = asyncio.ensure_future(limiter.acquire())  # unbounded, 1 s
    doomed = asyncio.ensure_future(limiter.acquire(max_wait=2.5))  # predicted 2 s
    survivor = asyncio.ensure_future(limiter.acquire(max_wait=3.2))  # predicted 3 s
    await asyncio.sleep(0)
    limiter.pause(2)  # now: head 2 s, doomed 3 s > 2.5, survivor 3 s once doomed has left
    limiter.pause(2.1)  # a second pass before the doomed waiter has run: survivor 3.1 s
    with pytest.raises(RateLimitWaitError):
        await doomed
    await asyncio.gather(head, survivor)
    assert clock.now() == pytest.approx(3.1)


async def saturated_rechecks(rpm: int) -> tuple[int, int]:
    """Arrivals at twice capacity for two minutes, every call bounded and reconciled with
    unestimated output tokens. Returns (re-checks, admissions)."""
    clock = ManualClock()
    rechecks = 0

    class Saturated(RateLimiter):
        def _recheck(self) -> None:
            nonlocal rechecks
            rechecks += 1
            super()._recheck()

    limiter = Saturated(RateLimits(requests_per_minute=rpm, tokens_per_minute=10**9), clock=clock)
    admitted = 0

    async def caller() -> None:
        nonlocal admitted
        try:
            reservation = await limiter.acquire(1000, max_wait=30)
        except RateLimitWaitError:
            return
        admitted += 1
        await clock.sleep(2)
        reservation.reconcile(tokens=1500)

    rate = rpm / 60 * 2
    tasks = []
    for _ in range(int(120 * rate)):
        tasks.append(asyncio.ensure_future(caller()))
        await clock.sleep(1 / rate)
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=60)
    return rechecks, admitted


async def test_small_debts_do_not_rescan_a_saturated_queue() -> None:
    rechecks, admitted = await saturated_rechecks(1000)
    assert admitted > 3000
    assert rechecks * 50 <= admitted  # not a full re-check per admission


@pytest.mark.parametrize("mode", ["bound", "deadline"])
async def test_two_limiters_share_one_wait_bound_and_the_deadline(mode: str) -> None:
    clock = ManualClock()
    registry = RateLimiterRegistry({"p": rpm(600)}, models={("p", "pm"): rpm(600)}, clock=clock)
    inner = ScriptedModel([reply("never")], provider="p", model="pm")
    model = registry.wrap(inner, fallback_max_wait=10)
    provider_limiter = registry.for_provider("p")
    model_limiter = registry.for_model("p", "pm")
    assert provider_limiter is not None
    assert model_limiter is not None
    provider_limiter.pause(9)

    async def pause_model_limiter_later() -> None:
        await clock.sleep(8.5)
        model_limiter.pause(9)

    later = asyncio.ensure_future(pause_model_limiter_later())
    scope = fallback_scope(True) if mode == "bound" else deadline_scope(clock.now() + 10)
    with scope, pytest.raises(RateLimitWaitError):
        await model.complete(ask())
    assert clock.now() <= 10  # the total wait stays within the one bound
    assert inner.calls == 0  # nothing sent
    assert provider_limiter.available()[0] == pytest.approx(600)  # refunded
    await later


async def test_a_call_admitted_at_its_deadline_is_not_sent() -> None:
    clock = ManualClock()
    limiter = RateLimiter(rpm(600), clock=clock)
    inner = ScriptedModel([reply("never")])
    model = RateLimitedModel(inner, limiter)
    limiter.pause(10)  # capacity comes back exactly at the deadline
    with deadline_scope(10), pytest.raises(RateLimitWaitError, match="deadline passed"):
        await model.complete(ask())
    assert inner.calls == 0
    assert limiter.available()[0] == 600  # refunded
