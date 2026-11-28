"""The assembled stack end to end: route → retry → breaker → rate limit → ScriptedModel."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import random
from collections import Counter
from collections.abc import AsyncIterator
from typing import Any

import pytest

from kit.llm.adapters.base import UsageRecord
from kit.llm.capabilities import Modality
from kit.llm.clock import Clock, SystemClock
from kit.llm.errors import ContextLengthError, LLMError, OverloadedError
from kit.llm.ratelimit import RateLimiterRegistry, RateLimits, RateLimitWaitError
from kit.llm.retry import RetryEvent, RetryPolicy
from kit.llm.router import (
    BreakerPolicy,
    BreakerState,
    BreakerTransition,
    NoCapableModelError,
    RouteEvent,
    StackBuilder,
)
from kit.llm.streaming import MessageEnd, StreamRestart, TextDelta, accumulate
from kit.llm.types import ImageBlock, Message, Request
from kit.testing import SCRIPTED_CAPABILITIES, ScriptedModel, http_error, reply
from kit.testing.clock import ManualClock


def ask(text: str = "hi") -> Request:
    return Request(messages=[Message.user(text)])


class Provider:
    """A scripted provider that can be switched down (529) and up again."""

    def __init__(self, name: str, clock: Clock, steps: int = 200) -> None:
        self.down = False
        self.clock = clock
        self.served_at: list[float] = []
        self.model = ScriptedModel([self._step] * steps, provider=name, model=f"{name}-m")

    def _step(self, _: Request) -> Any:
        if self.down:
            return http_error(529, "overloaded")
        self.served_at.append(self.clock.now())
        return reply(f"from {self.model.provider}")


def stack(clock: ManualClock, **kw: Any) -> tuple[StackBuilder, dict[str, list[Any]]]:
    seen: dict[str, list[Any]] = {"retry": [], "breaker": [], "route": []}
    builder = StackBuilder(
        retry=kw.pop("retry", RetryPolicy(max_attempts=2, base_delay=1, jitter="none")),
        breaker=kw.pop("breaker", BreakerPolicy(failure_threshold=3, cooldown_s=30)),
        clock=clock,
        rng=random.Random(0),
        retry_observer=seen["retry"].append,
        breaker_observer=seen["breaker"].append,
        route_observer=seen["route"].append,
        **kw,
    )
    return builder, seen


async def test_provider_outage_fails_over_and_recovers() -> None:
    clock = ManualClock()
    primary, fallback = Provider("primary", clock), Provider("fallback", clock)
    builder, seen = stack(clock)
    route = builder.route([primary.model, fallback.model], name="writing")
    ledger: list[UsageRecord] = []
    route.add_usage_hook(ledger.append)
    breaker = builder.breaker_for("primary", "primary-m")
    assert breaker is not None

    primary.down = True
    # Call 1: 529 (failure 1), one 1 s backoff, 529 (failure 2): retries exhausted.
    assert (await route.complete(ask())).provider == "fallback"
    assert primary.model.calls == 2
    assert fallback.served_at == [1.0]
    # Call 2: the third 529 opens the breaker; the retry sees that before sleeping and
    # gives up at once, so the fallback serves with no time lost.
    assert (await route.complete(ask())).provider == "fallback"
    assert primary.model.calls == 3
    assert breaker.state is BreakerState.OPEN
    assert fallback.served_at == [1.0, 1.0]
    # Call 3: breaker open -> primary not even tried.
    assert (await route.complete(ask())).provider == "fallback"
    assert primary.model.calls == 3
    assert fallback.served_at == [1.0, 1.0, 1.0]

    # The provider recovers; after the cool-down a single probe closes the breaker.
    primary.down = False
    await clock.advance(30)
    assert breaker.state is BreakerState.HALF_OPEN
    assert (await route.complete(ask())).provider == "primary"
    assert breaker.state is BreakerState.CLOSED
    assert (await route.complete(ask())).provider == "primary"
    assert primary.served_at == [31.0, 31.0]

    transitions: list[BreakerTransition] = seen["breaker"]
    assert [(t.from_state, t.to_state, t.at) for t in transitions] == [
        (BreakerState.CLOSED, BreakerState.OPEN, 1.0),
        (BreakerState.OPEN, BreakerState.HALF_OPEN, 31.0),
        (BreakerState.HALF_OPEN, BreakerState.CLOSED, 31.0),
    ]
    route_events: list[RouteEvent] = seen["route"]
    assert [(e.action, e.index) for e in route_events] == [
        ("fallback", 0),
        ("served", 1),
        ("fallback", 0),
        ("served", 1),
        ("fallback", 0),
        ("served", 1),
        ("served", 0),
        ("served", 0),
    ]
    # The route records the provider's real error, not the breaker's refusal, for the
    # call that opened the breaker; a call refused outright records CircuitOpenError.
    fallbacks = [e for e in route_events if e.action == "fallback"]
    assert [type(e.error).__name__ for e in fallbacks] == [
        "OverloadedError",
        "OverloadedError",
        "CircuitOpenError",
    ]
    give_ups = [e for e in seen["retry"] if isinstance(e, RetryEvent) and e.action == "give_up"]
    assert [e.reason for e in give_ups] == ["attempts_exhausted", "circuit_open", "not_retryable"]
    # Ledger: one record per billed call; failed 529s billed nothing.
    assert Counter(r.provider for r in ledger) == {"fallback": 3, "primary": 2}


async def test_stream_outage_mid_answer_retries_then_fails_over() -> None:
    clock = ManualClock()
    primary = ScriptedModel(
        [
            reply("primary part one", interrupt_after=5),
            reply("primary part two", interrupt_after=5),
        ],
        provider="primary",
    )
    fallback = ScriptedModel([reply("the fallback's full answer")], provider="fallback")
    builder, seen = stack(clock)
    route = builder.route([primary, fallback])
    ledger: list[UsageRecord] = []
    route.add_usage_hook(ledger.append)

    events = [e async for e in route.stream(ask())]
    assert sum(isinstance(e, StreamRestart) for e in events) == 2  # retry, then fallback
    assert (await accumulate(_aiter(events))).text == "the fallback's full answer"
    # Both broken primary attempts are billed (partial), the fallback once, nothing twice.
    assert [(r.provider, r.partial) for r in ledger] == [
        ("primary", True),
        ("primary", True),
        ("fallback", False),
    ]
    assert [e.action for e in seen["retry"]] == ["retry", "give_up", "success"]


async def _aiter(items: list[Any]) -> AsyncIterator[Any]:
    for item in items:
        yield item


async def test_many_concurrent_callers_share_the_provider_rate_limit() -> None:
    clock = ManualClock()
    primary = Provider("primary", clock)
    limits = RateLimiterRegistry(
        {"primary": RateLimits(requests_per_minute=60, request_burst=5)}, clock=clock
    )
    builder, _ = stack(clock, rate_limits=limits)
    # Two tiers sharing the primary adapter still share one limiter.
    tiers = builder.tiers(
        {"cheap": [primary.model], "writing": [primary.model, Provider("b", clock).model]}
    )
    ledger: list[UsageRecord] = []
    tiers.add_usage_hook(ledger.append)

    results = await asyncio.gather(
        *(tiers["cheap" if i % 2 else "writing"].complete(ask(f"q{i}")) for i in range(25))
    )
    assert all(r.provider == "primary" for r in results)
    times = primary.served_at
    assert times[:5] == [0.0] * 5
    assert times[5:] == [float(n) for n in range(1, 21)]
    assert len(ledger) == 25


async def test_concurrent_callers_during_an_outage_trip_the_breaker_and_fail_over() -> None:
    clock = ManualClock()
    primary, fallback = Provider("primary", clock), Provider("fallback", clock)
    primary.down = True
    builder, _ = stack(clock)
    route = builder.route([primary.model, fallback.model])
    ledger: list[UsageRecord] = []
    route.add_usage_hook(ledger.append)

    results = await asyncio.gather(*(route.complete(ask()) for _ in range(20)))
    assert all(r.provider == "fallback" for r in results)
    # Only the attempts before the breaker opened reached the dead provider.
    assert primary.model.calls == 3
    assert len(ledger) == 20


async def test_rate_limit_429_pauses_concurrent_callers_and_is_retried() -> None:
    clock = ManualClock()
    calls: list[float] = []
    first = {"value": True}

    def step(_: Request) -> Any:
        calls.append(clock.now())
        if first["value"]:
            first["value"] = False
            return http_error(429, headers={"retry-after": "10"})
        return reply("ok")

    adapter = ScriptedModel([step] * 10, provider="acme")
    limits = RateLimiterRegistry({"acme": RateLimits(requests_per_minute=600)}, clock=clock)
    builder, seen = stack(
        clock, rate_limits=limits, retry=RetryPolicy(max_attempts=3, base_delay=1)
    )
    route = builder.route([adapter])
    results = await asyncio.gather(*(route.complete(ask()) for _ in range(4)))
    assert len(results) == 4
    # The first call got the 429 at t=0; every other call queued behind the pause.
    assert calls[0] == 0
    assert all(t >= 10 for t in calls[1:])
    assert len(calls) == 5
    breaker = builder.breaker_for("acme", adapter.model)
    assert breaker is not None
    assert breaker.state is BreakerState.CLOSED
    assert [e.action for e in seen["retry"]].count("retry") == 1


# =========================================================================== review scenarios


async def test_long_429_pause_does_not_block_the_route() -> None:
    clock = ManualClock()
    primary = ScriptedModel(
        [http_error(429, headers={"retry-after": "3600"}), reply("primary again")],
        provider="p",
        model="pm",
    )
    fallback = ScriptedModel([reply("fb 1"), reply("fb 2")], provider="f", model="fm")
    limits = RateLimiterRegistry({"p": RateLimits(requests_per_minute=600)}, clock=clock)
    builder, seen = stack(clock, rate_limits=limits, retry=RetryPolicy(jitter="none"))
    route = builder.route([primary, fallback])
    # Call 1: the hour-long retry-after is beyond max_retry_after: give up, fall back.
    assert (await route.complete(ask())).provider == "f"
    # Call 2: the primary's limiter is paused (capped at 60 s, beyond the 30 s queue
    # bound), so the primary is skipped at once instead of blocking.
    assert (await route.complete(ask())).provider == "f"
    assert clock.now() == 0
    limiter = limits.for_provider("p")
    assert limiter is not None
    assert limiter.paused_until == 60
    fallbacks = [e for e in seen["route"] if e.action == "fallback"]
    assert isinstance(fallbacks[1].error, RateLimitWaitError)
    # After the capped pause the primary serves again.
    await clock.advance(60)
    assert (await route.complete(ask())).provider == "p"


async def test_breaker_opening_mid_retry_fails_over_without_sleeping() -> None:
    clock = ManualClock()
    primary = ScriptedModel(
        [http_error(503, headers={"retry-after": "30"})] * 5, provider="p", model="pm"
    )
    fallback = ScriptedModel([reply("fb")], provider="f", model="fm")
    builder, seen = stack(
        clock,
        retry=RetryPolicy(max_attempts=4, jitter="none"),
        breaker=BreakerPolicy(failure_threshold=1, cooldown_s=60),
    )
    route = builder.route([primary, fallback])
    assert (await route.complete(ask())).provider == "f"
    assert clock.now() == 0
    assert primary.calls == 1
    assert isinstance(seen["route"][0].error, OverloadedError)


NO_IMAGES = SCRIPTED_CAPABILITIES.model_copy(
    update={"input_modalities": frozenset({Modality.TEXT})}
)


async def test_unsupported_request_through_the_stack_consumes_nothing() -> None:
    clock = ManualClock()
    limits = RateLimiterRegistry(
        {"t": RateLimits(requests_per_minute=60, request_burst=1, tokens_per_minute=100_000)},
        clock=clock,
    )
    limiter = limits.for_provider("t")
    assert limiter is not None
    await limiter.acquire()  # the provider is busy
    text_only = ScriptedModel([], provider="t", model="tm", capabilities=NO_IMAGES)
    builder, _ = stack(clock, rate_limits=limits, max_queue_wait=0.5)
    route = builder.route([text_only])
    request = Request(messages=[Message.user("?", ImageBlock(url="https://example.com/x.png"))])
    for _ in range(3):
        with pytest.raises(NoCapableModelError):
            await route.complete(request)
    assert clock.now() == 0
    assert limiter.available() == (0, 100_000)


async def test_retry_deadline_bounds_rate_limit_queueing() -> None:
    clock = ManualClock()
    limits = RateLimiterRegistry({"p": RateLimits(requests_per_minute=600)}, clock=clock)
    primary = ScriptedModel([reply("never")], provider="p")
    fallback = ScriptedModel([reply("fb")], provider="f")
    builder, seen = stack(
        clock, rate_limits=limits, retry=RetryPolicy(deadline=3), max_queue_wait=None
    )
    limiter = limits.for_provider("p")
    assert limiter is not None
    limiter.pause(20)
    assert (await builder.route([primary, fallback]).complete(ask())).provider == "f"
    assert clock.now() == 0
    assert isinstance(seen["route"][0].error, RateLimitWaitError)


async def test_outage_and_recovery_on_the_real_clock() -> None:
    clock = SystemClock()
    primary, fallback = Provider("primary", clock), Provider("fallback", clock)
    builder = StackBuilder(
        retry=RetryPolicy(max_attempts=2, base_delay=0.005, jitter="none"),
        breaker=BreakerPolicy(failure_threshold=2, cooldown_s=0.2),
        clock=clock,
    )
    route = builder.route([primary.model, fallback.model])
    breaker = builder.breaker_for("primary", "primary-m")
    assert breaker is not None
    primary.down = True
    assert (await route.complete(ask())).provider == "fallback"  # 2 failures: open
    assert breaker.state is BreakerState.OPEN
    assert (await route.complete(ask())).provider == "fallback"  # refused (or, after a
    primary.down = False  # stall longer than the cool-down, a failed probe: still fallback)
    await asyncio.sleep(0.25)  # past the cool-down
    if breaker.state is BreakerState.OPEN:  # a stalled run re-opened it: wait once more
        await asyncio.sleep(0.25)
    assert (await route.complete(ask())).provider == "primary"  # the probe closes it
    assert breaker.state is BreakerState.CLOSED


# ----------------------------------------------------------------------- fuzz (bounded port of f2)


def fuzz_provider(name: str, rng: random.Random, replies: Counter[str]) -> ScriptedModel:
    def step(_: Request) -> Any:
        r = rng.random()
        if r < 0.2:
            return http_error(529)
        if r < 0.3:
            return http_error(429, headers={"retry-after": str(rng.choice([0.5, 2]))})
        if r < 0.45:
            replies[name] += 1
            return reply("x" * 40, interrupt_after=rng.randint(1, 6))
        if r < 0.5:
            return http_error(400)
        replies[name] += 1
        return reply("y" * 40)

    return ScriptedModel([step] * 10_000, provider=name, model=name + "-m")


async def fuzz_call(route: Any, rng: random.Random, clock: ManualClock) -> None:
    req = ask()
    mode = rng.choice(["drain", "aclose", "noclose", "complete", "cancel", "message_end"])
    with contextlib.suppress(LLMError):
        if mode == "complete":
            await route.complete(req)
        elif mode == "drain":
            async for _ in route.stream(req):
                pass
        elif mode in ("aclose", "message_end"):
            async with contextlib.aclosing(route.stream(req)) as s:
                async for e in s:
                    if mode == "aclose" and isinstance(e, TextDelta) and rng.random() < 0.3:
                        break
                    if mode == "message_end" and e.type == "message_end":
                        break
        elif mode == "noclose":
            s = route.stream(req)
            async for e in s:
                if isinstance(e, TextDelta) and rng.random() < 0.3:
                    break
            del s
        else:
            coro = route.complete(req) if rng.random() < 0.5 else _drain(route, req)
            task = asyncio.ensure_future(coro)
            await clock.sleep(rng.random() * 0.3)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, LLMError):
                await task


async def _drain(route: Any, req: Request) -> None:
    async for _ in route.stream(req):
        pass


@pytest.mark.parametrize("seed", range(5))
async def test_fuzz_full_stack_accounting(seed: int) -> None:
    rng = random.Random(seed)
    clock = ManualClock()
    replies: Counter[str] = Counter()
    a, b = fuzz_provider("a", rng, replies), fuzz_provider("b", rng, replies)
    limits = RateLimiterRegistry(
        {
            "a": RateLimits(requests_per_minute=120, request_burst=3, tokens_per_minute=10_000),
            "b": RateLimits(requests_per_minute=120, request_burst=3),
        },
        clock=clock,
    )
    builder = StackBuilder(
        retry=RetryPolicy(max_attempts=3, base_delay=0.2, max_delay=1),
        breaker=BreakerPolicy(failure_threshold=3, cooldown_s=2, half_open_max_calls=2),
        rate_limits=limits,
        rng=random.Random(seed),
        max_queue_wait=5,
    )
    route = builder.route([a, b])
    records: list[UsageRecord] = []
    route.add_usage_hook(records.append)
    finals: list[str] = []
    route.observer = lambda e: finals.append(e.action) if e.action != "fallback" else None
    tasks = []
    for _ in range(60):
        tasks.append(asyncio.ensure_future(fuzz_call(route, rng, clock)))
        await clock.sleep(rng.random() * 0.1)
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=30)
    gc.collect()
    for _ in range(50):
        await asyncio.sleep(0)
    ids = Counter((r.provider, r.request_id) for r in records)
    assert all(n == 1 for n in ids.values())  # no call reported twice
    per_provider = Counter(r.provider for r in records)
    for p in ("a", "b"):
        assert per_provider[p] == replies[p]  # every billed reply reported exactly once
        br = builder.breaker_for(p, p + "-m")
        assert br is not None
        assert br._probes == 0  # every call finished: no leaked half-open probe slot
        lim = limits.for_provider(p)
        assert lim is not None
        assert lim.waiting == 0
    assert len(finals) == 60  # exactly one final route event per call


# =========================================================================== review 2


async def test_single_model_route_burst_succeeds_by_waiting() -> None:
    clock = ManualClock()
    model = ScriptedModel([reply("ok")] * 100, provider="p", model="pm")
    limits = RateLimiterRegistry({"p": RateLimits(requests_per_minute=50)}, clock=clock)
    route = StackBuilder(rate_limits=limits, rng=random.Random(0)).route([model])
    results = await asyncio.gather(*(route.complete(ask()) for _ in range(100)))
    assert len(results) == 100  # no RateLimitWaitError: there is nothing to fall back to
    assert clock.now() == pytest.approx(60)  # 50 at once, then 50 more at 50 / minute


async def test_single_model_route_waits_out_a_429_pause() -> None:
    clock = ManualClock()
    model = ScriptedModel(
        [http_error(429, headers={"retry-after": "45"})] + [reply("ok")] * 20,
        provider="p",
        model="pm",
    )
    limits = RateLimiterRegistry({"p": RateLimits(requests_per_minute=600)}, clock=clock)
    route = StackBuilder(rate_limits=limits, rng=random.Random(0)).route([model])

    async def call(i: int) -> str:
        await clock.sleep(i * 0.5)
        return (await route.complete(ask())).text

    results = await asyncio.gather(*(call(i) for i in range(11)))
    assert results == ["ok"] * 11  # the first is retried after 45 s, the rest waited
    assert clock.now() == pytest.approx(45)


async def complete_or_stream(model: Any, request: Request, streamed: bool) -> Any:
    if not streamed:
        return await model.complete(request)
    final = None
    async for event in model.stream(request):
        if isinstance(event, MessageEnd):
            final = event.response
    return final


@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_only_models_with_a_fallback_are_bounded(streamed: bool) -> None:
    clock = ManualClock()
    primary = ScriptedModel([http_error(529)] * 10, provider="p", model="pm")
    fallback = ScriptedModel([reply("waited for f")], provider="f", model="fm")
    limits = RateLimiterRegistry(
        {
            "p": RateLimits(requests_per_minute=600),
            "f": RateLimits(requests_per_minute=60, request_burst=1),
        },
        clock=clock,
    )
    builder = StackBuilder(
        rate_limits=limits,
        retry=RetryPolicy(max_attempts=1),
        max_queue_wait=1,
        rng=random.Random(0),
    )
    f_limiter = limits.for_provider("f")
    assert f_limiter is not None
    f_limiter.pause(40)  # the fallback's provider is paused far beyond max_queue_wait
    response = await complete_or_stream(builder.route([primary, fallback]), ask(), streamed)
    assert response.text == "waited for f"  # the last model queues instead of failing
    assert clock.now() == pytest.approx(40)


async def test_raising_observers_never_fail_a_billed_call() -> None:
    def broken(_: object) -> None:
        raise RuntimeError("tracing backend down")

    clock = ManualClock()
    model = ScriptedModel([reply("ok")], provider="p", model="pm")
    limits = RateLimiterRegistry(
        {"p": RateLimits(requests_per_minute=600)}, clock=clock, observer=broken
    )
    builder = StackBuilder(
        rate_limits=limits,
        rng=random.Random(0),
        route_observer=broken,
        retry_observer=broken,
        breaker_observer=broken,
    )
    route = builder.route([model])
    assert (await route.complete(ask())).text == "ok"
    limiter = limits.for_provider("p")
    assert limiter is not None
    assert limiter.available()[0] == 599


# =========================================================================== review 3


@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_primary_with_a_usable_fallback_is_bounded(streamed: bool) -> None:
    clock = ManualClock()
    primary = ScriptedModel([reply("never")], provider="p", model="pm")
    fallback = ScriptedModel([reply("from f")], provider="f", model="fm")
    limits = RateLimiterRegistry({"p": RateLimits(requests_per_minute=600)}, clock=clock)
    builder = StackBuilder(rate_limits=limits, rng=random.Random(0))
    p_limiter = limits.for_provider("p")
    assert p_limiter is not None
    p_limiter.pause(45)  # longer than max_queue_wait (30 s)
    response = await complete_or_stream(builder.route([primary, fallback]), ask(), streamed)
    assert response.text == "from f"
    assert clock.now() == 0  # failed over at once instead of queueing


@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("variant", ["fallback_breaker_open", "fallback_cannot_serve"])
async def test_primary_queues_when_no_later_model_can_serve(variant: str, streamed: bool) -> None:
    """[A, B] where B is unusable for this call: A must queue like a single-model route."""
    clock = ManualClock()
    a = ScriptedModel([reply("a")] * 100, provider="p", model="pm")
    b = ScriptedModel(
        [reply("b")] * 100,
        provider="q",
        model="qm",
        capabilities=NO_IMAGES if variant == "fallback_cannot_serve" else SCRIPTED_CAPABILITIES,
    )
    limits = RateLimiterRegistry(
        {p: RateLimits(requests_per_minute=50) for p in ("p", "q")}, clock=clock
    )
    builder = StackBuilder(
        rate_limits=limits, rng=random.Random(0), breaker=BreakerPolicy(cooldown_s=10_000)
    )
    route = builder.route([a, b])
    request = ask()
    if variant == "fallback_breaker_open":
        breaker = builder.breaker_for("q", "qm")
        assert breaker is not None
        while breaker.state is BreakerState.CLOSED:
            breaker.record_error(breaker.acquire(), OverloadedError())
    else:
        request = Request(messages=[Message.user("?", ImageBlock(url="https://example.com/x.png"))])
    results = await asyncio.gather(
        *(complete_or_stream(route, request, streamed) for _ in range(100))
    )
    assert [r.text for r in results] == ["a"] * 100  # all waited; none failed
    assert b.calls == 0
    assert clock.now() == pytest.approx(60)


# =========================================================================== demo follow-up


@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_single_model_route_surfaces_context_length_unwrapped(streamed: bool) -> None:
    clock = ManualClock()
    model = ScriptedModel(
        [http_error(400, "prompt too long", context_length=True)], provider="ollama", model="qwen"
    )
    route = StackBuilder(clock=clock, rng=random.Random(0)).route([model])
    with pytest.raises(ContextLengthError) as info:
        await complete_or_stream(route, ask(), streamed)
    assert str(info.value) == "prompt too long status=400 at ollama/qwen"
    assert model.calls == 1  # not retried
