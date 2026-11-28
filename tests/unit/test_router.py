"""CircuitBreaker, FallbackRoute, TierRegistry and StackBuilder."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

import pytest

from kit.llm.adapters.base import ChatModel, UsageRecord
from kit.llm.capabilities import Modality
from kit.llm.clock import fallback_available
from kit.llm.errors import (
    AdapterError,
    AuthError,
    BadRequestError,
    ContextLengthError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    ModelNotFoundError,
    OverloadedError,
    ProviderError,
    QuotaExhaustedError,
    RateLimitError,
    RefusalError,
    SchemaValidationError,
    ServerError,
    StreamInterruptedError,
    TruncatedError,
    UnsupportedCapability,
)
from kit.llm.ratelimit import RateLimitedModel, RateLimiterRegistry, RateLimits
from kit.llm.retry import RetryEvent, RetryingModel, RetryPolicy
from kit.llm.router import (
    AllModelsFailedError,
    BreakerPolicy,
    BreakerState,
    BreakerTransition,
    CircuitBreaker,
    CircuitBreakerModel,
    CircuitOpenError,
    FallbackRoute,
    NoCapableModelError,
    RouteEvent,
    StackBuilder,
    TierRegistry,
    UnknownTierError,
    build_route,
    route_failures,
)
from kit.llm.streaming import MessageEnd, StreamEvent, StreamRestart, TextDelta, accumulate
from kit.llm.types import (
    ImageBlock,
    Message,
    ReasoningBlock,
    Request,
    Response,
    StopReason,
    ToolCallBlock,
    ToolResultBlock,
    ToolSpec,
)
from kit.testing import (
    SCRIPTED_CAPABILITIES,
    ScriptedModel,
    ScriptExhausted,
    http_error,
    reply,
    tool_call,
)
from kit.testing.clock import ManualClock


def ask(text: str = "hi", **kw: Any) -> Request:
    return Request(messages=[Message.user(text)], **kw)


# =========================================================================== breaker


def breaker(**kw: Any) -> tuple[CircuitBreaker, ManualClock, list[BreakerTransition]]:
    clock = ManualClock(autojump=False)
    seen: list[BreakerTransition] = []
    policy = BreakerPolicy(**{"failure_threshold": 3, "cooldown_s": 30, **kw})
    return CircuitBreaker(policy, clock=clock, name="p/m", observer=seen.append), clock, seen


def fail(b: CircuitBreaker, err: LLMError | None = None) -> None:
    b.record_error(b.acquire(), err or OverloadedError("529"))


def succeed(b: CircuitBreaker) -> None:
    b.record_success(b.acquire())


class TestBreaker:
    def test_opens_after_consecutive_tripping_failures(self) -> None:
        b, _, seen = breaker()
        fail(b)
        fail(b)
        assert b.state is BreakerState.CLOSED
        assert b.failures == 2
        err = ServerError("500")
        fail(b, err)
        assert b.state is BreakerState.OPEN
        assert [(t.from_state, t.to_state) for t in seen] == [
            (BreakerState.CLOSED, BreakerState.OPEN)
        ]
        assert seen[0].error is err

    def test_success_resets_the_consecutive_count(self) -> None:
        b, _, _ = breaker()
        fail(b)
        fail(b)
        succeed(b)
        fail(b)
        fail(b)
        assert b.state is BreakerState.CLOSED

    @pytest.mark.parametrize(
        "err",
        [
            BadRequestError("400"),
            AuthError("401"),
            RateLimitError("429"),
            RefusalError("no"),
            UnsupportedCapability("x"),
            OverloadedError("529 but flagged", fallback_ok=True),  # still trips (control)
        ],
        ids=lambda e: type(e).__name__,
    )
    def test_only_trips_breaker_errors_count(self, err: LLMError) -> None:
        b, _, _ = breaker(failure_threshold=1)
        fail(b, err)
        assert (b.state is BreakerState.OPEN) == err.trips_breaker

    def test_rate_limits_count_when_opted_in(self) -> None:
        b, _, _ = breaker(failure_threshold=2, count_rate_limits=True)
        fail(b, RateLimitError("429"))
        fail(b, RateLimitError("429"))
        assert b.state is BreakerState.OPEN

    def test_instance_flag_is_read(self) -> None:
        b, _, _ = breaker(failure_threshold=1)
        err = BadRequestError("odd")
        err.trips_breaker = True
        fail(b, err)
        assert b.state is BreakerState.OPEN

    async def test_window_mode_counts_recent_failures_only(self) -> None:
        b, clock, _ = breaker(failure_threshold=3, window_s=10)
        fail(b)
        await clock.advance(6)
        fail(b)
        succeed(b)  # does not reset in window mode
        await clock.advance(6)  # the first failure (t=0) left the window
        fail(b)
        assert b.state is BreakerState.CLOSED
        assert b.failures == 2
        fail(b)
        assert b.state is BreakerState.OPEN

    async def test_open_refuses_until_cooldown_then_half_open(self) -> None:
        b, clock, seen = breaker(failure_threshold=1)
        fail(b)
        await clock.advance(10)
        with pytest.raises(CircuitOpenError) as info:
            b.acquire()
        assert info.value.retry_after == pytest.approx(20)
        assert info.value.fallback_ok
        assert not info.value.retryable
        await clock.advance(20)
        assert b.state is BreakerState.HALF_OPEN
        assert seen[-1].to_state is BreakerState.HALF_OPEN

    async def test_half_open_admits_limited_probes_and_closes_on_success(self) -> None:
        b, clock, seen = breaker(failure_threshold=1)
        fail(b)
        await clock.advance(30)
        probe = b.acquire()
        with pytest.raises(CircuitOpenError):
            b.acquire()  # only one probe at a time
        b.record_success(probe)
        assert b.state is BreakerState.CLOSED
        assert [t.to_state for t in seen] == [
            BreakerState.OPEN,
            BreakerState.HALF_OPEN,
            BreakerState.CLOSED,
        ]
        b.acquire()  # closed again: no limit

    async def test_half_open_with_several_probes_and_success_threshold(self) -> None:
        b, clock, _ = breaker(failure_threshold=1, half_open_max_calls=2, success_threshold=2)
        fail(b)
        await clock.advance(30)
        p1, p2 = b.acquire(), b.acquire()
        with pytest.raises(CircuitOpenError):
            b.acquire()
        b.record_success(p1)
        assert b.state is BreakerState.HALF_OPEN
        b.record_success(p2)
        assert b.state is BreakerState.CLOSED

    async def test_probe_failure_reopens_for_a_fresh_cooldown(self) -> None:
        b, clock, _ = breaker(failure_threshold=1)
        fail(b)
        await clock.advance(30)
        fail(b)  # the probe
        assert b.state is BreakerState.OPEN
        await clock.advance(29)
        assert b.state is BreakerState.OPEN
        await clock.advance(1)
        assert b.state is BreakerState.HALF_OPEN

    async def test_neutral_probe_outcome_frees_the_slot(self) -> None:
        b, clock, _ = breaker(failure_threshold=1)
        fail(b)
        await clock.advance(30)
        probe = b.acquire()
        b.record_error(probe, BadRequestError("our bug"))  # says nothing about health
        assert b.state is BreakerState.HALF_OPEN
        b.release(b.acquire())  # e.g. cancelled
        assert b.state is BreakerState.HALF_OPEN
        succeed(b)
        assert b.state is BreakerState.CLOSED

    async def test_results_from_an_earlier_state_are_ignored(self) -> None:
        b, clock, _ = breaker(failure_threshold=1)
        slow = b.acquire()  # admitted while closed
        fail(b)  # opens
        b.record_success(slow)  # must not close it
        assert b.state is BreakerState.OPEN
        await clock.advance(30)
        failed_probe = b.acquire()
        b.record_error(failed_probe, OverloadedError())  # reopen
        await clock.advance(30)
        probe = b.acquire()
        b.record_success(failed_probe)  # already used: ignored
        assert b.state is BreakerState.HALF_OPEN
        b.record_success(probe)
        assert b.state is BreakerState.CLOSED

    def test_invalid_policy(self) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            BreakerPolicy(failure_threshold=0)


class GatedModel:
    """A ChatModel whose calls block until released (to hold calls in flight)."""

    provider = "gated"
    model = "g"
    capabilities = SCRIPTED_CAPABILITIES

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.calls = 0
        self.fail_with: LLMError | None = None

    async def complete(self, request: Request) -> Response:
        self.calls += 1
        await self.gate.wait()
        if self.fail_with is not None:
            raise self.fail_with
        return Response(message=Message.assistant("ok"), stop_reason=StopReason.END_TURN)

    async def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
        yield MessageEnd(response=await self.complete(request))


async def test_half_open_probe_concurrency_through_the_wrapper() -> None:
    clock = ManualClock(autojump=False)
    b = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=5), clock=clock)
    inner = GatedModel()
    model = CircuitBreakerModel(inner, b)
    inner.fail_with = OverloadedError()
    inner.gate.set()
    with pytest.raises(OverloadedError):
        await model.complete(ask())
    await clock.advance(5)
    inner.gate.clear()
    inner.fail_with = None
    probe = asyncio.ensure_future(model.complete(ask()))
    await clock.advance(0)
    others = await asyncio.gather(
        *(model.complete(ask()) for _ in range(5)), return_exceptions=True
    )
    assert all(isinstance(e, CircuitOpenError) for e in others)
    assert inner.calls == 2  # the first failure and the single probe
    inner.gate.set()
    await probe
    assert b.state is BreakerState.CLOSED


async def test_cancelled_probe_frees_the_slot() -> None:
    clock = ManualClock(autojump=False)
    b = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=5), clock=clock)
    inner = GatedModel()
    model = CircuitBreakerModel(inner, b)
    b.record_error(b.acquire(), OverloadedError())
    await clock.advance(5)
    probe = asyncio.ensure_future(model.complete(ask()))
    await clock.advance(0)
    probe.cancel()
    with pytest.raises(asyncio.CancelledError):
        await probe
    assert b.state is BreakerState.HALF_OPEN
    b.acquire()  # the slot is free again


async def test_breaker_model_open_does_not_call_inner_and_names_the_model() -> None:
    inner = ScriptedModel([http_error(500), reply("never")], provider="acme", model="m1")
    model = CircuitBreakerModel(inner, CircuitBreaker(BreakerPolicy(failure_threshold=1)))
    assert isinstance(model, ChatModel)
    with pytest.raises(ServerError):
        await model.complete(ask())
    with pytest.raises(CircuitOpenError) as info:
        await model.complete(ask())
    assert (info.value.provider, info.value.model) == ("acme", "m1")
    with pytest.raises(CircuitOpenError):
        _ = [e async for e in model.stream(ask())]
    assert inner.calls == 1


async def test_breaker_model_stream_outcomes() -> None:
    b = CircuitBreaker(BreakerPolicy(failure_threshold=2))
    inner = ScriptedModel(
        [
            reply("broken", interrupt_after=3),
            reply("an answer we abandon"),
            reply("broken again", interrupt_after=3),
        ]
    )
    model = CircuitBreakerModel(inner, b)
    with pytest.raises(StreamInterruptedError):
        _ = [e async for e in model.stream(ask())]
    assert b.failures == 1
    async with contextlib.aclosing(model.stream(ask())) as s:
        async for e in s:
            if isinstance(e, TextDelta):
                break
    assert b.failures == 1  # abandoning is neutral
    with pytest.raises(StreamInterruptedError):
        _ = [e async for e in model.stream(ask())]
    assert b.state is BreakerState.OPEN


# =========================================================================== route


def route_of(*models: ChatModel) -> tuple[FallbackRoute, list[RouteEvent]]:
    events: list[RouteEvent] = []
    return FallbackRoute(models, name="r", observer=events.append), events


FALLBACK_ERRORS: list[LLMError] = [
    OverloadedError("529"),
    ServerError("500"),
    RateLimitError("429"),
    LLMTimeoutError("slow"),
    LLMConnectionError("reset"),
    StreamInterruptedError("cut"),
    AuthError("401"),
    QuotaExhaustedError("402"),
    ModelNotFoundError("404"),
    ContextLengthError("too long"),
    UnsupportedCapability("no", capability="effort"),
    RefusalError("refused, but the caller opted in to shopping around", fallback_ok=True),
    SchemaValidationError("bad json"),
    TruncatedError("cut off"),
    ProviderError("???"),
    CircuitOpenError("open"),
]


@pytest.mark.parametrize("error", FALLBACK_ERRORS, ids=lambda e: type(e).__name__)
async def test_falls_back_on_fallback_ok_errors(error: LLMError) -> None:
    primary = ScriptedModel([error], provider="alpha")
    fallback = ScriptedModel([reply("from beta")], provider="beta")
    route, events = route_of(primary, fallback)
    response = await route.complete(ask())
    assert response.text == "from beta"
    assert response.provider == "beta"
    assert [(e.action, e.index) for e in events] == [("fallback", 0), ("served", 1)]
    assert events[0].error is error


@pytest.mark.parametrize(
    "error",
    [
        BadRequestError("malformed"),
        AdapterError("bug"),
        RefusalError("refused"),  # refusal policy: no fallback by default
        OverloadedError("529 but told not to", fallback_ok=False),
    ],
    ids=lambda e: type(e).__name__,
)
async def test_does_not_fall_back_when_fallback_is_not_ok(error: LLMError) -> None:
    primary = ScriptedModel([error], provider="alpha")
    fallback = ScriptedModel([reply("never")], provider="beta")
    route, events = route_of(primary, fallback)
    with pytest.raises(type(error)) as info:
        await route.complete(ask())
    assert info.value is error
    assert fallback.calls == 0
    assert [e.action for e in events] == ["failed"]


async def test_all_failed_aggregates_every_failure() -> None:
    e1, e2, e3 = OverloadedError("a down"), AuthError("b key"), ServerError("c 500")
    e1.retry_after, e3.retry_after = 9.0, 4.0
    models = [
        ScriptedModel([e1], provider="a"),
        ScriptedModel([e2], provider="b"),
        ScriptedModel([e3], provider="c"),
    ]
    route, events = route_of(*models)
    with pytest.raises(AllModelsFailedError) as info:
        await route.complete(ask())
    err = info.value
    assert err.errors == [e1, e2, e3]
    assert [(f.index, f.provider) for f in err.failures] == [(0, "a"), (1, "b"), (2, "c")]
    assert err.__cause__ is e3
    assert err.retry_after == 4.0
    assert "a down" in str(err)
    assert "b key" in str(err)
    assert "c 500" in str(err)
    assert not isinstance(err, NoCapableModelError)
    assert [e.action for e in events] == ["fallback", "fallback", "failed"]
    assert events[-1].error is err


NO_IMAGES = SCRIPTED_CAPABILITIES.model_copy(
    update={"input_modalities": frozenset({Modality.TEXT})}
)


def image_request() -> Request:
    return Request(
        messages=[Message.user("what is this?", ImageBlock(url="https://example.com/x.png"))]
    )


async def test_fallback_that_cannot_serve_is_recorded_and_skipped() -> None:
    primary = ScriptedModel([http_error(529)], provider="a")
    text_only = ScriptedModel([], provider="b", capabilities=NO_IMAGES)
    vision = ScriptedModel([reply("a cat")], provider="c")
    route, events = route_of(primary, text_only, vision)
    response = await route.complete(image_request())
    assert response.text == "a cat"
    assert text_only.calls == 0
    assert isinstance(events[1].error, UnsupportedCapability)
    assert events[1].error.capability == "input_modalities.image"


async def test_no_model_capable_raises_a_clear_error() -> None:
    a = ScriptedModel([], provider="a", capabilities=NO_IMAGES)
    b = ScriptedModel([], provider="b", capabilities=NO_IMAGES)
    route, _ = route_of(a, b)
    with pytest.raises(NoCapableModelError) as info:
        await route.complete(image_request())
    assert isinstance(info.value, UnsupportedCapability)
    assert isinstance(info.value, AllModelsFailedError)
    assert info.value.capability == "input_modalities.image"
    assert a.calls == b.calls == 0


async def test_route_is_a_chat_model_with_the_primarys_identity() -> None:
    primary = ScriptedModel(provider="a", model="m-a")
    route, _ = route_of(primary, ScriptedModel(provider="b"))
    assert isinstance(route, ChatModel)
    assert (route.provider, route.model, route.capabilities) == (
        "a",
        "m-a",
        primary.capabilities,
    )
    with pytest.raises(ValueError, match="at least one"):
        FallbackRoute([])


async def test_open_breaker_skips_the_primary() -> None:
    b = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=60))
    b.record_error(b.acquire(), OverloadedError())
    primary = ScriptedModel([reply("never")], provider="a")
    fallback = ScriptedModel([reply("served")], provider="b")
    route, events = route_of(CircuitBreakerModel(primary, b), fallback)
    assert (await route.complete(ask())).text == "served"
    assert primary.calls == 0
    assert isinstance(events[0].error, CircuitOpenError)


async def test_cancellation_is_not_a_fallback() -> None:
    primary = ScriptedModel([asyncio.CancelledError()], provider="a")
    fallback = ScriptedModel([reply("never")], provider="b")
    route, events = route_of(primary, fallback)
    with pytest.raises(asyncio.CancelledError):
        await route.complete(ask())
    assert fallback.calls == 0
    assert [(e.action, e.index) for e in events] == [("cancelled", 0)]


# --------------------------------------------------------------------------- foreign raw


async def test_history_crosses_providers_safely_in_a_tool_loop() -> None:
    """alpha answers turn 1 with signed reasoning; it is down for turn 2, so beta serves;
    alpha is back for turn 3. Each adapter sees only its own raw, and alpha's own raw
    survives the detour because the route never rewrites the caller's history."""
    tools = [ToolSpec(name="get_weather")]
    alpha_up = {"value": True}

    def alpha_step(_: Request) -> Any:
        return reply("Sunny.") if alpha_up["value"] else http_error(529)

    alpha = ScriptedModel(
        [
            reply(
                reasoning="need the weather",
                tool_calls=[tool_call("get_weather", {"city": "Paris"}, raw={"sig": "a"})],
            ),
            alpha_step,
            alpha_step,
        ],
        provider="alpha",
    )
    beta = ScriptedModel(
        [reply("It is sunny in Paris.", reasoning="beta thought")], provider="beta"
    )
    route, _ = route_of(alpha, beta)

    history = [Message.user("Weather in Paris?")]
    turn1 = await route.complete(Request(messages=history, tools=tools))
    assert turn1.provider == "alpha"
    call = turn1.tool_calls[0]
    history += [turn1.message, Message.tool(ToolResultBlock.of(call, "18C, clear"))]

    alpha_up["value"] = False
    turn2 = await route.complete(Request(messages=history, tools=tools))
    assert turn2.provider == "beta"
    seen_by_beta = beta.requests[-1].messages
    assert not any(isinstance(b, ReasoningBlock) for m in seen_by_beta for b in m.content)
    beta_call = next(b for m in seen_by_beta for b in m.content if isinstance(b, ToolCallBlock))
    assert (beta_call.provider, beta_call.raw) == (None, None)
    assert beta_call.id == call.id
    assert beta_call.arguments == {"city": "Paris"}
    # The route passed the caller's history untouched.
    assert beta.original_requests[-1].messages[1].reasoning

    history += [turn2.message, Message.user("Thanks! And tomorrow?")]
    alpha_up["value"] = True
    turn3 = await route.complete(Request(messages=history, tools=tools))
    assert turn3.provider == "alpha"
    seen_by_alpha = alpha.requests[-1].messages
    own_reasoning = seen_by_alpha[1].reasoning
    assert len(own_reasoning) == 1
    assert own_reasoning[0].raw == {"signature": "sig-1"}
    assert seen_by_alpha[1].tool_calls[0].raw == {"sig": "a"}
    assert not seen_by_alpha[3].reasoning  # beta's reasoning dropped
    assert seen_by_alpha[3].text == "It is sunny in Paris."
    assert seen_by_alpha[3].content[0].provider is None


# --------------------------------------------------------------------------- streams


async def collect(model: ChatModel, request: Request | None = None) -> list[Any]:
    return [e async for e in model.stream(request or ask())]


async def test_stream_fallback_before_output_has_no_restart() -> None:
    route, events = route_of(
        ScriptedModel([http_error(529)], provider="a"),
        ScriptedModel([reply("from b")], provider="b"),
    )
    out = await collect(route)
    assert not any(isinstance(e, StreamRestart) for e in out)
    assert out[-1].response.text == "from b"
    assert [(e.action, e.streamed) for e in events] == [("fallback", True), ("served", True)]


async def test_stream_fallback_after_output_emits_one_restart() -> None:
    route, _ = route_of(
        ScriptedModel([reply("half an answer from a", interrupt_after=5)], provider="a"),
        ScriptedModel([reply("whole answer from b")], provider="b"),
    )
    out = await collect(route)
    restarts = [e for e in out if isinstance(e, StreamRestart)]
    assert len(restarts) == 1
    assert "falling back from a/" in restarts[0].reason
    assert (await accumulate(_aiter(out))).text == "whole answer from b"


async def _aiter(items: list[Any]) -> AsyncIterator[Any]:
    for item in items:
        yield item


async def drain(stream: AsyncIterator[Any], into: list[Any]) -> None:
    async for event in stream:
        into.append(event)


async def test_stream_does_not_fall_back_on_fallback_not_ok() -> None:
    fallback = ScriptedModel([reply("never")], provider="b")
    route, _ = route_of(
        ScriptedModel(
            [reply("partial", interrupt_after=4, interrupt_with=AdapterError("bug"))],
            provider="a",
        ),
        fallback,
    )
    with pytest.raises(AdapterError):
        await collect(route)
    assert fallback.calls == 0


async def test_stream_all_failed_raises_aggregate_without_trailing_restart() -> None:
    route, _ = route_of(
        ScriptedModel([reply("a part", interrupt_after=4)], provider="a"),
        ScriptedModel([reply("b part", interrupt_after=4)], provider="b"),
    )
    seen: list[Any] = []
    with pytest.raises(AllModelsFailedError) as info:
        await drain(route.stream(ask()), seen)
    assert len(info.value.failures) == 2
    assert sum(isinstance(e, StreamRestart) for e in seen) == 1  # only between a and b


async def test_stream_restart_from_retry_resets_route_state() -> None:
    clock = ManualClock()
    primary = RetryingModel(
        ScriptedModel(
            [reply("first try", interrupt_after=5), reply("second try", interrupt_after=5)],
            provider="a",
        ),
        RetryPolicy(max_attempts=2, jitter="none"),
        clock=clock,
    )
    route, _ = route_of(primary, ScriptedModel([reply("fallback answer")], provider="b"))
    out = await collect(route)
    assert sum(isinstance(e, StreamRestart) for e in out) == 2  # retry's, then the route's
    assert (await accumulate(_aiter(out))).text == "fallback answer"


# =========================================================================== tiers


async def test_tier_lookup_and_errors() -> None:
    cheap = FallbackRoute([ScriptedModel([reply("cheap answer")], provider="small")])
    writing = FallbackRoute([ScriptedModel([reply("prose")], provider="big")])
    tiers = TierRegistry({"cheap": cheap})
    tiers.register("writing", writing)
    assert tiers.get("cheap") is cheap
    assert tiers["writing"] is writing
    assert "cheap" in tiers
    assert "nope" not in tiers
    assert tiers.names == ["cheap", "writing"]
    assert len(tiers) == 2
    assert list(tiers) == tiers.names
    assert (await tiers["cheap"].complete(ask())).text == "cheap answer"
    with pytest.raises(UnknownTierError, match=r"'nope'.*cheap, writing"):
        tiers.get("nope")
    with pytest.raises(ValueError, match="already registered"):
        tiers.register("cheap", writing)
    tiers.register("cheap", writing, replace=True)
    assert tiers["cheap"] is writing


async def test_usage_hook_on_tiers_reaches_each_shared_adapter_once() -> None:
    shared = ScriptedModel([reply("x"), reply("y")], provider="shared")
    other = ScriptedModel([], provider="other")
    builder = StackBuilder(clock=ManualClock())
    tiers = builder.tiers({"cheap": [shared, other], "writing": [other, shared]})
    records: list[UsageRecord] = []
    remove = tiers.add_usage_hook(records.append)
    await shared.complete(ask())
    assert len(records) == 1
    remove()
    await shared.complete(ask())
    assert len(records) == 1


# =========================================================================== builder


def test_builder_assembles_retry_breaker_ratelimit_adapter() -> None:
    adapter = ScriptedModel(provider="acme", model="m")
    clock = ManualClock()
    builder = StackBuilder(
        rate_limits=RateLimiterRegistry({"acme": RateLimits(requests_per_minute=60)}, clock=clock),
        clock=clock,
    )
    stack = builder.model(adapter)
    assert isinstance(stack, RetryingModel)
    assert isinstance(stack.wrapped, CircuitBreakerModel)
    assert isinstance(stack.wrapped.wrapped, RateLimitedModel)
    assert stack.wrapped.wrapped.wrapped is adapter
    assert builder.model(adapter) is stack  # memoised
    assert stack.wrapped.breaker is builder.breaker_for("acme", "m")
    # A second adapter object for the same provider/model shares the breaker.
    twin = builder.model(ScriptedModel(provider="acme", model="m"))
    assert twin is not stack
    assert isinstance(twin, RetryingModel)
    assert isinstance(twin.wrapped, CircuitBreakerModel)
    assert twin.wrapped.breaker is stack.wrapped.breaker


def test_builder_layers_can_be_left_out() -> None:
    adapter = ScriptedModel()
    assert StackBuilder(use_retry=False, use_breaker=False).model(adapter) is adapter
    route = build_route([adapter, ScriptedModel(provider="b")], name="writing")
    assert route.name == "writing"
    assert len(route.models) == 2
    assert all(isinstance(m, RetryingModel) for m in route.models)


# =========================================================================== review fixes


class TestBreakerAdmitsAndLease:
    async def test_admits_reflects_state_and_cooldown(self) -> None:
        b, clock, _ = breaker(failure_threshold=1, cooldown_s=30)
        assert b.admits()
        fail(b)
        assert not b.admits()
        assert not b.admits(29)
        assert b.admits(30)  # the cool-down will be over by then
        await clock.advance(30)
        assert b.admits()  # half-open with a free probe slot
        probe = b.acquire()
        assert not b.admits()  # slot taken
        b.release(probe)
        assert b.admits()

    async def test_half_open_admits_later_when_slots_are_taken(self) -> None:
        b, clock, _ = breaker(failure_threshold=1, cooldown_s=5)
        fail(b)
        await clock.advance(5)
        b.acquire()  # the probe in flight
        assert not b.admits()  # nothing free right now...
        assert b.admits(2.0)  # ...but the probe may close the breaker by then

    async def test_expired_probe_lease_frees_the_slot_without_failing(self) -> None:
        b, clock, seen = breaker(failure_threshold=1, cooldown_s=5, probe_timeout_s=20)
        fail(b)
        await clock.advance(5)
        hung = b.acquire()
        with pytest.raises(CircuitOpenError):
            b.acquire()
        await clock.advance(20)  # t = 25: the lease is over
        assert b.state is BreakerState.HALF_OPEN  # not a failure
        second = b.acquire()  # the slot is free for another probe
        b.release(second)
        assert [t.to_state for t in seen] == [BreakerState.OPEN, BreakerState.HALF_OPEN]
        b.record_success(hung)  # the slow probe's late success still counts
        assert b.state is BreakerState.CLOSED

    async def test_late_probe_failure_still_reopens(self) -> None:
        b, clock, _ = breaker(failure_threshold=1, cooldown_s=5, probe_timeout_s=20)
        fail(b)
        await clock.advance(5)
        slow = b.acquire()
        await clock.advance(30)
        b.record_error(slow, OverloadedError("late"))
        assert b.state is BreakerState.OPEN


class SlowModel:
    """A healthy model whose answers take ``secs`` (virtual) seconds; streams 10 chunks."""

    provider = "slow"
    model = "s"
    capabilities = SCRIPTED_CAPABILITIES

    def __init__(self, clock: ManualClock, secs: float) -> None:
        self.clock = clock
        self.secs = secs

    async def complete(self, request: Request) -> Response:
        await self.clock.sleep(self.secs)
        return Response(message=Message.assistant("long answer"), stop_reason=StopReason.END_TURN)

    async def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
        for _ in range(10):
            await self.clock.sleep(self.secs / 10)
            yield TextDelta(index=0, text="x")
        yield MessageEnd(
            response=Response(message=Message.assistant("x" * 10), stop_reason=StopReason.END_TURN)
        )


@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_probe_slower_than_its_lease_still_closes_the_breaker(streamed: bool) -> None:
    clock = ManualClock()
    seen: list[BreakerTransition] = []
    b = CircuitBreaker(
        BreakerPolicy(failure_threshold=1, cooldown_s=30, probe_timeout_s=60),
        clock=clock,
        observer=seen.append,
    )
    b.record_error(b.acquire(), OverloadedError())
    await clock.advance(30)
    model = CircuitBreakerModel(SlowModel(clock, 90), b)  # every answer takes 90 s
    if streamed:
        async with contextlib.aclosing(model.stream(ask())) as stream:
            async for e in stream:
                if isinstance(e, MessageEnd):
                    break
    else:
        await model.complete(ask())
    assert b.state is BreakerState.CLOSED
    assert [(t.to_state, t.at) for t in seen] == [
        (BreakerState.OPEN, 0),
        (BreakerState.HALF_OPEN, 30),
        (BreakerState.CLOSED, 120),
    ]


async def test_stream_events_renew_the_probe_lease() -> None:
    clock = ManualClock()
    b = CircuitBreaker(
        BreakerPolicy(failure_threshold=1, cooldown_s=5, probe_timeout_s=20), clock=clock
    )
    b.record_error(b.acquire(), OverloadedError())
    await clock.advance(5)
    model = CircuitBreakerModel(SlowModel(clock, 90), b)  # an event every 9 s
    refused: list[bool] = []

    async def other_caller() -> None:
        await clock.sleep(40)  # long past a non-renewed 20 s lease
        try:
            b.release(b.acquire())
            refused.append(False)
        except CircuitOpenError:
            refused.append(True)

    other = asyncio.ensure_future(other_caller())
    _ = [e async for e in model.stream(ask())]
    await other
    assert refused == [True]  # the streaming probe still held its slot
    assert b.state is BreakerState.CLOSED


async def test_hung_probe_through_the_wrapper_does_not_wedge_the_breaker() -> None:
    clock = ManualClock(autojump=False)
    b = CircuitBreaker(
        BreakerPolicy(failure_threshold=1, cooldown_s=5, probe_timeout_s=10), clock=clock
    )
    b.record_error(b.acquire(), OverloadedError())
    await clock.advance(5)
    inner = GatedModel()
    model = CircuitBreakerModel(inner, b)
    probe = asyncio.ensure_future(model.complete(ask()))
    await clock.advance(0)
    await clock.advance(10_000)
    b.acquire()  # admitted again despite the hung call
    probe.cancel()
    with pytest.raises(asyncio.CancelledError):
        await probe


async def test_stream_stopped_at_message_end_counts_as_success_everywhere() -> None:
    clock = ManualClock(autojump=False)
    b = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=5), clock=clock)
    b.record_error(b.acquire(), OverloadedError())
    await clock.advance(5)
    retry_events: list[RetryEvent] = []
    route_events: list[RouteEvent] = []
    route = FallbackRoute(
        [
            RetryingModel(
                CircuitBreakerModel(ScriptedModel([reply("ok")] * 3), b),
                RetryPolicy(),
                clock=clock,
                observer=retry_events.append,
            )
        ],
        observer=route_events.append,
    )
    async with contextlib.aclosing(route.stream(ask())) as stream:
        async for e in stream:
            if isinstance(e, MessageEnd):
                break
    assert b.state is BreakerState.CLOSED  # the half-open probe succeeded
    assert [e.action for e in retry_events] == ["success"]
    assert [e.action for e in route_events] == ["served"]


async def test_stream_successes_reset_the_consecutive_failure_count() -> None:
    b = CircuitBreaker(BreakerPolicy(failure_threshold=2))
    model = CircuitBreakerModel(ScriptedModel([http_error(500), reply("ok"), http_error(500)]), b)
    with pytest.raises(ServerError):
        await model.complete(ask())
    async with contextlib.aclosing(model.stream(ask())) as stream:
        async for e in stream:
            if isinstance(e, MessageEnd):
                break
    with pytest.raises(ServerError):
        await model.complete(ask())
    assert b.state is BreakerState.CLOSED


async def test_stream_abandoned_before_message_end_is_neutral_and_reported() -> None:
    clock = ManualClock(autojump=False)
    b = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=5), clock=clock)
    b.record_error(b.acquire(), OverloadedError())
    await clock.advance(5)
    route, events = route_of(CircuitBreakerModel(ScriptedModel([reply("a long answer")]), b))
    async with contextlib.aclosing(route.stream(ask())) as stream:
        async for e in stream:
            if isinstance(e, TextDelta):
                break
    assert b.state is BreakerState.HALF_OPEN
    assert b.admits()  # the probe slot was freed
    assert [e.action for e in events] == ["abandoned"]


async def test_route_reports_aborted_calls() -> None:
    route, events = route_of(ScriptedModel([], provider="a"), ScriptedModel(provider="b"))
    with pytest.raises(ScriptExhausted):
        await route.complete(ask())
    assert [(e.action, e.index) for e in events] == [("aborted", 0)]
    assert isinstance(events[0].exception, ScriptExhausted)


async def test_unsupported_request_is_not_masked_by_an_open_breaker() -> None:
    clock = ManualClock(autojump=False)
    b = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=5), clock=clock)
    text_only = ScriptedModel([], capabilities=NO_IMAGES)
    model = CircuitBreakerModel(text_only, b)
    b.record_error(b.acquire(), OverloadedError())
    with pytest.raises(UnsupportedCapability):
        await model.complete(image_request())
    with pytest.raises(UnsupportedCapability):
        _ = [e async for e in model.stream(image_request())]
    await clock.advance(5)
    with pytest.raises(UnsupportedCapability):
        await model.complete(image_request())
    assert b.admits()  # the refused request did not take the probe slot


async def test_route_check_reports_no_capable_model() -> None:
    route, _ = route_of(
        ScriptedModel(provider="a", capabilities=NO_IMAGES),
        ScriptedModel(provider="b", capabilities=NO_IMAGES),
    )
    with pytest.raises(NoCapableModelError) as info:
        route.check(image_request())
    assert info.value.capability == "input_modalities.image"
    mixed, _ = route_of(ScriptedModel(provider="a", capabilities=NO_IMAGES), ScriptedModel())
    mixed.check(image_request())  # one capable model is enough


async def test_earlier_failures_stay_attached_to_a_non_fallback_error() -> None:
    outage = OverloadedError("primary down")
    bad = BadRequestError("fallback rejects it")
    route, _ = route_of(ScriptedModel([outage], provider="a"), ScriptedModel([bad], provider="b"))
    with pytest.raises(BadRequestError) as info:
        await route.complete(ask())
    assert info.value is bad
    assert [f.error for f in route_failures(bad)] == [outage, bad]
    assert any("primary down" in note for note in bad.__notes__)
    assert route_failures(ServerError("never routed")) == []


async def test_earlier_failures_stay_attached_for_streams_too() -> None:
    bad = AdapterError("bug")
    route, _ = route_of(
        ScriptedModel([http_error(529)], provider="a"), ScriptedModel([bad], provider="b")
    )
    with pytest.raises(AdapterError):
        await collect(route)
    assert [type(f.error) for f in route_failures(bad)] == [OverloadedError, AdapterError]


def test_builder_requires_one_shared_clock() -> None:
    clock = ManualClock()
    registry = RateLimiterRegistry({"acme": RateLimits(requests_per_minute=60)}, clock=clock)
    with pytest.raises(ValueError, match="share one clock"):
        StackBuilder(rate_limits=registry, clock=ManualClock())
    assert StackBuilder(rate_limits=registry).clock is clock  # taken from the registry


def test_builder_configures_the_limiter_layer() -> None:
    clock = ManualClock()
    registry = RateLimiterRegistry({"acme": RateLimits(requests_per_minute=60)}, clock=clock)
    estimator = lambda r: 7  # noqa: E731
    usage_cost = lambda u: 3  # noqa: E731
    builder = StackBuilder(
        rate_limits=registry,
        retry=RetryPolicy(max_retry_after=45),
        estimator=estimator,
        usage_cost=usage_cost,
        default_429_pause=2.5,
    )
    stack = builder.model(ScriptedModel(provider="acme"))
    assert isinstance(stack, RetryingModel)
    assert isinstance(stack.wrapped, CircuitBreakerModel)
    limited = stack.wrapped.wrapped
    assert isinstance(limited, RateLimitedModel)
    assert limited.max_wait is None  # always-on bound: none
    assert limited.fallback_max_wait == 30.0  # DEFAULT_MAX_QUEUE_WAIT, with a fallback
    assert limited.max_pause == 45  # tied to the retry policy
    assert limited.default_429_pause == 2.5
    assert limited.estimator is estimator
    assert limited.usage_cost is usage_cost
    route = build_route(
        [ScriptedModel(provider="acme")],
        rate_limits=registry,
        estimator=estimator,
        usage_cost=usage_cost,
        default_429_pause=1.0,
        max_queue_wait=None,
    )
    first = route.models[0]
    assert isinstance(first, RetryingModel)
    assert isinstance(first.wrapped, CircuitBreakerModel)
    inner = first.wrapped.wrapped
    assert isinstance(inner, RateLimitedModel)
    assert inner.estimator is estimator
    assert inner.usage_cost is usage_cost
    assert inner.default_429_pause == 1.0
    assert inner.max_wait is None
    assert inner.fallback_max_wait is None


async def test_route_admits_if_any_model_does() -> None:
    open_breaker = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=30))
    open_breaker.record_error(open_breaker.acquire(), OverloadedError())
    blocked = CircuitBreakerModel(ScriptedModel(provider="a"), open_breaker)
    healthy = ScriptedModel(provider="b")
    assert FallbackRoute([blocked, healthy]).admits()
    assert not FallbackRoute([blocked]).admits()
    assert FallbackRoute([blocked]).admits(30)  # the cool-down will be over by then


async def test_raising_breaker_observer_does_not_disturb_the_breaker() -> None:
    def broken(_: BreakerTransition) -> None:
        raise RuntimeError("tracing backend down")

    b = CircuitBreaker(BreakerPolicy(failure_threshold=1), observer=broken)
    model = CircuitBreakerModel(ScriptedModel([http_error(500)]), b)
    with pytest.raises(ServerError):  # the provider's error, not the observer's
        await model.complete(ask())
    assert b.state is BreakerState.OPEN


async def test_raising_route_observer_does_not_fail_the_call() -> None:
    def broken(_: RouteEvent) -> None:
        raise RuntimeError("tracing backend down")

    route = FallbackRoute(
        [ScriptedModel([http_error(529)], provider="a"), ScriptedModel([reply("ok")])],
        observer=broken,
    )
    assert (await route.complete(ask())).text == "ok"


class ScopeProbe:
    """Records whether a fallback exists for it (and for a task it spawns), then fails."""

    capabilities = SCRIPTED_CAPABILITIES

    def __init__(self, name: str) -> None:
        self.provider = name
        self.model = name + "-m"
        self.seen: list[bool] = []
        self.spawned: list[bool] = []

    async def complete(self, request: Request) -> Response:
        self.seen.append(fallback_available())

        async def child() -> bool:
            return fallback_available()

        self.spawned.append(await asyncio.ensure_future(child()))
        raise OverloadedError("down")

    async def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
        self.seen.append(fallback_available())
        raise OverloadedError("down")
        yield  # pragma: no cover


@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_fallback_scope_in_nested_routes(streamed: bool) -> None:
    a, b, c = ScopeProbe("a"), ScopeProbe("b"), ScopeProbe("c")
    route = FallbackRoute([FallbackRoute([a, b]), c])
    with pytest.raises(AllModelsFailedError):
        await (collect(route) if streamed else route.complete(ask()))
    # b is the inner route's last model, but the outer route still has c to fall back to.
    assert (a.seen, b.seen, c.seen) == ([True], [True], [False])
    if not streamed:
        assert a.spawned == [False]  # bound to the task: a spawned task does not see it


# =========================================================================== demo follow-up


@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_single_tried_model_raises_its_own_error(streamed: bool) -> None:
    own = ContextLengthError("prompt too long", status_code=400)
    route, events = route_of(ScriptedModel([own], provider="ollama", model="qwen"))
    with pytest.raises(ContextLengthError) as info:
        await (collect(route) if streamed else route.complete(ask()))
    assert info.value is own  # unchanged, so typed handling (a context_length stop) applies
    assert [f.error for f in route_failures(own)] == [own]
    assert str(own) == "prompt too long status=400 at ollama/qwen"  # the location once
    assert [(e.action, e.index, e.error) for e in events] == [("failed", 0, own)]


async def test_own_error_when_the_other_models_were_skipped() -> None:
    open_breaker = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=60))
    open_breaker.record_error(open_breaker.acquire(), OverloadedError())
    own = ContextLengthError("too long for a")
    route, _ = route_of(
        ScriptedModel([own], provider="a"),
        CircuitBreakerModel(ScriptedModel(provider="b"), open_breaker),
        ScriptedModel(provider="c", capabilities=NO_IMAGES),
    )
    request = image_request()
    with pytest.raises(ContextLengthError) as info:
        await route.complete(request)
    assert info.value is own
    assert [type(f.error) for f in route_failures(own)] == [
        ContextLengthError,
        CircuitOpenError,
        UnsupportedCapability,
    ]
    assert any("also tried" in note and "CircuitOpenError" in note for note in own.__notes__)


async def test_two_tried_models_aggregate_and_expose_their_error_classes() -> None:
    route, _ = route_of(
        ScriptedModel([ContextLengthError("too long", status_code=400)], provider="a"),
        ScriptedModel([ContextLengthError("still too long")], provider="b"),
    )
    with pytest.raises(AllModelsFailedError) as info:
        await route.complete(ask())
    err = info.value
    assert err.error_types == [ContextLengthError, ContextLengthError]
    assert all(isinstance(e, ContextLengthError) for e in err.errors)
    text = str(err)
    assert text.count("ContextLengthError") == 2
    assert text.count("a/scripted-model") == 1  # each location named once,
    assert text.count("b/scripted-model") == 1
    assert not text.endswith("scripted-model")  # and no trailing " at provider/model"
