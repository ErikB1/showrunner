"""Every stop path: typed reason, a history that validates, and a thread the next run can
continue. Includes the plan's loop tests: turn ceiling, max-tokens with pending calls,
budget trip (tokens, dollars through a real ledger, wall-clock on a fake clock)."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

import pytest
from pydantic import BaseModel

from kit.agents import StopReason
from kit.llm.errors import BadRequestError, ServerError
from kit.llm.ledger import Ledger
from kit.llm.types import Response, Usage
from kit.llm.types import StopReason as ModelStop
from kit.runtime import AGENT_LEDGER_LABELS, Budget, BudgetKind, BudgetTripped, ModelCallFinished
from kit.testing import (
    ScriptedModel,
    http_error,
    json_reply,
    refusal,
    reply,
    tool_call,
)
from kit.testing.clock import ManualClock
from kit.tools import Toolset, tool
from tests.unit.agents.helpers import (
    RAN,
    assert_continues,
    assert_valid,
    lookup,
    make_agent,
    publish,
    save_note,
    sink,
)
from tests.unit.agents.test_loop_basic import price_table


async def test_turn_ceiling_answers_the_last_turns_calls_without_running_them() -> None:
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("lookup", {"query": f"q{i}"})]) for i in range(3)]
    )
    app = make_agent(model, budget=Budget(max_turns=3)).compile()
    result = await app.run("dig")
    assert result.stop_reason is StopReason.MAX_TURNS
    assert result.stop is not None
    assert result.stop.budget_trip is not None
    assert result.stop.budget_trip.kind is BudgetKind.TURNS
    assert model.calls == 3
    # Turns 1 and 2 ran their lookups; turn 3's calls hit the ceiling before the tool
    # batch and were answered "not executed".
    assert RAN["lookup"] == 2
    last = result.transcript[-1]
    assert last.role == "tool"
    assert "Not executed" in last.tool_results[0].text
    await assert_continues(app, result, model)


async def test_max_tokens_with_complete_pending_calls_executes_them_and_continues() -> None:
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("save_note", {"text": "a"})], stop="max_tokens"),
            reply("done"),
        ]
    )
    app = make_agent(model).compile()
    result = await app.run("go")
    assert result.completed
    assert RAN["save_note"] == 1
    assert_valid(result)


class _Truncating:
    """Wraps a ScriptedModel; marks the last tool call of max_tokens answers truncated
    (``complete()`` cannot script invalid arguments)."""

    def __init__(self, inner: ScriptedModel) -> None:
        self.inner = inner
        self.provider = inner.provider
        self.model = inner.model
        self.capabilities = inner.capabilities

    async def complete(self, request: Any) -> Response:
        resp = await self.inner.complete(request)
        if resp.stop_reason is not ModelStop.MAX_TOKENS or not resp.tool_calls:
            return resp
        content = list(resp.message.content)
        last = content[-1]
        content[-1] = last.model_copy(
            update={"arguments": {}, "invalid_arguments": '{"text": "unfinis'}
        )
        msg = resp.message.model_copy(update={"content": content})
        return resp.model_copy(update={"message": msg})

    def stream(self, request: Any) -> Any:
        return self.inner.stream(request)


async def test_max_tokens_truncated_call_is_not_run_and_model_sees_why() -> None:
    inner = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("lookup", {"query": "complete"}),
                    tool_call("save_note", {"text": "unfinished"}),
                ],
                stop="max_tokens",
            ),
            reply("recovered"),
        ]
    )
    app = make_agent(inner).compile()
    app.agent.model = _Truncating(inner)
    result = await app.run("go")
    assert result.completed
    assert RAN["lookup"] == 1
    assert RAN["save_note"] == 0  # truncated arguments: never run
    tool_msg = result.transcript[2]
    assert tool_msg.tool_results[1].is_error
    assert "not a valid JSON object" in tool_msg.tool_results[1].text
    assert_valid(result)


async def test_max_tokens_truncated_call_when_streaming() -> None:
    model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("save_note", arguments_text='{"text": "cut')],
                stop="max_tokens",
            ),
            reply("ok"),
        ]
    )
    app = make_agent(model, streaming=True).compile()
    result = await app.run("go")
    assert result.completed
    call = result.transcript[1].tool_calls[0]
    assert call.invalid_arguments == '{"text": "cut'
    assert RAN["save_note"] == 0


async def test_max_tokens_policy_stop_answers_every_call_without_running_it() -> None:
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("save_note", {"text": "a"})], stop="max_tokens")]
    )
    app = make_agent(model, on_max_tokens="stop").compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.MAX_TOKENS
    assert result.stop is not None
    assert result.stop.model_stop_reason == "max_tokens"
    assert RAN["save_note"] == 0
    assert "Not executed" in result.transcript[-1].tool_results[0].text
    await assert_continues(app, result, model)


async def test_consecutive_truncations_stop_the_run() -> None:
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup", {"query": "1"})], stop="max_tokens"),
            reply(tool_calls=[tool_call("lookup", {"query": "2"})], stop="max_tokens"),
        ]
    )
    app = make_agent(model, max_consecutive_truncations=2).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.MAX_TOKENS
    assert RAN["lookup"] == 1
    await assert_continues(app, result, model)


async def test_max_tokens_without_calls_keeps_the_truncated_text() -> None:
    model = ScriptedModel([reply("The answer is", stop="max_tokens")])
    app = make_agent(model).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.MAX_TOKENS
    assert result.text == "The answer is"
    await assert_continues(app, result, model)


async def test_refusal_stops_with_a_typed_reason() -> None:
    model = ScriptedModel([refusal()])
    app = make_agent(model).compile()
    result = await app.run("do something bad")
    assert result.stop_reason is StopReason.REFUSAL
    await assert_continues(app, result, model)


class Out(BaseModel):
    answer: str


async def test_refusal_under_structured_output_is_a_stop_not_an_exception() -> None:
    model = ScriptedModel([refusal()])
    app = make_agent(model, output_schema=Out).compile()
    result = await app.run("q")
    assert result.stop_reason is StopReason.REFUSAL
    assert result.text == "I can't help with that."
    assert result.stop is not None
    assert result.stop.error is not None
    assert result.stop.error.type == "RefusalError"
    nxt = await assert_continues(app, result, model, json_reply({"answer": "a"}))
    assert nxt.output == Out(answer="a")


async def test_invalid_structured_output_after_repair() -> None:
    model = ScriptedModel([reply("not json"), reply("still not json")])
    app = make_agent(model, output_schema=Out).compile()
    result = await app.run("q")
    assert result.stop_reason is StopReason.INVALID_OUTPUT
    assert result.stop is not None
    assert result.stop.error is not None
    assert result.stop.error.type == "SchemaValidationError"
    assert result.output is None
    await assert_continues(app, result, model, json_reply({"answer": "a"}))


async def test_model_error_mid_run_ends_with_error_attached() -> None:
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("save_note", {"text": "a"})]), http_error(500)]
    )
    events = sink()
    app = make_agent(model, sinks=[events]).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.MODEL_ERROR
    assert isinstance(result.error, ServerError)
    assert result.stop is not None
    assert result.stop.error is not None
    assert result.stop.error.type == "ServerError"
    assert result.transcript[-1].role == "tool"  # nothing appended for the failed call
    failed = events.of_type(ModelCallFinished)[-1]
    assert failed.error is not None
    assert failed.error.type == "ServerError"
    assert RAN["save_note"] == 1
    await assert_continues(app, result, model)


async def test_context_length_error_is_its_own_stop() -> None:
    model = ScriptedModel([http_error(400, "too long", context_length=True)])
    app = make_agent(model).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.CONTEXT_LENGTH
    await assert_continues(app, result, model)


async def test_bad_request_is_a_bug_and_propagates_leaving_a_valid_thread() -> None:
    model = ScriptedModel(
        [reply(tool_calls=[tool_call("lookup", {"query": "x"})]), http_error(400, "bad")]
    )
    app = make_agent(model).compile()
    with pytest.raises(BadRequestError):
        await app.run("go", thread_id="t-bug")
    state = await app.result("t-bug")
    assert_valid(state)
    model.add(reply("fine now"))
    nxt = await app.run("again", thread_id="t-bug")
    assert nxt.completed


async def test_token_budget_trip() -> None:
    model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("lookup", {"query": "x"})],
                usage=Usage(input_tokens=80, output_tokens=40),
            ),
        ]
    )
    events = sink()
    app = make_agent(model, budget=Budget(max_tokens=100), sinks=[events]).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.BUDGET_TOKENS
    trip = result.stop.budget_trip if result.stop else None
    assert trip is not None
    assert trip.over_by == Decimal(20)
    assert RAN["lookup"] == 0  # tripped before the tool batch
    assert events.of_type(BudgetTripped)[0].where == "before_tools"
    await assert_continues(app, result, model)


async def test_dollar_budget_trip_reads_the_real_ledger() -> None:
    usage = Usage(input_tokens=1000, output_tokens=0)  # $1.00 at the test price (1000/Mtok)
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup", {"query": "1"})], usage=usage),
            reply(tool_calls=[tool_call("lookup", {"query": "2"})], usage=usage),
            reply(tool_calls=[tool_call("lookup", {"query": "3"})], usage=usage),
        ]
    )
    ledger = Ledger(table=price_table(), index_labels=AGENT_LEDGER_LABELS)
    ledger.attach(model)
    app = make_agent(model, budget=Budget(max_dollars=Decimal("2")), ledger=ledger).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.BUDGET_DOLLARS
    assert model.calls == 2
    assert RAN["lookup"] == 1  # the second batch was stopped by the trip
    trip = result.stop.budget_trip if result.stop else None
    assert trip is not None
    assert trip.used == Decimal(2)
    await assert_continues(app, result, model)


async def test_wall_clock_deadline_cancels_a_running_side_effecting_tool() -> None:
    clock = ManualClock()

    @tool(side_effect="spend")
    async def render(prompt: str) -> str:
        """Slow paid render."""
        RAN["render"] += 1
        await clock.sleep(10)
        RAN["render_done"] += 1
        return "image"

    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("render", {"prompt": "p"}),
                    tool_call("lookup", {"query": "q"}),
                ]
            )
        ]
    )
    events = sink()
    app = make_agent(
        model,
        tools=Toolset([render, lookup]),
        budget=Budget(max_seconds=5),
        clock=clock,
        sinks=[events],
    ).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.BUDGET_TIME
    assert RAN["render"] == 1
    assert RAN["render_done"] == 0
    results = result.transcript[-1].tool_results
    assert "may or may not have executed" in results[0].text
    assert "Not executed" in results[1].text
    assert RAN["lookup"] == 0
    assert events.of_type(BudgetTripped)[-1].where == "deadline"
    assert result.elapsed_s == pytest.approx(5.0)
    await assert_continues(app, result, model)


async def test_wall_clock_deadline_on_a_slow_model_call() -> None:
    clock = ManualClock()

    class Slow(ScriptedModel):
        async def complete(self, request: Any) -> Response:
            await clock.sleep(30)
            return await super().complete(request)

    model = Slow([reply("late")])
    app = make_agent(model, budget=Budget(max_seconds=10), clock=clock).compile()
    result = await app.run("go")
    assert result.stop_reason is StopReason.BUDGET_TIME
    assert result.transcript[-1].role == "user"
    model.add(reply("continuing fine"))
    app.agent.model = ScriptedModel([reply("continuing fine")])
    nxt = await app.run("again", thread_id=result.thread_id)
    assert nxt.completed


async def test_paused_time_does_not_count_against_the_time_budget() -> None:
    clock = ManualClock()
    model = ScriptedModel([reply(tool_calls=[tool_call("publish", {"title": "t"})]), reply("ok")])
    app = make_agent(model, budget=Budget(max_seconds=10), clock=clock).compile()
    paused = await app.run("go")
    assert paused.interrupted
    await clock.advance(3600)  # an hour waiting for a human
    result = await app.resume(paused.thread_id, paused.approve_all())
    assert result.completed
    assert result.elapsed_s < 10
    assert RAN["publish"] == 1


async def test_cancellation_propagates_and_the_thread_stays_valid() -> None:
    gate = asyncio.Event()

    @tool
    async def wait_forever(x: str) -> str:
        """Blocks."""
        await gate.wait()
        return x

    model = ScriptedModel([reply(tool_calls=[tool_call("wait_forever", {"x": "1"})])])
    app = make_agent(model, tools=Toolset([wait_forever, save_note, publish])).compile()
    task = asyncio.create_task(app.run("go", thread_id="t-cancel"))
    for _ in range(50):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # A new run on the thread closes the dangling calls and continues.
    model.add(reply("fresh start"))
    nxt = await app.run("new question", thread_id="t-cancel")
    assert nxt.completed
    assert_valid(nxt)
    closed = nxt.transcript[2]
    assert closed.role == "tool"
    assert "safe to call it again" in closed.tool_results[0].text
