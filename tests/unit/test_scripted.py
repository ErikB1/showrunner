from __future__ import annotations

from typing import Any

import pytest

from kit.llm.adapters.base import ChatModel
from kit.llm.errors import AuthError, BadRequestError, OverloadedError, ServerError
from kit.llm.streaming import (
    BlockEnd,
    BlockStart,
    MessageEnd,
    MessageStart,
    MessageStop,
    ReasoningDelta,
    TextDelta,
    ToolCallArgsDelta,
    UsageUpdate,
)
from kit.llm.types import (
    Message,
    Request,
    StopReason,
    ToolCallBlock,
    ToolChoice,
    ToolSpec,
    Usage,
)
from kit.testing import (
    ScriptedModel,
    ScriptExhausted,
    ScriptMismatch,
    expect,
    http_error,
    reasoning,
    reply,
    tool_call,
)


def ask(text: str = "hi", **kw: Any) -> Request:
    return Request(messages=[Message.user(text)], **kw)


TOOLS = [ToolSpec(name="get_weather")]


async def test_is_a_chat_model() -> None:
    assert isinstance(ScriptedModel(), ChatModel)


async def test_plays_steps_in_order_and_records_requests() -> None:
    m = ScriptedModel([reply("one"), reply("two")])
    assert (await m.complete(ask("a"))).text == "one"
    assert (await m.complete(ask("b"))).text == "two"
    assert [r.messages[0].text for r in m.requests] == ["a", "b"]
    m.assert_exhausted()


async def test_exhausted_fails_loudly_with_request_summary() -> None:
    m = ScriptedModel([reply("one")])
    await m.complete(ask())
    with pytest.raises(ScriptExhausted, match=r"(?s)called 2 time\(s\).*'hi'"):
        await m.complete(ask())


async def test_assert_exhausted_reports_unplayed() -> None:
    m = ScriptedModel([reply("one"), reply("two")])
    await m.complete(ask())
    with pytest.raises(AssertionError, match="1 scripted step"):
        m.assert_exhausted()


async def test_parallel_tool_calls_get_deterministic_ids() -> None:
    m = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call("get_weather", {"city": "Paris"}),
                    tool_call("get_weather", {"city": "Tokyo"}),
                ]
            ),
            reply(tool_calls=[tool_call("get_weather", {"city": "Oslo"}, id="fixed")]),
        ]
    )
    r1 = await m.complete(ask(tools=TOOLS))
    r2 = await m.complete(ask(tools=TOOLS))
    assert [c.id for c in r1.tool_calls] == ["call_1", "call_2"]
    assert [c.arguments["city"] for c in r1.tool_calls] == ["Paris", "Tokyo"]
    assert r1.stop_reason is StopReason.TOOL_USE
    assert r2.tool_calls[0].id == "fixed"


async def test_reasoning_gets_provider_and_signature() -> None:
    m = ScriptedModel(
        [reply("ok", reasoning="hmm"), reply("ok", reasoning=reasoning("x", raw={"custom": 1}))]
    )
    r1 = await m.complete(ask())
    r2 = await m.complete(ask())
    assert r1.message.reasoning[0].provider == "scripted"
    assert r1.message.reasoning[0].raw == {"signature": "sig-1"}
    assert r2.message.reasoning[0].raw == {"custom": 1}
    assert all(b.provider == "scripted" for b in r1.message.content)


async def test_default_usage_is_deterministic_and_explicit_usage_wins() -> None:
    a = await ScriptedModel([reply("hello world")]).complete(ask("question"))
    b = await ScriptedModel([reply("hello world")]).complete(ask("question"))
    assert a.usage == b.usage
    assert a.usage.input_tokens > 0
    assert a.usage.output_tokens > 0
    u = Usage(input_tokens=5, cache_read_tokens=100, output_tokens=2)
    c = await ScriptedModel([reply("x", usage=u)]).complete(ask())
    assert c.usage == u


async def test_callable_step_sees_request() -> None:
    m = ScriptedModel([lambda req: reply(f"echo: {req.messages[-1].text}")])
    assert (await m.complete(ask("ping"))).text == "echo: ping"


async def test_expect_passes_and_fails() -> None:
    m = ScriptedModel(
        [
            expect(lambda r: r.tools[0].name == "get_weather", reply("ok"), "has weather tool"),
            expect(lambda r: r.temperature == 0, reply("never")),
        ]
    )
    assert (await m.complete(ask(tools=TOOLS))).text == "ok"
    with pytest.raises(ScriptMismatch, match="<lambda>"):
        await m.complete(ask(temperature=1.0))


async def test_expect_with_assert_statement() -> None:
    def check(req: Request) -> None:
        assert req.system == "be nice", f"system was {req.system!r}"

    m = ScriptedModel([expect(check, reply("x"))])
    with pytest.raises(ScriptMismatch, match="system was None"):
        await m.complete(ask())


@pytest.mark.parametrize(
    ("step", "exc"),
    [
        (http_error(500), ServerError),
        (http_error(529), OverloadedError),
        (http_error(401, "bad key"), AuthError),
        (AuthError("direct"), AuthError),
    ],
)
async def test_error_steps(step: Any, exc: type[Exception]) -> None:
    m = ScriptedModel([step, reply("recovered")])
    with pytest.raises(exc):
        await m.complete(ask())
    assert (await m.complete(ask())).text == "recovered"


async def test_stream_event_shape() -> None:
    m = ScriptedModel(
        [
            reply(
                "abcdefghij",
                reasoning="think",
                tool_calls=[tool_call("get_weather", {"c": 1})],
                usage=Usage(input_tokens=7, cache_read_tokens=3, output_tokens=9),
            )
        ],
        chunk_size=4,
    )
    events = [e async for e in m.stream(ask(tools=TOOLS))]
    kinds = [type(e) for e in events]
    assert kinds[0] is MessageStart
    assert kinds[-2:] == [MessageStop, MessageEnd]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["abcd", "efgh", "ij"]
    assert [e.text for e in events if isinstance(e, ReasoningDelta)] == ["thin", "k"]
    assert "".join(e.delta for e in events if isinstance(e, ToolCallArgsDelta)) == '{"c":1}'
    starts = [e for e in events if isinstance(e, BlockStart)]
    assert [s.kind for s in starts] == ["reasoning", "text", "tool_call"]
    assert starts[2].tool_name == "get_weather"
    ends = [e for e in events if isinstance(e, BlockEnd)]
    assert ends[0].raw == {"signature": "sig-1"}
    usages = [e.usage for e in events if isinstance(e, UsageUpdate)]
    assert usages[0].output_tokens == 0  # input reported first, output at the end
    final = events[-1]
    assert isinstance(final, MessageEnd)
    assert final.response.usage == Usage(input_tokens=7, cache_read_tokens=3, output_tokens=9)


# ---------------------------------------------------------------------- MAJOR 7


DANGLING = [
    Message.user("q"),
    Message.assistant(ToolCallBlock(id="c1", name="get_weather")),
    Message.user("and now?"),
]


async def test_rejects_conversations_real_providers_reject() -> None:
    m = ScriptedModel([reply("never")])
    for messages in ([], [Message.user()], DANGLING):
        with pytest.raises(BadRequestError, match="invalid conversation"):
            await m.complete(Request(messages=messages, tools=TOOLS))
    assert m.calls == 0
    assert m.remaining == 1


async def test_conversation_validation_opt_out() -> None:
    m = ScriptedModel([reply("fine")], validate_conversation=False)
    assert (await m.complete(Request(messages=DANGLING, tools=TOOLS))).text == "fine"


@pytest.mark.parametrize(
    ("kw", "calls", "problem"),
    [
        ({"tool_choice": "none"}, 1, "tool_choice='none'"),
        ({"parallel_tool_calls": False}, 2, "parallel_tool_calls=False"),
        ({"tool_choice": "required"}, 0, "required"),
        ({"tool_choice": ToolChoice.tool("get_weather")}, 0, "forced by tool_choice"),
        ({}, -1, "undeclared"),
    ],
)
async def test_impossible_replies_fail_loudly(kw: dict[str, Any], calls: int, problem: str) -> None:
    if calls == -1:
        step = reply(tool_calls=[tool_call("not_declared")])
    else:
        step = reply(
            "text" if calls == 0 else None,
            tool_calls=[tool_call("get_weather") for _ in range(calls)],
        )
    m = ScriptedModel([step])
    with pytest.raises(ScriptMismatch, match=problem):
        await m.complete(ask(tools=TOOLS, **kw))


async def test_unchecked_reply_may_violate_policy() -> None:
    m = ScriptedModel(
        [reply(tool_calls=[tool_call("get_weather"), tool_call("get_weather")], unchecked=True)]
    )
    resp = await m.complete(ask(tools=TOOLS, parallel_tool_calls=False))
    assert len(resp.tool_calls) == 2


async def test_original_requests_recorded() -> None:
    m = ScriptedModel([reply("x")])
    req = ask()
    await m.complete(req)
    assert m.original_requests == [req]
    assert m.requests[0].max_output_tokens is not None  # prepared version differs
