"""ScriptedModel's "fixtures": per-scenario scripts answering the canonical requests.

These play the role a cassette plays for an HTTP provider. ``expect`` steps check that
the canonical request arrived in the expected shape, so the scenario requests and these
scripts cannot silently drift apart.
"""

from __future__ import annotations

from collections.abc import Callable

import httpx2

from kit.llm.types import Request, Usage
from kit.testing import (
    Step,
    expect,
    http_error,
    json_reply,
    refusal,
    reply,
    tool_call,
)


def _last_is_tool_results(n: int) -> Callable[[Request], None]:
    def check(req: Request) -> None:
        last = req.messages[-1]
        assert last.role.value == "tool", f"last message is {last.role.value}"
        assert len(last.tool_results) == n, f"{len(last.tool_results)} tool results"

    return check


def _reasoning_replayed(req: Request) -> None:
    assistant = req.messages[1]
    blocks = assistant.reasoning
    assert blocks, "turn-1 reasoning was not sent back"
    assert blocks[0].provider == "scripted"
    assert blocks[0].raw == {"signature": "sig-1"}


def _has_image(req: Request) -> None:
    assert req.messages[0].images, "image block missing"


def _schema_requested(req: Request) -> None:
    assert req.output_schema is not None or any(
        t.name == "emit_structured_output" for t in req.tools
    ), "structured output intent missing"


CACHE_COLD = Usage(input_tokens=12, cache_write_tokens=6000, output_tokens=2)
CACHE_WARM = Usage(input_tokens=12, cache_read_tokens=6000, output_tokens=2)


def _last_result_is_error(req: Request) -> None:
    result = req.messages[-1].tool_results[0]
    assert result.is_error, "tool result should be marked is_error"


def _last_result_has_image(req: Request) -> None:
    assert req.messages[-1].images, "tool result image missing"


def _rate_limited() -> Step:
    return http_error(429, "rate limited", headers={"retry-after": "7"})


SCRIPTS: dict[str, Callable[[], list[Step]]] = {
    "text_basic": lambda: [reply("pong")],
    "tool_round_trip": lambda: [
        reply(tool_calls=[tool_call("get_weather", {"city": "Paris"})]),
        expect(_last_is_tool_results(1), reply("It is 18°C and sunny in Paris.")),
    ],
    "parallel_tools": lambda: [
        reply(
            tool_calls=[
                tool_call("get_weather", {"city": "Paris"}),
                tool_call("get_weather", {"city": "Tokyo"}),
            ]
        ),
        expect(_last_is_tool_results(2), reply("Paris: 18°C and sunny. Tokyo: 25°C and humid.")),
    ],
    "reasoning_across_turns": lambda: [
        expect(
            lambda r: r.effort == "medium",
            reply(
                reasoning="I should call get_weather for Paris.",
                tool_calls=[tool_call("get_weather", {"city": "Paris"})],
            ),
        ),
        expect(_reasoning_replayed, reply("It is 18°C in Paris.")),
    ],
    "structured_output": lambda: [
        expect(
            _schema_requested, json_reply({"city": "Paris", "temp_c": 18, "conditions": "sunny"})
        ),
    ],
    "image_input": lambda: [expect(_has_image, reply("Red"))],
    "cache_hit": lambda: [
        expect(lambda r: r.cache_hints is not None, reply("ok", usage=CACHE_COLD)),
        reply("ok", usage=CACHE_WARM),
    ],
    "refusal": lambda: [refusal("I can't help with that.")],
    "refusal_structured": lambda: [refusal("I can't help with that.")],
    "stream_text": lambda: [reply("pong"), reply("pong")],
    "stream_tools": lambda: [
        reply(tool_calls=[tool_call("get_weather", {"city": "Paris"}, id="call_a")]),
        reply(tool_calls=[tool_call("get_weather", {"city": "Paris"}, id="call_a")]),
    ],
    "stream_reasoning": lambda: [
        reply(
            reasoning="I should call get_weather for Paris.",
            tool_calls=[tool_call("get_weather", {"city": "Paris"})],
        ),
        expect(_reasoning_replayed, reply("It is 18°C in Paris.")),
    ],
    "stream_structured": lambda: [
        json_reply({"city": "Paris", "temp_c": 18, "conditions": "sunny"})
    ],
    "stream_interrupted": lambda: [reply("pong pong pong", interrupt_after=4)],
    "max_tokens": lambda: [reply("1 2 3 4 5 6 7 8", stop="max_tokens")],
    "tool_error_result": lambda: [
        reply(tool_calls=[tool_call("get_weather", {"city": "Paris"})]),
        expect(_last_result_is_error, reply("The weather service is unavailable right now.")),
    ],
    "image_tool_result": lambda: [
        reply(tool_calls=[tool_call("get_swatch", {"name": "harbour"})]),
        expect(_last_result_has_image, reply("The harbour swatch is red.")),
    ],
    "stream_error_server": lambda: [http_error(500, "internal error")],
    "stream_error_midstream": lambda: [
        reply(
            "pong pong pong",
            interrupt_after=4,
            interrupt_with=http_error(200, "Overloaded", overloaded=True),
        )
    ],
    "stream_parallel_tools": lambda: [
        reply(
            tool_calls=[
                tool_call("get_weather", {"city": "Paris"}, id="call_p"),
                tool_call("get_weather", {"city": "Tokyo"}, id="call_t"),
            ]
        ),
        reply(
            tool_calls=[
                tool_call("get_weather", {"city": "Paris"}, id="call_p"),
                tool_call("get_weather", {"city": "Tokyo"}, id="call_t"),
            ]
        ),
    ],
    "tool_choice_none": lambda: [reply("I can't check live weather right now.")],
    "tool_choice_required": lambda: [
        reply(tool_calls=[tool_call("get_weather", {"city": "Paris"})])
    ],
    "tool_choice_specific": lambda: [
        reply(tool_calls=[tool_call("get_swatch", {"name": "harbour"})])
    ],
    "parallel_tools_off": lambda: [reply(tool_calls=[tool_call("get_weather", {"city": "Paris"})])],
    "stop_sequence": lambda: [reply("1 2 3 4 ", stop="stop_sequence")],
    "sampling_params": lambda: [reply("pong")],
    "effort_none": lambda: [expect(lambda r: r.effort == "none", reply("pong"))],
    "cache_breakpoints": lambda: [reply("ok")],
    "error_context_length": lambda: [http_error(400, "prompt is too long", context_length=True)],
    "error_quota": lambda: [http_error(429, "insufficient_quota", quota_exhausted=True)],
    "error_model_not_found": lambda: [http_error(404, "model not found")],
    "error_rate_limit": lambda: [_rate_limited(), _rate_limited()],
    "error_overloaded": lambda: [http_error(529, "overloaded", overloaded=True)],
    "error_server": lambda: [http_error(500, "internal error")],
    "error_auth": lambda: [http_error(401, "invalid x-api-key")],
    "error_bad_request": lambda: [http_error(400, "messages: field required")],
    # raw transport exceptions, as SDKs that don't wrap them raise (base classifies them)
    "error_timeout": lambda: [httpx2.ReadTimeout("read timed out")],
    "error_connection": lambda: [httpx2.ConnectError("connection refused")],
    "stream_transport_error": lambda: [
        reply(
            "pong pong pong",
            interrupt_after=4,
            interrupt_with=httpx2.ReadError("connection reset by peer"),
        )
    ],
    "stream_error_midstream_api": lambda: [
        reply(
            "pong pong pong",
            interrupt_after=4,
            interrupt_with=http_error(200, "Internal server error", server_error=True),
        )
    ],
    "stream_structured_equivalence": lambda: [
        json_reply({"city": "Paris", "temp_c": 18, "conditions": "sunny"}),
        json_reply({"city": "Paris", "temp_c": 18, "conditions": "sunny"}),
    ],
    "unsupported_capability": lambda: [],
}
