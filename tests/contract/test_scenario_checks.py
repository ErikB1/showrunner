"""The scenarios must fail on wrong adapter behaviour (they are not tautologies), and the
body-level checks used for cassette providers must catch dropped artifacts."""

from __future__ import annotations

from typing import Any

import pytest

from kit.llm.capabilities import Modality, ModelCapabilities, StructuredOutputMode
from kit.llm.errors import StreamInterruptedError
from kit.llm.types import STRUCTURED_OUTPUT_TOOL_NAME, ReasoningBlock, Request, ToolCallBlock, Usage
from kit.testing import (
    SCRIPTED_CAPABILITIES,
    ScriptedModel,
    ScriptExhausted,
    ScriptMismatch,
    http_error,
    json_reply,
    reply,
    tool_call,
)
from tests.contract import scenarios as scn
from tests.contract.harness import ScenarioContext


def ctx(
    model: ScriptedModel | None = None,
    bodies: list[Any] | None = None,
    body_check: Any = None,
    scenario: str = "x",
) -> ScenarioContext:
    return ScenarioContext(
        provider="fake",
        scenario=scenario,
        deterministic=True,
        sent_requests=(lambda: model.requests) if model is not None else None,
        sent_bodies=(lambda: bodies) if bodies is not None else None,
        body_check=body_check,
    )


SIG = "EqQBCkgIARABGAIiQLongSignatureValue=="
ANTHROPIC_RAW = {"type": "thinking", "thinking": "plan", "signature": SIG}


def test_distinctive_leaves_are_only_replay_keys() -> None:  # R2 MAJOR 1
    assert scn.distinctive_leaves(ANTHROPIC_RAW) == [SIG]
    assert scn.distinctive_leaves({"functionCall": {"name": "f"}, "thoughtSignature": "abc"}) == [
        "abc"
    ]
    # ids and long strings are not replay artifacts
    assert scn.distinctive_leaves({"type": "tool_use", "id": "toolu_01AbCdEfGhIjKlMnOpQr"}) == []
    tool = ToolCallBlock(id="toolu_01AbCdEfGhIjKlMnOpQr", name="t", raw={"id": "toolu_01AbCdEf"})
    assert scn.replay_artifacts(tool) == []
    plain = ReasoningBlock(text="r", raw={"reasoning": "a host's plain reasoning text"})
    assert scn.replay_artifacts(plain) == ["a host's plain reasoning text"]


async def test_no_reasoning_adapter_fails_on_the_body_path() -> None:  # R2 MAJOR 1
    """A cassette provider that returns only a tool call (raw = its id) and no reasoning
    must fail, although the id is in the turn-2 body."""
    tool_raw = {"type": "tool_use", "id": "toolu_01AbCdEfGhIjKlMnOpQr", "name": "get_weather"}
    model = ScriptedModel(
        [
            reply(
                tool_calls=[
                    tool_call(
                        "get_weather",
                        {"city": "Paris"},
                        id="toolu_01AbCdEfGhIjKlMnOpQr",
                        raw=tool_raw,
                    )
                ]
            ),
            reply("It is 18°C."),
        ]
    )
    bodies = [{"messages": []}, {"messages": [{"content": [tool_raw]}]}]
    with pytest.raises(AssertionError, match="no reasoning artifact"):
        await scn.reasoning_across_turns(model, ctx(bodies=bodies))
    model2 = ScriptedModel(
        [
            reply(tool_calls=[tool_call("get_weather", {"city": "Paris"}, raw=tool_raw)]),
            reply("ok"),
        ]
    )
    with pytest.raises(AssertionError, match="no reasoning artifact"):
        await scn.stream_reasoning(model2, ctx(bodies=bodies))


def test_body_check_catches_dropped_signature() -> None:
    sent_with = {"messages": [{"role": "assistant", "content": [ANTHROPIC_RAW]}]}
    sent_without = {"messages": [{"role": "assistant", "content": [{"type": "text"}]}]}
    scn.assert_body_contains(ctx(bodies=[{}, sent_with]), 1, [SIG], "x")
    with pytest.raises(AssertionError, match="not found in request body #2"):
        scn.assert_body_contains(ctx(bodies=[{}, sent_without]), 1, [SIG], "x")


def test_body_search_finds_schema_keys() -> None:  # R2 MAJOR 9
    body = {"response_format": {"json_schema": {"properties": {"temp_c": {"type": "integer"}}}}}
    scn.assert_body_contains(ctx(bodies=[body]), 0, ["temp_c"], "schema")
    with pytest.raises(AssertionError, match="schema"):
        scn.assert_body_contains(ctx(bodies=[{}]), 0, ["temp_c"], "schema")


async def test_compile_scenarios_need_a_body_check_on_cassette_providers() -> None:  # R2 M9
    model = ScriptedModel([reply("I can't check.")])
    with pytest.raises(AssertionError, match="must declare body_check"):
        await scn.tool_choice_none(model, ctx(bodies=[{}], scenario="tool_choice_none"))

    seen: list[tuple[str, int]] = []

    def check(scenario: str, call: int, body: Any) -> None:
        seen.append((scenario, call))
        assert body == {"tool_choice": {"type": "none"}}, "tool_choice not sent"

    model = ScriptedModel([reply("I can't check.")])
    await scn.tool_choice_none(
        model,
        ctx(
            bodies=[{"tool_choice": {"type": "none"}}],
            body_check=check,
            scenario="tool_choice_none",
        ),
    )
    assert seen == [("tool_choice_none", 0)]
    model = ScriptedModel([reply("I can't check.")])
    with pytest.raises(AssertionError, match="tool_choice not sent"):
        await scn.tool_choice_none(model, ctx(bodies=[{}], body_check=check))


async def test_reasoning_tokens_alone_do_not_pass() -> None:
    model = ScriptedModel(
        [
            reply(
                tool_calls=[tool_call("get_weather", {"city": "Paris"})],
                usage=Usage(input_tokens=10, output_tokens=50, reasoning_tokens=40),
            ),
            reply("It is 18°C."),
        ]
    )
    with pytest.raises(AssertionError, match="no reasoning artifact"):
        await scn.reasoning_across_turns(model, ctx(model))


async def test_reasoning_dropped_by_adapter_fails() -> None:
    model = ScriptedModel(
        [
            reply(reasoning="r", tool_calls=[tool_call("get_weather", {"city": "Paris"})]),
            reply("It is 18°C."),
        ]
    )
    original = model.prepare

    def drop_reasoning(req: Request) -> Request:
        p = original(req)
        msgs = [
            m.model_copy(update={"content": [b for b in m.content if b.type != "reasoning"]})
            for m in p.messages
        ]
        return p.model_copy(update={"messages": msgs})

    model.prepare = drop_reasoning  # type: ignore[method-assign]
    with pytest.raises(AssertionError, match="lost its raw payload"):
        await scn.reasoning_across_turns(model, ctx(model))


async def test_stream_structured_passes_for_forced_tool_with_preamble() -> None:
    caps = SCRIPTED_CAPABILITIES.model_copy(
        update={"structured_output": StructuredOutputMode.FORCED_TOOL}
    )
    pretty = '{"city": "Paris", "temp_c": 18, "conditions": "sunny"}'
    model = ScriptedModel(
        [
            reply(
                "Here you go.",
                tool_calls=[
                    tool_call(
                        STRUCTURED_OUTPUT_TOOL_NAME,
                        {"city": "Paris", "temp_c": 18, "conditions": "sunny"},
                        arguments_text=pretty,
                    )
                ],
            )
        ],
        capabilities=caps,
    )
    await scn.stream_structured(model, ctx(model))


# R2 NIT 2: each wrong behaviour must fail with the scenario's *own* complaint (matched
# by message / exception type), not with an unrelated error (a script mistake, a TypeError).
@pytest.mark.parametrize(
    ("scenario", "script", "exc", "message"),
    [
        ("max_tokens", [reply("1 2 3")], AssertionError, "expected MAX_TOKENS"),
        ("stream_interrupted", [reply("pong")], pytest.fail.Exception, "DID NOT RAISE"),
        (
            "stream_error_midstream",
            [reply("pong", interrupt_after=3)],
            StreamInterruptedError,  # not the retryable ServerError the scenario demands
            "stream ended",
        ),
        (
            "tool_error_result",
            [reply(tool_calls=[tool_call("get_weather", {"city": "Paris"})]), reply("")],
            AssertionError,
            "no answer after the failed tool call",
        ),
        (
            "stream_structured",
            [json_reply({"city": "Paris", "temp_c": 17, "conditions": "x"})],
            AssertionError,
            "expected 18",
        ),
        (
            "tool_choice_none",
            [reply(tool_calls=[tool_call("get_weather")], unchecked=True)],
            AssertionError,
            "must not produce tool calls",
        ),
        (
            "tool_choice_required",
            [reply("hello", unchecked=True)],
            AssertionError,
            "must produce a tool call",
        ),
        (
            "parallel_tools_off",
            [
                reply(
                    tool_calls=[tool_call("get_weather"), tool_call("get_weather")],
                    unchecked=True,
                )
            ],
            AssertionError,
            "parallel_tool_calls=False but got 2",
        ),
        ("stop_sequence", [reply("1 2 3 4 ")], AssertionError, "end_turn"),
        # R3: transport drop not surfaced as StreamInterruptedError (clean end instead)
        ("stream_transport_error", [reply("pong pong")], pytest.fail.Exception, "DID NOT RAISE"),
        (
            "stream_error_midstream_api",
            [
                reply(
                    "pong pong",
                    interrupt_after=4,
                    interrupt_with=http_error(200, "overloaded", overloaded=True),
                )
            ],
            AssertionError,
            "not an overload",
        ),
        (
            "stream_structured_equivalence",
            [
                json_reply({"city": "Paris", "temp_c": 18, "conditions": "sunny"}),
                json_reply({"city": "Paris", "temp_c": 19, "conditions": "sunny"}),
            ],
            AssertionError,
            "!=",
        ),
        (
            "effort_none",
            [reply("pong", reasoning="thinking anyway")],
            AssertionError,
            "reasoning was returned",
        ),
    ],
)
async def test_new_scenarios_fail_on_wrong_behaviour(
    scenario: str, script: list[Any], exc: type[BaseException], message: str
) -> None:
    model = ScriptedModel(script)
    run = getattr(scn, scenario)
    with pytest.raises(exc) as ei:
        await run(model, ctx(model, scenario=scenario))
    assert not isinstance(ei.value, ScriptExhausted | ScriptMismatch), "unrelated failure"
    assert message in str(ei.value), str(ei.value)


@pytest.mark.parametrize(
    "caps",
    [
        # no tools at all (the OpenAI-compatible author's case): forced_tool_choice must
        # not be expected, since tool_calling is reported first
        ModelCapabilities(
            context_window=8000,
            max_output_tokens=100,  # below the canonical requests' budgets
            tool_calling=False,
            sampling_params=frozenset(),
        ),
        # tools but no forced choice; images inline only
        ModelCapabilities(
            context_window=8000,
            max_output_tokens=100,
            tool_calling=True,
            forced_tool_choice=False,
            input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
            image_urls=False,
        ),
    ],
)
async def test_unsupported_capability_needs_no_ordering_luck(caps: ModelCapabilities) -> None:
    labels = [label for label, _ in scn.capability_violations(caps)]
    assert ("forced_tool_choice" in labels) is caps.tool_calling
    model = ScriptedModel([], capabilities=caps)
    await scn.unsupported_capability(model, ctx(model, scenario="unsupported_capability"))
