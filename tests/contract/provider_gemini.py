"""Gemini (Developer API, generateContent) in the adapter contract suite.

Fixtures under ``fixtures/gemini/`` are **authored from the docs** (no API key was
available): every request was captured from the adapter (capture mode) and checked
against the API reference; every response was written from the API reference / guides
cited in each cassette's ``notes``. Re-record them when a key exists.

Confirm live (first thing to do with a real key; from the independent review)
------------------------------------------------------------------------------
1. The Developer API accepts the literal ``skip_thought_signature_validator`` placeholder
   (sent as that string, not base64-encoded) on foreign function calls in the current
   turn (evidence so far is from Vertex docs and SDK bug reports).
2. How gemini-3.5-flash-lite answers ``REFUSAL_PROMPT``: expected a textual refusal with
   finishReason STOP (adjustable filters are off by default), hence ``refusal`` /
   ``refusal_structured`` are declared missing; a SAFETY finish or prompt block would
   change that.
3. Foreign / synthesised tool-call ids sent on both functionCall and functionResponse
   are accepted, and the answer is not the "empty response with finish_reason STOP" that
   mismatched ids cause.
4. ``output_schema`` together with function declarations on both Flash-Lite models
   (documented for "Gemini 3 series"; now allowed).
5. Streamed text/signature layout (signature on an empty final part vs on the last text
   chunk), and that replaying every streamed chunk as its own part is accepted.
6. Whether default (minimal) thinking answers carry a thoughtSignature on the last part.
7. The real function-call id format, and that ids are always present on both models.
8. Implicit cache hits on Flash-Lite (min token count undocumented) and the cached-count
   granularity in ``cache_hit``.
9. Whether ``x-gemini-service-tier`` is present on standard and flex responses (documented
   only for priority; absent → reported as ``standard``).
10. Error bodies: 429 QuotaFailure ``quotaId`` strings / RetryInfo presence / per-day
    naming; 402 and spend-limit messages; context-length wording (400 and 500); 404
    wording for models vs referenced files; in-stream error chunk shape; the invalid-key
    response (400 ``API_KEY_INVALID`` per the docs; 401 vs 400/403).
11. Image token counts on Gemini 3 (1120 per image at default media resolution).
12. Replaying signatures across models under one provider id (e.g. 3.1 and 3.5
    Flash-Lite in one conversation) is accepted.
13. Whether consecutive ``user`` Contents (no alternation) are accepted; the adapter merges
    adjacent plain user messages so it never sends them.
14. Whether a user text Content right after a functionResponse Content starts a new turn or
    is merged into it, and how the model treats user text folded into a function response
    (the adapter folds it, as the 3.x docs prescribe for inline instructions).
15. Whether ``x-gemini-service-tier: flex`` is present on successful flex responses (absent
    → reported as ``flex``; sharpens item 9).
16. The shape of ``MALFORMED_FUNCTION_CALL`` responses (parts present?) and their
    ``finishMessage`` text (the SDK currently drops ``finishMessage`` for this API).
"""

from __future__ import annotations

import os
from typing import Any

from kit.llm.adapters.base import ChatModel
from kit.llm.adapters.gemini import GeminiAdapter, make_gemini_client
from kit.llm.types import (
    ImageBlock,
    Message,
    Request,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
)
from tests.contract.harness import BuildArgs, ProviderUnderTest
from tests.contract.scenarios import (
    SAMPLING_VALUES,
    WEATHER_TOOL,
    swatch_turn1_request,
    text_basic_request,
    tool_turn1_request,
)

MODEL = "gemini-3.5-flash-lite"


def build_gemini(args: BuildArgs) -> ChatModel:
    assert args.http_client is not None, "Gemini is a cassette provider"
    client = make_gemini_client(
        api_key=os.environ.get("GEMINI_API_KEY", "test-key"),  # dummy key in replay
        http_client=args.http_client,
    )
    return GeminiAdapter(client=client, model=MODEL)


def _calling_config(body: Any) -> dict[str, Any]:
    config = body.get("toolConfig", {}).get("functionCallingConfig")
    assert isinstance(config, dict), f"no toolConfig.functionCallingConfig in {body!r}"
    return config


def check_gemini_body(scenario: str, call: int, body: Any) -> None:
    """Asserts that the generateContent body encodes the scenario's canonical intent."""
    generation = body.get("generationConfig", {})
    if scenario == "tool_choice_none":
        assert _calling_config(body) == {"mode": "NONE"}
    elif scenario == "tool_choice_required":
        assert _calling_config(body) == {"mode": "ANY"}  # any declared function
    elif scenario == "tool_choice_specific":
        assert _calling_config(body) == {"mode": "ANY", "allowedFunctionNames": ["get_swatch"]}
    elif scenario == "sampling_params":
        # gemini-3.5-flash-lite declares only seed (+ stop); temperature/top_p/top_k are
        # deprecated and ignored for it, so they must not be sent.
        assert generation.get("seed") == SAMPLING_VALUES["seed"]
        for absent in ("temperature", "topP", "topK"):
            assert absent not in generation, absent
    elif scenario == "stop_sequence":
        assert generation.get("stopSequences") == ["5"]
    elif scenario == "effort_none":  # pragma: no cover - expected missing (cannot disable)
        raise AssertionError("gemini-3.5-flash-lite cannot turn thinking off")
    else:
        raise AssertionError(f"no Gemini body check for scenario {scenario!r}")


def _prefilled() -> Request:
    req = text_basic_request()
    return req.model_copy(update={"messages": [*req.messages, Message.assistant("po")]})


def _url_image_in_tool_result() -> Request:
    """An image by URL inside a function response: only Files API URIs are documented."""
    req = swatch_turn1_request()
    call = ToolCallBlock(id="c1", name="get_swatch", arguments={"name": "harbour"})
    image = ImageBlock(url="https://example.com/harbour.png", media_type="image/png")
    result = ToolResultBlock.of(call, [TextBlock(text="Swatch 'harbour':"), image])
    return req.model_copy(
        update={"messages": [*req.messages, Message.assistant(call), Message.tool(result)]}
    )


def _bad_tool_name() -> Request:
    req = tool_turn1_request()
    tool = WEATHER_TOOL.model_copy(update={"name": "1weather"})
    return req.model_copy(update={"tools": [tool]})


PROVIDERS: list[ProviderUnderTest] = [
    ProviderUnderTest(
        name="gemini",
        build=build_gemini,
        # No structural refusal: adjustable safety filters are off by default for Gemini
        # 2.5+ (safety-settings guide), so a refusal is ordinary text with STOP. Prompt
        # blocks (promptFeedback.blockReason) still exist for core harms and are
        # unit-tested.
        structural_refusal_without_schema=False,
        expected_missing={
            "refusal_structured": (
                "no structural refusal signal: adjustable safety filters are off by default "
                "and responseJsonSchema forces JSON, so a refusal cannot be told apart "
                "from an answer; prompt-block / SAFETY → RefusalError is unit-tested"
            ),
            "stop_sequence": (
                "Gemini reports finishReason STOP both for a natural end and for a stop "
                "sequence (FinishReason.STOP), so StopReason.STOP_SEQUENCE cannot be "
                "derived; stopSequences compilation is unit-tested"
            ),
            "parallel_tools_off": (
                "capability not declared: generateContent has no field that limits a turn "
                "to one function call, so parallel_tool_calls=False is refused"
            ),
            "effort_none": (
                "capability not declared: Gemini 3 Flash-Lite cannot turn thinking off "
                "(thinking guide: minimal 'likely will not think'); effort='none' is refused"
            ),
            "cache_breakpoints": (
                "capability not declared: Gemini caching is implicit (automatic); there "
                "are no cache breakpoints to send"
            ),
        },
        must_refuse={
            "assistant_prefill": _prefilled,
            "tool_name": _bad_tool_name,
            "image_in_tool_results.url": _url_image_in_tool_result,
        },
        body_check=check_gemini_body,
    )
]
