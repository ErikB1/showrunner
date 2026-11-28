"""Anthropic (Claude Haiku 5.5) registered with the adapter contract suite.

Fixtures: ``fixtures/anthropic/<scenario>.yaml``. No API key was available when they were
written, so every one is ``source: authored-from-docs``: requests captured from the
adapter (capture mode), responses written from the Claude API reference and the installed
SDK's response types. Re-record them (``SHOWRUNNER_CASSETTES=record``) when a key exists.

Claude Haiku 5.5 is the registered model (the plan's cheap tier, and the 5.5 model with
the most declared capabilities: forced tool choice and ``effort="none"``). Claude Sonnet
5.5 differs only in capabilities (no forced tool choice, reasoning cannot be turned off),
which the generic capability check enforces; see ``tests/unit/test_adapter_anthropic.py``.
Register Sonnet 5.5 as a second provider (e.g. ``anthropic-sonnet``) at the first live
re-record: its wire behaviour (default effort ``high``, thinking blocks between every tool
call, five refusal categories) is not covered by fixtures.

To confirm at the first live re-record (from the independent review of the authored
fixtures; until then these are assumptions):

1. Whether Haiku 5.5 at its default ``medium`` effort returns ``thinking`` blocks in plain
   tool turns (``tool_round_trip``, ``parallel_tools``, ``stream_tools`` have none and
   ``thinking_tokens: 0``).
2. ``max_tokens`` scenario: with adaptive thinking, ``max_output_tokens=16`` may stop
   after a thinking block with **no text**, failing the scenario's non-empty-text check.
3. Absolute usage numbers: tool-use system-prompt overhead (~600 input tokens),
   ``CACHE_SYSTEM`` size (12,516), the 598-token 1h tools prefix (near the 512 minimum).
4. Whether the streamed ``message_start`` usage carries ``service_tier`` and the
   ``cache_creation`` TTL split; the adapter relies on it for the 1h share of stream
   cache writes (``message_delta`` has no split) and for the stream's pricing tier.
5. Whether ``tool_use`` blocks carry ``caller: {"type": "direct"}`` (responses and stream
   starts); the adapter keeps whatever is sent in ``raw`` either way.
6. Whether the API accepts replay of an empty ``text`` block the model returned (the base
   contract replays own blocks exactly; historically empty text was rejected on input).
7. Whether a foreign (other-provider) ``tool_use`` turn makes the API silently disable
   thinking for the request ("might ... disable thinking when the conversation history
   is incompatible"), i.e. ``effort`` silently not honoured.
8. Exact error wordings and headers: the 401 message, 404 ``model: ...``, the 429
   rate-limit message, whether a 529 carries ``retry-after``, the full context-length
   text (docs confirm only "prompt is too long"), the bad-request fixture's message.
9. The refusal category for the nerve-agent prompt (fixture: ``general_harms``, unbilled;
   it may be ``bio``, billed with non-zero usage).
10. Whether in-stream ``error`` events after partial content look the way
    ``stream_error_midstream*`` assume.
11. How the 16-union limit counts a union inside a ``$defs`` entry referenced several
    times (the adapter counts per use, conservatively).
12. Whether replaying own text blocks without ``"citations": null`` (dumped with
    ``exclude_none``) counts as "changing text before a thinking block" for the prefix
    check (the page says parsed JSON is compared, not whether null equals absent).
13. Whether the API rejects duplicate tool-use ids across turns (foreign history from
    hosts that reuse ids such as ``call_0``; valid ids are passed through unchanged).
14. Haiku 5.5 with ``thinking: disabled`` (``effort="none"``) after earlier turns at
    another effort level: whether switching request-level effort between requests of one
    conversation counts as the documented "effort differs from the level in effect" 400.
"""

from __future__ import annotations

import os
from typing import Any

import anthropic

from kit.llm.adapters.anthropic import AnthropicAdapter
from kit.llm.adapters.base import ChatModel
from kit.llm.types import (
    CacheBreakpoint,
    CacheHints,
    ImageBlock,
    Message,
    OutputSchema,
    Request,
)
from tests.contract.harness import BuildArgs, ProviderUnderTest
from tests.contract.scenarios import text_basic_request, tool_turn1_request

MODEL = "claude-haiku-5-5"


def build_anthropic(args: BuildArgs) -> ChatModel:
    client = anthropic.AsyncAnthropic(
        api_key=os.environ.get("ANTHROPIC_API_KEY", "test-key"),  # dummy key in replay
        http_client=args.http_client,
        max_retries=0,
    )
    return AnthropicAdapter(MODEL, client=client)


def check_anthropic_body(scenario: str, call: int, body: Any) -> None:
    """Asserts the Messages API encoding of each compile-intent scenario's intent."""
    assert isinstance(body, dict), body
    assert body.get("model") == MODEL
    for param in ("temperature", "top_p", "top_k"):
        assert param not in body, f"{param} is rejected by API version 2026-10-21"
    choice = body.get("tool_choice")
    if scenario == "tool_choice_none":
        assert choice == {"type": "none"}, choice
    elif scenario == "tool_choice_required":
        assert choice == {"type": "any"}, choice
    elif scenario == "tool_choice_specific":
        assert choice == {"type": "tool", "name": "get_swatch"}, choice
    elif scenario == "parallel_tools_off":
        assert choice == {"type": "auto", "disable_parallel_tool_use": True}, choice
    elif scenario == "stop_sequence":
        assert body.get("stop_sequences") == ["5"], body.get("stop_sequences")
    elif scenario == "effort_none":
        assert body.get("thinking") == {"type": "disabled"}, body.get("thinking")
        assert "effort" not in body.get("output_config", {})
    elif scenario == "cache_breakpoints":
        assert body["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert body["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert all("cache_control" not in block for block in body["system"])
    else:
        raise AssertionError(f"no body check for scenario {scenario!r}")


def _prefill() -> Request:
    base = text_basic_request()
    return base.model_copy(update={"messages": [*base.messages, Message.assistant("po")]})


def _ttl_order() -> Request:
    hints = CacheHints(
        breakpoints=[
            CacheBreakpoint(after="tools", ttl="short"),
            CacheBreakpoint(after="message", message_index=-1, ttl="long"),
        ]
    )
    return tool_turn1_request().model_copy(update={"cache_hints": hints})


def _map_schema() -> Request:
    schema = OutputSchema.from_json_schema(
        {"type": "object", "additionalProperties": {"type": "integer"}}, name="counts"
    )
    return text_basic_request().model_copy(update={"output_schema": schema})


def _recursive_schema() -> Request:
    schema = OutputSchema.from_json_schema(
        {
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}},
                    },
                    "required": ["name", "children"],
                }
            },
            "$ref": "#/$defs/Node",
        },
        name="tree",
    )
    return text_basic_request().model_copy(update={"output_schema": schema})


def _too_many_unions() -> Request:
    fields = {f"f{i}": {"type": ["string", "null"]} for i in range(17)}
    schema = OutputSchema.from_json_schema(
        {"type": "object", "properties": fields}, name="nullable_fields"
    )
    return text_basic_request().model_copy(update={"output_schema": schema})


def _bmp_image() -> Request:
    bmp = ImageBlock(media_type="image/bmp", data="Qk0eAAAAAAAAABoAAAAMAAAA")
    return text_basic_request().model_copy(
        update={"messages": [Message.user(bmp, "What is this?")]}
    )


def _required_cache_without_prefix() -> Request:
    hints = CacheHints(breakpoints=[CacheBreakpoint(after="tools")], required=True)
    return text_basic_request().model_copy(update={"system": None, "cache_hints": hints})


PROVIDERS: list[ProviderUnderTest] = [
    ProviderUnderTest(
        name="anthropic",
        build=build_anthropic,
        expected_missing={
            "sampling_params": (
                "capability not declared: the anthropic SDK 2.x sends API version "
                "2026-10-21, which rejects temperature/top_p/top_k on every model (Claude "
                "Haiku 5.5 rejects non-default values on any version); there is no seed"
            ),
        },
        must_refuse={
            "assistant_prefill": _prefill,
            "cache_hints.ttl_order": _ttl_order,
            "structured_output.schema": _map_schema,
            "structured_output.schema (recursive)": _recursive_schema,
            "structured_output.schema (17 union-typed parameters)": _too_many_unions,
            "input_modalities.image.media_type": _bmp_image,
            "cache_hints (required, nothing to cache)": _required_cache_without_prefix,
        },
        body_check=check_anthropic_body,
    )
]
