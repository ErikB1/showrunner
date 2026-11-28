"""Contract-suite registration of the OpenAI-compatible adapter (Chat Completions).

Two raw-compatibility domains are covered:

* ``ollama``: ``qwen3:8b`` on a local Ollama 0.40.11. Fixtures are **recorded** live
  (``SHOWRUNNER_CASSETTES=record``, Ollama on 127.0.0.1:11434) wherever the scenario can
  be provoked; the rest are authored from Ollama's source or declared missing with the
  reason.
* ``openai``: ``gpt-6-sol``, the GPT mid tier that supports function tools on Chat
  Completions (only with ``reasoning_effort: "none"``, which the adapter sends when tools
  are present; see ``kit/llm/adapters/openai_compat.py``, "Provider-driven rule"). No
  API key exists for this project yet, so every fixture is **authored from the docs**
  (developers.openai.com API reference + the SDK 3.59 types) and listed by the suite as
  needing a live re-record. ``gpt-6.2-sol`` (no tools on Chat Completions) stays in the
  catalogue and is covered by unit tests.

Scenario-specific adapter configuration (only where a real recording needs it): the
``error_model_not_found`` adapter is configured with a model id the server does not
have, ``error_connection`` points at a closed port, and ``error_timeout`` uses a 1 ms
SDK timeout. The canonical *requests* are never changed.

Could not verify: needs a live re-record
----------------------------------------
From the independent review (2026-11-25); none of this can be checked without keys:

* every ``openai/*`` fixture (all authored), in particular: that array-root and
  ``$ref``-root strict schemas 400 (the adapter now sends object roots); ``system`` vs
  ``developer`` behaviour and implicit-cache eligibility (the adapter now sends
  ``developer``); whether a per-breakpoint ``ttl: "12h"`` is accepted on Chat
  Completions; whether ``prompt_tokens`` includes ``cache_write_tokens``; the real 429
  rate-limit body ``type``; the context-length error message; the shape of an in-stream
  error chunk (undocumented for Chat Completions); tool-call delta fragmenting; whether
  ``stop`` / ``seed`` are accepted by gpt-6-sol; realistic usage numbers;
* the OpenRouter profile (reasoning / ``reasoning_details`` replay, usage only in the
  final chunk, the mid-stream error chunk with ``finish_reason: "error"``,
  ``reasoning: {effort}``, ``top_k``): documented, no fixtures, behaviour unverified;
* the vLLM profile (``reasoning`` field and replay, ``reasoning_effort`` →
  ``enable_thinking``, ``parallel_tool_calls=false``, ``top_k``, error ``type`` strings):
  documented, no fixtures, behaviour unverified;
* Ollama's lack of an in-stream error chunk (``stream_error_midstream*``) rests on a
  reading of ``middleware/openai.go`` v0.40.11;
* (review 2) whether OpenAI strict mode accepts the ``oneOf`` + ``discriminator`` that
  ``strict_json_schema`` leaves in place for Pydantic discriminated unions (the guide
  lists only ``anyOf``), and non-null ``default`` keywords left in strict schemas;
* (review 2) Ollama with a raised server context: from the measured mechanism the same
  blind spots apply relative to the window N (single message cut to ~N/2,
  multi-message drops reported just under N); not re-measured.

Warning: silent truncation on Ollama is only partly detected
-----------------------------------------------------------
The adapter's truncation guard catches generation overflow exactly, but a conversation
(e.g. a tool loop) that outgrows the server's context is caught only when Ollama's
trimmed prompt happens to land in the top 6% of the window; otherwise Ollama silently
drops the oldest messages (including the task) and the answer comes back with no error.
In an independent live sweep 20 of 42 overflowing tool loops passed undetected (14-49% of
the prompt lost; table in ``kit/llm/adapters/openai_compat.py``). The guard reduces the
risk, it does not remove it: the remedy is a server context large enough for the whole
conversation, declared to match (an exact pre-call token count is possible future work).

Restoring the Ollama fixtures lost to the default context (an open decision)
---------------------------------------------------------------------------
The local server runs qwen3:8b with Ollama's default ``num_ctx`` 4096 (GPUs < 24 GiB).
Three canonical requests do not fit it, so their fixtures were removed and declared
missing. To restore them, the server's context must be raised (``OLLAMA_CONTEXT_LENGTH``)
and ``build_ollama`` must declare the same window for those scenarios (per-scenario
capabilities, like ``error_model_not_found``), then record:

==========================  ===================  ======================================
scenario                    server context       declare in build_ollama
==========================  ===================  ======================================
``reasoning_across_turns``  8,192                ``context_window=8192`` (the canonical
``stream_reasoning``        8,192                request reserves 4,096 output tokens)
``cache_hit``               16,384               ``context_window=16384`` (11,932-token
                                                 prompt; KV cache ~2.4 GB, fits a 12 GB
                                                 card beside the 5.6 GB weights)
==========================  ===================  ======================================
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import openai

from kit.llm.adapters.base import ChatModel
from kit.llm.adapters.openai_compat import OpenAICompatAdapter
from kit.llm.types import (
    CacheBreakpoint,
    CacheHints,
    Message,
    Request,
    ToolCallBlock,
    ToolChoice,
    ToolResultBlock,
)
from tests.contract.harness import BuildArgs, ProviderUnderTest
from tests.contract.scenarios import text_basic_request, tool_turn1_request

OLLAMA_URL = "http://127.0.0.1:11434/v1"
OLLAMA_CLOSED_PORT_URL = "http://127.0.0.1:9/v1"  # nothing listens on the discard port
OLLAMA_MODEL = "qwen3:8b"
OLLAMA_MISSING_MODEL = "qwen3:does-not-exist"

OPENAI_MODEL = "gpt-6-sol"


def build_ollama(args: BuildArgs) -> ChatModel:
    base_url = OLLAMA_CLOSED_PORT_URL if args.scenario == "error_connection" else OLLAMA_URL
    client = openai.AsyncOpenAI(
        api_key="ollama", base_url=base_url, http_client=args.http_client, max_retries=0
    )
    kw: dict[str, Any] = {}
    model = OLLAMA_MODEL
    if args.scenario == "error_model_not_found":
        # The catalogue has no entry for a missing model: declare qwen3's capabilities.
        from kit.llm.adapters.openai_compat import capabilities_for

        model = OLLAMA_MISSING_MODEL
        kw["capabilities"] = capabilities_for("ollama", OLLAMA_MODEL)
    if args.scenario == "error_timeout":
        kw["default_timeout_s"] = 0.001
    return OpenAICompatAdapter(client=client, model=model, provider="ollama", **kw)


def build_openai(args: BuildArgs) -> ChatModel:
    client = openai.AsyncOpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", "test-key"),
        http_client=args.http_client,
        max_retries=0,
    )
    return OpenAICompatAdapter(client=client, model=OPENAI_MODEL, provider="openai")


# ---------------------------------------------------------------------- body checks


def _common_body_check(scenario: str, body: dict[str, Any], *, tool_choice: bool) -> bool:
    """Wire assertions shared by both hosts; returns True if the scenario was handled."""
    if scenario == "tool_choice_none":
        if tool_choice:
            assert body.get("tool_choice") == "none", body.get("tool_choice")
            assert body.get("tools"), "tools must still be declared with tool_choice=none"
        else:
            # Hosts that ignore tool_choice get `none` by not seeing the tools at all.
            assert "tools" not in body, "tools sent although tool_choice=none is emulated"
            assert "tool_choice" not in body
        return True
    if scenario == "tool_choice_required":
        assert body.get("tool_choice") == "required"
        return True
    if scenario == "tool_choice_specific":
        assert body.get("tool_choice") == {"type": "function", "function": {"name": "get_swatch"}}
        return True
    if scenario == "parallel_tools_off":
        assert body.get("parallel_tool_calls") is False
        return True
    if scenario == "stop_sequence":
        assert body.get("stop") == ["5"]
        return True
    return False


def check_ollama_body(scenario: str, call: int, body: Any) -> None:
    assert isinstance(body, dict)
    if _common_body_check(scenario, body, tool_choice=False):
        return
    if scenario == "sampling_params":
        assert body.get("temperature") == 0.2
        assert body.get("top_p") == 0.9
        assert body.get("seed") == 7
        assert "top_k" not in body  # Ollama's compat layer has no top_k
        return
    if scenario == "effort_none":
        # Ollama reports no reasoning_tokens, so the scenario's `reasoning_tokens == 0` is
        # vacuous there; what it checks for Ollama is that the request turned thinking off
        # (here) and that the answer carries no reasoning block (the `reasoning` field is
        # absent from the recorded response).
        assert body.get("reasoning_effort") == "none"
        return
    raise AssertionError(f"no ollama body check for {scenario!r}")


def check_openai_body(scenario: str, call: int, body: Any) -> None:
    assert isinstance(body, dict)
    if body.get("tools"):
        # gpt-6-sol accepts function tools on Chat Completions only with effort "none".
        assert body.get("reasoning_effort") == "none", body.get("reasoning_effort")
    if _common_body_check(scenario, body, tool_choice=True):
        return
    if scenario == "effort_none":
        assert body.get("reasoning_effort") == "none"
        return
    if scenario == "cache_breakpoints":
        marked = [
            part
            for msg in body["messages"]
            if isinstance(msg.get("content"), list)
            for part in msg["content"]
            if "prompt_cache_breakpoint" in part
        ]
        assert marked, "no prompt_cache_breakpoint sent"
        return
    raise AssertionError(f"no openai body check for {scenario!r}")


# ---------------------------------------------------------------------- declarations

_NO_TOOL_CHOICE = (
    "capability not declared: Ollama ignores tool_choice (verified live 2026-11-25: "
    "tool_choice='none' and 'required' both still produced a get_weather call; the "
    "v0.40.11 compat request struct has no tool_choice field)"
)

OLLAMA_EXPECTED_MISSING: dict[str, str] = {
    "image_input": "capability not declared: qwen3:8b has no vision (/api/show capabilities: "
    "completion, tools, thinking)",
    "image_tool_result": "capability not declared: qwen3:8b has no vision",
    "tool_choice_required": _NO_TOOL_CHOICE,
    "tool_choice_specific": _NO_TOOL_CHOICE,
    "parallel_tools_off": "capability not declared: Ollama ignores parallel_tool_calls (verified "
    "live: parallel_tool_calls=false still returned two calls), so it cannot be limited",
    "stop_sequence": "Chat Completions reports finish_reason='stop' for stop sequences too "
    "(Ollama passes done_reason 'stop' through), so STOP_SEQUENCE cannot be detected",
    "cache_breakpoints": "capability not declared: Ollama caching is automatic KV reuse, "
    "no breakpoints",
    "refusal_structured": "no refusal signal at all: Ollama has no refusal field and "
    "json_schema output is grammar-constrained, so a refusal cannot be expressed",
    "stream_error_midstream": "Ollama v0.40.11 /v1/chat/completions has no in-stream error "
    "chunk (middleware/openai.go ChatWriter only writes errors as non-200 JSON bodies)",
    "stream_error_midstream_api": "Ollama v0.40.11 /v1/chat/completions has no in-stream "
    "error chunk (see stream_error_midstream)",
    "error_context_length": "Ollama's /v1 endpoint never returns a context-length error: it "
    "truncates silently (verified live: an 11,932-token prompt at num_ctx 4096 returned "
    "prompt_tokens=2050, HTTP 200). The adapter raises ContextLengthError itself (prompt-floor "
    "guard, unit-tested); there is no provider error body to record",
    "cache_hit": "the canonical request (CACHE_SYSTEM: 11,932 tokens on qwen3:8b, measured with "
    "/api/chat truncate=false) cannot fit the server's default 4096-token context; the "
    "earlier recording was produced from an 83%-truncated prompt and was deleted. The "
    "adapter now refuses the request before the call (ContextLengthError). Re-record with "
    "OLLAMA_CONTEXT_LENGTH >= 16384 and matching declared capabilities",
    "reasoning_across_turns": "the canonical request reserves max_output_tokens=4096, the "
    "server's whole default 4096-token context; its prompt fits (303 tokens, recorded "
    "earlier) but the output reservation cannot, so the catalogue's max_output_tokens "
    "(3072, below the window) refuses it before the call. Reasoning replay is covered by "
    "the unit tests and the opt-in live test (turn-2 prompt_tokens with vs without the "
    "replayed reasoning). Restore: server context 8192 (see the module docstring)",
    "stream_reasoning": "same as reasoning_across_turns: the 4096-token output reservation "
    "of the canonical request cannot fit the server's default 4096-token context",
    "max_tokens": "qwen3:8b thinks by default and the canonical request sets no effort: "
    "all 16 tokens go to reasoning (recorded 4 times live: content '', finish_reason "
    "'length'); the scenario needs visible text",
    "error_rate_limit": "a local Ollama server has no rate limits (no 429 in "
    "middleware/openai.go or server/routes.go request paths)",
    "error_auth": "a local Ollama server has no authentication",
    "error_quota": "a local Ollama server has no quota or billing",
}

OPENAI_EXPECTED_MISSING: dict[str, str] = {
    "reasoning_across_turns": "capability not declared: Chat Completions returns no "
    "reasoning content for OpenAI models (reasoning_replay=False); besides, gpt-6-sol "
    "accepts tools on Chat Completions only with reasoning_effort 'none', so the canonical "
    "effort='medium' + tools request is refused (effort+tools, see must_refuse)",
    "stream_reasoning": "capability not declared: no reasoning content on Chat Completions, "
    "and effort='medium' with tools is refused (effort+tools)",
    "image_tool_result": "capability not declared: Chat Completions tool messages carry text "
    "only (SDK ChatCompletionToolMessageParam.content: str | text parts)",
    "stop_sequence": "capability not declared: stop is undocumented for GPT-6 models; Chat "
    "Completions could not report STOP_SEQUENCE anyway (finish_reason 'stop')",
    "sampling_params": "the canonical request sets temperature/top_p without an effort, so "
    "gpt-6-sol would run at its default effort 'medium', where 'When reasoning effort is not "
    "none, remove temperature, top_p' (GPT-6 guide); the adapter refuses it before the call "
    "(effort+sampling_params, see must_refuse)",
    "cache_breakpoints": "capability not declared: caching is declared AUTOMATIC (tool "
    "definitions cannot carry prompt_cache_breakpoint, and Chat Completions usage cannot "
    "tell 12-hour cache writes from 30-minute ones, so the long TTL cannot be honoured)",
    "max_tokens": "not authored: the canonical request leaves effort at gpt-6-sol's default "
    "'medium', so max_completion_tokens=16 is expected to be spent on reasoning with empty "
    "content; the scenario needs visible text, which would be fiction to author",
}

#: Combination rules OpenAICompatAdapter._check_request enforces for gpt-6-sol.
OPENAI_MUST_REFUSE: dict[str, Callable[[], Request]] = {
    "effort+tools": lambda: tool_turn1_request().model_copy(update={"effort": "medium"}),
    "effort+sampling_params": lambda: text_basic_request().model_copy(update={"temperature": 0.2}),
    "caching.ttl": lambda: text_basic_request().model_copy(
        update={
            "cache_hints": CacheHints(
                breakpoints=[CacheBreakpoint(after="system", ttl="long")], required=True
            )
        }
    ),
}


def _tool_none_with_history() -> Request:
    """tool_choice='none' after a tool round trip: Ollama cannot honour it (it ignores
    tool_choice, and omitting the tools makes qwen3 imitate a call as text)."""
    first = tool_turn1_request()
    call = ToolCallBlock(id="call_1", name="get_weather", arguments={"city": "Paris"})
    return first.model_copy(
        update={
            "tool_choice": ToolChoice.none(),
            "messages": [
                *first.messages,
                Message.assistant(call),
                Message.tool(ToolResultBlock.of(call, "18°C and sunny")),
                Message.user("Now Tokyo, but answer without tools."),
            ],
        }
    )


#: Combination rules OpenAICompatAdapter._check_request enforces for Ollama.
OLLAMA_MUST_REFUSE: dict[str, Callable[[], Request]] = {
    "tool_choice.none+tool_history": _tool_none_with_history,
}


PROVIDERS: list[ProviderUnderTest] = [
    ProviderUnderTest(
        name="ollama",
        build=build_ollama,
        structural_refusal_without_schema=False,
        expected_missing=OLLAMA_EXPECTED_MISSING,
        must_refuse=OLLAMA_MUST_REFUSE,
        body_check=check_ollama_body,
    ),
    ProviderUnderTest(
        name="openai",
        build=build_openai,
        structural_refusal_without_schema=False,
        expected_missing=OPENAI_EXPECTED_MISSING,
        must_refuse=OPENAI_MUST_REFUSE,
        body_check=check_openai_body,
    ),
]
