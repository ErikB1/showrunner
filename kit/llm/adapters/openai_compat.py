"""One adapter over the OpenAI **Chat Completions** wire format for OpenAI, OpenRouter,
Ollama and vLLM.

Hosts differ in data, not in code paths: each instance carries a :class:`HostProfile`
(which body fields the host accepts, where it puts reasoning text, how it reports
usage, ...) and a ``provider`` id (the raw-compatibility domain, see
``kit.llm.types``). Convenience constructors build a correctly configured instance per
host::

    OpenAICompatAdapter.for_ollama("qwen3:8b")                     # local, catalogued
    OpenAICompatAdapter.for_openai("gpt-6-sol")                    # OPENAI_API_KEY
    OpenAICompatAdapter.for_ollama("my-model", capabilities=local_model_capabilities(
        context_window=8192, tools=True, thinking=True))           # an uncatalogued model

.. warning:: **Ollama truncates silently.** The ``ollama/qwen3:8b`` catalogue entry
   declares ``context_window=4096`` because that is the ``num_ctx`` an Ollama server runs
   models with by default on a GPU with less than 24 GiB VRAM (``/api/ps`` shows it as
   ``context_length``; larger GPUs default higher, so 4096 is conservative there), not the
   model's 40,960. Ollama's OpenAI-compatible endpoint **cuts a longer prompt without any
   error** (measured: an 11,932-token prompt came back as ``prompt_tokens=2050``, HTTP 200:
   83% dropped, system prompt garbled) and has no per-request ``num_ctx``. To use more
   context, raise it on the **server** (``OLLAMA_CONTEXT_LENGTH=32768 ollama serve``, or
   ``PARAMETER num_ctx`` in a Modelfile) **and** declare the same value
   (``capabilities=local_model_capabilities(context_window=32768, ...)``): the declared
   window must match what the server really uses.

   How Ollama overflows (``server/prompt.go`` v0.40.11 and measurements, qwen3:8b,
   ``num_ctx`` 4096): a prompt that fits is never cut, whatever ``max_tokens`` is; with
   **several messages** whole oldest non-system messages are dropped (the task first)
   until the rendered prompt is ``<= num_ctx``, so the reported ``prompt_tokens`` lands
   within one message of the window; a **single message** larger than the window is cut
   to about half the window (``prompt_tokens=2050``); a generation that runs past the
   window is context-shifted silently.

   The adapter guards hosts with :attr:`HostProfile.silent_truncation` (Ollama) itself,
   using :func:`prompt_tokens_floor`, a **lower bound** of the prompt's token count (only
   text the chat template renders; one token per 16 characters, and for the Qwen
   tokenizer one per letter run and per digit; replayed reasoning only where the
   template renders it, see :attr:`HostProfile.rendered_reasoning`):

   * before the call, ``floor + max_output_tokens > context_window`` raises
     :class:`~kit.llm.errors.ContextLengthError` (even the lower bound does not fit with
     the requested output);
   * after the call, :class:`~kit.llm.errors.ContextLengthError` is raised (usage still
     reported, as partial) when the reported ``prompt_tokens`` is **below the floor**
     (the single-message cut); when ``prompt_tokens + completion_tokens`` **exceeds the
     window** (the generation overflowed: exact); or when ``prompt_tokens`` is **at or
     above** :attr:`HostProfile.drop_signature_fraction` of the window (Ollama: 94%), where
     some multi-message drops land (many land lower and are missed: see the limits
     below). The last rule is conservative: a prompt that genuinely fills the last 6% of
     the window is rejected too (measured: a 4-round tool loop of 3,918 real tokens, not
     cut, is rejected).

   Measured limits (qwen3:8b, 4096 window, 32 prompt types plus truncation sweeps):

   * the qwen floor stayed below the real count everywhere (real/floor 1.01 for digits
     and repeated short words, 1.5-2.4 for prose, code, JSON, Cyrillic, Arabic, URLs, up
     to 9-17 for CJK and emoji); the generic floor (characters / 16) stayed below too
     (1.03 for the densest text, ``"-="`` repeated at ~15 characters per token);
   * single-message cuts: caught for prose of 5.3k-9k and JSON of 4.7k-17k real tokens
     (56-88% cut); blind spot: a single message above the window but below about
     ``2050 × real/floor`` tokens (empty for prose and JSON, several thousand tokens for
     CJK, emoji, Markdown tables or short repeated tokens; wider with the generic floor of
     models other than qwen);
   * generation overflow (prompt + completion > window) is caught exactly;
   * **multi-message overflow is only partly caught.** A message drop is detected only
     when the trimmed prompt happens to land in the top 6% of the window (or the floor
     or the generation-overflow rule fires). Where it lands depends on how the message
     sizes line up with the window, not on a size class, so otherwise a multi-message
     overflow on a silently-truncating host **passes undetected**: the answer is built
     from a prompt that lost its oldest messages, including the task, and no error is
     raised. Measured by an independent live sweep (Ollama + qwen3:8b, window 4096,
     overflowing tool loops):

     ========================  =====  ======  ======  ============  ===========
     tool result size          tried  caught  missed  landed at     prompt lost
     ========================  =====  ======  ======  ============  ===========
     ~200 tokens               4      4       0       98-99%        -
     ~400 tokens               4      3       1       91.2%         49%
     ~500 tokens               4      0       4       88.7-90.1%    22-49%
     ~610 tokens               4      0       4       92.5-93.3%    14-49%
     ~750 tokens               4      4       0       95.4%         -
     ~830 tokens               4      0       4       84.2%         20-49%
     ~940 tokens               6      6       0       94.7-95%      -
     ~1,050 tokens             3      0       3       80.1%         25-49%
     ~1,190 tokens             2      0       2       90.5%         25-40%
     ~1,480 tokens             3      1       2       75.8%         33-49%
     ========================  =====  ======  ======  ============  ===========

     In total **20 of 42 overflowing loops were missed** (14-49% of the prompt lost).
     The guard reduces the risk; it does not remove it. The real remedies are a server
     context large enough for the whole conversation (``OLLAMA_CONTEXT_LENGTH``, declared
     to match in ``capabilities``) and, as possible future work, an exact pre-call token
     count for the host.

Capabilities are never guessed: a (provider, model) pair missing from
:data:`CAPABILITY_CATALOG` must be given explicitly (``capabilities=``), otherwise the
constructor raises :class:`UnknownModelError`. :func:`local_model_capabilities` makes
declaring a local model a one-liner.

Provider-driven rule: tools on Chat Completions need reasoning effort ``none``
-----------------------------------------------------------------------------
OpenAI documents that newer reasoning models accept function tools on Chat Completions
**only with ``reasoning_effort: "none"``** ("Starting with GPT-5.4, Chat Completions does
not support tool calling with reasoning_effort values other than none",
https://developers.openai.com/api/docs/guides/migrate-to-responses; GPT-6 Sol / Luna
model pages: "Chat Completions supports function calling only with reasoning_effort set
to none"), while their default effort is ``medium``. Models with
:attr:`ModelConstraints.tools_require_effort_none` therefore behave as follows:

* a request **with tools and an explicit effort other than ``none``** is refused with
  ``UnsupportedCapability(capability="effort+tools")`` before any network call
  (reasoning with tools needs the Responses API, a possible later mode);
* a request **with tools and no effort** is sent with ``reasoning_effort: "none"``
  explicitly. This is not a silent degradation: the caller left effort to the provider,
  and the provider's only valid choice with tools is ``none`` (its default ``medium``
  would be rejected). ``Response.usage.reasoning_tokens`` is 0 accordingly.

Likewise :attr:`ModelConstraints.sampling_requires_effort_none` ("When reasoning effort is
not none, remove temperature, top_p, and top_logprobs", GPT-6 guide): ``temperature`` /
``top_p`` are refused (``"effort+sampling_params"``) unless the effective effort is
``none`` (explicit, or implied by the tools rule above). The constraints are per-model
data in :data:`MODEL_CONSTRAINTS` (or the ``constraints=`` argument), not special cases.

Wire mapping (canonical → Chat Completions)
-------------------------------------------
* ``system`` → one ``system`` message (``developer`` on OpenAI: "With o1 models and newer,
  use developer messages for this purpose instead", Chat Completions reference;
  :attr:`HostProfile.system_role`); user text/images → ``content`` parts
  (images as ``image_url`` data URIs); assistant → ``content`` string + ``tool_calls``
  (+ the host's reasoning replay field, see below); a ``tool`` message → one
  ``role="tool"`` message per result. Chat Completions has no error flag on tool
  results, so ``is_error`` results are sent as ``"ERROR: <text>"``.
* ``tools`` → ``function`` tools; ``tool_choice`` → ``"auto" | "none" | "required" |
  {"type": "function", ...}``. Hosts that ignore ``tool_choice`` (Ollama, verified
  live) get ``none`` by **omitting the tools**, which is equivalent only while the
  history holds no tool calls: with tool history the model imitates a call in plain text
  (verified live), so ``tool_choice="none"`` with tool history is refused there
  (``UnsupportedCapability``, capability ``tool_choice.none+tool_history``); forcing a
  call is refused too.
* ``effort`` → ``reasoning_effort`` (OpenAI, Ollama, vLLM: vLLM maps it onto the chat
  template's ``enable_thinking``) or ``reasoning.effort`` (OpenRouter).
* ``output_schema`` (native mode) → ``response_format: json_schema`` (``strict`` with
  :func:`~kit.llm.types.strict_json_schema` where the host honours it; a schema that
  cannot be made strict is sent non-strict). OpenAI strict mode needs an object root:
  those models declare ``structured_output_object_root`` (the base class wraps arrays /
  scalars as ``{"value": ...}`` and unwraps the answer); a root ``$ref`` (recursive
  Pydantic model) is inlined (:func:`~kit.llm.adapters.base.wrap_output_schema`), and a
  schema that still has no object root is refused before the call.
* ``cache_hints``: ``key`` → ``prompt_cache_key`` (OpenAI). OpenAI explicit breakpoints
  (``prompt_cache_breakpoint`` on content parts) are compiled for system/message
  breakpoints; tool definitions cannot carry one (tools precede the system prompt, so a
  system breakpoint covers them). The reference and SDK allow a per-breakpoint
  ``ttl: "30m" | "12h"`` on Chat Completions content parts (``prompt_cache_options.ttl``
  is ``"30m"`` only), but Chat Completions usage reports cache writes without a TTL split
  (``prompt_tokens_details.cache_write_tokens``), so a 12-hour write could not be priced.
  ``ttl="long"`` is therefore sent as the default (30-minute) TTL as a hint, and
  ``required=True`` with ``ttl="long"`` is refused (capability ``caching.ttl``).
* ``max_output_tokens`` → ``max_completion_tokens`` (OpenAI, OpenRouter, vLLM) or
  ``max_tokens`` (Ollama: its compat layer ignores ``max_completion_tokens``).

Parsing
-------
Blocks are ordered reasoning → text → refusal → tool calls, in ``_parse`` and in the
stream (fixed stream indices 0, 1, 2, 3+i), so streamed and non-streamed answers
accumulate identically. Reasoning text comes from the host's extra message/delta field
(Ollama ``reasoning``, vLLM ``reasoning_content``/``reasoning``, OpenRouter ``reasoning``
+ ``reasoning_details``); OpenAI Chat Completions returns none. ``message.refusal`` is a
text block with ``raw={"refusal": ...}`` and ``StopReason.REFUSAL``. Tool-call arguments
that are not a JSON object become ``invalid_arguments`` (never a crash); missing ids are
synthesised as ``call_<completion id>_<index>``.

``finish_reason``: ``stop`` → END_TURN (Chat Completions does not say whether a stop
sequence fired, so ``STOP_SEQUENCE`` is never reported), ``length`` → MAX_TOKENS,
``tool_calls`` / ``function_call`` → TOOL_USE (also ``stop`` with tool calls),
``content_filter`` → CONTENT_FILTER, anything else → OTHER.

Usage: ``prompt_tokens`` includes cache reads (``prompt_tokens_details.cached_tokens``)
and cache writes (``prompt_tokens_details.cache_write_tokens``); both are subtracted.
Chat Completions reports writes without a TTL split; only 30-minute writes are sent (see
above), so writes map to ``cache_write_tokens``. ``completion_tokens`` includes reasoning
tokens (``completion_tokens_details.reasoning_tokens``). Ollama does not report reasoning
tokens: its thinking is inside ``output_tokens`` and ``reasoning_tokens`` stays 0
("unknown" per the ``Usage`` contract).

Hosts that parse tool calls themselves (:attr:`HostProfile.server_side_tool_parsing`,
Ollama) drop a malformed call silently and return an empty ``stop``. With tools offered,
no text, no calls and output tokens generated, the adapter raises a **retryable**
:class:`~kit.llm.errors.UnusableAnswerError` instead of returning an empty final answer.

Streams always close the SDK response (``finally``), on normal end, early exit,
errors and cancellation, so the host stops generating and the connection is released.

``service_tier``: ``default`` → standard, ``flex`` → flex, ``priority`` / ``fast`` (Fast
mode) → priority, absent → standard (no tier is ever requested); anything else
(``scale``, ``auto``, a tier added later) → ``"unknown"``, which the ledger refuses to
price as standard. ``request_id`` is the ``x-request-id`` header (None when the host sends
none: Ollama's completion ids are small numbers that repeat).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx2
import openai

from kit.llm.adapters.base import LLMAdapter, UsageHook, wrap_output_schema
from kit.llm.capabilities import (
    CachingMode,
    Modality,
    ModelCapabilities,
    ReasoningControl,
    StructuredOutputMode,
)
from kit.llm.errors import (
    OPENAI_ERROR_CODE_FLAGS,
    AdapterError,
    ContextLengthError,
    ErrorFlags,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    ProviderError,
    RefusalError,
    UnsupportedCapability,
    UnusableAnswerError,
    error_from_status,
    flags_for_error_type,
)
from kit.llm.streaming import (
    BlockEnd,
    BlockStart,
    MessageStart,
    MessageStop,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCallArgsDelta,
    UsageTracker,
    UsageUpdate,
    parse_tool_arguments,
)
from kit.llm.types import (
    CacheBreakpoint,
    Effort,
    ImageBlock,
    Message,
    ReasoningBlock,
    Request,
    Response,
    Role,
    ServiceTier,
    StopReason,
    StrictSchemaError,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    Usage,
    strict_json_schema,
)

__all__ = [
    "CAPABILITY_CATALOG",
    "HOST_PROFILES",
    "MODEL_CONSTRAINTS",
    "FloorTokenizer",
    "HostProfile",
    "ModelConstraints",
    "OpenAICompatAdapter",
    "UnknownModelError",
    "capabilities_for",
    "local_model_capabilities",
    "map_finish_reason",
    "map_service_tier",
    "prompt_tokens_floor",
]

DEFAULT_TIMEOUT_S = 600.0
"""SDK timeout when the request sets no ``timeout_s`` (the base class enforces
``timeout_s`` itself; this only keeps the SDK from waiting forever)."""

TOOL_ERROR_PREFIX = "ERROR: "

ReasoningRendering = Literal["after_last_user", "all", "none"]
"""Which replayed reasoning a chat template renders (see :func:`prompt_tokens_floor`)."""

FloorTokenizer = Literal["generic", "qwen"]
"""How :func:`prompt_tokens_floor` bounds a text: ``generic`` = characters / 16 (any
tokenizer); ``qwen`` = additionally one token per letter run and per digit, which the
Qwen2/Qwen3 tokenizer's pre-tokenizer guarantees (it splits letter runs apart and every
digit into its own token; measured: 3,000 random digits = 3,016 prompt tokens)."""

# Stream/parse block slots (indices in the final message; need not be contiguous).
_REASONING, _TEXT, _REFUSAL, _TOOLS = 0, 1, 2, 3


# ====================================================================== host profiles


@dataclass(frozen=True)
class HostProfile:
    """What one Chat-Completions host accepts and returns. Data, not behaviour."""

    name: str
    reasoning_fields: tuple[str, ...] = ()
    """Extra message / delta fields carrying reasoning text, first non-empty wins."""
    reasoning_details: bool = False
    """The host returns an OpenRouter-style ``reasoning_details`` array."""
    replay_reasoning_field: str | None = None
    """Assistant-message field the host accepts reasoning text back in (Ollama
    ``reasoning``), or None if reasoning text is not sent back."""
    replay_reasoning_details: bool = False
    """Send ``reasoning_details`` back unchanged on assistant messages (OpenRouter)."""
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_completion_tokens"
    tool_choice: bool = True
    """The host honours ``tool_choice`` (Ollama ignores it: verified live)."""
    parallel_tool_calls_param: bool = True
    """The host honours ``parallel_tool_calls`` (Ollama ignores it: verified live)."""
    effort_style: Literal["reasoning_effort", "reasoning_object", None] = "reasoning_effort"
    system_role: Literal["system", "developer"] = "system"
    """Role of the instructions message (OpenAI: ``developer`` for o1 and newer models)."""
    silent_truncation: bool = False
    """The host cuts prompts longer than its context without an error (Ollama's
    OpenAI-compatible endpoint): enables the truncation guard (module docstring)."""
    drop_signature_fraction: float | None = None
    """Silent-truncation hosts: a reported prompt at or above this fraction of the window
    is treated as the result of a silent multi-message drop (module docstring)."""
    rendered_reasoning: ReasoningRendering = "none"
    """Which replayed reasoning the host's chat template renders into the prompt (used
    only by the truncation guard's floor): Ollama + qwen3 renders it only after the last
    user message (measured live)."""
    server_side_tool_parsing: bool = False
    """The host parses tool calls out of the model text itself and silently drops a
    malformed one (Ollama: the answer comes back empty, ``finish_reason: stop``)."""
    refusal_error_types: frozenset[str] = frozenset()
    """Error type strings that mean "the model / a moderation layer refused" (OpenRouter
    403 ``refusal`` / ``content_policy_violation``): raised as ``RefusalError``."""
    strict_schema: bool = True
    """``response_format.json_schema.strict`` is meaningful (Ollama ignores everything but
    ``schema``)."""
    top_k: bool = False
    """Accepts a top-level ``top_k`` (vLLM, OpenRouter extension)."""
    service_tier: bool = False
    """Reports ``service_tier`` (OpenAI)."""
    prompt_cache_key: bool = False
    cache_breakpoints: bool = False
    """OpenAI ``prompt_cache_breakpoint`` on content parts (GPT-5.6 and later)."""
    remote_image_urls: bool = True
    """``image_url`` may be an http(s) URL (Ollama accepts only data URIs). Used to derive
    ``ModelCapabilities.image_urls``; the generic capability check does the refusing."""
    image_in_tool_messages: bool = False
    """``tool`` messages may hold ``image_url`` parts (OpenAI's tool message type is text
    only; Ollama's compat layer accepts them)."""
    include_usage: bool = True
    """Send ``stream_options.include_usage`` and require the final usage chunk."""
    extra_error_flags: Mapping[str, ErrorFlags] = field(default_factory=dict)
    """Host-specific error ``type`` / ``code`` strings → classification flags."""


_OPENAI_ERROR_FLAGS: dict[str, ErrorFlags] = {
    # OpenAI error codes whose meaning does not depend on the status (kit.llm.errors), plus
    # https://developers.openai.com/api/docs/guides/error-codes (checked 2026-11-25). The
    # ambiguous `invalid_request_error` type (400, 401 and 404 alike) stays unmapped.
    **OPENAI_ERROR_CODE_FLAGS,
    "rate_limit_error": {"rate_limited": True},
    "slow_down": {"rate_limited": True},
    "server_is_overloaded": {"overloaded": True},
    "service_unavailable_error": {"overloaded": True},
    "credit_balance_exhausted": {"quota_exhausted": True},
    "organization_spend_limit_exceeded": {"quota_exhausted": True},
    "project_spend_limit_exceeded": {"quota_exhausted": True},
    "organization_usage_limit_exceeded": {"quota_exhausted": True},
}

#: Built-in host profiles. Sources: Ollama v0.40.11 ``openai/openai.go`` +
#: ``middleware/openai.go`` and live probes (2026-11-25); OpenAI Chat Completions
#: reference + SDK 3.59 types; OpenRouter / vLLM docs (cited per entry below).
HOST_PROFILES: dict[str, HostProfile] = {
    "openai": HostProfile(
        name="openai",
        system_role="developer",
        service_tier=True,
        prompt_cache_key=True,
        cache_breakpoints=True,
        extra_error_flags=_OPENAI_ERROR_FLAGS,
    ),
    "ollama": HostProfile(
        name="ollama",
        reasoning_fields=("reasoning",),
        replay_reasoning_field="reasoning",
        max_tokens_param="max_tokens",
        tool_choice=False,
        parallel_tool_calls_param=False,
        strict_schema=False,
        remote_image_urls=False,
        image_in_tool_messages=True,
        silent_truncation=True,
        # Measured on qwen3:8b (2026-11-26): ~2.1k chars of reasoning on an assistant turn
        # before the last user message add 0 prompt tokens (40 → 40; also a tool loop two
        # turns back: 183 → 183); after it (current tool loop / last message) they are
        # rendered (168 → 592, 15 → 439). Matches the template's `gt $i $lastUserIdx`.
        rendered_reasoning="after_last_user",
        # Ollama (server/prompt.go) drops whole messages from the front until the prompt is
        # <= num_ctx, so it lands somewhere within one message of the window, depending on
        # how the message sizes line up with it. This rule catches a drop ONLY when the
        # trimmed prompt lands in the top 6% of the window. Independent live sweep (window
        # 4096, overflowing tool loops): caught for ~200/~750/~940-token tool results,
        # missed for ~500/~610/~830/~1,050/~1,190 (landing at 80-93%), 1 of 4 missed at
        # ~400 and 2 of 3 at ~1,480: 20 of 42 overflows passed undetected (14-49% of the
        # prompt lost). It reduces the risk; it does not remove it (module docstring).
        drop_signature_fraction=0.94,
        server_side_tool_parsing=True,
        # Ollama does not report reasoning_tokens: thinking is inside completion_tokens.
        # No table: Ollama derives `type` from the HTTP status (openai.NewError: 400 →
        # invalid_request_error, 404 → not_found_error, everything else → api_error), so
        # the status alone classifies.
    ),
    # https://openrouter.ai/docs/guides/best-practices/reasoning-tokens ("Preserving
    # Reasoning": pass message.reasoning or the full reasoning_details back unmodified),
    # https://openrouter.ai/docs/api_reference/overview (usage always in the final chunk;
    # include_usage "deprecated and have no effect"), .../errors-and-debugging (mid-stream
    # `error` chunk with metadata.error_type; numeric error.code).
    "openrouter": HostProfile(
        name="openrouter",
        reasoning_fields=("reasoning", "reasoning_content"),
        reasoning_details=True,
        replay_reasoning_field="reasoning",
        replay_reasoning_details=True,
        effort_style="reasoning_object",
        top_k=True,
        extra_error_flags={
            **_OPENAI_ERROR_FLAGS,
            "provider_overloaded": {"overloaded": True},
            "provider_unavailable": {"server_error": True},
            "server": {"server_error": True},
            "timeout": {"timeout": True},
        },
        refusal_error_types=frozenset({"refusal", "content_policy_violation"}),
    ),
    # https://docs.vllm.ai/en/latest/features/reasoning_outputs/ ("reasoning used to be
    # called reasoning_content"; vLLM maps reasoning_effort onto the template's
    # enable_thinking: "none → enable_thinking = false"),
    # .../features/interleaved_thinking/ (reasoning sent back on assistant messages),
    # .../serving/online_serving/openai_compatible_server/ (top_k extra param).
    "vllm": HostProfile(
        name="vllm",
        # response_format json_schema {name, schema} drives guided decoding; array roots
        # are fine (.../features/structured_outputs/), `strict` adds nothing.
        strict_schema=False,
        reasoning_fields=("reasoning", "reasoning_content"),
        replay_reasoning_field="reasoning",
        top_k=True,
        extra_error_flags={
            "serviceunavailableerror": {"overloaded": True},
            "internalservererror": {"server_error": True},
            "notfounderror": {"model_not_found": True},
        },
    ),
}


# ====================================================================== capabilities


class UnknownModelError(ValueError):
    """No catalogued capabilities for (provider, model): pass ``capabilities=`` explicitly."""


#: Measured / documented capabilities per (provider, model). Never extended by guessing.
CAPABILITY_CATALOG: dict[tuple[str, str], ModelCapabilities] = {
    # Ollama 0.40.11, qwen3:8b Q4_K_M, measured live 2026-11-25:
    # * /api/show capabilities = completion, tools, thinking (no vision);
    #   thinking values [false, true] → reasoning is on/off only: "none" turns it off,
    #   every other effort just turns it on, so only "medium" (= on) is declared.
    # * tool_choice and parallel_tool_calls are ignored (tool_choice="none" still called
    #   the tool; parallel_tool_calls=false still returned two calls).
    # * response_format json_schema → grammar-constrained `format`.
    # * cached_tokens reported (KV-cache reuse), so caching is AUTOMATIC (and free).
    # * !! SILENT TRUNCATION !! context_window=4096 is the server's DEFAULT num_ctx
    #   (/api/ps context_length=4096; "< 24 GiB VRAM: 4k context",
    #   https://docs.ollama.com/context-length), not the model's 40960. Ollama's /v1
    #   endpoint cuts longer prompts without an error (an 11,932-token prompt came back as
    #   prompt_tokens=2050, HTTP 200). Raise it server-side (OLLAMA_CONTEXT_LENGTH /
    #   Modelfile num_ctx; /v1 has no per-request num_ctx) AND declare the same window via
    #   capabilities=local_model_capabilities(context_window=...). The profile's
    #   silent_truncation guard refuses requests that cannot fit and answers built from a
    #   truncated prompt. max_output_tokens 3072 (a budget the guard can admit: it leaves
    #   1024 for the prompt); default 2048, because qwen3 thinks by default and spent all
    #   of a 1024 budget on thinking in ~1 of 4 agent demo runs.
    # * the compat layer has no top_k field.
    ("ollama", "qwen3:8b"): ModelCapabilities(
        structured_output=StructuredOutputMode.NATIVE_JSON_SCHEMA,
        tool_calling=True,
        forced_tool_choice=False,
        parallel_tool_calls=True,
        parallel_tool_calls_control=False,
        image_in_tool_results=False,
        reasoning=ReasoningControl.EFFORT_LEVELS,
        effort_levels=frozenset({"none", "medium"}),
        reasoning_replay=True,
        caching=CachingMode.AUTOMATIC,
        sampling_params=frozenset({"temperature", "top_p", "stop", "seed"}),
        input_modalities=frozenset({Modality.TEXT}),
        image_urls=False,  # the compat layer decodes only base64 data URIs
        streaming=True,
        context_window=4096,
        max_output_tokens=3072,
        default_max_output_tokens=2048,
    ),
    # OpenAI gpt-6.2-sol on Chat Completions, from the docs (checked 2026-11-25):
    # * https://developers.openai.com/api/docs/models/gpt-6.2-sol: 1,050,000 context,
    #   128,000 max output, input text + image, structured outputs, prompt caching.
    # * https://developers.openai.com/api/docs/guides/latest-model/gpt-6.2-astra: "GPT-6.2
    #   Astra and GPT-6.2 Sol support Chat Completions, but tool calling requires
    #   Responses." → no tools on this adapter. "omit temperature, top_p, logprobs, and
    #   top_logprobs" → no sampling params; seed / stop are undocumented for the model
    #   and therefore not declared.
    # * reasoning guide: effort "none" is rejected; "If you currently use none or
    #   minimal, use low instead" → low..max.
    # * Chat Completions returns no reasoning content → no replay.
    # * Strict structured outputs need an object root ("the root level object of a schema
    #   must be an object", structured-outputs guide) → structured_output_object_root.
    # * "Maximum input tokens: 922,000" = context 1,050,000 - max output 128,000.
    # * Caching is automatic (implicit breakpoint); explicit breakpoints are compiled as
    #   hints but the model is declared AUTOMATIC (tools cannot carry a breakpoint and
    #   the long TTL is Responses-only).
    # OpenAI gpt-6-sol (GPT mid tier with tools on Chat Completions), from
    # https://developers.openai.com/api/docs/models/gpt-6-sol (checked 2026-11-25):
    # "Input modalities: text, image", "1,050,000 context window", "128,000 max output
    # tokens", features streaming / structured_outputs / function_calling / image_input /
    # prompt_caching, effort "none, low, medium (default), high, xhigh, and max", and
    # "Chat Completions supports function calling only with reasoning_effort set to none"
    # (encoded in MODEL_CONSTRAINTS). Function calling guide
    # (https://developers.openai.com/api/docs/guides/function-calling): parallel calls "on
    # supported models beginning with GPT-5", parallel_tool_calls=false "ensures exactly
    # zero or one tool is called"; tool_choice required / a named function. Tool messages
    # carry text only (SDK ChatCompletionToolMessageParam) → no images in tool results.
    # temperature/top_p only with effort none (MODEL_CONSTRAINTS); seed/stop are not
    # documented for GPT-6 models and not declared. No reasoning content on Chat
    # Completions → no replay.
    ("openai", "gpt-6-sol"): ModelCapabilities(
        structured_output=StructuredOutputMode.NATIVE_JSON_SCHEMA,
        structured_output_object_root=True,
        tool_calling=True,
        forced_tool_choice=True,
        parallel_tool_calls=True,
        parallel_tool_calls_control=True,
        image_in_tool_results=False,
        reasoning=ReasoningControl.EFFORT_LEVELS,
        effort_levels=frozenset({"none", "low", "medium", "high", "xhigh", "max"}),
        reasoning_replay=False,
        caching=CachingMode.AUTOMATIC,
        sampling_params=frozenset({"temperature", "top_p"}),
        input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
        streaming=True,
        context_window=1_050_000,
        max_output_tokens=128_000,
        default_max_output_tokens=16_000,
    ),
    # gpt-6-luna (cheap tier): https://developers.openai.com/api/docs/models/gpt-6-luna has
    # the same limits, modalities, features, effort levels and Chat Completions rule.
    ("openai", "gpt-6-luna"): ModelCapabilities(
        structured_output=StructuredOutputMode.NATIVE_JSON_SCHEMA,
        structured_output_object_root=True,
        tool_calling=True,
        forced_tool_choice=True,
        parallel_tool_calls=True,
        parallel_tool_calls_control=True,
        image_in_tool_results=False,
        reasoning=ReasoningControl.EFFORT_LEVELS,
        effort_levels=frozenset({"none", "low", "medium", "high", "xhigh", "max"}),
        reasoning_replay=False,
        caching=CachingMode.AUTOMATIC,
        sampling_params=frozenset({"temperature", "top_p"}),
        input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
        streaming=True,
        context_window=1_050_000,
        max_output_tokens=128_000,
        default_max_output_tokens=16_000,
    ),
    ("openai", "gpt-6.2-sol"): ModelCapabilities(
        structured_output=StructuredOutputMode.NATIVE_JSON_SCHEMA,
        structured_output_object_root=True,
        tool_calling=False,
        reasoning=ReasoningControl.EFFORT_LEVELS,
        effort_levels=frozenset({"low", "medium", "high", "xhigh", "max"}),
        reasoning_replay=False,
        caching=CachingMode.AUTOMATIC,
        sampling_params=frozenset(),
        input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
        streaming=True,
        context_window=1_050_000,
        max_output_tokens=128_000,
        default_max_output_tokens=16_000,
    ),
}


@dataclass(frozen=True)
class ModelConstraints:
    """Per-model request rules that the flat :class:`ModelCapabilities` cannot express
    (see the module docstring, "Provider-driven rule")."""

    tools_require_effort_none: bool = False
    """Function tools are accepted on Chat Completions only with ``reasoning_effort:
    "none"``: tools + another explicit effort is refused; tools + no effort sends
    ``"none"`` explicitly."""
    sampling_requires_effort_none: bool = False
    """``temperature`` / ``top_p`` are accepted only when the effective effort is
    ``none``."""
    default_effort: Effort | None = None
    """The effort the API applies when the request sets none (None = no reasoning)."""
    floor_tokenizer: FloorTokenizer = "generic"
    """Tokenizer family for the silent-truncation guard's prompt floor."""


#: Per-(provider, model) request rules. Models not listed have none.
MODEL_CONSTRAINTS: dict[tuple[str, str], ModelConstraints] = {
    # Model pages https://developers.openai.com/api/docs/models/gpt-6-sol and .../gpt-6-luna:
    # "Chat Completions supports function calling only with reasoning_effort set to none",
    # "reasoning.effort supports none, low, medium (default), high, xhigh, and max";
    # GPT-6 guide: "When reasoning effort is not none, remove temperature, top_p, and
    # top_logprobs". The GPT-5.6 family can be declared the same way
    # (https://developers.openai.com/api/docs/guides/upgrading-to-gpt-5p6-sol).
    ("openai", "gpt-6-sol"): ModelConstraints(
        tools_require_effort_none=True, sampling_requires_effort_none=True, default_effort="medium"
    ),
    ("openai", "gpt-6-luna"): ModelConstraints(
        tools_require_effort_none=True, sampling_requires_effort_none=True, default_effort="medium"
    ),
    # No tools at all on Chat Completions (tool_calling=False in the catalogue); sampling
    # params are never accepted (sampling_params empty), effort "none" is rejected.
    ("openai", "gpt-6.2-sol"): ModelConstraints(default_effort="medium"),
    # Qwen3 uses the Qwen2 tokenizer (letter runs and single digits are separate
    # pre-tokenizer pieces): a much tighter floor for the truncation guard.
    ("ollama", "qwen3:8b"): ModelConstraints(floor_tokenizer="qwen"),
}


def capabilities_for(provider: str, model: str) -> ModelCapabilities:
    """Catalogued capabilities of ``model`` on ``provider``; raises :class:`UnknownModelError`."""
    try:
        return CAPABILITY_CATALOG[(provider, model)]
    except KeyError:
        known = ", ".join(f"{p}/{m}" for p, m in sorted(CAPABILITY_CATALOG)) or "none"
        raise UnknownModelError(
            f"no catalogued capabilities for {provider}/{model} (known: {known}). Pass "
            "capabilities= explicitly, e.g. local_model_capabilities(context_window=..., "
            "tools=..., thinking=...) for a local model; capabilities are never guessed."
        ) from None


def local_model_capabilities(
    *,
    context_window: int,
    tools: bool = True,
    thinking: bool = False,
    can_disable_thinking: bool = False,
    vision: bool = False,
    structured_output: bool = True,
    max_output_tokens: int | None = None,
    host: str = "ollama",
) -> ModelCapabilities:
    """Capabilities for a local model behind Ollama or vLLM, from what you know of it.

    ``context_window`` must be the window the server actually runs the model with: Ollama
    defaults to ``num_ctx`` 4096 and **truncates longer prompts silently** (no error);
    raise it server-side (``OLLAMA_CONTEXT_LENGTH`` or a Modelfile ``num_ctx``) and pass
    the same number here. ``thinking`` declares that the model reasons (``effort``
    "medium" = on); add ``can_disable_thinking=True`` only if the model can really turn
    it off (``effort="none"``): some cannot (Ollama: "GPT-OSS ... "none" uses "low"
    because GPT-OSS cannot disable thinking"). On Ollama, ``tool_choice`` and
    ``parallel_tool_calls`` are not honoured, so forced tool choice and parallel-call
    control are not declared; on vLLM they are (with ``--enable-auto-tool-choice``).
    """
    profile = HOST_PROFILES[host]
    sampling = {"temperature", "top_p", "stop", "seed"}
    if profile.top_k:
        sampling.add("top_k")
    # Leave room for the prompt: a budget equal to the window can never be admitted by the
    # truncation guard. Thinking models need a larger default (qwen3:8b spent all of a
    # 1024-token budget on thinking in about 1 run in 4 of the agent demo).
    out = max_output_tokens or max(1, context_window * 3 // 4)
    default_out = min(out, max(1, context_window // 2 if thinking else context_window // 4))
    levels: frozenset[Effort] = frozenset()
    if thinking:
        levels = frozenset({"none", "medium"}) if can_disable_thinking else frozenset({"medium"})
    return ModelCapabilities(
        structured_output=(
            StructuredOutputMode.NATIVE_JSON_SCHEMA
            if structured_output
            else StructuredOutputMode.NONE
        ),
        tool_calling=tools,
        forced_tool_choice=tools and profile.tool_choice,
        parallel_tool_calls=tools,
        parallel_tool_calls_control=tools and profile.parallel_tool_calls_param,
        image_in_tool_results=vision and tools and profile.image_in_tool_messages,
        reasoning=ReasoningControl.EFFORT_LEVELS if thinking else ReasoningControl.NONE,
        effort_levels=levels,
        reasoning_replay=thinking and profile.replay_reasoning_field is not None,
        caching=CachingMode.AUTOMATIC if host == "ollama" else CachingMode.NONE,
        sampling_params=frozenset(sampling),
        input_modalities=frozenset({Modality.TEXT, Modality.IMAGE} if vision else {Modality.TEXT}),
        image_urls=profile.remote_image_urls,
        streaming=True,
        context_window=context_window,
        max_output_tokens=out,
        default_max_output_tokens=default_out,
    )


# ====================================================================== mapping helpers


def map_finish_reason(
    finish_reason: str | None, *, has_tool_calls: bool, refused: bool
) -> StopReason:
    """Chat Completions ``finish_reason`` → canonical stop reason."""
    if refused:
        return StopReason.REFUSAL
    match finish_reason:
        case "stop":
            return StopReason.TOOL_USE if has_tool_calls else StopReason.END_TURN
        case "length":
            return StopReason.MAX_TOKENS
        case "tool_calls" | "function_call":
            return StopReason.TOOL_USE
        case "content_filter":
            return StopReason.CONTENT_FILTER
        case _:
            return StopReason.OTHER


def map_service_tier(value: str | None) -> ServiceTier:
    """OpenAI ``service_tier`` → canonical tier. ``fast`` / ``priority`` are Fast mode
    (priced as ``priority``); not reported → ``standard`` (the adapter never requests a
    tier); anything else (``scale``, ``auto``, a tier added later) → ``"unknown"`` so it is
    never priced as standard."""
    match value:
        case None | "" | "default":
            return "standard"
        case "priority" | "fast":
            return "priority"
        case "flex":
            return "flex"
        case _:
            return "unknown"


def _usage_counts(usage: Any) -> dict[str, int | None]:
    """Raw counts from a ``usage`` object (SDK model or dict) for ``UsageTracker.update``."""
    if usage is None:
        return {}
    u = usage if isinstance(usage, dict) else usage.model_dump(mode="json")
    prompt = u.get("prompt_tokens_details") or {}
    completion = u.get("completion_tokens_details") or {}
    return {
        "input": u.get("prompt_tokens"),
        "cache_read": prompt.get("cached_tokens"),
        "cache_write": prompt.get("cache_write_tokens"),
        "output": u.get("completion_tokens"),
        "reasoning": completion.get("reasoning_tokens"),
    }


_RUN = re.compile(r"(.)\1{3,}", re.DOTALL)
FLOOR_CHARS_PER_TOKEN = 16
"""Chars per token assumed by :func:`prompt_tokens_floor`. Measured on qwen3:8b over 32
prompt types (prose, code, JSON, CJK, Cyrillic, Arabic, Devanagari, emoji, base64, hex,
URLs, HTML, tool schemas and results): the densest text was ``"-="`` repeated, about
15 chars per token, and long English words ~14; everything else was 2-8."""

# Wire fields a chat template does not render as text (ids, part types, image data).
_UNRENDERED = frozenset(
    {"role", "id", "tool_call_id", "type", "image_url", "url", "prompt_cache_breakpoint"}
)
_REASONING_KEYS = frozenset({"reasoning", "reasoning_content", "reasoning_details"})


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() if k not in _UNRENDERED for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


_LETTER_RUN = re.compile(r"[^\W\d_]+")
_DIGIT = re.compile(r"\d")


def _text_floor(text: str, tokenizer: FloorTokenizer) -> int:
    by_chars = len(_RUN.sub(r"\1", text)) // FLOOR_CHARS_PER_TOKEN
    if tokenizer == "qwen":
        pieces = len(_LETTER_RUN.findall(text)) + len(_DIGIT.findall(text))
        return max(by_chars, pieces)
    return by_chars


def prompt_tokens_floor(
    body: Mapping[str, Any],
    *,
    reasoning: ReasoningRendering = "none",
    tokenizer: FloorTokenizer = "generic",
) -> int:
    """A conservative LOWER bound on the prompt tokens of a Chat Completions ``body``.

    Counts the characters of what a chat template renders: message text, tool results,
    tool definitions, and per assistant message either its text or (if it has none) its
    tool calls (templates differ on rendering both). Not counted: ids, part types, image
    data (each image counts 1 token), the response schema (Ollama applies it as a
    grammar), and replayed reasoning except where ``reasoning`` says the template renders
    it: ``"after_last_user"`` = only on assistant messages after the last user message
    (measured for qwen3:8b on Ollama: reasoning on earlier turns adds 0 prompt tokens,
    inside the current tool loop it is rendered), ``"all"``, or ``"none"``. Runs of 4+
    identical characters collapse to one; the total is divided by
    :data:`FLOOR_CHARS_PER_TOKEN` (16), per text; with ``tokenizer="qwen"`` a text counts
    at least one token per letter run and per digit (see :data:`FloorTokenizer`). Each
    text's bound is a true lower bound, so their sum is one too. It can miss truncation;
    it must never exceed the real count.
    """
    texts: list[str] = []
    images = 0
    messages = list(body.get("messages", []))
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    for i, message in enumerate(messages):
        content = message.get("content")
        if isinstance(content, list):
            images += sum(1 for part in content if part.get("type") == "image_url")
        visible = {k: v for k, v in message.items() if k not in _REASONING_KEYS}
        if message.get("role") == "assistant":
            text = _strings(visible.get("content"))
            texts.extend(text if any(text) else _strings(visible.get("tool_calls")))
            if reasoning == "all" or (reasoning == "after_last_user" and i > last_user):
                texts.extend(_strings({k: message[k] for k in _REASONING_KEYS if k in message}))
        else:
            texts.extend(_strings(visible))
    texts.extend(_strings(body.get("tools", [])))
    return sum(_text_floor(t, tokenizer) for t in texts) + images


def _new_tracker() -> UsageTracker:
    return UsageTracker(input_includes_cache=True, output_includes_reasoning=True)


def _schema_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:64]
    return cleaned or "output"


def _tool_raw(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    """The canonical ``raw`` of a parsed tool call (identical in parse and stream)."""
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _extra(obj: Any, name: str) -> Any:
    """A host-specific extra field of an SDK model (``model_extra``) or dict."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    value = getattr(obj, name, None)
    if value is None and obj.model_extra:
        value = obj.model_extra.get(name)
    return value


def _data_uri(image: ImageBlock) -> str:
    if image.url is not None:
        return image.url
    return f"data:{image.media_type};base64,{image.data}"


# ====================================================================== the adapter


@dataclass(frozen=True)
class _Payload:
    body: dict[str, Any]
    timeout: float
    prompt_floor: int | None = None
    """Silent-truncation hosts: :func:`prompt_tokens_floor` of ``body``."""
    tools_offered: bool = False
    """Tools were sent (for the swallowed-tool-call check)."""


@dataclass(frozen=True)
class _Reply:
    """The SDK response plus what ``_parse`` needs to judge it."""

    completion: Any
    payload: _Payload


class OpenAICompatAdapter(LLMAdapter[_Payload, _Reply]):
    """Chat Completions adapter for OpenAI, OpenRouter, Ollama, vLLM (and custom hosts).

    ``client`` is an ``openai.AsyncOpenAI`` built with ``max_retries=0`` (retries belong
    to ``kit/llm/retry.py``; a client with retries enabled is refused). ``provider`` is
    the raw-compatibility domain (one per host family: never ``"openai"`` for Ollama).
    ``profile`` defaults to ``HOST_PROFILES[provider]``; a custom host must pass one.
    ``capabilities`` default to the catalogue entry for (provider, model).
    """

    default_provider = "openai"

    def __init__(
        self,
        *,
        client: openai.AsyncOpenAI,
        model: str,
        provider: str | None = None,
        capabilities: ModelCapabilities | None = None,
        profile: HostProfile | None = None,
        usage_hooks: Sequence[UsageHook] = (),
        default_timeout_s: float = DEFAULT_TIMEOUT_S,
        constraints: ModelConstraints | None = None,
    ) -> None:
        provider = provider or self.default_provider
        if profile is None:
            if provider not in HOST_PROFILES:
                raise ValueError(
                    f"no built-in host profile for provider {provider!r}; pass profile= "
                    f"(built-in: {sorted(HOST_PROFILES)})"
                )
            profile = HOST_PROFILES[provider]
        if client.max_retries != 0:
            raise ValueError(
                "build the openai client with max_retries=0: retries belong to kit/llm/retry.py"
            )
        super().__init__(
            model=model,
            capabilities=capabilities or capabilities_for(provider, model),
            provider=provider,
            usage_hooks=usage_hooks,
        )
        self._client = client
        self.profile = profile
        self.default_timeout_s = default_timeout_s
        self.constraints = constraints or MODEL_CONSTRAINTS.get(
            (provider, model), ModelConstraints()
        )
        # _check_request compiles once for the truncation guard; _compile reuses it.
        self._precompiled: tuple[Request, _Payload] | None = None

    # ------------------------------------------------------------------ constructors

    @classmethod
    def _build(
        cls,
        provider: str,
        model: str,
        *,
        base_url: str | None,
        api_key: str | None,
        http_client: httpx2.AsyncClient | None,
        **kw: Any,
    ) -> OpenAICompatAdapter:
        client = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, http_client=http_client, max_retries=0
        )
        return cls(client=client, model=model, provider=provider, **kw)

    @classmethod
    def for_openai(
        cls,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
        **kw: Any,
    ) -> OpenAICompatAdapter:
        """OpenAI (``OPENAI_API_KEY`` unless ``api_key`` is given)."""
        return cls._build(
            "openai",
            model,
            base_url=base_url,
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            http_client=http_client,
            **kw,
        )

    @classmethod
    def for_ollama(
        cls,
        model: str = "qwen3:8b",
        *,
        base_url: str = "http://127.0.0.1:11434/v1",
        http_client: httpx2.AsyncClient | None = None,
        **kw: Any,
    ) -> OpenAICompatAdapter:
        """A local Ollama server (no API key; the SDK needs a non-empty placeholder).

        The catalogued ``qwen3:8b`` window is the server default ``num_ctx`` of 4096, and
        Ollama truncates longer prompts **silently**: if the server runs with a larger
        ``OLLAMA_CONTEXT_LENGTH``, pass matching ``capabilities=`` (see the module doc).

        **Warning:** the adapter's truncation guard catches generation overflow exactly,
        but a conversation (e.g. a tool loop) that outgrows the window is caught only when
        Ollama's trimmed prompt happens to land in the top 6% of the window; otherwise
        Ollama silently drops the oldest messages (including the task) and the answer is
        returned with no error. In a live sweep 20 of 42 overflowing tool loops passed
        undetected (14-49% of the prompt lost). The guard reduces the risk, it does not
        remove it: run the server with a context large enough for the whole conversation
        and declare it to match.
        """
        return cls._build(
            "ollama", model, base_url=base_url, api_key="ollama", http_client=http_client, **kw
        )

    @classmethod
    def for_openrouter(
        cls,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
        http_client: httpx2.AsyncClient | None = None,
        **kw: Any,
    ) -> OpenAICompatAdapter:
        """OpenRouter (``OPENROUTER_API_KEY``). Pass ``capabilities=`` for the routed model."""
        return cls._build(
            "openrouter",
            model,
            base_url=base_url,
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY"),
            http_client=http_client,
            **kw,
        )

    @classmethod
    def for_vllm(
        cls,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        http_client: httpx2.AsyncClient | None = None,
        **kw: Any,
    ) -> OpenAICompatAdapter:
        """A vLLM OpenAI-compatible server. Pass ``capabilities=`` (e.g.
        ``local_model_capabilities(..., host="vllm")``)."""
        return cls._build(
            "vllm", model, base_url=base_url, api_key=api_key, http_client=http_client, **kw
        )

    # ------------------------------------------------------------------ checks

    def _check_request(self, request: Request) -> None:
        """Host / model combination rules (the generic capability check already ran)."""
        p = self.profile
        choice = request.tool_choice
        if request.tools and choice is not None and not p.tool_choice:
            if choice.mode in ("required", "tool"):
                raise UnsupportedCapability(
                    f"{p.name} ignores tool_choice, so {choice.mode!r} cannot be enforced",
                    capability="forced_tool_choice",
                )
            if choice.mode == "none" and _has_tool_history(request):
                # Omitting the tools is the emulation; with tool calls in the history the
                # model then imitates a call as plain text (verified live on Ollama).
                raise UnsupportedCapability(
                    f"{p.name} ignores tool_choice; 'none' can only be emulated (by omitting "
                    "the tools) while the history holds no tool calls",
                    capability="tool_choice.none+tool_history",
                )
        if (
            request.tools
            and request.parallel_tool_calls is False
            and self.capabilities.parallel_tool_calls
            and not p.parallel_tool_calls_param
        ):
            raise UnsupportedCapability(
                f"{p.name} ignores parallel_tool_calls", capability="parallel_tool_calls_control"
            )
        rules = self.constraints
        if (
            rules.tools_require_effort_none
            and request.tools
            and request.effort not in (None, "none")
        ):
            raise UnsupportedCapability(
                f"{self.model} accepts tools on Chat Completions only with reasoning effort "
                f"'none' (got {request.effort!r}); reasoning with tools needs the Responses API",
                capability="effort+tools",
            )
        sampling = [n for n in ("temperature", "top_p") if getattr(request, n) is not None]
        effective = self._effective_effort(request)
        if rules.sampling_requires_effort_none and sampling and effective != "none":
            raise UnsupportedCapability(
                f"{self.model} accepts {', '.join(sampling)} only with reasoning effort 'none' "
                f"(effective effort: {effective!r})",
                capability="effort+sampling_params",
            )
        hints = request.cache_hints
        if hints is not None and hints.required and any(b.ttl == "long" for b in hints.breakpoints):
            raise UnsupportedCapability(
                "Chat Completions usage cannot tell 12-hour cache writes from 30-minute ones, "
                "so a required long TTL cannot be honoured and priced",
                capability="caching.ttl",
            )
        schema = request.output_schema
        # Strict structured output needs an object root. The base class wraps non-object
        # roots for models declaring structured_output_object_root; a root $ref is inlined
        # in _response_format. Anything still needing a wrap here means the capability is
        # missing: refuse rather than wrap behind the base class's back.
        if schema is not None and p.strict_schema and wrap_output_schema(schema.json_schema)[1]:
            raise UnsupportedCapability(
                f"{p.name} structured output needs an object-rooted schema; declare "
                "structured_output_object_root=True so the base class wraps "
                f"{schema.name!r}",
                capability="structured_output.object_root",
            )
        if p.silent_truncation:
            payload = self._build_payload(request)
            self._precompiled = (request, payload)
            floor = payload.prompt_floor or 0
            budget = request.max_output_tokens or 0
            window = self.capabilities.context_window
            if floor + budget > window:
                raise ContextLengthError(
                    f"the prompt is at least {floor} tokens (a conservative lower bound) and "
                    f"{budget} output tokens are reserved, more than the declared context "
                    f"window of {window}; {p.name} would truncate the prompt silently. Raise "
                    "the server's context (and declare it) or shorten the request.",
                )

    # ------------------------------------------------------------------ compile

    def _compile(self, request: Request) -> _Payload:
        cached, self._precompiled = self._precompiled, None
        if cached is not None and cached[0] is request:
            return cached[1]  # compiled by _check_request moments ago (same object)
        return self._build_payload(request)

    def _build_payload(self, request: Request) -> _Payload:
        p = self.profile
        breakpoints = self._breakpoints(request)
        messages: list[dict[str, Any]] = []
        if request.system:
            messages.append(
                {
                    "role": p.system_role,
                    "content": self._text_content(request.system, breakpoints.get("system")),
                }
            )
        for i, msg in enumerate(request.messages):
            marker = breakpoints.get(i)
            if msg.role is Role.USER:
                messages.append({"role": "user", "content": self._user_content(msg, marker)})
            elif msg.role is Role.ASSISTANT:
                messages.append(self._assistant(msg, marker))
            else:
                results = msg.tool_results
                for j, result in enumerate(results):
                    messages.append(
                        self._tool_message(result, marker if j == len(results) - 1 else None)
                    )

        body: dict[str, Any] = {"model": self.model, "messages": messages}
        choice = request.tool_choice
        send_tools = bool(request.tools) and not (
            choice is not None and choice.mode == "none" and not p.tool_choice
        )
        if send_tools:
            body["tools"] = [self._tool(t) for t in request.tools]
            if choice is not None and p.tool_choice:
                body["tool_choice"] = (
                    {"type": "function", "function": {"name": choice.name}}
                    if choice.mode == "tool"
                    else choice.mode
                )
            if request.parallel_tool_calls is not None and p.parallel_tool_calls_param:
                body["parallel_tool_calls"] = request.parallel_tool_calls
        self._compile_effort(request, body)
        if request.output_schema is not None:
            body["response_format"] = self._response_format(request)
        hints = request.cache_hints
        if hints is not None and hints.key and p.prompt_cache_key:
            body["prompt_cache_key"] = hints.key
        if request.max_output_tokens is not None:
            body[p.max_tokens_param] = request.max_output_tokens
        for name in ("temperature", "top_p", "seed", "top_k"):
            value = getattr(request, name)
            if value is not None:
                body[name] = value
        if request.stop:
            body["stop"] = list(request.stop)
        timeout = request.timeout_s or self.default_timeout_s
        floor = (
            prompt_tokens_floor(
                body, reasoning=p.rendered_reasoning, tokenizer=self.constraints.floor_tokenizer
            )
            if p.silent_truncation
            else None
        )
        return _Payload(
            body=body,
            timeout=timeout,
            prompt_floor=floor,
            tools_offered="tools" in body,
        )

    def _breakpoints(self, request: Request) -> dict[Any, dict[str, Any]]:
        """Content parts that get an OpenAI ``prompt_cache_breakpoint``: ``"system"`` or a
        message index → the marker. Tools have no breakpoint field (see module doc)."""
        hints = request.cache_hints
        if hints is None or not self.profile.cache_breakpoints:
            return {}
        out: dict[Any, dict[str, Any]] = {}
        n = len(request.messages)
        for bp in hints.breakpoints:
            bp_: CacheBreakpoint = bp
            if bp_.after == "message" and bp_.message_index is not None:
                out[bp_.message_index % n] = {"mode": "explicit"}
            elif bp_.after == "system" and request.system:
                out["system"] = {"mode": "explicit"}
        return out

    @staticmethod
    def _text_content(text: str, marker: dict[str, Any] | None) -> Any:
        if marker is None:
            return text
        return [{"type": "text", "text": text, "prompt_cache_breakpoint": marker}]

    def _user_content(self, msg: Message, marker: dict[str, Any] | None) -> Any:
        blocks = msg.content
        if marker is None and len(blocks) == 1 and isinstance(blocks[0], TextBlock):
            return blocks[0].text
        parts: list[dict[str, Any]] = []
        for block in blocks:
            if isinstance(block, TextBlock):
                parts.append({"type": "text", "text": block.text})
            elif isinstance(block, ImageBlock):
                parts.append({"type": "image_url", "image_url": {"url": _data_uri(block)}})
        if marker is not None and parts:
            parts[-1]["prompt_cache_breakpoint"] = marker
        return parts

    def _assistant(self, msg: Message, marker: dict[str, Any] | None) -> dict[str, Any]:
        p = self.profile
        texts: list[str] = []
        refusals: list[str] = []
        reasoning: list[str] = []
        details: list[Any] = []
        calls: list[dict[str, Any]] = []
        for block in msg.content:
            own = block.provider == self.provider and isinstance(block.raw, dict)
            if isinstance(block, TextBlock):
                if own and "refusal" in block.raw:
                    refusals.append(str(block.raw["refusal"]))
                elif own and isinstance(block.raw.get("content"), str):
                    texts.append(block.raw["content"])
                else:
                    texts.append(block.text)
            elif isinstance(block, ReasoningBlock):
                # Only own-provider reasoning reaches here (the base class drops the rest).
                raw = block.raw if isinstance(block.raw, dict) else {}
                if p.replay_reasoning_details and isinstance(raw.get("reasoning_details"), list):
                    details.extend(raw["reasoning_details"])
                if p.replay_reasoning_field:
                    text = next(
                        (raw[f] for f in p.reasoning_fields if isinstance(raw.get(f), str)),
                        block.text,
                    )
                    if text:
                        reasoning.append(text)
            elif isinstance(block, ToolCallBlock):
                calls.append(self._call(block, own))
        out: dict[str, Any] = {"role": "assistant"}
        text = "".join(texts)
        if marker is not None and text:
            out["content"] = [{"type": "text", "text": text, "prompt_cache_breakpoint": marker}]
        elif text or not calls:
            out["content"] = text  # an assistant message needs content unless it has calls
        else:
            out["content"] = None
        if refusals:
            out["refusal"] = "".join(refusals)
        if calls:
            out["tool_calls"] = calls
        if details:
            # The full array, unmodified, is the documented replay form; the plain text
            # would duplicate it.
            out["reasoning_details"] = details
        elif reasoning and p.replay_reasoning_field:
            out[p.replay_reasoning_field] = "".join(reasoning)
        return out

    @staticmethod
    def _call(block: ToolCallBlock, own: bool) -> dict[str, Any]:
        arguments = json.dumps(block.arguments, ensure_ascii=False)
        if own and block.invalid_arguments is None:
            fn = block.raw.get("function") if isinstance(block.raw, dict) else None
            text = fn.get("arguments") if isinstance(fn, dict) else None
            # Replay the provider's exact argument string when it means the same object.
            if isinstance(text, str) and parse_tool_arguments(text) == (block.arguments, None):
                arguments = text
        return {
            "id": block.id,
            "type": "function",
            "function": {"name": block.name, "arguments": arguments},
        }

    def _tool_message(self, result: ToolResultBlock, marker: dict[str, Any] | None) -> Any:
        prefix = TOOL_ERROR_PREFIX if result.is_error else ""
        images = [c for c in result.content if isinstance(c, ImageBlock)]
        if not images:
            text = prefix + result.text
            if marker is not None:
                return {
                    "role": "tool",
                    "tool_call_id": result.tool_call_id,
                    "content": [{"type": "text", "text": text, "prompt_cache_breakpoint": marker}],
                }
            return {"role": "tool", "tool_call_id": result.tool_call_id, "content": text}
        if not self.profile.image_in_tool_messages:  # _check_request refuses this earlier
            raise UnsupportedCapability(
                "tool messages carry text only", capability="image_in_tool_results"
            )
        parts: list[dict[str, Any]] = []
        if prefix:
            parts.append({"type": "text", "text": prefix.strip()})
        for c in result.content:
            if isinstance(c, TextBlock):
                parts.append({"type": "text", "text": c.text})
            else:
                parts.append({"type": "image_url", "image_url": {"url": _data_uri(c)}})
        return {"role": "tool", "tool_call_id": result.tool_call_id, "content": parts}

    @staticmethod
    def _tool(tool: Any) -> dict[str, Any]:
        fn: dict[str, Any] = {"name": tool.name, "parameters": tool.parameters}
        if tool.description:
            fn["description"] = tool.description
        return {"type": "function", "function": fn}

    def _effective_effort(self, request: Request) -> Effort | None:
        """The effort the provider will apply (see "Provider-driven rule")."""
        if request.effort is not None:
            return request.effort
        if self.constraints.tools_require_effort_none and request.tools:
            return "none"
        return self.constraints.default_effort

    def _compile_effort(self, request: Request, body: dict[str, Any]) -> None:
        effort = request.effort
        if effort is None and self.constraints.tools_require_effort_none and request.tools:
            effort = "none"  # the only effort the provider accepts with tools; see module doc
        if effort is None:
            return
        style = self.profile.effort_style
        if style == "reasoning_effort":
            body["reasoning_effort"] = effort
        elif style == "reasoning_object":
            body["reasoning"] = {"effort": effort}
        else:
            raise UnsupportedCapability(
                f"{self.profile.name} has no reasoning control", capability="effort"
            )

    def _response_format(self, request: Request) -> dict[str, Any]:
        schema = request.output_schema
        assert schema is not None
        spec: dict[str, Any] = {"name": _schema_name(schema.name)}
        root = schema.json_schema
        if self.profile.strict_schema:
            # The base class already wrapped non-object roots; this inlines a root $ref
            # (recursive models) so the root is an object ("the root level object of a
            # schema must be an object", OpenAI structured-outputs guide).
            inlined, would_wrap = wrap_output_schema(root)
            if not would_wrap:  # never wrap here: only the base class wraps (and unwraps)
                root = inlined
        if self.profile.strict_schema and schema.strict:
            try:
                spec["schema"] = strict_json_schema(root)
                spec["strict"] = True
            except StrictSchemaError:
                spec["schema"] = root
                spec["strict"] = False
        else:
            spec["schema"] = root
        return {"type": "json_schema", "json_schema": spec}

    # ------------------------------------------------------------------ send / parse

    async def _send(self, payload: _Payload) -> _Reply:
        body = dict(payload.body)
        completion = await self._client.chat.completions.create(
            model=body.pop("model"),
            messages=body.pop("messages"),
            extra_body=body or None,
            timeout=payload.timeout,
        )
        return _Reply(completion=completion, payload=payload)

    def _usage_of(self, raw: _Reply) -> Usage | None:
        usage = getattr(raw.completion, "usage", None)
        if usage is None:
            return None
        tracker = _new_tracker()
        return tracker.update(**_usage_counts(usage))

    def _service_tier_of(self, raw: _Reply) -> ServiceTier | None:
        return map_service_tier(getattr(raw.completion, "service_tier", None))

    def _check_truncation(
        self, prompt_tokens: int | None, completion_tokens: int | None, payload: _Payload
    ) -> None:
        """Silent-truncation hosts: three post-call rules (module docstring)."""
        floor = payload.prompt_floor
        if floor is None or prompt_tokens is None:
            return
        name, window = self.profile.name, self.capabilities.context_window
        if prompt_tokens < floor:
            raise ContextLengthError(
                f"{name} reported {prompt_tokens} prompt tokens for a request of at least "
                f"{floor}: the prompt was truncated silently (it does not fit the server's "
                "context), so the answer is unusable. Raise the server's context and declare "
                "it.",
            )
        if completion_tokens is not None and prompt_tokens + completion_tokens > window:
            raise ContextLengthError(
                f"{name} reported {prompt_tokens} prompt + {completion_tokens} completion "
                f"tokens, more than the declared context window of {window}: the generation "
                "overflowed the window (the host shifts context silently), so the answer is "
                "unusable.",
            )
        fraction = self.profile.drop_signature_fraction
        if fraction is not None and prompt_tokens >= fraction * window:
            raise ContextLengthError(
                f"{name} reported {prompt_tokens} prompt tokens, at or above "
                f"{fraction:.0%} of the declared context window of {window}: that is where the "
                "host lands after silently dropping old messages, so the answer is treated as "
                "unusable (conservative: a prompt that genuinely fills the last few percent "
                "of the window is rejected too).",
            )

    def _check_swallowed_tool_call(
        self, payload: _Payload, finish: str | None, empty: bool, output_tokens: int | None
    ) -> None:
        """Hosts that parse tool calls server-side drop a malformed call silently: tools
        offered, ``stop``, no text, no calls, but tokens generated → unusable, retryable."""
        if (
            self.profile.server_side_tool_parsing
            and payload.tools_offered
            and finish == "stop"
            and empty
            and (output_tokens or 0) > 0
        ):
            raise UnusableAnswerError(
                f"{self.profile.name} returned an empty answer with finish_reason 'stop' after "
                f"generating {output_tokens} tokens while tools were offered: the model most "
                "likely emitted a malformed tool call that the host's parser dropped",
                retryable=True,
            )

    def _parse(self, raw: _Reply) -> Response:
        payload = raw.payload
        completion = raw.completion
        error = _extra(completion, "error")
        if not completion.choices:
            if error is not None:
                raise self._error_from_body(error)
            raise AdapterError("chat completion without choices")
        choice = completion.choices[0]
        choice_error = _extra(choice, "error")
        if choice.finish_reason == "error" or choice_error is not None:
            raise self._error_from_body(choice_error or error)
        msg = choice.message
        blocks: list[Any] = []
        reasoning_block = self._reasoning_block(msg)
        if reasoning_block is not None:
            blocks.append(reasoning_block)
        if msg.content:
            blocks.append(
                TextBlock(text=msg.content, provider=self.provider, raw={"content": msg.content})
            )
        refusal = msg.refusal
        if refusal:
            blocks.append(TextBlock(text=refusal, provider=self.provider, raw={"refusal": refusal}))
        for i, tc in enumerate(msg.tool_calls or []):
            if getattr(tc, "type", "function") != "function":
                raise AdapterError(f"unsupported tool call type {tc.type!r}")
            call_id = tc.id or f"call_{completion.id}_{i}"
            text = tc.function.arguments or ""
            args, invalid = parse_tool_arguments(text)
            blocks.append(
                ToolCallBlock(
                    id=call_id,
                    name=tc.function.name,
                    arguments=args,
                    invalid_arguments=invalid,
                    arguments_text=text,
                    provider=self.provider,
                    raw=_tool_raw(call_id, tc.function.name, text),
                )
            )
        tracker = _new_tracker()
        counts = _usage_counts(completion.usage)
        tracker.update(**counts)
        self._check_truncation(counts.get("input"), counts.get("output"), payload)
        self._check_swallowed_tool_call(
            payload,
            choice.finish_reason,
            not msg.content and not refusal and not msg.tool_calls,
            counts.get("output"),
        )
        return Response(
            message=Message(role=Role.ASSISTANT, content=blocks),
            stop_reason=map_finish_reason(
                choice.finish_reason,
                has_tool_calls=bool(msg.tool_calls),
                refused=bool(refusal),
            ),
            raw_stop_reason=choice.finish_reason,
            usage=tracker.usage(),
            model=completion.model or self.model,
            service_tier=map_service_tier(completion.service_tier),
            request_id=getattr(completion, "_request_id", None),
        )

    def _reasoning_block(self, msg: Any) -> ReasoningBlock | None:
        p = self.profile
        text = ""
        raw: dict[str, Any] = {}
        for f in p.reasoning_fields:
            value = _extra(msg, f)
            if isinstance(value, str) and value:
                text, raw = value, {f: value}
                break
        if p.reasoning_details:
            details = _extra(msg, "reasoning_details")
            if isinstance(details, list) and details:
                raw["reasoning_details"] = details
        if not raw:
            return None
        return ReasoningBlock(text=text, provider=self.provider, raw=raw)

    # ------------------------------------------------------------------ stream

    async def _stream_events(self, payload: _Payload) -> AsyncIterator[StreamEvent]:
        body = dict(payload.body)
        if self.profile.include_usage:
            body["stream_options"] = {"include_usage": True}
        stream = await self._client.chat.completions.create(
            model=body.pop("model"),
            messages=body.pop("messages"),
            stream=True,
            extra_body=body or None,
            timeout=payload.timeout,
        )
        try:
            state = _StreamState(self)
            headers = getattr(getattr(stream, "response", None), "headers", None)
            state.header_request_id = headers.get("x-request-id") if headers else None
            async for chunk in stream:
                for event in state.on_chunk(chunk):
                    yield event
                if chunk.usage is not None:
                    self._check_truncation(
                        chunk.usage.prompt_tokens, chunk.usage.completion_tokens, payload
                    )
                    if state.stopped:
                        self._check_swallowed_tool_call(
                            payload,
                            state.finish_reason,
                            not state.text and not state.refusal and not state.tools,
                            chunk.usage.completion_tokens,
                        )
        finally:
            # Always release the response: on early exit (aclose), errors and
            # cancellation the host must stop generating and the connection go back
            # to the pool (otherwise Ollama finishes the abandoned generation first).
            await stream.close()

    # ------------------------------------------------------------------ errors

    def _flags(self, *names: Any) -> ErrorFlags:
        flags: ErrorFlags = {}
        for name in names:
            if not isinstance(name, str | int):
                continue
            # A host's own meaning of a type string replaces the generic one.
            flags.update(flags_for_error_type(str(name), extra=self.profile.extra_error_flags))
        return flags

    def _refusal(self, names: list[Any], message: str, **kw: Any) -> LLMError | None:
        refusals = self.profile.refusal_error_types
        if any(isinstance(n, str) and n.strip().lower() in refusals for n in names):
            return RefusalError(f"refused by the provider: {message}", **kw)
        return None

    def _error_from_body(self, body: Any, message: str = "") -> LLMError:
        """An error object delivered with HTTP 200 (in a stream, or OpenRouter's
        ``choices``-less / ``finish_reason: "error"`` bodies). Classified by its type /
        code strings; a numeric ``code`` (OpenRouter, vLLM: the HTTP status the error
        stands for) is used as the status."""
        err = body if isinstance(body, dict) else {}
        message = message or str(err.get("message") or "error in a 200 response")
        code = err.get("code")
        status = code if isinstance(code, int) and 400 <= code <= 599 else 200
        refused = self._refusal(_error_names(err), message, status_code=status, body=body)
        if refused is not None:
            return refused
        flags = self._flags(*_error_names(err))
        if not flags.get("context_length") and _looks_like_context_length(message):
            flags["context_length"] = True
        return error_from_status(status, message, body=body, **flags)

    def _map_error(self, exc: Exception) -> LLMError | None:
        if isinstance(exc, openai.APITimeoutError):
            return LLMTimeoutError(f"request timed out: {exc}")
        if isinstance(exc, openai.APIConnectionError):
            return LLMConnectionError(f"connection failed: {exc}")
        if isinstance(exc, openai.APIStatusError):
            body = exc.body if isinstance(exc.body, dict) else {}
            refused = self._refusal(
                _error_names(body),
                exc.message,
                status_code=exc.status_code,
                request_id=exc.request_id,
                body=exc.body,
            )
            if refused is not None:
                return refused
            flags = self._flags(*_error_names(body))
            if not flags.get("context_length") and _looks_like_context_length(exc.message):
                flags["context_length"] = True
            return error_from_status(
                exc.status_code,
                exc.message,
                headers=dict(exc.response.headers),
                request_id=exc.request_id,
                body=exc.body,
                **flags,
            )
        if isinstance(exc, openai.APIError):
            # An error payload inside an HTTP-200 stream (`data: {"error": {...}}`).
            return self._error_from_body(exc.body, exc.message)
        if isinstance(exc, openai.OpenAIError):
            return ProviderError(f"{type(exc).__name__}: {exc}")
        return None  # raw httpx2 transport errors are classified by the base class


def _has_tool_history(request: Request) -> bool:
    return any(
        isinstance(b, ToolCallBlock | ToolResultBlock) for m in request.messages for b in m.content
    )


def _error_names(body: Mapping[str, Any]) -> list[Any]:
    """Classification strings of an error body: OpenAI ``type`` / ``code``, OpenRouter
    ``metadata.error_type``."""
    metadata = body.get("metadata")
    names = [body.get("type"), body.get("code")]
    if isinstance(metadata, dict):
        names.append(metadata.get("error_type"))
    return names


_CONTEXT_PATTERNS = re.compile(
    r"maximum context length|context length exceeded|context_length_exceeded|"
    r"context window|prompt is too long|too many tokens",
    re.IGNORECASE,
)


def _looks_like_context_length(message: str) -> bool:
    return bool(_CONTEXT_PATTERNS.search(message or ""))


# ====================================================================== stream state


@dataclass
class _ToolState:
    index: int
    id: str | None = None
    name: str | None = None
    parts: list[str] = field(default_factory=list)
    started: bool = False


class _StreamState:
    """Chunks → canonical events. Tool calls are assembled by their ``index``; a host
    may send a call whole in one chunk, omit ids, or repeat them."""

    def __init__(self, adapter: OpenAICompatAdapter) -> None:
        self.adapter = adapter
        self.provider = adapter.provider
        self.profile = adapter.profile
        self.tracker = _new_tracker()
        self.started = False
        self.header_request_id: str | None = None
        self.completion_id = ""
        self.finish_reason: str | None = None
        self.stopped = False
        self.service_tier: str | None = None
        self.usage_seen = False
        self.reasoning: list[str] = []
        self.reasoning_field: str | None = None
        self.details: list[Any] = []
        self.text: list[str] = []
        self.refusal: list[str] = []
        self.tools: dict[int, _ToolState] = {}

    def on_chunk(self, chunk: Any) -> list[StreamEvent]:
        out: list[StreamEvent] = []
        if not self.started:
            self.started = True
            self.completion_id = chunk.id or ""
            out.append(
                MessageStart(
                    provider=self.provider,
                    model=chunk.model or None,
                    request_id=self.header_request_id,
                    service_tier=(
                        map_service_tier(chunk.service_tier) if chunk.service_tier else None
                    ),
                )
            )
        if chunk.service_tier:
            self.service_tier = chunk.service_tier
        for choice in chunk.choices or []:
            # After the stop marker only usage counts (OpenRouter repeats finish_reason on
            # its usage chunk).
            if choice.index != 0 or self.stopped:
                continue
            out.extend(self._delta(choice.delta))
            if choice.finish_reason:
                self.finish_reason = choice.finish_reason
                out.extend(self._stop())
        if chunk.usage is not None:
            self.usage_seen = True
            self.tracker.update(**_usage_counts(chunk.usage))
            out.append(UsageUpdate(usage=self.tracker.usage()))
        return out

    def _delta(self, delta: Any) -> list[StreamEvent]:
        out: list[StreamEvent] = []
        if delta is None:
            return out
        for f in self.profile.reasoning_fields:
            value = _extra(delta, f)
            if isinstance(value, str) and value:
                if self.reasoning_field is None:
                    self.reasoning_field = f
                if f == self.reasoning_field:
                    self.reasoning.append(value)
                    out.append(ReasoningDelta(index=_REASONING, text=value))
                break
        if self.profile.reasoning_details:
            details = _extra(delta, "reasoning_details")
            if isinstance(details, list) and details:
                if not self.reasoning and not self.details:
                    out.append(BlockStart(index=_REASONING, kind="reasoning"))
                self.details.extend(details)
        if delta.content:
            self.text.append(delta.content)
            out.append(TextDelta(index=_TEXT, text=delta.content))
        if delta.refusal:
            self.refusal.append(delta.refusal)
            out.append(TextDelta(index=_REFUSAL, text=delta.refusal))
        for tc in delta.tool_calls or []:
            out.extend(self._tool_delta(tc))
        return out

    def _tool_delta(self, tc: Any) -> list[StreamEvent]:
        """Assemble tool calls by ``index``. A call starts (``BlockStart``) once its name
        and id are known; without an id it waits until the stop marker, so a real id that
        arrives after the name is used and a synthesised one only when none ever came. A
        fragment without ``index`` continues the single call in progress, unless it opens a
        new call (it carries a name, or a different id: a name only comes with a call's
        first delta); with several calls in progress it is ambiguous (``AdapterError``).
        Name fragments of one ``index`` are concatenated, as the SDK's own accumulator
        does."""
        fn = tc.function
        name = fn.name if fn is not None and fn.name else None
        if tc.index is not None:
            idx = tc.index
        elif not self.tools:
            idx = 0
        elif len(self.tools) == 1:
            only = next(iter(self.tools.values()))
            if (tc.id and only.id and tc.id != only.id) or (name and only.name):
                idx = only.index + 1  # a new call opens: still unambiguous
            else:
                idx = only.index
        else:
            raise AdapterError(
                f"tool-call delta without index while {len(self.tools)} calls are in progress"
            )
        state = self.tools.get(idx)
        if state is None:
            state = self.tools[idx] = _ToolState(index=idx)
        if tc.id and state.id is None:
            state.id = tc.id
        if name and not state.started:
            state.name = (state.name or "") + name  # names may arrive in fragments
        fragment = fn.arguments if fn is not None and fn.arguments else ""
        if fragment:
            state.parts.append(fragment)
        if not state.started and state.name and state.id:
            return self._start_tool(state)
        if state.started and fragment:
            return [ToolCallArgsDelta(index=_TOOLS + idx, delta=fragment)]
        return []

    def _start_tool(self, state: _ToolState) -> list[StreamEvent]:
        state.started = True
        if state.id is None:
            state.id = f"call_{self.completion_id}_{state.index}"
        assert state.name is not None
        out: list[StreamEvent] = [
            BlockStart(
                index=_TOOLS + state.index,
                kind="tool_call",
                tool_call_id=state.id,
                tool_name=state.name,
                provider=self.provider,
            )
        ]
        out.extend(ToolCallArgsDelta(index=_TOOLS + state.index, delta=p) for p in state.parts)
        return out

    def _stop(self) -> list[StreamEvent]:
        """Close every block and emit the stop marker (on the ``finish_reason`` chunk)."""
        self.stopped = True
        out: list[StreamEvent] = []
        if self.reasoning or self.details:
            raw: dict[str, Any] = {}
            if self.reasoning and self.reasoning_field:
                raw[self.reasoning_field] = "".join(self.reasoning)
            if self.details:
                raw["reasoning_details"] = _merge_details(self.details)
            out.append(BlockEnd(index=_REASONING, provider=self.provider, raw=raw))
        if self.text:
            raw_text = {"content": "".join(self.text)}
            out.append(BlockEnd(index=_TEXT, provider=self.provider, raw=raw_text))
        if self.refusal:
            text = "".join(self.refusal)
            out.append(BlockEnd(index=_REFUSAL, provider=self.provider, raw={"refusal": text}))
        for idx in sorted(self.tools):
            state = self.tools[idx]
            if state.name is None:
                raise AdapterError(f"streamed tool call {idx} never received a name")
            if not state.started:  # no id ever arrived: synthesise it now
                out.extend(self._start_tool(state))
            assert state.id is not None
            assert state.name is not None
            out.append(
                BlockEnd(
                    index=_TOOLS + idx,
                    provider=self.provider,
                    raw=_tool_raw(state.id, state.name, "".join(state.parts)),
                )
            )
        out.append(
            MessageStop(
                stop_reason=map_finish_reason(
                    self.finish_reason,
                    has_tool_calls=bool(self.tools),
                    refused=bool(self.refusal),
                ),
                raw_stop_reason=self.finish_reason,
                service_tier=map_service_tier(self.service_tier) if self.service_tier else None,
                # With include_usage the usage chunk follows the finish_reason chunk; a
                # stream cut before it is recorded as partial by the base class.
                usage_follows=self.profile.include_usage,
            )
        )
        return out


def _merge_details(details: list[Any]) -> list[Any]:
    """Streamed ``reasoning_details`` fragments merged per ``index`` (text concatenated),
    matching the non-streamed array. Fragments without an index are kept as they are."""
    merged: dict[Any, dict[str, Any]] = {}
    order: list[Any] = []
    loose: list[Any] = []
    for item in details:
        if not isinstance(item, dict) or "index" not in item:
            loose.append(item)
            continue
        key = item["index"]
        if key not in merged:
            merged[key] = dict(item)
            order.append(key)
            continue
        target = merged[key]
        for k, v in item.items():
            if k in ("text", "summary", "data", "signature") and isinstance(v, str):
                target[k] = (target.get(k) or "") + v
            elif v is not None:
                target.setdefault(k, v)
    return [merged[k] for k in order] + loose
