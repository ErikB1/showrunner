"""Anthropic adapter: Claude models through the official ``anthropic`` SDK (Messages API).

Native SDK adapter (``anthropic.AsyncAnthropic``; SDK 2.x, which sends
``anthropic-version: 2026-10-21``). It fills in the hooks of
:class:`~kit.llm.adapters.base.LLMAdapter`; everything provider-independent (capability
check, ``prepare()``, structured-output validation and repair, usage hooks, timeouts,
stream accumulation) lives in the base class.

Sources (checked 2026-11-25; the API moves monthly, re-check when changing this file):

* Models: https://platform.claude.com/docs/en/models/haiku-5-5/overview and
  .../models/sonnet-5-5/overview (ids, 1M context, 128K output, default effort, "omit
  temperature/top_p/top_k", minimum cacheable prompt 512 tokens).
* Thinking: https://platform.claude.com/docs/en/build-with-claude/thinking (per-model
  ``thinking`` table, display defaults, forced tool use, preserved thinking, redacted
  thinking, streaming of ``thinking_delta`` / ``signature_delta``).
* Effort: https://platform.claude.com/docs/en/build-with-claude/effort
  (``output_config.effort`` levels per model).
* Structured outputs: https://platform.claude.com/docs/en/build-with-claude/structured-outputs
  (``output_config.format``; ``additionalProperties: false`` required; unsupported
  keywords).
* Prompt caching: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
  (``cache_control``; at most 4 breakpoints; ``ttl: "1h"``; a longer TTL must come
  before a shorter one; thinking blocks and empty text cannot carry ``cache_control``;
  ``usage.cache_creation`` split by TTL).
* Tool results: https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
* Errors: https://platform.claude.com/docs/en/api/errors and .../api/rate-limits
  (error types, ``error.details.error_code``, spend limits, ramp limits, retry headers).
* Streaming: https://platform.claude.com/docs/en/build-with-claude/streaming
* Refusals: https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
* Sampling: https://platform.claude.com/docs/en/api/migration-2026-10-21 (API version
  ``2026-10-21`` rejects ``temperature`` / ``top_p`` / ``top_k`` on every model).

How the normalised intent compiles
----------------------------------
* ``system`` → a list with one ``text`` block.
* Roles: ``user`` → ``user``; ``assistant`` → ``assistant``; a ``tool`` message → a
  ``user`` message of ``tool_result`` blocks. Consecutive messages that land on the same
  wire role are merged into one message (the API combines them anyway); tool results then
  come first, as the API requires.
* Append-only history: every parsed or streamed block carries ``raw`` (``thinking``
  with its ``signature``, ``redacted_thinking`` with its ``data``, and ``text`` /
  ``tool_use`` too), and own-provider blocks are replayed from it in their original
  order, so an own assistant turn goes back exactly as received (preserved thinking
  checks the prefix). Own blocks without ``raw`` and foreign blocks are sent from their
  canonical fields; tool-call ids that violate Anthropic's ``^[a-zA-Z0-9_-]+$`` (foreign
  history) are mapped deterministically, identically for the call and its result.
* ``tool_choice``: auto → ``auto``, none → ``none``, required → ``any``, tool(name) →
  ``tool``; ``parallel_tool_calls=False`` adds ``disable_parallel_tool_use: true``.
* ``effort``: a level → ``output_config.effort``; ``"none"`` → ``thinking: {"type":
  "disabled"}`` where the model accepts it (Haiku 5.5, which then runs at its default
  effort ``medium``, inside the "high or below" limit).
* ``output_schema`` → ``output_config.format = {"type": "json_schema", "schema": ...}``.
  Anthropic's constrained decoding is always strict, so the schema is always put into
  strict shape with :func:`kit.llm.types.strict_json_schema` (maps cannot be expressed:
  refused before the call), then cleaned of keywords the API does not support with the
  SDK's ``anthropic.transform_schema`` (they move into descriptions; our side still
  validates the full schema). Type arrays (``"type": ["string", "null"]``), which the
  SDK transform cannot take, are first rewritten into an exactly equivalent ``anyOf``.
  The schema is used as given: a non-object root has already been wrapped by the base
  class (``structured_output_object_root``), which also unwraps the answer.
* ``cache_hints`` → ``cache_control`` markers: after tools = on the last tool; after
  system = on the system block; after message *i* = on the last block of message *i*
  that may carry one (thinking blocks may not; the marker moves back to the nearest
  earlier block, i.e. a slightly shorter cached prefix). ``ttl="long"`` → ``"1h"``.
* ``stop`` → ``stop_sequences``; ``max_output_tokens`` → ``max_tokens``.
* An explicit per-call SDK timeout is always passed (an ``httpx2.Timeout``), so the SDK
  never refuses a long non-streaming call client-side. Connect: 5 s (the SDK's own
  default), so a dead connection is found quickly. Read/write: ``Request.timeout_s`` when
  the caller set one (authoritative); otherwise, for a non-streaming call, the larger of
  the adapter default (600 s) and the SDK's own estimate for the call, ``3600 s *
  max_tokens / 128000`` (``_base_client.py`` ``_calculate_nonstreaming_timeout``; 1 h at
  the 128K maximum), so a long generation is not cut and re-paid on retry; for a stream
  the unscaled default, since there it bounds the wait for each chunk (a stalled stream
  is detected without waiting for the whole generation's estimate).

Combinations refused before any call (``_check_request``)
---------------------------------------------------------
* a conversation ending in an assistant message (prefill: 400 on Claude 4.6 and later);
* a long-TTL cache breakpoint placed after a short-TTL one (400 per the caching docs);
* an output schema the API cannot take: one that cannot be put into strict shape (maps /
  open objects), a recursive one (any definition, used or not), an external ``$ref``,
  ``anyOf`` / ``oneOf`` next to non-annotation keywords, a type array without an exact
  ``anyOf`` rewrite, more than 16 union-typed parameters (``anyOf`` / type arrays, counted
  after our own strict transformation with definitions expanded per use), or anything
  else the schema preparation fails on (structured-outputs page, "JSON Schema
  limitations" and "Explicit limits": these are 400s);
* an image whose (declared) media type is not ``image/jpeg``, ``image/png``,
  ``image/gif`` or ``image/webp`` (the API reference's image source);
* ``CacheHints.required`` with a breakpoint that has nothing cacheable before it.

Unknown provider content: a content block or delta type the adapter does not know raises
``AdapterError``, in ``_parse`` and in the stream alike: the base contract forbids
silently dropping a block we cannot represent (the turn would be replayed altered). It is
new provider output rather than a bug in our request, so that instance sets
``fallback_ok=True`` (the errors module lets an instance override the class flags): a
router may serve the request elsewhere; it is still not retried and does not trip the
breaker. Provider-executed tool blocks keep the class default (no fallback). Unknown
top-level stream *events* are ignored, as the streaming page asks ("handle unknown event
types gracefully"): they carry no content of the message.

Foreign history in a tool loop: the models here run *adaptive* thinking, where (per the
thinking docs) "no assistant turn needs to start with" a thinking block and forced tool
calls legitimately carry none; mid-turn conflicts "degrade gracefully" (the API disables
thinking for that request instead of erroring). Foreign tool calls without our thinking
blocks are therefore sent as they are; only their ids are mapped if needed.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, cast

import anthropic
import httpx2

from kit.llm.adapters.base import LLMAdapter, UsageHook
from kit.llm.capabilities import (
    CachingMode,
    Modality,
    ModelCapabilities,
    ReasoningControl,
    StructuredOutputMode,
)
from kit.llm.errors import (
    ANTHROPIC_ERROR_TYPE_FLAGS,
    AdapterError,
    AuthError,
    ErrorFlags,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    ProviderError,
    UnsupportedCapability,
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
    OutputSchema,
    ReasoningBlock,
    Request,
    Response,
    Role,
    ServiceTier,
    StopReason,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    Usage,
    strict_json_schema,
)

__all__ = [
    "ANTHROPIC_MODELS",
    "CLAUDE_HAIKU_5_5",
    "CLAUDE_SONNET_5_5",
    "AnthropicAdapter",
    "AnthropicModelInfo",
    "anthropic_capabilities",
]

# ---------------------------------------------------------------------- capabilities


@dataclass(frozen=True)
class AnthropicModelInfo:
    """What the adapter needs to know about one Claude model."""

    capabilities: ModelCapabilities
    effort_none_thinking: Mapping[str, Any] | None = None
    """The ``thinking`` value that turns reasoning fully off (``effort="none"``), or None
    if the model cannot turn it off (then ``"none"`` is not in ``effort_levels``)."""


_LEVELS: frozenset[Effort] = frozenset(("low", "medium", "high", "xhigh", "max"))
_NONE: frozenset[Effort] = frozenset(("none",))

CLAUDE_HAIKU_5_5 = ModelCapabilities(
    structured_output=StructuredOutputMode.NATIVE_JSON_SCHEMA,
    # "Claude returns valid JSON that matches your schema"; every example has an object
    # root, so the base class wraps other roots as {"value": ...} and unwraps once.
    structured_output_object_root=True,
    tool_calling=True,
    # Forced tool use "works with adaptive thinking"; the models that reject it are listed
    # (Opus 5.5, Sonnet 5.5, Fable/Mythos 5.1/5.2) and Haiku 5.5 is not among them.
    forced_tool_choice=True,
    parallel_tool_calls=True,
    parallel_tool_calls_control=True,  # tool_choice.disable_parallel_tool_use
    image_in_tool_results=True,
    reasoning=ReasoningControl.EFFORT_LEVELS,
    # all five levels + thinking {"type": "disabled"} (accepted at effort high or below)
    effort_levels=_LEVELS | _NONE,
    reasoning_replay=True,
    caching=CachingMode.EXPLICIT,
    max_cache_breakpoints=4,
    # API version 2026-10-21 rejects temperature/top_p/top_k on every model; no seed.
    sampling_params=frozenset({"stop"}),
    input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
    streaming=True,
    context_window=1_000_000,
    max_output_tokens=128_000,
    default_max_output_tokens=16_000,
)

CLAUDE_SONNET_5_5 = CLAUDE_HAIKU_5_5.model_copy(
    update={
        # "tool_choice: type 'tool' and 'any' are not supported for this model" (400)
        "forced_tool_choice": False,
        # "disabled" is a 400; "between_tools" only turns off *up-front* thinking (progress
        # updates still come back as thinking blocks), so reasoning cannot be turned off.
        "effort_levels": _LEVELS,
    }
)

ANTHROPIC_MODELS: Mapping[str, AnthropicModelInfo] = MappingProxyType(
    {
        "claude-haiku-5-5": AnthropicModelInfo(
            CLAUDE_HAIKU_5_5, effort_none_thinking=MappingProxyType({"type": "disabled"})
        ),
        "claude-sonnet-5-5": AnthropicModelInfo(CLAUDE_SONNET_5_5),
    }
)
"""Models with declared capabilities. Others need ``capabilities=`` (never guessed)."""


def anthropic_capabilities(model: str) -> ModelCapabilities:
    """Declared capabilities of a known Claude model id; ``ValueError`` for unknown ids."""
    info = ANTHROPIC_MODELS.get(model)
    if info is None:
        raise ValueError(
            f"no declared capabilities for Anthropic model {model!r} (known: "
            f"{', '.join(sorted(ANTHROPIC_MODELS))}); pass capabilities= explicitly"
        )
    return info.capabilities


# ---------------------------------------------------------------------- constants

_DEFAULT_TIMEOUT_S = 600.0
#: The SDK's own expected-duration estimate for a non-streaming call: 1 h for 128K tokens.
_SDK_SECONDS_PER_TOKEN = 3600 / 128_000
_CONNECT_TIMEOUT_S = 5.0  # the SDK's default connect timeout
_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})
#: Structured outputs, "Explicit limits": parameters with union types across strict schemas.
_MAX_UNION_PARAMS = 16
_ID_OK = re.compile(r"^[a-zA-Z0-9_-]+$")
_CACHEABLE = frozenset({"text", "image", "tool_use", "tool_result"})
_REPLAY_TYPES = frozenset({"thinking", "redacted_thinking"})

_STOP_REASONS: Mapping[str, StopReason] = MappingProxyType(
    {
        "end_turn": StopReason.END_TURN,
        "tool_use": StopReason.TOOL_USE,
        "max_tokens": StopReason.MAX_TOKENS,
        "stop_sequence": StopReason.STOP_SEQUENCE,
        "refusal": StopReason.REFUSAL,
        "pause_turn": StopReason.PAUSE,
        "model_context_window_exceeded": StopReason.CONTEXT_LENGTH,
    }
)

_TIERS: Mapping[str, ServiceTier] = MappingProxyType(
    {"standard": "standard", "priority": "priority", "batch": "batch"}
)

#: ``error.details.error_code`` values that mean a hard spend/billing limit (not a
#: temporary rate limit): backing off will not help.
_QUOTA_CODES = frozenset(
    {
        "enforced_spend_limit_reached",
        "contract_spend_limit_reached",
        "linked_organization_spend_limit_reached",
        "linked_organization_billing_unavailable",
    }
)
#: The 400 a user-set spend limit returns has no code; the docs give the message prefix.
_SPEND_LIMIT_400 = re.compile(r"^\s*you have reached your specified (workspace )?api usage limits")
_CONTEXT_LENGTH = re.compile(r"prompt is too long|exceeds? the (model'?s )?context window", re.I)


# ---------------------------------------------------------------------- the adapter


class AnthropicAdapter(LLMAdapter[dict[str, Any], Any]):
    """Claude via the Messages API. See the module docstring for the compile rules.

    ``client``: an ``anthropic.AsyncAnthropic`` (tests inject one backed by a cassette
    transport). Built from ``api_key`` (or the SDK's own credential resolution) when
    omitted. SDK retries are always disabled (a client with retries is copied with
    ``max_retries=0``): retries belong to ``kit/llm/retry.py``.

    ``capabilities``: required for model ids not in :data:`ANTHROPIC_MODELS`.

    ``thinking_display``: ``"summarized"`` returns readable thinking summaries (the 5.5
    models default to ``"omitted"``: empty thinking text, signature only). Billing is the
    same either way.
    """

    default_provider = "anthropic"

    def __init__(
        self,
        model: str,
        *,
        client: anthropic.AsyncAnthropic | None = None,
        api_key: str | None = None,
        capabilities: ModelCapabilities | None = None,
        provider: str | None = None,
        usage_hooks: Sequence[UsageHook] = (),
        default_timeout_s: float = _DEFAULT_TIMEOUT_S,
        thinking_display: Literal["summarized", "omitted"] | None = None,
    ) -> None:
        info = ANTHROPIC_MODELS.get(model)
        if capabilities is None:
            capabilities = anthropic_capabilities(model)
        super().__init__(
            model=model, capabilities=capabilities, provider=provider, usage_hooks=usage_hooks
        )
        self._effort_none_thinking = (
            dict(info.effort_none_thinking) if info and info.effort_none_thinking else None
        )
        if client is None:
            client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=0)
        elif client.max_retries != 0:
            client = client.with_options(max_retries=0)
        self._client = client
        self._default_timeout_s = default_timeout_s
        self._thinking_display = thinking_display

    # ------------------------------------------------------------------ checks

    def _check_request(self, request: Request) -> None:
        if request.messages and request.messages[-1].role is Role.ASSISTANT:
            raise UnsupportedCapability(
                "the conversation ends with an assistant message (prefill), which Claude "
                "4.6 and later models reject",
                capability="assistant_prefill",
            )
        if request.output_schema is not None:
            try:
                _wire_schema(request.output_schema)
            except Exception as exc:  # whatever we cannot send is refused, never raised raw
                raise UnsupportedCapability(
                    f"output schema cannot be expressed as Anthropic structured output: "
                    f"{type(exc).__name__}: {exc}",
                    capability="structured_output.schema",
                ) from exc
        for image in _images(request):
            if image.media_type is not None and image.media_type not in _IMAGE_TYPES:
                raise UnsupportedCapability(
                    f"image media type {image.media_type!r} is not one of "
                    f"{', '.join(sorted(_IMAGE_TYPES))}",
                    capability="input_modalities.image.media_type",
                )
        if request.effort == "none" and self._effort_none_thinking is None:
            # Only reachable with caller-supplied capabilities that claim "none".
            raise UnsupportedCapability(
                f"{self.model} cannot turn reasoning off", capability="effort"
            )
        layout = _Layout.build(request, self.provider)
        hints = request.cache_hints
        if hints is not None and hints.required and layout.unplaceable(request):
            raise UnsupportedCapability(
                "caching is required but a cache breakpoint has nothing cacheable before it",
                capability="cache_hints",
            )
        seen_short = False
        for _, ttl in layout.cache_targets(request):
            if ttl == "short":
                seen_short = True
            elif seen_short:
                raise UnsupportedCapability(
                    "a long-TTL cache breakpoint must come before every short-TTL one",
                    capability="cache_hints.ttl_order",
                )

    # ------------------------------------------------------------------ compile

    def _compile(self, request: Request) -> dict[str, Any]:
        layout = _Layout.build(request, self.provider)
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_output_tokens,
            "messages": layout.messages,
        }
        if layout.system:
            payload["system"] = layout.system
        if layout.tools:
            payload["tools"] = layout.tools
        choice = _tool_choice(request)
        if choice is not None:
            payload["tool_choice"] = choice

        output_config: dict[str, Any] = {}
        if request.effort == "none":
            assert self._effort_none_thinking is not None  # _check_request guarantees it
            payload["thinking"] = dict(self._effort_none_thinking)
        else:
            if request.effort is not None:
                output_config["effort"] = request.effort
            if self._thinking_display is not None:
                payload["thinking"] = {"type": "adaptive", "display": self._thinking_display}
        if request.output_schema is not None:
            output_config["format"] = {
                "type": "json_schema",
                "schema": _wire_schema(request.output_schema),
            }
        if output_config:
            payload["output_config"] = output_config
        if request.stop:
            payload["stop_sequences"] = list(request.stop)

        for (where, a, b), ttl in layout.cache_targets(request):
            marker: dict[str, Any] = {"type": "ephemeral"}
            if ttl == "long":
                marker["ttl"] = "1h"
            if where == "tools":
                layout.tools[a]["cache_control"] = marker
            elif where == "system":
                layout.system[a]["cache_control"] = marker
            else:
                layout.messages[a]["content"][b]["cache_control"] = marker
        # Not part of the HTTP body: the SDK's per-request timeout.
        payload["timeout"] = _Timeouts(
            explicit=request.timeout_s,
            default=self._default_timeout_s,
            max_tokens=request.max_output_tokens or 0,
        )
        return payload

    # ------------------------------------------------------------------ calls

    async def _send(self, payload: dict[str, Any]) -> Any:
        create = cast(Any, self._client.messages).create
        return await create(**{**payload, "timeout": payload["timeout"].sdk(streaming=False)})

    async def _stream_events(self, payload: dict[str, Any]) -> AsyncIterator[StreamEvent]:
        create = cast(Any, self._client.messages).create
        timeout = payload["timeout"].sdk(streaming=True)
        stream = await create(**{**payload, "timeout": timeout}, stream=True)
        state = _StreamState(self.provider, stream.response.headers.get("request-id"))
        try:
            async for event in stream:
                for out in state.translate(event):
                    yield out
        finally:
            await stream.close()

    # ------------------------------------------------------------------ parse

    def _parse(self, raw: Any) -> Response:
        p = self.provider
        content: list[Any] = []
        for block in raw.content:
            kind = block.type
            if kind == "text":
                content.append(TextBlock(text=block.text, provider=p, raw=_dump(block)))
            elif kind == "thinking":
                content.append(ReasoningBlock(text=block.thinking, provider=p, raw=_dump(block)))
            elif kind == "redacted_thinking":
                content.append(ReasoningBlock(redacted=True, provider=p, raw=_dump(block)))
            elif kind == "tool_use":
                text = json.dumps(block.input, ensure_ascii=False)
                args, invalid = parse_tool_arguments(text)
                content.append(
                    ToolCallBlock(
                        id=block.id,
                        name=block.name,
                        arguments=args,
                        invalid_arguments=invalid,
                        arguments_text=text,
                        provider=p,
                        raw=_dump(block),
                    )
                )
            else:
                raise _unsupported_block(kind)
        tracker = _tracker()
        _feed_usage(tracker, raw.usage)
        stop = raw.stop_reason
        # The canonical Response has no field for refusal details (category, explanation),
        # so they are kept in the debugging ``raw`` (complete() only: stream events have
        # no place for them either).
        details = getattr(raw, "stop_details", None)
        return Response(
            raw={"stop_details": _dump(details)} if details is not None else None,
            message=Message(role=Role.ASSISTANT, content=content),
            stop_reason=_stop_reason(stop),
            raw_stop_reason=stop,
            usage=tracker.usage(),
            provider=p,
            model=raw.model or self.model,
            service_tier=_tier(getattr(raw.usage, "service_tier", None)) or "standard",
            request_id=getattr(raw, "_request_id", None),
        )

    # ------------------------------------------------------------------ errors

    def _map_error(self, exc: Exception) -> LLMError | None:
        if isinstance(exc, anthropic.APIStatusError):
            return _status_error(exc)
        if isinstance(exc, anthropic.APITimeoutError):
            return LLMTimeoutError(f"request timed out: {exc}")
        if isinstance(exc, anthropic.APIConnectionError):
            return LLMConnectionError(f"connection error: {exc}")
        if isinstance(exc, anthropic.APIResponseValidationError):
            return ProviderError(
                f"response failed SDK validation: {exc}",
                status_code=exc.status_code,
                body=exc.body,
            )
        if isinstance(exc, anthropic.CredentialsError):
            return AuthError(f"no usable Anthropic credentials: {exc}")
        if isinstance(exc, anthropic.AnthropicError):
            return ProviderError(f"{type(exc).__name__}: {exc}")
        # Raw httpx2 errors (a connection dropping or stalling mid-stream; the SDK wraps
        # only failures before the response) are classified by the base class, which
        # knows whether stream events had already arrived.
        return None

    def _usage_of(self, raw: Any) -> Usage | None:
        usage = getattr(raw, "usage", None)
        if usage is None:
            return None
        tracker = _tracker()
        _feed_usage(tracker, usage)
        return tracker.usage()

    def _service_tier_of(self, raw: Any) -> ServiceTier | None:
        return _tier(getattr(getattr(raw, "usage", None), "service_tier", None))


# ---------------------------------------------------------------------- compile helpers


@dataclass(frozen=True)
class _Timeouts:
    """The SDK timeout of one call (see the module docstring); resolved per call kind."""

    explicit: float | None
    default: float
    max_tokens: int

    def sdk(self, *, streaming: bool) -> httpx2.Timeout:
        if self.explicit is not None:
            read = self.explicit
        elif streaming:
            read = self.default
        else:
            read = max(self.default, _SDK_SECONDS_PER_TOKEN * self.max_tokens)
        return httpx2.Timeout(read, connect=min(_CONNECT_TIMEOUT_S, read))


@dataclass
class _Layout:
    """The wire messages / system / tools of a request, plus where each canonical
    message's blocks ended up (for message-indexed cache breakpoints)."""

    system: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    spans: list[tuple[int, int, int]] = field(default_factory=list)
    """Per canonical message: (wire message index, first block, end block)."""

    @classmethod
    def build(cls, request: Request, provider: str) -> _Layout:
        system = [{"type": "text", "text": request.system}] if request.system else []
        tools: list[dict[str, Any]] = []
        for spec in request.tools:
            tool: dict[str, Any] = {"name": spec.name}
            if spec.description:
                tool["description"] = spec.description
            tool["input_schema"] = spec.parameters
            tools.append(tool)
        layout = cls(system=system, tools=tools, messages=[])
        for msg in request.messages:
            role = "assistant" if msg.role is Role.ASSISTANT else "user"
            blocks = [b for b in (_block(x, provider) for x in msg.content) if b is not None]
            wire = layout.messages
            if not blocks:  # nothing sendable (e.g. own reasoning without raw): skip it
                end = len(wire[-1]["content"]) if wire else 0
                layout.spans.append((len(wire) - 1, end, end))
                continue
            if wire and wire[-1]["role"] == role:
                start = len(wire[-1]["content"])
                wire[-1]["content"].extend(blocks)
            else:
                start = 0
                wire.append({"role": role, "content": blocks})
            layout.spans.append((len(wire) - 1, start, len(wire[-1]["content"])))
        return layout

    def cache_targets(
        self, request: Request
    ) -> list[tuple[tuple[str, int, int], Literal["short", "long"]]]:
        """Unique marker positions in prompt order with their TTL (``long`` wins when two
        breakpoints land on the same block)."""
        hints = request.cache_hints
        if hints is None:
            return []
        found: dict[tuple[str, int, int], Literal["short", "long"]] = {}
        for bp in hints.breakpoints:
            target = self._target(bp)
            if target is None:
                continue  # nothing cacheable before it: no prefix to mark
            if found.get(target) != "long":
                found[target] = bp.ttl
        order = {"tools": 0, "system": 1, "messages": 2}
        return sorted(found.items(), key=lambda kv: (order[kv[0][0]], kv[0][1], kv[0][2]))

    def unplaceable(self, request: Request) -> list[CacheBreakpoint]:
        """Breakpoints with nothing cacheable before them (no marker can be placed)."""
        hints = request.cache_hints
        return [bp for bp in (hints.breakpoints if hints else []) if self._target(bp) is None]

    def _target(self, bp: CacheBreakpoint) -> tuple[str, int, int] | None:
        if bp.after == "message" and bp.message_index is not None and self.spans:
            n = len(self.spans)
            index = bp.message_index % n
            for i in range(index, -1, -1):
                w, start, end = self.spans[i]
                if w < 0:
                    continue
                content = self.messages[w]["content"]
                for j in range(end - 1, start - 1, -1):
                    if _cacheable(content[j]):
                        return ("messages", w, j)
        if bp.after in ("message", "system") and self.system:
            return ("system", len(self.system) - 1, 0)
        if self.tools:
            return ("tools", len(self.tools) - 1, 0)
        return None


def _cacheable(block: dict[str, Any]) -> bool:
    if block.get("type") not in _CACHEABLE:
        return False
    return not (block.get("type") == "text" and not block.get("text"))


def _block(block: Any, provider: str) -> dict[str, Any] | None:
    own = _own_raw(block, provider)
    if own is not None:
        return own
    if isinstance(block, ReasoningBlock):
        return None  # not replayable (base already drops foreign/unsigned reasoning)
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    if isinstance(block, ImageBlock):
        return _image(block)
    if isinstance(block, ToolCallBlock):
        return {
            "type": "tool_use",
            "id": _wire_id(block.id),
            "name": block.name,
            "input": block.arguments,
        }
    if isinstance(block, ToolResultBlock):
        out: dict[str, Any] = {"type": "tool_result", "tool_use_id": _wire_id(block.tool_call_id)}
        inner = [
            {"type": "text", "text": c.text} if isinstance(c, TextBlock) else _image(c)
            for c in block.content
        ]
        if inner:
            out["content"] = inner
        if block.is_error:
            out["is_error"] = True
        return out
    raise AdapterError(f"cannot compile content block {type(block).__name__}")


def _own_raw(block: Any, provider: str) -> dict[str, Any] | None:
    """An own-provider block's ``raw`` in request shape (``None`` values dropped), if it
    is a block type the Messages API accepts back in an assistant turn."""
    raw = block.raw
    if block.provider != provider or not isinstance(raw, dict):
        return None
    shaped = {k: v for k, v in cast(dict[str, Any], raw).items() if v is not None}
    expected = {
        ReasoningBlock: _REPLAY_TYPES,
        TextBlock: frozenset({"text"}),
        ToolCallBlock: frozenset({"tool_use"}),
    }.get(type(block), frozenset())
    if shaped.get("type") not in expected:
        return None
    if shaped["type"] == "tool_use":
        shaped["id"] = _wire_id(str(shaped.get("id", "")))
    return shaped


def _image(block: ImageBlock) -> dict[str, Any]:
    if block.data is not None:
        source = {"type": "base64", "media_type": block.media_type, "data": block.data}
    else:
        source = {"type": "url", "url": block.url}
    return {"type": "image", "source": source}


def _wire_id(call_id: str) -> str:
    """Anthropic tool ids must match ``^[a-zA-Z0-9_-]+$``; foreign ids are mapped
    deterministically (same input → same output, so calls and results stay paired)."""
    if _ID_OK.match(call_id):
        return call_id
    digest = hashlib.sha256(call_id.encode()).hexdigest()[:12]
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", call_id)[:48]
    return f"{cleaned}_{digest}"


def _tool_choice(request: Request) -> dict[str, Any] | None:
    choice = request.tool_choice
    single = request.parallel_tool_calls is False
    if not request.tools:
        return None  # nothing to choose from; ``none``/``auto`` are no-ops here
    if choice is None:
        return {"type": "auto", "disable_parallel_tool_use": True} if single else None
    if choice.mode == "none":
        return {"type": "none"}
    out: dict[str, Any]
    if choice.mode == "auto":
        out = {"type": "auto"}
    elif choice.mode == "required":
        out = {"type": "any"}
    else:
        out = {"type": "tool", "name": choice.name}
    if single:
        out["disable_parallel_tool_use"] = True
    return out


def _wire_schema(schema: OutputSchema) -> dict[str, Any]:
    """The JSON Schema sent in ``output_config.format`` (see the module docstring). The
    base class has already given a non-object schema an object root
    (``structured_output_object_root``), so the schema is used as given.

    Raises (``ValueError`` / ``StrictSchemaError`` / anything the SDK transform raises)
    for schemas the API cannot take; ``_check_request`` turns that into
    ``UnsupportedCapability``.
    """
    strict = strict_json_schema(schema.json_schema)
    defs = _definitions(strict)
    _refuse_external_refs(strict)
    if _is_recursive(strict, defs):
        raise ValueError("recursive schemas are not supported by structured outputs")
    expanded = _expand_type_arrays(strict)
    _refuse_any_of_siblings(expanded)
    wire = anthropic.transform_schema(expanded)
    unions = _count_unions(wire, _definitions(wire))
    if unions > _MAX_UNION_PARAMS:
        raise ValueError(
            f"{unions} union-typed parameters (anyOf / type arrays, after making every "
            f"property required, definitions counted per use) exceed the documented "
            f"limit of {_MAX_UNION_PARAMS}"
        )
    return wire


_KEYWORDS_BY_TYPE: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "object": frozenset(
            {
                "properties",
                "required",
                "additionalProperties",
                "patternProperties",
                "propertyNames",
                "minProperties",
                "maxProperties",
            }
        ),
        "array": frozenset(
            {
                "items",
                "prefixItems",
                "minItems",
                "maxItems",
                "uniqueItems",
                "contains",
                "minContains",
                "maxContains",
            }
        ),
        "string": frozenset({"format", "pattern", "minLength", "maxLength"}),
        "number": frozenset(
            {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
        ),
    }
)
_KEYWORDS_BY_TYPE_ALL = frozenset().union(*_KEYWORDS_BY_TYPE.values())
_ANNOTATIONS = frozenset({"title", "description", "default", "examples", "$comment"})
_COMBINATORS = ("anyOf", "allOf", "oneOf", "not")


def _json_type_ok(value: Any, json_type: str) -> bool:
    """Whether ``value`` is an instance of the JSON Schema type ``json_type``."""
    if json_type == "null":
        return value is None
    if json_type == "boolean":
        return isinstance(value, bool)
    if json_type == "integer":
        number = isinstance(value, int | float) and not isinstance(value, bool)
        return number and value == int(value)
    if json_type == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if json_type == "string":
        return isinstance(value, str)
    if json_type == "array":
        return isinstance(value, list)
    if json_type == "object":
        return isinstance(value, dict)
    return False


def _expand_type_arrays(node: Any) -> Any:
    """Rewrite JSON-Schema type arrays (``"type": ["string", "null"]``), which the SDK's
    ``transform_schema`` cannot handle, into an exactly equivalent ``anyOf`` of single-type
    branches, each keeping the keywords that apply to its type. With ``enum`` / ``const``
    the values constrain the type, so the array is dropped after filtering ``enum`` to the
    listed types. Shapes without an exact rewrite raise ``ValueError`` (refused): a type
    array next to ``anyOf`` / ``allOf`` / ``oneOf`` / ``not``, a ``const`` outside the
    types, an ``enum`` with no value of the types."""
    if isinstance(node, list):
        return [_expand_type_arrays(n) for n in cast(list[Any], node)]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {k: _expand_type_arrays(v) for k, v in cast(dict[str, Any], node).items()}
    types = out.get("type")
    if not isinstance(types, list):
        return out
    names = cast(list[str], types)
    del out["type"]
    if any(k in out for k in _COMBINATORS):
        raise ValueError(f"a type array next to {', '.join(k for k in _COMBINATORS if k in out)}")
    if "const" in out:
        if not any(_json_type_ok(out["const"], t) for t in names):
            raise ValueError(f"const {out['const']!r} is not of the types {names}")
        return out
    if "enum" in out:
        kept = [v for v in cast(list[Any], out["enum"]) if any(_json_type_ok(v, t) for t in names)]
        if not kept:
            raise ValueError(f"no enum value is of the types {names}")
        return {**out, "enum": kept}
    branches: list[dict[str, Any]] = []
    for t in names:
        branch: dict[str, Any] = {"type": t}
        group = _KEYWORDS_BY_TYPE.get("number" if t == "integer" else t, frozenset())
        branch.update({k: v for k, v in out.items() if k in group})
        branches.append(branch)
    rest = {k: v for k, v in out.items() if k not in _KEYWORDS_BY_TYPE_ALL}
    return {**rest, "anyOf": branches}


def _definitions(schema: dict[str, Any]) -> dict[str, Any]:
    """``{"#/$defs/Name": sub-schema, ...}`` for ``$defs`` and ``definitions``."""
    defs: dict[str, Any] = {}
    for key in ("$defs", "definitions"):
        block = schema.get(key)
        if isinstance(block, dict):
            defs.update(
                {f"#/{key}/{name}": sub for name, sub in cast(dict[str, Any], block).items()}
            )
    return defs


def _walk(node: Any) -> Iterator[dict[str, Any]]:
    """Every dict node of a schema (definitions included)."""
    if isinstance(node, list):
        for n in cast(list[Any], node):
            yield from _walk(n)
    elif isinstance(node, dict):
        yield cast(dict[str, Any], node)
        for v in cast(dict[str, Any], node).values():
            yield from _walk(v)


def _refuse_external_refs(schema: dict[str, Any]) -> None:
    for node in _walk(schema):
        ref = node.get("$ref")
        if isinstance(ref, str) and not ref.startswith("#"):
            raise ValueError(f"external $ref {ref!r} is not supported")


def _refuse_any_of_siblings(schema: dict[str, Any]) -> None:
    """Structured outputs: "``anyOf`` in the same schema object as keywords such as
    ``type`` or ``properties``" is not supported (annotations are fine). Checked before
    the SDK transform, which would otherwise move such siblings into the description
    (``oneOf`` becomes ``anyOf`` there), silently loosening the schema."""
    for node in _walk(schema):
        for key in ("anyOf", "oneOf"):
            if key in node:
                extra = set(node) - _ANNOTATIONS - {key, "$defs", "definitions"}
                if extra:
                    raise ValueError(f"{key} next to {sorted(extra)} is not supported")


def _is_recursive(schema: dict[str, Any], defs: dict[str, Any]) -> bool:
    """True if a ``$ref`` points back at the root or any definitions (used or not)
    reference each other in a cycle (structured outputs: "Recursive schemas" are not
    supported)."""

    def refs(node: Any) -> set[str]:
        if isinstance(node, list):
            return set().union(*(refs(n) for n in cast(list[Any], node)))
        if not isinstance(node, dict):
            return set()
        found = {v for k, v in node.items() if k == "$ref" and isinstance(v, str)}
        for k, v in cast(dict[str, Any], node).items():
            if k not in ("$defs", "definitions"):
                found |= refs(v)
        return found

    graph = {name: refs(sub) for name, sub in defs.items()}
    graph["#"] = refs(schema)
    state: dict[str, int] = {}  # 1 = on the stack, 2 = done

    def cyclic(name: str) -> bool:
        if state.get(name) == 1:
            return True
        if state.get(name) == 2:
            return False
        state[name] = 1
        if any(cyclic(r) for r in graph.get(name, set()) if r in graph):
            return True
        state[name] = 2
        return False

    return any(cyclic(name) for name in graph)


def _count_unions(node: Any, defs: dict[str, Any]) -> int:
    """Union-typed parameters (``anyOf`` / type arrays), with every ``$ref`` expanded
    per use (conservative: how the API counts reused definitions is undocumented).
    Definitions themselves are counted only through their uses. Needs a non-recursive
    schema."""
    if isinstance(node, list):
        return sum(_count_unions(n, defs) for n in cast(list[Any], node))
    if not isinstance(node, dict):
        return 0
    here = 1 if "anyOf" in node or isinstance(node.get("type"), list) else 0
    ref = node.get("$ref")
    if isinstance(ref, str) and ref in defs:
        here += _count_unions(defs[ref], defs)
    return here + sum(
        _count_unions(v, defs)
        for k, v in cast(dict[str, Any], node).items()
        if k not in ("$defs", "definitions")
    )


def _images(request: Request) -> Iterator[ImageBlock]:
    for msg in request.messages:
        for block in msg.content:
            if isinstance(block, ImageBlock):
                yield block
            elif isinstance(block, ToolResultBlock):
                yield from (c for c in block.content if isinstance(c, ImageBlock))


# ---------------------------------------------------------------------- parse helpers


def _dump(block: Any) -> dict[str, Any]:
    return cast(dict[str, Any], block.model_dump(mode="json", exclude_none=True))


def _unsupported_block(kind: str) -> AdapterError:
    if kind == "server_tool_use" or kind.endswith("_tool_result"):
        return AdapterError(
            f"provider-executed tool block {kind!r}: server-side tools are not supported"
        )
    return _unknown_content(f"content block type {kind!r}")


def _unknown_content(what: str) -> AdapterError:
    """Provider content this adapter cannot represent. Never dropped silently (the turn
    would be replayed altered), so it fails; but it is new provider output, not a bug in
    a request, so another provider may serve the request (``fallback_ok`` on this
    instance; still not retried and not a health signal)."""
    return AdapterError(f"unsupported Anthropic {what}", fallback_ok=True)


def _stop_reason(raw: str | None) -> StopReason:
    return _STOP_REASONS.get(raw or "", StopReason.OTHER)


def _tier(raw: str | None) -> ServiceTier | None:
    """The canonical tier; ``"unknown"`` (never ``"standard"``) for a tier we do not
    know, so the ledger does not price it as standard. None when none was reported."""
    if not raw:
        return None
    return _TIERS.get(raw, "unknown")


def _tracker() -> UsageTracker:
    # Anthropic: input_tokens excludes cache reads/writes; output includes thinking.
    return UsageTracker(input_includes_cache=False, output_includes_reasoning=True)


def _feed_usage(tracker: UsageTracker, usage: Any) -> None:
    """Feed a ``Usage`` (response / message_start) into the tracker."""
    if usage is None:
        return
    write_total = getattr(usage, "cache_creation_input_tokens", None)
    split = getattr(usage, "cache_creation", None)
    if split is not None:
        short, long_ = split.ephemeral_5m_input_tokens, split.ephemeral_1h_input_tokens
    elif write_total is not None:
        short, long_ = write_total, 0  # no breakdown reported: the default TTL is 5m
    else:
        short = long_ = None
    details = getattr(usage, "output_tokens_details", None)
    tracker.update(
        input=getattr(usage, "input_tokens", None),
        cache_read=getattr(usage, "cache_read_input_tokens", None),
        cache_write=short,
        cache_write_long=long_,
        output=getattr(usage, "output_tokens", None),
        reasoning=details.thinking_tokens if details is not None else None,
    )


def _feed_delta_usage(tracker: UsageTracker, usage: Any) -> None:
    """Feed a cumulative ``message_delta`` usage. It has no TTL breakdown, so a changed
    cache-write total keeps the long-TTL part from ``message_start``."""
    if usage is None:
        return
    total = getattr(usage, "cache_creation_input_tokens", None)
    short = None
    if total is not None:
        long_ = tracker.usage().cache_write_long_tokens
        short = max(0, total - long_)
    details = getattr(usage, "output_tokens_details", None)
    tracker.update(
        input=getattr(usage, "input_tokens", None),
        cache_read=getattr(usage, "cache_read_input_tokens", None),
        cache_write=short,
        output=getattr(usage, "output_tokens", None),
        reasoning=details.thinking_tokens if details is not None else None,
    )


# ---------------------------------------------------------------------- streaming


@dataclass
class _OpenBlock:
    kind: Literal["text", "reasoning", "tool_call", "redacted"]
    parts: list[str] = field(default_factory=list)
    """Text, thinking text or argument JSON fragments, as streamed."""
    signature: list[str] = field(default_factory=list)
    raw: Any = None
    """Fixed fields from ``content_block_start`` (tool id/name, redacted data)."""


class _StreamState:
    """Translates the SDK's raw stream events into canonical stream events."""

    def __init__(self, provider: str, request_id: str | None) -> None:
        self.provider = provider
        self.request_id = request_id
        self.tracker = _tracker()
        self.blocks: dict[int, _OpenBlock] = {}
        self.stop_reason: str | None = None
        self.tier: ServiceTier | None = None

    def translate(self, event: Any) -> Iterator[StreamEvent]:
        kind = getattr(event, "type", None)
        if kind == "message_start":
            message = event.message
            usage = getattr(message, "usage", None)
            self.tier = _tier(getattr(usage, "service_tier", None))
            yield MessageStart(
                provider=self.provider,
                model=message.model,
                request_id=self.request_id,
                service_tier=self.tier,
            )
            if usage is not None:
                _feed_usage(self.tracker, usage)
                yield UsageUpdate(usage=self.tracker.usage())
        elif kind == "content_block_start":
            yield from self._start(event.index, event.content_block)
        elif kind == "content_block_delta":
            yield from self._delta(event.index, event.delta)
        elif kind == "content_block_stop":
            yield from self._stop(event.index)
        elif kind == "message_delta":
            self.stop_reason = event.delta.stop_reason or self.stop_reason
            _feed_delta_usage(self.tracker, getattr(event, "usage", None))
            yield UsageUpdate(usage=self.tracker.usage())
        elif kind == "message_stop":
            yield MessageStop(
                stop_reason=_stop_reason(self.stop_reason),
                raw_stop_reason=self.stop_reason,
                service_tier=self.tier,
            )
        # ping is filtered by the SDK; other new event types are ignored (versioning policy)

    def _start(self, index: int, block: Any) -> Iterator[StreamEvent]:
        p = self.provider
        kind = block.type
        if kind == "text":
            self.blocks[index] = _OpenBlock("text", parts=[block.text or ""])
            yield BlockStart(index=index, kind="text", provider=p)
            if block.text:
                yield TextDelta(index=index, text=block.text)
        elif kind == "thinking":
            self.blocks[index] = _OpenBlock(
                "reasoning", parts=[block.thinking or ""], signature=[block.signature or ""]
            )
            yield BlockStart(index=index, kind="reasoning", provider=p)
            if block.thinking:
                yield ReasoningDelta(index=index, text=block.thinking)
        elif kind == "redacted_thinking":
            raw = _dump(block)
            self.blocks[index] = _OpenBlock("redacted", raw=raw)
            yield BlockStart(index=index, kind="reasoning", redacted=True, provider=p, raw=raw)
        elif kind == "tool_use":
            initial = json.dumps(block.input, ensure_ascii=False) if block.input else ""
            fixed = {k: v for k, v in _dump(block).items() if k != "input"}
            self.blocks[index] = _OpenBlock("tool_call", parts=[initial], raw=fixed)
            yield BlockStart(
                index=index,
                kind="tool_call",
                tool_call_id=block.id,
                tool_name=block.name,
                provider=p,
            )
            if initial:
                yield ToolCallArgsDelta(index=index, delta=initial)
        else:
            raise _unsupported_block(kind)

    def _delta(self, index: int, delta: Any) -> Iterator[StreamEvent]:
        kind = delta.type
        open_block = self.blocks.get(index)
        if kind == "text_delta":
            piece = delta.text
            if open_block is not None:
                open_block.parts.append(piece)
            if piece:
                yield TextDelta(index=index, text=piece)
        elif kind == "thinking_delta":
            piece = delta.thinking
            if open_block is not None:
                open_block.parts.append(piece)
            if piece:
                yield ReasoningDelta(index=index, text=piece)
        elif kind == "signature_delta":
            if open_block is None:
                raise AdapterError(f"signature_delta for unknown block {index}")
            open_block.signature.append(delta.signature)
        elif kind == "input_json_delta":
            piece = delta.partial_json
            if open_block is not None:
                open_block.parts.append(piece)
            if piece:
                yield ToolCallArgsDelta(index=index, delta=piece)
        elif kind == "citations_delta":
            pass  # citations need document input, which the kit never sends
        else:
            raise _unknown_content(f"stream delta type {kind!r}")

    def _stop(self, index: int) -> Iterator[StreamEvent]:
        """Close a block with the same ``raw`` that ``_parse`` stores for it."""
        block = self.blocks.pop(index, None)
        raw: Any = None
        if block is not None:
            joined = "".join(block.parts)
            if block.kind == "text":
                raw = {"type": "text", "text": joined}
            elif block.kind == "reasoning":
                raw = {
                    "type": "thinking",
                    "thinking": joined,
                    "signature": "".join(block.signature),
                }
            elif block.kind == "redacted":
                raw = block.raw
            else:
                args, _ = parse_tool_arguments(joined)
                raw = {**block.raw, "input": args}  # every field the start event carried
        yield BlockEnd(index=index, provider=self.provider, raw=raw)


# ---------------------------------------------------------------------- errors


def _status_error(exc: anthropic.APIStatusError) -> LLMError:
    status = exc.status_code
    headers = exc.response.headers
    body = exc.body
    error_type = exc.type or _body_field(body, "type")
    code = exc.error_code
    message = exc.api_message or _body_field(body, "message") or str(exc)
    request_id = exc.request_id or (
        cast(dict[str, Any], body).get("request_id") if isinstance(body, dict) else None
    )
    lowered = message.lower()
    flags: ErrorFlags = flags_for_error_type(error_type, extra=ANTHROPIC_ERROR_TYPE_FLAGS)
    if code in _QUOTA_CODES or (status == 400 and _SPEND_LIMIT_400.match(lowered)):
        flags = ErrorFlags(quota_exhausted=True)
    elif code == "ramp_limit_exceeded":
        flags = ErrorFlags(rate_limited=True)
    elif code == "organization_on_hold":
        # "Anthropic has disabled the organization for trust and safety reasons": an
        # account block, not a malformed request; another provider may work.
        flags = ErrorFlags(auth=True)
    elif error_type == "invalid_request_error" and _CONTEXT_LENGTH.search(message):
        flags = ErrorFlags(context_length=True)
    # One path for HTTP errors and in-stream (status 200) error events: the type's flags
    # win over the status, and every error gets headers (retry-after, x-should-retry),
    # request id and body the same way.
    return error_from_status(
        status, message, headers=headers, request_id=request_id, body=body, **flags
    )


def _body_field(body: object, key: str) -> str | None:
    if isinstance(body, dict):
        error = cast(dict[str, Any], body).get("error")
        if isinstance(error, dict):
            value = cast(dict[str, Any], error).get(key)
            return value if isinstance(value, str) else None
    return None
