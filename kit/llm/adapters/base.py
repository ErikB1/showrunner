"""The adapter interface every provider implements, and the shared template around it.

Two layers:

* :class:`ChatModel` is the structural protocol everything above the adapters
  codes against (agent loop, stages, evals). Adapters implement it, and so will
  the reliability wrappers (retry, rate limiter, router/fallback, circuit
  breaker), which take a ``ChatModel`` and return a ``ChatModel``.
* :class:`LLMAdapter` is the abstract base class for provider adapters. Its
  public ``complete()`` / ``stream()`` are a *template method*: the base class
  does everything provider-independent, and a subclass fills in a few hooks.

What the base class does (subclasses must NOT redo these)
---------------------------------------------------------
1. ``check_request(request, capabilities)`` on the caller's request, then
   ``prepare()`` (below), then the subclass's ``_check_request`` on the
   **prepared** request (what will actually be sent): raise
   ``UnsupportedCapability`` before any network call.
2. ``prepare()`` the request:

   * :func:`~kit.llm.types.strip_foreign_raw` on the history, so the
     subclass only ever sees ``raw`` from its own provider; message-indexed
     cache breakpoints are remapped to the stripped history;
   * structured output in ``FORCED_TOOL`` mode: appends the synthetic tool
     ``STRUCTURED_OUTPUT_TOOL_NAME`` (parameters = the schema) to the caller's
     tools (which are kept, so history containing their calls stays valid) and
     forces it: ``tool_choice=tool(synthetic)`` when the caller has no tools or
     said ``none``, ``required`` otherwise (the model then calls a real tool
     or emits the answer);
   * structured output in ``PROMPT_ONLY`` mode: appends schema instructions to
     ``system``;
   * in both emulated modes ``output_schema`` is then cleared, so **if a
     subclass sees ``request.output_schema`` it must compile it natively**;
   * ``max_output_tokens`` defaults to ``capabilities.default_max_output_tokens``
     (not the ceiling);
   * without tools, ``tool_choice="none"`` and ``parallel_tool_calls`` are
     removed (meaningless, and some providers reject them);
   * empty text blocks and empty assistant messages are removed
     (``kit.llm.types`` rule 4); unsigned (``provider=None``) and foreign
     reasoning blocks are dropped.

3. Enforce ``request.timeout_s`` (→ ``LLMTimeoutError``): for ``complete()``
   the wall time of the provider call; for ``stream()`` the total time spent
   **waiting on the provider** for events (time the consumer spends between
   events does not count).
4. Classify exceptions by where they come from:

   * the provider call (``_send``; iterating ``_stream_events``) → ``_map_error``;
     unmapped exceptions from ``_send`` become ``ProviderError``;
   * adapter code (``_compile``, ``_parse``, ``_check_request``, stream
     translation) → any non-``LLMError`` is an adapter bug: ``AdapterError``
     (no fallback, no breaker trip). Because provider calls and translation
     are interleaved inside ``_stream_events``, an exception there that
     ``_map_error`` does not recognise is also treated as an adapter bug, so
     ``_map_error`` must recognise every exception the SDK can raise;
   * stream-protocol violations (including a subclass emitting ``MessageEnd``
     or ``StreamRestart``) and canonical objects that fail validation →
     ``AdapterError``;
   * raw HTTP transport exceptions (``httpx2`` / ``httpx``) that ``_map_error``
     does not map are classified centrally (:func:`classify_transport_error`):
     timeouts → ``LLMTimeoutError``; other transport errors →
     ``StreamInterruptedError`` once stream events were seen, else
     ``LLMConnectionError``.

   ``provider`` / ``model`` are filled on the error.
5. Timing: sets ``Response.latency_ms``; sets ``provider`` and (if empty)
   ``model``.
6. Forced-tool structured output: the synthetic call is replaced, in place, by
   a text block holding the provider's own argument string (so history never
   contains a dangling call), and **any text the model wrote around it is
   suppressed** (it is commentary, not the answer). Both happen identically in
   ``complete()`` and ``stream()`` (the stream shows the synthetic call's
   argument deltas as ``TextDelta`` and never shows the suppressed text).
   ``Response.original_message`` keeps the provider's message unmodified,
   including the synthetic call's ``raw``. For a non-object schema (wrapped as
   ``{"value": ...}`` for the tool), the text is the bare value, as in the
   native and prompt-only modes. What is guaranteed between ``complete()`` and
   ``stream()``: the same ``parsed`` value and semantically equal JSON text.
   The text is not necessarily byte-identical: providers that return tool
   arguments as an object (Anthropic ``input``, Gemini ``args``) yield
   compact JSON from ``complete()`` but their own fragments from the stream.
7. Calls every **usage hook** once per provider call (including the repair
   call) with a :class:`UsageRecord`. A stream that breaks, or that the
   consumer abandons (``aclose()``), after events arrived is reported with
   the usage seen so far and ``partial=True``; so is a stream that ends after
   ``MessageStop(usage_follows=True)`` without the announced usage, and a
   ``complete()`` whose ``_parse`` fails on a billed response (usage from
   ``_usage_of``). On that error/abandon path a
   hook that raises never replaces the original error: its exception is
   attached to the original as a note (``__notes__``).
8. Structured output: re-validates with Pydantic (or ``jsonschema`` for a
   dict schema), sets ``Response.parsed``; on failure sends **one repair
   retry** with the validation errors; if that also fails raises
   ``SchemaValidationError``. A final answer that is a refusal / content
   filter raises ``RefusalError``; ``max_tokens`` / ``context_length`` raise
   ``TruncatedError``; ``pause`` / ``other`` raise ``UnusableAnswerError``.
   (Without ``output_schema`` such responses are returned as-is; the caller
   inspects ``stop_reason``.) A response that stops for ``tool_use`` is not a
   final answer and is returned without validation.
9. Streaming: accumulates the subclass's events, then emits exactly one
   ``MessageEnd`` with the final validated response; emits ``StreamRestart``
   before a repair attempt.

What a subclass implements
--------------------------
``default_provider`` (class attribute) / ``provider=`` (constructor argument)
    The raw-compatibility domain id (``"anthropic"``, ``"openai"``,
    ``"gemini"``, ``"ollama"``, ``"openrouter"``, ...), stamped on every block
    it parses. Per instance, so one OpenAI-compatible class serves every host.

``_check_request(request)`` (optional override)
    Receives the **prepared** request (after ``prepare()``: e.g. in forced-tool
    structured-output mode it already carries the synthetic tool and the forced
    ``tool_choice``), before any network call. Raise
    :class:`~kit.llm.errors.UnsupportedCapability` (with a ``capability`` like
    ``"effort+tool_choice"``) for *combinations* the flat
    :class:`ModelCapabilities` flags can't express, e.g. "forced ``tool_choice``
    only without reasoning" (Anthropic *manual* extended thinking). Never let
    the provider turn such a request into a 400. Per-model limits that hold on
    *every* request are flat capabilities instead: e.g. current Claude Opus /
    Sonnet 5.5 reject forced tool use always (``forced_tool_choice=False``), and
    current Claude models reject non-default ``temperature`` / ``top_p`` /
    ``top_k`` always (leave them out of ``sampling_params``). Verify per model
    against the provider docs.

``_compile(request) -> payload``
    Pure function: canonical (prepared) request → provider payload (SDK
    kwargs). Responsibilities: role/block mapping (see ``kit.llm.types``
    docstring), replay ``raw`` for own-provider blocks, tools, ``tool_choice``,
    ``parallel_tool_calls``, ``effort`` (levels, or
    ``capabilities.budget_for(effort)``), native ``output_schema`` (use
    :func:`kit.llm.types.strict_json_schema` when the provider needs strict
    schemas and ``OutputSchema.strict`` is set), ``cache_hints`` (explicit
    breakpoints or ``key``), sampling params, stop. Must not drop anything the
    request asks for: anything the capabilities claim but the compile step
    can't express is a bug. Never enable provider-executed (server-side) tools.

    *Foreign history in a tool loop.* After a router fallback mid-loop the
    history may hold tool calls from another provider, without the artifacts
    this provider requires. The adapter must keep the request valid:

    * Anthropic, *manual* extended thinking only (``thinking: {type: "enabled"}``
      on models that still offer it): the final assistant turn must start with
      a thinking block, so a foreign ``tool_use`` turn is rejected; refuse with
      ``UnsupportedCapability`` from ``_check_request`` (or drop thinking only
      when ``effort`` is None). With *adaptive* thinking (the default on current
      Claude models) this requirement is relaxed and the API itself strips or
      disables what it cannot use, so no remedy beyond the append-only rule is
      needed.

    *Append-only history (Anthropic preserved thinking; good practice for all).*
    Own-provider assistant turns must be sent back **exactly as received**:
    every block, in order, including thinking / redacted-thinking blocks and
    empty-text blocks. To make that possible, ``_parse`` and the stream store
    ``raw`` on **every** block they produce (text and tool calls too), so the
    base class never drops or rewrites an own turn (the empty-text rule only
    removes blocks *without* ``raw``), and ``_compile`` replays each own block
    from ``raw`` (request shape, see ``kit.llm.types`` rule 2). Use one provider
    id per provider API (``"anthropic"`` for all Claude models): when the model
    changes mid-conversation, keep sending the whole history; the provider API
    itself discards reasoning the current model cannot use. Leaving out turns
    in the middle (what per-model ids would cause) invalidates later thinking.
    ``system`` and ``tools`` must stay stable within a conversation; changing
    them mid-conversation is not supported yet.
    * Gemini: the current turn's function calls need thought signatures.
      Function-call parts without an own ``raw`` must be compiled the way
      Google documents for history the model did not produce (a placeholder
      signature; verify the current value in the Gemini docs when writing
      the adapter), or the request refused with ``UnsupportedCapability``.
    * OpenAI-compatible: no requirement (reasoning is never mandatory).

``async _send(payload) -> raw``
    Make the non-streaming provider call (the SDK client must be created with
    the SDK's own retries disabled, e.g. ``max_retries=0``: retries belong to
    ``kit/llm/retry.py``) and return the raw SDK response. Pass an explicit
    per-request timeout to the SDK (derived from ``timeout_s``, or a generous
    default): some SDKs refuse long non-streaming calls without one (the
    Anthropic SDK raises client-side above ~21k ``max_tokens``).

``_usage_of(raw) -> Usage | None`` (optional override)
    Canonical usage from a raw response, used only when ``_parse`` fails on a
    billed response, so the ledger still sees the spend (``partial=True``).

``_parse(raw) -> Response``
    Raw SDK response → canonical ``Response``: assistant blocks with
    ``provider`` and ``raw`` set (``raw`` via ``model_dump(mode="json")``),
    normalised ``stop_reason`` + ``raw_stop_reason``, ``Usage`` derived with
    :class:`kit.llm.streaming.UsageTracker`, ``request_id``, ``model`` (as
    reported), ``service_tier``. Use :func:`kit.llm.streaming.parse_tool_arguments`
    for tool args (and set ``arguments_text`` when the provider sends a
    string). A provider-executed tool block raises ``AdapterError``.

``_stream_events(payload) -> AsyncIterator[StreamEvent]``
    Async generator: make the streaming call and translate provider events to
    the canonical events in :mod:`kit.llm.streaming` (``MessageStart``,
    ``BlockStart``/deltas/``BlockEnd``, ``UsageUpdate`` snapshots from a
    ``UsageTracker``, and finally ``MessageStop``). Never emit ``MessageEnd``
    or ``StreamRestart``. An error event inside an HTTP-200 stream (Anthropic
    ``event: error``, OpenAI-compatible ``data: {"error": ...}`` chunks) must be
    raised and mapped by the payload's error type
    (``error_from_status(200, **flags_for_error_type(type, extra=<your table>))``). Put the
    provider's ``service_tier`` on ``MessageStart`` / ``MessageStop``.
    ``UsageUpdate`` may follow ``MessageStop``; if the provider reports usage
    after its stop marker (OpenAI-compatible with ``include_usage``), emit
    ``MessageStop(usage_follows=True)`` so a stream cut before that report is
    recorded as partial. The accumulated result must
    equal what ``_parse`` would produce for the same answer (the contract
    suite checks this).

``_map_error(exc) -> LLMError | None``
    Provider/SDK exception → taxonomy (``kit.llm.errors``; use
    ``error_from_status`` and pass ``rate_limited`` / ``quota_exhausted`` /
    ``overloaded`` / ``server_error`` / ``context_length`` /
    ``model_not_found`` / ``auth`` / ``bad_request`` / ``retry_after`` learned
    from the error body, e.g. via ``flags_for_error_type(type, extra=...)``).
    Map the SDK's own error classes, all of them (at least the SDK's base
    error class → ``ProviderError``); during streaming an unrecognised
    non-transport exception is treated as an adapter bug. Raw ``httpx2`` /
    ``httpx`` transport exceptions need no mapping: the anthropic and
    google-genai SDKs raise them **unwrapped** while a stream is read (and
    google-genai also on plain calls), and the base class classifies them
    (timeout / connection / stream interrupted). Return None for exceptions
    you do not recognise.

Where later work attaches
-------------------------
* Cost ledger (``kit/llm/ledger.py``): a usage hook (``add_usage_hook``);
  ``UsageRecord.model`` is the configured id the price table keys on.
* Retry / rate limit / router / circuit breaker: ``ChatModel`` wrappers that
  switch on the instance flags ``err.retryable`` / ``err.fallback_ok`` /
  ``err.trips_breaker`` and on ``err.retry_after``; a router falling back
  mid-stream emits ``StreamRestart`` before the fallback's events.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, ClassVar, Literal, NoReturn, Protocol, runtime_checkable

import httpx2
import jsonschema
from pydantic import ValidationError

from kit.llm.capabilities import ModelCapabilities, StructuredOutputMode, check_request
from kit.llm.errors import (
    AdapterError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    ProviderError,
    RefusalError,
    SchemaValidationError,
    StreamInterruptedError,
    TruncatedError,
    UnusableAnswerError,
)
from kit.llm.streaming import (
    BlockEnd,
    BlockStart,
    MessageEnd,
    MessageStop,
    StreamAccumulator,
    StreamEvent,
    StreamProtocolError,
    StreamRestart,
    TextDelta,
    ToolCallArgsDelta,
)
from kit.llm.types import (
    STRUCTURED_OUTPUT_TOOL_NAME,
    CacheBreakpoint,
    CacheHints,
    Message,
    OutputSchema,
    Request,
    Response,
    Role,
    ServiceTier,
    StopReason,
    TextBlock,
    ToolCallBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    Usage,
    drop_empty_text,
    dumps_json,
    strip_foreign_raw_with_index,
)

__all__ = [
    "ChatModel",
    "LLMAdapter",
    "UsageHook",
    "UsageRecord",
    "classify_transport_error",
    "extract_json_text",
    "object_schema",
    "validate_structured",
    "wrap_output_schema",
]


@runtime_checkable
class ChatModel(Protocol):
    """What callers code against. Implemented by adapters and reliability wrappers."""

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def capabilities(self) -> ModelCapabilities: ...

    async def complete(self, request: Request) -> Response: ...

    def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
        """Async generator of events; close it (``aclose``) when stopping early."""
        ...


@dataclass(frozen=True)
class UsageRecord:
    """One billed provider call, as seen at the adapter boundary."""

    provider: str
    model: str
    """The **configured** model id of the adapter (what the price table keys on)."""
    provider_model: str
    """The model id the provider reported (dated snapshot, ``vendor/model``, ...)."""
    usage: Usage
    request_id: str | None
    latency_ms: float
    metadata: dict[str, str]
    """``Request.metadata`` of the originating request (run id, stage, ...)."""
    purpose: Literal["primary", "repair"]
    streamed: bool
    service_tier: ServiceTier = "standard"
    partial: bool = False
    """True for a stream that broke or was abandoned: ``usage`` is what was reported so
    far (the provider may bill more)."""
    at: datetime = field(default_factory=lambda: datetime.now(UTC))


UsageHook = Callable[[UsageRecord], Awaitable[None] | None]
"""Called once per provider call. May be sync or async. Exceptions propagate to the caller
(so a budget hook can stop a run by raising)."""

_REPAIR_INSTRUCTION = (
    "Your previous output did not match the required JSON Schema.\n"
    "Problems:\n{errors}\n"
    "Reply again with only the corrected JSON value, no prose and no code fences."
)
_PROMPT_ONLY_INSTRUCTION = (
    "Respond with only a JSON value that conforms to this JSON Schema "
    "(no prose, no code fences):\n{schema}"
)


class LLMAdapter[PayloadT, RawT](ABC):
    """Abstract base of all provider adapters. See the module docstring for the contract."""

    default_provider: ClassVar[str]
    """Provider id used when the constructor gets no ``provider=``."""

    def __init__(
        self,
        *,
        model: str,
        capabilities: ModelCapabilities,
        provider: str | None = None,
        usage_hooks: Sequence[UsageHook] = (),
    ) -> None:
        self._provider = provider or type(self).default_provider
        self._model = model
        self._capabilities = capabilities
        self._usage_hooks: list[UsageHook] = list(usage_hooks)

    # ------------------------------------------------------------------ identity

    @property
    def provider(self) -> str:
        """Raw-compatibility domain id of this instance."""
        return self._provider

    @property
    def model(self) -> str:
        """The configured model id."""
        return self._model

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def __repr__(self) -> str:
        return f"{type(self).__name__}(provider={self.provider!r}, model={self.model!r})"

    # ------------------------------------------------------------------ usage hooks

    def add_usage_hook(self, hook: UsageHook) -> Callable[[], None]:
        """Register a hook; returns a function that unregisters it."""
        self._usage_hooks.append(hook)
        return lambda: self._usage_hooks.remove(hook)

    async def _emit_usage(self, record: UsageRecord) -> None:
        for hook in list(self._usage_hooks):
            result = hook(record)
            if inspect.isawaitable(result):
                await result

    def _record(
        self,
        *,
        response: Response | None,
        usage: Usage,
        request: Request,
        purpose: Literal["primary", "repair"],
        streamed: bool,
        latency_ms: float,
        partial: bool = False,
        request_id: str | None = None,
        service_tier: ServiceTier | None = None,
    ) -> UsageRecord:
        return UsageRecord(
            provider=self.provider,
            model=self.model,
            provider_model=(response.model if response else "") or self.model,
            usage=usage,
            request_id=response.request_id if response else request_id,
            latency_ms=latency_ms,
            metadata=dict(request.metadata),
            purpose=purpose,
            streamed=streamed,
            service_tier=(response.service_tier if response else (service_tier or "standard")),
            partial=partial,
        )

    # ------------------------------------------------------------------ subclass hooks

    def _usage_of(self, raw: RawT) -> Usage | None:
        """Optional: canonical usage from a raw response, used only when ``_parse`` fails
        on a billed response (reported with ``partial=True``). Default: None."""
        del raw
        return None

    def _service_tier_of(self, raw: RawT) -> ServiceTier | None:
        """Optional: the service tier of a raw response, used with ``_usage_of`` when
        ``_parse`` fails, so the partial record is priced on the right tier. Default:
        None (recorded as ``standard``)."""
        del raw
        return None

    def _check_request(self, request: Request) -> None:  # noqa: B027 - optional hook
        """Optional: refuse provider-specific request *combinations* with
        ``UnsupportedCapability`` before any network call. Default: accept."""

    @abstractmethod
    def _compile(self, request: Request) -> PayloadT:
        """Prepared canonical request → provider payload. Pure."""

    @abstractmethod
    async def _send(self, payload: PayloadT) -> RawT:
        """Non-streaming provider call; returns the raw SDK response."""

    @abstractmethod
    def _parse(self, raw: RawT) -> Response:
        """Raw SDK response → canonical Response."""

    @abstractmethod
    def _stream_events(self, payload: PayloadT) -> AsyncIterator[StreamEvent]:
        """Streaming provider call → canonical events ending with MessageStop."""

    @abstractmethod
    def _map_error(self, exc: Exception) -> LLMError | None:
        """Provider/SDK exception → taxonomy error, or None if unknown."""

    # ------------------------------------------------------------------ preparation

    def check(self, request: Request, *, streaming: bool = False) -> None:
        """Everything that runs before a call: the generic capability check, then the
        adapter's ``_check_request`` on the **prepared** request. Raises
        ``UnsupportedCapability``; never touches the network."""
        self._checked(request, streaming=streaming)

    def _checked(self, request: Request, *, streaming: bool) -> Request:
        check_request(request, self.capabilities, streaming=streaming)
        prepared = self.prepare(request)
        try:
            self._check_request(prepared)
        except Exception as exc:  # noqa: BLE001 - classified below
            self._raise_adapter(exc)
        return prepared

    def prepare(self, request: Request) -> Request:
        """The request as the subclass's ``_compile`` will see it (public for tests)."""
        messages, index = strip_foreign_raw_with_index(request.messages, self.provider)
        update: dict[str, Any] = {"messages": messages}
        if request.cache_hints is not None:
            update["cache_hints"] = _remap_cache_hints(
                request.cache_hints, index, len(request.messages)
            )
        if request.max_output_tokens is None:
            caps = self.capabilities
            update["max_output_tokens"] = min(
                caps.default_max_output_tokens, caps.max_output_tokens
            )
        schema = request.output_schema
        mode = self.capabilities.structured_output
        wrapped = False
        if schema is not None and mode is StructuredOutputMode.FORCED_TOOL:
            # Forced-tool mode is kept deliberately: models with tool calling but no native
            # structured output (e.g. some OpenRouter / vLLM hosts) need it.
            parameters, wrapped = wrap_output_schema(schema.json_schema)
            synth = ToolSpec(
                name=STRUCTURED_OUTPUT_TOOL_NAME,
                description=f"Emit the final answer as a {schema.name} object.",
                parameters=parameters,
            )
            update["tools"] = [*request.tools, synth]
            caller_may_call = request.tools and (
                request.tool_choice is None or request.tool_choice.mode != "none"
            )
            update["tool_choice"] = (
                ToolChoice.required()
                if caller_may_call
                else ToolChoice.tool(STRUCTURED_OUTPUT_TOOL_NAME)
            )
            update["output_schema"] = None
        elif schema is not None and self.capabilities.structured_output_object_root:
            # The mode needs an object root: the base class wraps (once) and unwraps (once).
            root, wrapped = wrap_output_schema(schema.json_schema)
            if wrapped:
                schema = OutputSchema(name=schema.name, json_schema=root, strict=schema.strict)
                update["output_schema"] = schema
        if schema is not None and mode is StructuredOutputMode.PROMPT_ONLY:
            instruction = _PROMPT_ONLY_INSTRUCTION.format(
                schema=json.dumps(schema.json_schema, indent=2, sort_keys=True)
            )
            update["system"] = (
                f"{request.system}\n\n{instruction}" if request.system else instruction
            )
            update["output_schema"] = None
        if not update.get("tools", request.tools):
            # Without tools these settings are meaningless (and some providers 400 on them):
            # tool_choice="none" is trivially honoured and parallel_tool_calls is moot.
            if request.tool_choice is not None and request.tool_choice.mode == "none":
                update["tool_choice"] = None
            if request.parallel_tool_calls is not None:
                update["parallel_tool_calls"] = None
        # model_copy skips validation, which is what we want: the synthetic tool name is
        # reserved for callers, not for us.
        prepared = request.model_copy(update=update)
        prepared._output_wrapped = wrapped
        return prepared

    # ------------------------------------------------------------------ complete

    async def complete(self, request: Request) -> Response:
        """Run one call (plus at most one structured-output repair call)."""
        prepared = self._checked(request, streaming=False)
        forced = _is_forced_tool(prepared)
        unwrap = prepared.output_wrapped
        started = time.perf_counter()
        response, original = await self._complete_once(
            prepared, request, "primary", started, forced, unwrap
        )
        if request.output_schema is None:
            return response
        repaired = self._validate_or_repair(request, prepared, response, original)
        if isinstance(repaired, tuple):  # repair needed
            second, _ = await self._complete_once(
                repaired[0], request, "repair", started, forced, unwrap
            )
            second = second.model_copy(
                update={"usage": response.usage + second.usage, "repair_attempts": 1}
            )
            return self._validate_final(request, second)
        return repaired

    async def _complete_once(
        self,
        prepared: Request,
        original_request: Request,
        purpose: Literal["primary", "repair"],
        started: float,
        forced: bool,
        unwrap: bool = False,
    ) -> tuple[Response, Message]:
        call_started = time.perf_counter()
        try:
            payload = self._compile(prepared)
        except Exception as exc:  # noqa: BLE001 - adapter code: classified as adapter error
            self._raise_adapter(exc)
        try:
            async with asyncio.timeout(prepared.timeout_s):
                raw = await self._send(payload)
        except Exception as exc:  # noqa: BLE001 - the provider call: mapped
            self._raise_mapped(exc)
        try:
            response = self._parse(raw)
        except Exception as exc:
            err = self._adapter_error(exc)
            # The call was billed: report what usage can be extracted, flagged partial.
            usage = self._safe_usage_of(raw)
            if usage is not None:
                try:
                    tier = self._service_tier_of(raw)
                except Exception:  # noqa: BLE001 - best effort on an error path
                    tier = None
                await self._emit_reporting_failure(
                    self._record(
                        response=None,
                        usage=usage,
                        request=original_request,
                        purpose=purpose,
                        streamed=False,
                        latency_ms=(time.perf_counter() - call_started) * 1000,
                        partial=True,
                        service_tier=tier,
                    ),
                    err,
                )
            if err is exc:
                raise
            raise err from exc
        response, original = self._normalize(response, forced, unwrap)
        now = time.perf_counter()
        response = response.model_copy(update={"latency_ms": (now - started) * 1000})
        await self._emit_usage(
            self._record(
                response=response,
                usage=response.usage,
                request=original_request,
                purpose=purpose,
                streamed=False,
                latency_ms=(now - call_started) * 1000,
            )
        )
        return response, original

    # ------------------------------------------------------------------ stream

    async def stream(self, request: Request) -> AsyncGenerator[StreamEvent, None]:
        """Stream canonical events; the last event is always ``MessageEnd``.

        ``timeout_s`` bounds the total time spent *waiting on the provider* for events;
        time the consumer spends between events does not count. Consumers that stop
        early should close the stream (``contextlib.aclosing``) so partial usage is
        reported promptly.
        """
        prepared = self._checked(request, streaming=True)
        forced = _is_forced_tool(prepared)
        unwrap = prepared.output_wrapped
        started = time.perf_counter()
        purpose: Literal["primary", "repair"] = "primary"
        first: Response | None = None
        while True:
            acc = StreamAccumulator()
            view = _StreamView(forced, unwrap)
            call_started = time.perf_counter()
            budget = _WaitBudget(prepared.timeout_s)
            try:
                try:
                    events = self._stream_events(self._compile(prepared))
                except Exception as exc:  # noqa: BLE001 - adapter code
                    self._raise_adapter(exc)
                try:
                    while True:
                        try:
                            event = await budget.next(events)
                        except StopAsyncIteration:
                            break
                        except Exception as exc:  # noqa: BLE001 - provider or translation
                            self._raise_stream(exc, streamed=acc.events_seen > 0)
                        if isinstance(event, MessageEnd | StreamRestart):
                            self._raise_adapter(
                                StreamProtocolError(
                                    f"adapters must not emit {type(event).__name__}"
                                )
                            )
                        try:
                            acc.add(event)
                        except Exception as exc:  # noqa: BLE001 - protocol violation
                            self._raise_adapter(exc)
                        for out in view.translate(event):
                            yield out
                finally:
                    aclose = getattr(events, "aclose", None)
                    if aclose is not None:
                        await aclose()
                try:
                    raw_response = acc.build(provider=self.provider, model=self.model)
                except Exception as exc:  # noqa: BLE001 - interrupted (LLMError) or adapter bug
                    self._raise_adapter(exc)
                response, original = self._normalize(raw_response, forced, unwrap)
            except BaseException as exc:
                # Error or abandonment (GeneratorExit) after events arrived: report the
                # usage seen so far. The original error always wins over a failing hook.
                if acc.events_seen:
                    await self._emit_partial(acc, request, purpose, call_started, exc)
                raise
            now = time.perf_counter()
            response = response.model_copy(update={"latency_ms": (now - started) * 1000})
            await self._emit_usage(
                self._record(
                    response=response,
                    usage=response.usage,
                    request=request,
                    purpose=purpose,
                    streamed=True,
                    latency_ms=(now - call_started) * 1000,
                    # cut after the stop marker but before the announced usage report
                    partial=acc.usage_incomplete,
                )
            )
            if request.output_schema is None:
                yield MessageEnd(response=response)
                return
            if first is None:
                result = self._validate_or_repair(request, prepared, response, original)
                if isinstance(result, tuple):
                    first = response
                    prepared = result[0]
                    purpose = "repair"
                    yield StreamRestart(reason=f"structured output invalid: {result[1]}")
                    continue
                yield MessageEnd(response=result)
                return
            response = response.model_copy(
                update={"usage": first.usage + response.usage, "repair_attempts": 1}
            )
            yield MessageEnd(response=self._validate_final(request, response))
            return

    async def _emit_partial(
        self,
        acc: StreamAccumulator,
        request: Request,
        purpose: Literal["primary", "repair"],
        call_started: float,
        cause: BaseException,
    ) -> None:
        record = self._record(
            response=None,
            usage=acc.usage,
            request=request,
            purpose=purpose,
            streamed=True,
            latency_ms=(time.perf_counter() - call_started) * 1000,
            partial=True,
            request_id=acc.request_id,
            service_tier=acc.service_tier,
        )
        await self._emit_reporting_failure(record, cause)

    async def _emit_reporting_failure(self, record: UsageRecord, cause: BaseException) -> None:
        """Report usage on an error path; a failing hook never masks ``cause``."""
        try:
            await self._emit_usage(record)
        except Exception as hook_exc:  # noqa: BLE001 - must not mask the original error
            cause.add_note(f"a usage hook failed while reporting partial usage: {hook_exc!r}")

    # ------------------------------------------------------------------ shared internals

    def _raise_mapped(self, exc: Exception) -> NoReturn:
        """Re-raise an exception from **the provider call** as a taxonomy error (through
        ``_map_error``; unknown → ``ProviderError``). ``AssertionError`` (test-harness
        failures such as an exhausted script or a cassette mismatch) propagates unchanged."""
        if isinstance(exc, AssertionError):
            raise exc
        raise self._to_llm_error(exc) from exc

    def _raise_adapter(self, exc: Exception) -> NoReturn:
        """Re-raise an exception from **adapter code** (``_compile``, ``_parse``,
        ``_check_request``, event translation): ``LLMError`` s pass through (an adapter may
        raise ``UnsupportedCapability`` / ``AdapterError`` deliberately); anything else is an
        adapter bug → ``AdapterError`` (no fallback, no breaker trip)."""
        err = self._adapter_error(exc)
        if err is exc:
            raise exc
        raise err from exc

    def _adapter_error(self, exc: Exception) -> Exception:
        if isinstance(exc, AssertionError):
            return exc
        if isinstance(exc, LLMError):
            return self._fill(exc)
        return self._fill(AdapterError(f"adapter bug: {type(exc).__name__}: {exc}"))

    def _raise_stream(self, exc: Exception, *, streamed: bool = False) -> NoReturn:
        """An exception while iterating ``_stream_events`` (provider call and translation
        are interleaved there): mapped if ``_map_error`` recognises it; otherwise an
        HTTP transport error is classified by :func:`classify_transport_error`; the stream
        deadline becomes ``LLMTimeoutError``; anything else is an adapter bug. A plain
        ``LLMConnectionError`` after events arrived (e.g. the openai SDK's wrapped
        ``APIConnectionError``) is reported as ``StreamInterruptedError``."""
        if isinstance(exc, AssertionError):
            raise exc
        if isinstance(exc, LLMError):
            upgraded = _interrupted(exc, streamed)
            if upgraded is exc:
                raise self._fill(exc)
            raise self._fill(upgraded) from exc
        if isinstance(exc, _StreamWaitTimeout):
            raise self._fill(LLMTimeoutError(f"stream exceeded timeout_s: {exc}")) from exc
        mapped = self._safe_map(exc) or classify_transport_error(exc)
        if mapped is not None:
            raise self._fill(_interrupted(mapped, streamed)) from exc
        if isinstance(exc, TimeoutError):
            raise self._fill(LLMTimeoutError(f"stream timed out: {exc}")) from exc
        raise self._fill(AdapterError(f"adapter bug: {type(exc).__name__}: {exc}")) from exc

    def _safe_usage_of(self, raw: Any) -> Usage | None:
        try:
            return self._usage_of(raw)
        except Exception:  # noqa: BLE001 - best effort on an error path
            return None

    def _safe_map(self, exc: Exception) -> LLMError | None:
        try:
            return self._map_error(exc)
        except Exception:  # noqa: BLE001 - a broken mapper must not hide the original
            return None

    def _fill(self, err: LLMError) -> LLMError:
        if err.provider is None:
            err.provider = self.provider
        if err.model is None:
            err.model = self.model
        return err

    def _to_llm_error(self, exc: Exception) -> LLMError:
        if isinstance(exc, LLMError):
            return self._fill(exc)
        if isinstance(exc, StreamProtocolError | ValidationError):
            return self._fill(AdapterError(f"adapter produced invalid output: {exc}"))
        mapped = self._safe_map(exc) or classify_transport_error(exc)
        if mapped is None and isinstance(exc, TimeoutError):
            mapped = LLMTimeoutError(f"call exceeded timeout_s: {exc}")
        return self._fill(mapped or ProviderError(f"{type(exc).__name__}: {exc}"))

    def _normalize(
        self, response: Response, forced: bool, unwrap: bool = False
    ) -> tuple[Response, Message]:
        """Stamp identity; in forced-tool mode rewrite the message (see module doc, item 6).

        Returns ``(normalized, original_message)``; the original is kept for the
        forced-tool repair conversation.
        """
        original = response.message
        update: dict[str, Any] = {"provider": self.provider, "model": response.model or self.model}
        cleaned = drop_empty_text(original)
        if cleaned is not original:
            update["message"] = cleaned
        if forced:
            content: list[Any] = []
            real_calls = 0
            emitted = False
            for block in original.content:
                if isinstance(block, TextBlock):
                    continue  # commentary around the structured answer: suppressed
                if isinstance(block, ToolCallBlock) and block.name == STRUCTURED_OUTPUT_TOOL_NAME:
                    if not emitted:
                        text = _synthetic_text(block, unwrap)
                        if text:  # same empty-text rule as everywhere else
                            content.append(TextBlock(text=text))
                        emitted = True
                    continue
                if isinstance(block, ToolCallBlock):
                    real_calls += 1
                content.append(block)
            update["message"] = Message(role=Role.ASSISTANT, content=content)
            update["original_message"] = original
            if response.stop_reason is StopReason.TOOL_USE and not real_calls:
                update["stop_reason"] = StopReason.END_TURN
        elif unwrap:
            # Native / prompt-only modes: an adapter that had to wrap a non-object schema
            # as {"value": ...} gets the bare value as text, as in forced-tool mode. ``raw``
            # is kept, so an own turn is still replayed exactly as received.
            message = update.get("message", original)
            blocks = [
                b.model_copy(update={"text": _unwrap_value_text(b.text)})
                if isinstance(b, TextBlock)
                else b
                for b in message.content
            ]
            if blocks != message.content:
                update["message"] = message.model_copy(update={"content": blocks})
        return response.model_copy(update=update), original

    def _validate_or_repair(
        self,
        request: Request,
        prepared: Request,
        response: Response,
        original: Message,
    ) -> Response | tuple[Request, str]:
        """Validated response, or ``(repair_request, error_summary)`` if a repair is needed."""
        if response.stop_reason is StopReason.TOOL_USE:
            return response
        _raise_if_unusable(response)
        schema = request.output_schema
        assert schema is not None
        parsed, errors, _ = validate_structured(response, schema)
        if not errors:
            return response.model_copy(update={"parsed": parsed})
        feedback = _REPAIR_INSTRUCTION.format(errors="\n".join(f"- {e}" for e in errors))
        synth = [c for c in original.tool_calls if c.name == STRUCTURED_OUTPUT_TOOL_NAME]
        if synth:
            follow_up = Message.tool(
                *(
                    ToolResultBlock(
                        tool_call_id=c.id,
                        name=STRUCTURED_OUTPUT_TOOL_NAME,
                        content=[TextBlock(text=feedback)],
                        is_error=True,
                    )
                    for c in synth
                )
            )
        else:
            follow_up = Message.user(feedback)
        # Never send an empty assistant message (e.g. an empty answer): providers reject it.
        answer = drop_empty_text(original)
        history = [*prepared.messages, answer] if answer.content else [*prepared.messages]
        repair = prepared.model_copy(update={"messages": [*history, follow_up]})
        return repair, "; ".join(errors)

    def _validate_final(self, request: Request, response: Response) -> Response:
        if response.stop_reason is StopReason.TOOL_USE:
            return response
        _raise_if_unusable(response)
        schema = request.output_schema
        assert schema is not None
        parsed, errors, text = validate_structured(response, schema)
        if errors:
            raise SchemaValidationError(
                "structured output invalid after repair retry: " + "; ".join(errors),
                errors=errors,
                raw_output=text,
                response=response,
                provider=self.provider,
                model=response.model,
                request_id=response.request_id,
            )
        return response.model_copy(update={"parsed": parsed})


# ---------------------------------------------------------------------- module helpers


def _is_forced_tool(prepared: Request) -> bool:
    return any(t.name == STRUCTURED_OUTPUT_TOOL_NAME for t in prepared.tools)


def _synthetic_text(call: ToolCallBlock, unwrap: bool = False) -> str:
    """The structured answer as text: the provider's own argument string when it sent one
    (else compact JSON); for a wrapped non-object schema, the bare value."""
    if call.arguments_text is not None:
        text = call.arguments_text
    elif call.invalid_arguments is not None:
        text = call.invalid_arguments
    else:
        text = dumps_json(call.arguments)
    return _unwrap_value_text(text) if unwrap else text


def _unwrap_value_text(text: str) -> str:
    """``{"value": X}`` → JSON of ``X`` (compact); anything else unchanged."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(value, dict) and set(value) == {"value"}:
        return dumps_json(value["value"])
    return text


try:  # httpx is not a direct dependency, but google-genai can run on it
    import httpx as _httpx
except ImportError:  # pragma: no cover - depends on the environment
    _httpx = None


def _both(name: str) -> tuple[type[BaseException], ...]:
    """The exception class ``name`` from httpx2 and (if installed) httpx."""
    return tuple(t for t in (getattr(httpx2, name, None), getattr(_httpx, name, None)) if t)


_POOL_TIMEOUT_TYPES = _both("PoolTimeout")
_TIMEOUT_TYPES = _both("TimeoutException")
_CLIENT_CONFIG_TYPES = (
    _both("UnsupportedProtocol") + _both("LocalProtocolError") + _both("TooManyRedirects")
)
_DECODING_TYPES = _both("DecodingError")
_TRANSPORT_TYPES = _both("TransportError")


def _interrupted(err: LLMError, streamed: bool) -> LLMError:
    """A plain connection error after stream events arrived is an interrupted stream."""
    if not streamed or type(err) is not LLMConnectionError:
        return err
    overrides = {k: v for k, v in vars(err).items() if k in _FLAG_NAMES}
    return StreamInterruptedError(
        err.message,
        provider=err.provider,
        model=err.model,
        status_code=err.status_code,
        request_id=err.request_id,
        body=err.body,
        retry_after=err.retry_after,
        **overrides,  # per-instance flag overrides (e.g. x-should-retry) survive
    )


_FLAG_NAMES = frozenset({"retryable", "fallback_ok", "trips_breaker"})


def classify_transport_error(exc: BaseException) -> LLMError | None:
    """Classify a raw HTTP transport exception (``httpx2`` / ``httpx``), or None.

    Some SDKs raise these unwrapped (anthropic and google-genai while a stream is read;
    google-genai also on plain calls). In a stream, a connection error after events
    arrived is upgraded to ``StreamInterruptedError`` by the base class.

    ==========================================  =======================================
    exception                                   result
    ==========================================  =======================================
    ``PoolTimeout``                             ``LLMTimeoutError``, retryable, **no
                                                breaker trip** (local pool exhaustion)
    other ``TimeoutException``                  ``LLMTimeoutError`` (retryable)
    ``UnsupportedProtocol``,                    ``AdapterError``: a client/configuration
    ``LocalProtocolError``, ``TooManyRedirects`` problem (no retry, no fallback, no trip)
    ``DecodingError``                           ``LLMConnectionError`` (corrupted body;
                                                retryable)
    other ``TransportError`` (network, remote   ``LLMConnectionError`` (retryable)
    protocol, proxy, SSE)
    anything else (status errors, stream        None: not a transport failure
    misuse, invalid URL, ...)
    ==========================================  =======================================
    """
    name = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, _POOL_TIMEOUT_TYPES):
        return LLMTimeoutError(f"connection pool timeout: {name}", trips_breaker=False)
    if isinstance(exc, _TIMEOUT_TYPES):
        return LLMTimeoutError(f"transport timeout: {name}")
    if isinstance(exc, _CLIENT_CONFIG_TYPES):
        return AdapterError(f"HTTP client/configuration error: {name}")
    if isinstance(exc, _DECODING_TYPES):
        return LLMConnectionError(f"corrupted response body: {name}")
    if isinstance(exc, _TRANSPORT_TYPES):
        return LLMConnectionError(f"transport error: {name}")
    return None


def _remap_cache_hints(hints: CacheHints, index: list[int | None], n: int) -> CacheHints:
    """Point message breakpoints at the same prefix after messages were dropped.

    A breakpoint on a dropped message moves to the nearest kept message before
    it (the cacheable prefix ends there); one with nothing before it is dropped.
    """
    remapped: list[CacheBreakpoint] = []
    for bp in hints.breakpoints:
        if bp.message_index is None:
            remapped.append(bp)
            continue
        old = bp.message_index if bp.message_index >= 0 else n + bp.message_index
        new = next((index[i] for i in range(old, -1, -1) if index[i] is not None), None)
        if new is not None:
            remapped.append(bp.model_copy(update={"message_index": new}))
    return hints.model_copy(update={"breakpoints": remapped})


def object_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """An object-typed version of a structured-output schema (tool parameters must be
    objects). Adapters do not call this for structured output: they declare
    ``ModelCapabilities.structured_output_object_root`` and the base class wraps (in
    ``prepare()``) and unwraps (once) for them.

    Tool parameters must be an object schema. An object schema is used as is. A root
    ``$ref`` to an object definition (Pydantic's shape for recursive models) is inlined,
    keeping ``$defs`` at the root so internal references still resolve. Anything else
    (arrays, ``RootModel[list[...]]``, scalars) is wrapped as ``{"value": ...}`` with
    ``$defs`` / ``definitions`` hoisted to the wrapper root.

    The base class records the wrap (``Request.output_wrapped``) and unwraps the answer
    exactly once, so adapters never unwrap themselves.
    """
    return wrap_output_schema(schema)[0]


def wrap_output_schema(schema: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """``(object_schema, wrapped_in_value)``; see :func:`object_schema`."""
    if schema.get("type") == "object":
        return schema, False
    defs_key = next((k for k in ("$defs", "definitions") if k in schema), None)
    defs: dict[str, Any] = schema.get(defs_key, {}) if defs_key else {}
    body = {k: v for k, v in schema.items() if k != defs_key}
    ref = body.get("$ref")
    if isinstance(ref, str) and set(body) <= {"$ref", "title", "description"}:
        target = defs.get(ref.rsplit("/", 1)[-1])
        if isinstance(target, dict) and target.get("type") == "object":
            inlined = dict(target)
            if defs_key:
                inlined[defs_key] = defs
            return inlined, False
    wrapped: dict[str, Any] = {
        "type": "object",
        "properties": {"value": body},
        "required": ["value"],
    }
    if defs_key:
        wrapped[defs_key] = defs
    return wrapped, True


# Old private names, kept for adapters that already import them.


def _raise_if_unusable(response: Response) -> None:
    common = {
        "response": response,
        "provider": response.provider,
        "model": response.model,
        "request_id": response.request_id,
    }
    stop = response.stop_reason
    if stop in (StopReason.REFUSAL, StopReason.CONTENT_FILTER):
        raise RefusalError(f"model refused ({stop.value}): {response.text[:200]!r}", **common)
    if stop in (StopReason.MAX_TOKENS, StopReason.CONTEXT_LENGTH):
        raise TruncatedError(f"structured output truncated ({stop.value})", **common)
    if stop in (StopReason.PAUSE, StopReason.OTHER):
        raise UnusableAnswerError(
            f"not a final answer (stop_reason={stop.value}, raw={response.raw_stop_reason!r})",
            **common,
        )


_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```$", re.DOTALL)


def extract_json_text(text: str) -> str:
    """Best-effort: strip code fences / surrounding prose around one JSON value."""
    s = text.strip()
    m = _FENCE.match(s)
    if m:
        return m.group(1).strip()
    if s[:1] in "{[":
        return s
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        return s
    start = min(starts)
    end = max(s.rfind("}"), s.rfind("]"))
    return s[start : end + 1] if end > start else s


def validate_structured(response: Response, schema: OutputSchema) -> tuple[Any, list[str], str]:
    """Validate a response's text against ``schema``.

    Returns ``(parsed, errors, json_text)``; ``errors`` is empty on success.
    With a Pydantic model the parsed value is a model instance; with a bare
    JSON Schema it is the decoded JSON value checked by ``jsonschema``.
    """
    text = extract_json_text(response.text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, [f"not valid JSON: {exc.msg} at position {exc.pos}"], text
    # (A wrapped answer was already unwrapped, exactly once, when the message was
    # normalised; the value here is the bare answer.)
    if schema.model is not None:
        try:
            return schema.model.model_validate(value), [], text
        except ValidationError as exc:
            errs = [
                f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
                for e in exc.errors()
            ]
            return None, errs, text
    validator = jsonschema.Draft202012Validator(schema.json_schema)
    errs = [
        f"{'.'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
        for e in validator.iter_errors(value)
    ]
    return (None if errs else value), errs, text


class _StreamView:
    """What the consumer sees of a stream. In forced-tool mode: the synthetic call becomes a
    text block (its argument deltas become ``TextDelta``) and model text is suppressed,
    mirroring ``LLMAdapter._normalize`` exactly. With ``unwrap`` (non-object schema) the
    synthetic arguments are buffered and emitted once, as the bare value, when the block
    ends (a partial ``{"value": ...}`` cannot be unwrapped incrementally)."""

    def __init__(self, forced: bool, unwrap: bool = False) -> None:
        self.forced = forced
        self.unwrap = unwrap
        self.synth: set[int] = set()
        self.hidden: set[int] = set()
        self.buffers: dict[int, list[str]] = {}
        self.real_calls = 0

    def translate(self, event: Any) -> list[Any]:
        if not self.forced:
            return self._translate_native(event) if self.unwrap else [event]
        if isinstance(event, BlockStart):
            if event.kind == "tool_call" and event.tool_name == STRUCTURED_OUTPUT_TOOL_NAME:
                if self.synth:  # only the first synthetic call is shown (as in _normalize)
                    self.hidden.add(event.index)
                    return []
                self.synth.add(event.index)
                if self.unwrap:
                    self.buffers[event.index] = []
                return [BlockStart(index=event.index, kind="text")]
            if event.kind == "text":
                self.hidden.add(event.index)
                return []
            if event.kind == "tool_call":
                self.real_calls += 1
            return [event]
        if isinstance(event, TextDelta):
            self.hidden.add(event.index)
            return []
        if isinstance(event, ToolCallArgsDelta):
            if event.index in self.synth:
                if event.index in self.buffers:
                    self.buffers[event.index].append(event.delta)
                    return []
                return [TextDelta(index=event.index, text=event.delta)]
            if event.index in self.hidden:
                return []
            return [event]
        if isinstance(event, BlockEnd):
            if event.index in self.synth:
                return [*self._flush(event.index), BlockEnd(index=event.index)]
            if event.index in self.hidden:
                return []
            return [event]
        if isinstance(event, MessageStop):
            pending = [e for index in list(self.buffers) for e in self._flush(index)]
            if event.stop_reason is StopReason.TOOL_USE and not self.real_calls:
                event = event.model_copy(update={"stop_reason": StopReason.END_TURN})
            return [*pending, event]
        return [event]

    def _translate_native(self, event: Any) -> list[Any]:
        """Native/prompt-only mode with a wrapped schema: buffer text, emit it unwrapped
        when the block (or the message) ends, mirroring ``_normalize``."""
        if isinstance(event, TextDelta):
            self.buffers.setdefault(event.index, []).append(event.text)
            return []
        if isinstance(event, BlockEnd):
            return [*self._flush(event.index), event]
        if isinstance(event, MessageStop):
            return [*(e for index in list(self.buffers) for e in self._flush(index)), event]
        return [event]

    def _flush(self, index: int) -> list[Any]:
        parts = self.buffers.pop(index, None)
        if not parts:
            return []
        return [TextDelta(index=index, text=_unwrap_value_text("".join(parts)))]


class _StreamWaitTimeout(TimeoutError):
    """The stream's provider-wait budget (``timeout_s``) ran out."""


class _WaitBudget:
    """Tracks time spent waiting on ``anext(events)`` only (consumer time excluded)."""

    def __init__(self, timeout_s: float | None) -> None:
        self.remaining = timeout_s

    async def next[T](self, events: AsyncIterator[T]) -> T:
        if self.remaining is None:
            return await anext(events)
        if self.remaining <= 0:
            raise _StreamWaitTimeout("no provider-wait budget left")
        loop = asyncio.get_running_loop()
        began = loop.time()
        try:
            return await asyncio.wait_for(anext(events), self.remaining)
        except TimeoutError as exc:
            raise _StreamWaitTimeout(f"waited {self.remaining:.3f}s for the provider") from exc
        finally:
            self.remaining -= loop.time() - began
