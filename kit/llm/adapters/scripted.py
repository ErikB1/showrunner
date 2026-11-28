"""``ScriptedModel``: a deterministic fake adapter for tests.

It is a real :class:`~kit.llm.adapters.base.LLMAdapter` subclass, so tests
written against it exercise the same capability checks, structured-output
validation + repair, usage hooks, timing and streaming accumulation as the
provider adapters. Instead of calling a provider it pops the next *step* off a
script.

>>> from kit.testing import ScriptedModel, reply, tool_call
>>> model = ScriptedModel([
...     reply(tool_calls=[tool_call("get_weather", {"city": "Paris"})]),
...     reply("It is 18°C in Paris."),
... ])

Script steps
------------
* :class:`ScriptedReply` (build with :func:`reply`, :func:`json_reply`,
  :func:`refusal`): the assistant answer to return. Stop reason defaults to
  ``tool_use`` if it has tool calls, else ``end_turn``; usage defaults to a
  deterministic estimate (chars / 4).
* an exception instance (an :class:`~kit.llm.errors.LLMError`, or
  :func:`http_error` to go through the shared HTTP-status mapping): raised.
* a callable ``(Request) -> step``: computed from the request it receives.
* :func:`expect` ``(check, then)``: asserts something about the request, then
  plays ``then``. A failed check raises :class:`ScriptMismatch`.

Running out of steps raises :class:`ScriptExhausted`. Both are
``AssertionError`` subclasses and are never converted into LLM errors.

Behaving like a real provider
-----------------------------
* Conversations a real provider would reject (empty, not starting with a user
  message, unanswered or mismatched tool calls, empty content; see
  :meth:`Request.conversation_problems`) raise ``BadRequestError``, as the
  provider's 400 would. Opt out with ``validate_conversation=False``.
* A scripted reply that a real model could not give under the request fails
  loudly with :class:`ScriptMismatch`: tool calls under ``tool_choice="none"``,
  more than one call under ``parallel_tool_calls=False``, no call under
  ``required``, not calling the tool forced by ``tool_choice=tool(...)``, or
  calling a tool the request did not declare. Opt out per step with
  ``reply(..., unchecked=True)``.
* ``request_check`` lets a test model a provider's *combination* constraints
  (the ``_check_request`` hook): it receives each **prepared** request (as it
  would be sent) and may raise ``UnsupportedCapability``.

``model.requests`` records every request *as the provider received it*, i.e.
after ``LLMAdapter.prepare`` (foreign raw stripped, emulated structured output
applied, ``max_output_tokens`` defaulted). ``model.original_requests`` keeps
what the caller passed.

Provider identity defaults to ``"scripted"`` (``provider=`` overrides it):
every block it returns carries it; reasoning blocks get
``raw={"signature": "sig-<n>"}`` unless the script gives its own, so raw
round-tripping can be asserted.

Structured output: a :func:`json_reply` is rendered the way the configured
capabilities demand: JSON text for native / prompt-only modes, a call to the
synthetic structured-output tool in forced-tool mode. Scripts therefore don't
change when a test switches modes.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from kit.llm.adapters.base import LLMAdapter, UsageHook
from kit.llm.capabilities import (
    CachingMode,
    Modality,
    ModelCapabilities,
    ReasoningControl,
    StructuredOutputMode,
)
from kit.llm.errors import BadRequestError, LLMError, error_from_status
from kit.llm.streaming import (
    BlockEnd,
    BlockStart,
    MessageStart,
    MessageStop,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCallArgsDelta,
    UsageUpdate,
)
from kit.llm.types import (
    EFFORT_LEVELS,
    STRUCTURED_OUTPUT_TOOL_NAME,
    Message,
    ReasoningBlock,
    Request,
    Response,
    Role,
    ServiceTier,
    StopReason,
    TextBlock,
    ToolCallBlock,
    Usage,
    dumps_json,
)

__all__ = [
    "SCRIPTED_CAPABILITIES",
    "ScriptExhausted",
    "ScriptMismatch",
    "ScriptedHTTPError",
    "ScriptedModel",
    "ScriptedReply",
    "ScriptedToolCall",
    "Step",
    "expect",
    "http_error",
    "json_reply",
    "reasoning",
    "refusal",
    "reply",
    "tool_call",
]

#: Everything supported: the default for ScriptedModel. Pass your own to test refusals.
SCRIPTED_CAPABILITIES = ModelCapabilities(
    structured_output=StructuredOutputMode.NATIVE_JSON_SCHEMA,
    tool_calling=True,
    forced_tool_choice=True,
    parallel_tool_calls=True,
    parallel_tool_calls_control=True,
    image_in_tool_results=True,
    reasoning=ReasoningControl.EFFORT_LEVELS,
    effort_levels=frozenset(EFFORT_LEVELS),
    reasoning_replay=True,
    caching=CachingMode.EXPLICIT,
    max_cache_breakpoints=4,
    sampling_params=frozenset({"temperature", "top_p", "top_k", "stop", "seed"}),
    input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
    streaming=True,
    context_window=200_000,
    max_output_tokens=32_000,
)

_UNSET: Any = object()


class ScriptExhausted(AssertionError):
    """The model was called more times than the script has steps."""


class ScriptMismatch(AssertionError):
    """An :func:`expect` check rejected the request, or a scripted reply is impossible
    under the request (tool policy)."""


class ScriptedHTTPError(Exception):
    """Simulated provider HTTP error; mapped with :func:`kit.llm.errors.error_from_status`."""

    def __init__(
        self,
        status: int,
        message: str = "",
        *,
        headers: Mapping[str, str] | None = None,
        body: Any = None,
        **flags: Any,
    ) -> None:
        super().__init__(message or f"HTTP {status}")
        self.status = status
        self.message = message or f"HTTP {status}"
        self.headers = dict(headers or {})
        self.body = body
        self.flags = flags
        """Classification flags passed to ``error_from_status`` (``overloaded=True``, ...)."""


@dataclass(frozen=True)
class ScriptedToolCall:
    """A tool call in a script; ``id=None`` gets a deterministic ``call_<n>``."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str | None = None
    arguments_text: str | None = None
    """How the "provider" formats the arguments (default: compact sorted JSON)."""
    raw: Any = None


@dataclass
class ScriptedReply:
    """One scripted assistant answer."""

    blocks: list[TextBlock | ReasoningBlock | ScriptedToolCall] = field(default_factory=list)
    stop_reason: StopReason | None = None
    raw_stop_reason: str | None = None
    usage: Usage | None = None
    model: str | None = None
    request_id: str | None = None
    service_tier: ServiceTier = "standard"
    structured: Any = _UNSET
    """Set by :func:`json_reply`; rendered per structured-output mode."""
    interrupt_after: int | None = None
    """Streaming only: stop after this many events without ``MessageStop``..."""
    interrupt_with: BaseException | None = None
    """...and raise this instead of just ending (e.g. a mid-stream provider error)."""
    unchecked: bool = False
    """Skip the tool-policy checks (to script deliberately impossible replies)."""
    usage_after_stop: bool = False
    """Streaming only: report the final usage after ``MessageStop(usage_follows=True)``,
    as OpenAI-compatible streams do (combine with ``interrupt_after`` to cut before it)."""


@dataclass
class _Expect:
    check: Callable[[Request], object]
    then: Step
    description: str


Step = ScriptedReply | BaseException | Callable[[Request], Any] | _Expect


# ---------------------------------------------------------------------- builders


def tool_call(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    id: str | None = None,  # noqa: A002
    arguments_text: str | None = None,
    raw: Any = None,
) -> ScriptedToolCall:
    """A tool call for :func:`reply`. ``id=None`` is filled deterministically (``call_<n>``)."""
    return ScriptedToolCall(
        name=name, arguments=arguments or {}, id=id, arguments_text=arguments_text, raw=raw
    )


def reasoning(text: str = "", *, raw: Any = None, redacted: bool = False) -> ReasoningBlock:
    """A reasoning block; ``raw`` defaults to a deterministic fake signature."""
    return ReasoningBlock(text=text, raw=raw, redacted=redacted)


def reply(
    text: str | None = None,
    *,
    tool_calls: Sequence[ScriptedToolCall] = (),
    reasoning: str | ReasoningBlock | None = None,
    stop: StopReason | str | None = None,
    usage: Usage | None = None,
    model: str | None = None,
    request_id: str | None = None,
    service_tier: ServiceTier = "standard",
    interrupt_after: int | None = None,
    interrupt_with: BaseException | None = None,
    unchecked: bool = False,
    usage_after_stop: bool = False,
) -> ScriptedReply:
    """Assistant reply: optional reasoning, then text, then tool calls (in that order)."""
    blocks: list[TextBlock | ReasoningBlock | ScriptedToolCall] = []
    if reasoning is not None:
        blocks.append(
            reasoning if isinstance(reasoning, ReasoningBlock) else ReasoningBlock(text=reasoning)
        )
    if text is not None:
        blocks.append(TextBlock(text=text))
    blocks.extend(tool_calls)
    return ScriptedReply(
        blocks=blocks,
        stop_reason=StopReason(stop) if stop is not None else None,
        usage=usage,
        model=model,
        request_id=request_id,
        service_tier=service_tier,
        interrupt_after=interrupt_after,
        interrupt_with=interrupt_with,
        unchecked=unchecked,
        usage_after_stop=usage_after_stop,
    )


def json_reply(value: Any, **kw: Any) -> ScriptedReply:
    """Structured-output answer (any JSON value; for invalid output use ``reply(text)``).
    A ``text=`` keyword adds model commentary before it."""
    r = reply(**kw)
    r.structured = value
    return r


def refusal(
    text: str = "I can't help with that.", *, stop: StopReason = StopReason.REFUSAL
) -> ScriptedReply:
    return reply(text, stop=stop)


def http_error(
    status: int,
    message: str = "",
    *,
    headers: Mapping[str, str] | None = None,
    body: Any = None,
    **flags: Any,
) -> ScriptedHTTPError:
    """A provider HTTP error step, e.g. ``http_error(429, headers={"retry-after": "2"})`` or
    ``http_error(200, overloaded=True)`` (an in-stream error event)."""
    return ScriptedHTTPError(status, message, headers=headers, body=body, **flags)


def expect(check: Callable[[Request], object], then: Step, description: str = "") -> _Expect:
    """Assert on the received request, then play ``then``.

    ``check`` fails the step by returning a falsy value (other than None) or by raising
    AssertionError. Returning None counts as success, so plain ``assert`` statements work.
    """
    return _Expect(
        check=check,
        then=then,
        description=description or getattr(check, "__name__", "expectation"),
    )


# ---------------------------------------------------------------------- the model


@dataclass
class _Raw:
    reply: ScriptedReply
    request: Request
    call_index: int


class ScriptedModel(LLMAdapter[Request, _Raw]):
    """Deterministic scripted adapter. See the module docstring."""

    default_provider = "scripted"

    def __init__(
        self,
        script: Iterable[Step] = (),
        *,
        model: str = "scripted-model",
        provider: str | None = None,
        capabilities: ModelCapabilities = SCRIPTED_CAPABILITIES,
        usage_hooks: Sequence[UsageHook] = (),
        chunk_size: int = 8,
        delay_s: float = 0.0,
        event_delay_s: float = 0.0,
        validate_conversation: bool = True,
        request_check: Callable[[Request], None] | None = None,
    ) -> None:
        super().__init__(
            model=model, capabilities=capabilities, provider=provider, usage_hooks=usage_hooks
        )
        self._steps: deque[Step] = deque(script)
        self.requests: list[Request] = []
        self.original_requests: list[Request] = []
        self.chunk_size = chunk_size
        self.delay_s = delay_s
        """Seconds before the provider answers (before the first stream event)."""
        self.event_delay_s = event_delay_s
        """Seconds the provider takes for each stream event."""
        self._in_check = False
        self.validate_conversation = validate_conversation
        self.request_check = request_check
        self._call_counter = 0
        self._sig_counter = 0

    # -- script management
    def add(self, *steps: Step) -> ScriptedModel:
        self._steps.extend(steps)
        return self

    @property
    def remaining(self) -> int:
        return len(self._steps)

    @property
    def calls(self) -> int:
        return len(self.requests)

    def assert_exhausted(self) -> None:
        if self._steps:
            raise AssertionError(
                f"{len(self._steps)} scripted step(s) never played: {list(self._steps)!r}"
            )

    # -- LLMAdapter hooks
    def check(self, request: Request, *, streaming: bool = False) -> None:
        self._in_check = True  # a dry check is not a call: don't record it
        try:
            super().check(request, streaming=streaming)
        finally:
            self._in_check = False

    def prepare(self, request: Request) -> Request:
        if not self._in_check:
            self.original_requests.append(request)
        return super().prepare(request)

    def _usage_of(self, raw: _Raw) -> Usage | None:
        return raw.reply.usage

    def _service_tier_of(self, raw: _Raw) -> ServiceTier | None:
        return raw.reply.service_tier

    def _check_request(self, request: Request) -> None:
        if self.request_check is not None:
            self.request_check(request)

    def _compile(self, request: Request) -> Request:
        if self.validate_conversation:
            problems = request.conversation_problems()
            if problems:
                raise BadRequestError(
                    "invalid conversation (a real provider would reject it): "
                    + "; ".join(problems),
                    status_code=400,
                )
        return request

    async def _send(self, payload: Request) -> _Raw:
        self.requests.append(payload)
        index = len(self.requests)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if not self._steps:
            raise ScriptExhausted(
                f"ScriptedModel called {index} time(s) but the script had {index - 1} step(s). "
                f"Last request:\n{_summarize(payload)}"
            )
        step: Any = self._steps.popleft()
        while True:
            if isinstance(step, _Expect):
                try:
                    ok = step.check(payload)
                except AssertionError as exc:
                    raise ScriptMismatch(
                        f"call {index}: expectation {step.description!r} failed: {exc}\n"
                        f"Request:\n{_summarize(payload)}"
                    ) from exc
                if ok is not None and not ok:
                    raise ScriptMismatch(
                        f"call {index}: expectation {step.description!r} failed.\n"
                        f"Request:\n{_summarize(payload)}"
                    )
                step = step.then
            elif isinstance(step, BaseException):
                raise step
            elif isinstance(step, ScriptedReply):
                return _Raw(reply=step, request=payload, call_index=index)
            elif callable(step):
                step = step(payload)
            else:
                raise TypeError(f"invalid script step: {step!r}")

    def _parse(self, raw: _Raw) -> Response:
        r = raw.reply
        blocks = self._render_blocks(r, raw.request)
        message = Message(role=Role.ASSISTANT, content=blocks)
        if not r.unchecked:
            _check_tool_policy(message, raw.request, raw.call_index)
        stop = r.stop_reason or (StopReason.TOOL_USE if message.tool_calls else StopReason.END_TURN)
        return Response(
            message=message,
            stop_reason=stop,
            raw_stop_reason=r.raw_stop_reason or stop.value,
            usage=r.usage or _estimate_usage(raw.request, message),
            model=r.model or self.model,
            request_id=r.request_id or f"scripted-{raw.call_index}",
            service_tier=r.service_tier,
        )

    async def _stream_events(self, payload: Request) -> AsyncIterator[StreamEvent]:
        raw = await self._send(payload)
        response = self._parse(raw)
        limit = raw.reply.interrupt_after
        for count, event in enumerate(self._events_for(response, raw.reply.usage_after_stop)):
            if limit is not None and count >= limit:
                if raw.reply.interrupt_with is not None:
                    raise raw.reply.interrupt_with
                return
            await asyncio.sleep(self.event_delay_s)
            yield event

    def _map_error(self, exc: Exception) -> LLMError | None:
        if isinstance(exc, ScriptedHTTPError):
            return error_from_status(
                exc.status, exc.message, headers=exc.headers, body=exc.body, **exc.flags
            )
        return None

    # -- helpers
    def _next_id(self) -> str:
        self._call_counter += 1
        return f"call_{self._call_counter}"

    def _render_blocks(self, r: ScriptedReply, request: Request) -> list[Any]:
        blocks: list[Any] = []
        for b in r.blocks:
            if isinstance(b, ScriptedToolCall):
                blocks.append(
                    ToolCallBlock(
                        id=b.id or self._next_id(),
                        name=b.name,
                        arguments=b.arguments,
                        arguments_text=b.arguments_text or dumps_json(b.arguments),
                        provider=self.provider,
                        raw=b.raw,
                    )
                )
                continue
            if isinstance(b, ReasoningBlock) and b.raw is None:
                self._sig_counter += 1
                b = b.model_copy(update={"raw": {"signature": f"sig-{self._sig_counter}"}})
            blocks.append(b.model_copy(update={"provider": self.provider}))
        if r.structured is not _UNSET:
            # What a real model answers for the schema it was sent: wrapped as
            # {"value": ...} exactly when the base class wrapped the schema.
            value = {"value": r.structured} if request.output_wrapped else r.structured
            if any(t.name == STRUCTURED_OUTPUT_TOOL_NAME for t in request.tools):
                args = value if isinstance(value, dict) else {"value": value}
                blocks.append(
                    ToolCallBlock(
                        id=self._next_id(),
                        name=STRUCTURED_OUTPUT_TOOL_NAME,
                        arguments=args,
                        arguments_text=dumps_json(args),
                        provider=self.provider,
                    )
                )
            else:
                blocks.append(TextBlock(text=json.dumps(value), provider=self.provider))
        return blocks

    def _events_for(
        self, response: Response, usage_after_stop: bool = False
    ) -> Iterable[StreamEvent]:
        n = self.chunk_size
        yield MessageStart(
            provider=self.provider,
            model=response.model,
            request_id=response.request_id,
            service_tier=response.service_tier,
        )
        u = response.usage
        yield UsageUpdate(
            usage=Usage(
                input_tokens=u.input_tokens,
                cache_read_tokens=u.cache_read_tokens,
                cache_write_tokens=u.cache_write_tokens,
                cache_write_long_tokens=u.cache_write_long_tokens,
            )
        )
        for i, block in enumerate(response.message.content):
            if isinstance(block, TextBlock):
                yield BlockStart(index=i, kind="text")
                for part in _chunks(block.text, n):
                    yield TextDelta(index=i, text=part)
            elif isinstance(block, ReasoningBlock):
                yield BlockStart(index=i, kind="reasoning", redacted=block.redacted)
                for part in _chunks(block.text, n):
                    yield ReasoningDelta(index=i, text=part)
            elif isinstance(block, ToolCallBlock):
                yield BlockStart(
                    index=i, kind="tool_call", tool_call_id=block.id, tool_name=block.name
                )
                for part in _chunks(block.arguments_text or dumps_json(block.arguments), n):
                    yield ToolCallArgsDelta(index=i, delta=part)
            yield BlockEnd(index=i, provider=block.provider, raw=block.raw)
        stop = MessageStop(
            stop_reason=response.stop_reason,
            raw_stop_reason=response.raw_stop_reason,
            usage_follows=usage_after_stop,
        )
        if usage_after_stop:
            yield stop
            yield UsageUpdate(usage=u)
        else:
            yield UsageUpdate(usage=u)
            yield stop


def _check_tool_policy(message: Message, request: Request, index: int) -> None:
    """Fail loudly if a real model could not have produced ``message`` for ``request``."""
    calls = message.tool_calls
    names = [c.name for c in calls]
    choice = request.tool_choice
    problems: list[str] = []
    declared = {t.name for t in request.tools}
    undeclared = [n for n in names if n not in declared]
    if undeclared:
        problems.append(f"calls undeclared tools {undeclared}")
    if choice is not None and choice.mode == "none" and calls:
        problems.append(f"makes tool calls {names} under tool_choice='none'")
    if choice is not None and choice.mode == "required" and not calls:
        problems.append("makes no tool call under tool_choice='required'")
    if choice is not None and choice.mode == "tool" and choice.name not in names:
        problems.append(f"does not call {choice.name!r} forced by tool_choice")
    if request.parallel_tool_calls is False and len(calls) > 1:
        problems.append(f"makes {len(calls)} tool calls under parallel_tool_calls=False")
    if problems:
        raise ScriptMismatch(
            f"call {index}: the scripted reply is impossible for this request: "
            + "; ".join(problems)
            + ". Use reply(..., unchecked=True) if that is deliberate."
        )


def _chunks(text: str, n: int) -> list[str]:
    return [text[i : i + n] for i in range(0, len(text), n)] if text else []


def _estimate_usage(request: Request, message: Message) -> Usage:
    req_chars = (
        len(request.system or "")
        + sum(len(dumps_json(m.model_dump(mode="json"))) for m in request.messages)
        + sum(len(dumps_json(t.model_dump(mode="json"))) for t in request.tools)
    )
    reasoning_chars = sum(len(b.text) for b in message.reasoning)
    out_chars = (
        len(message.text)
        + reasoning_chars
        + sum(len(dumps_json(c.arguments)) + len(c.name) for c in message.tool_calls)
    )
    return Usage(
        input_tokens=max(1, math.ceil(req_chars / 4)),
        output_tokens=max(1, math.ceil(out_chars / 4)),
        reasoning_tokens=math.ceil(reasoning_chars / 4),
    )


def _summarize(request: Request) -> str:
    lines = []
    if request.system:
        lines.append(f"  system: {request.system[:120]!r}")
    if request.tools:
        lines.append(f"  tools: {[t.name for t in request.tools]}")
    for i, m in enumerate(request.messages):
        kinds = ",".join(b.type for b in m.content)
        lines.append(f"  [{i}] {m.role.value} ({kinds}): {m.text[:120]!r}")
    return "\n".join(lines) or "  <empty>"
