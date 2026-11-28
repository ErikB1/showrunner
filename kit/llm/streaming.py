"""Typed stream events and the accumulator that turns them into a :class:`Response`.

Event protocol
--------------
A public ``LLMAdapter.stream(request)`` yields, in order::

    MessageStart?                       (once, first; optional)
    ( BlockStart | TextDelta | ReasoningDelta | ToolCallArgsDelta | BlockEnd | UsageUpdate )*
    MessageStop                         (once: the provider signalled the end)
    MessageEnd                          (once, last: the complete, validated Response)

and possibly a ``StreamRestart`` in the middle (see below).

Blocks are addressed by an ``index`` chosen by the adapter (typically the
provider's own block / part / tool-call index). Indices need not be contiguous;
the final content is the blocks in ascending index order, minus blocks dropped
when the message is built (empty text blocks), so an index is an ordering key,
not necessarily the final position.

* ``BlockStart(index, kind, ...)`` opens a block. For ``kind="tool_call"`` it
  carries the call ``id`` and ``name`` (this is the "tool-call start" event).
  ``TextDelta``/``ReasoningDelta`` at an index with no ``BlockStart`` open a
  text/reasoning block implicitly (OpenAI Chat streams have no block starts).
* ``TextDelta`` / ``ReasoningDelta`` / ``ToolCallArgsDelta`` append text /
  reasoning text / raw JSON-argument fragments.
* ``BlockEnd(index, provider, raw)`` closes a block (the "tool-call end" for
  tool calls) and attaches the provider's raw payload (e.g. the Anthropic
  thinking ``signature`` that arrives as a delta, assembled by the adapter).
  Blocks without an explicit end are closed when the message ends.
* ``UsageUpdate(usage)`` carries the adapter's **complete cumulative usage so
  far**; the latest one wins. Providers report usage piecemeal (Anthropic:
  input at start, output at the end; Gemini: cached-token counts possibly only
  in later chunks), so adapters feed the provider's raw counts into a
  :class:`UsageTracker` and emit its derived snapshot. Deriving after merging
  matters: ``input_tokens`` is "prompt minus cached", and a field-wise max of
  derived values would overcount when the cached count arrives late.
* ``MessageStop(stop_reason)`` is emitted by adapters when the provider says
  the message is complete. A stream that ends without it is broken
  (:class:`~kit.llm.errors.StreamInterruptedError`). ``UsageUpdate`` may still
  follow it (OpenAI sends usage in a chunk after the ``finish_reason`` chunk):
  set ``MessageStop(usage_follows=True)`` when the provider will report usage
  after the stop marker. If the stream then ends without a ``UsageUpdate``, the
  response still builds, but its usage is incomplete
  (:attr:`StreamAccumulator.usage_incomplete`) and the call is recorded with
  ``partial=True``.
* ``service_tier`` (the pricing tier the provider served the call on) may be
  set on ``MessageStart`` and/or ``MessageStop``; the latest non-None value
  wins (Anthropic reports it in ``usage.service_tier``, OpenAI on chunks).
* Empty text blocks without ``raw`` are dropped when the message is built
  (see ``kit.llm.types``, rule 4).
* Violations of this protocol (a delta for an unopened tool call, a tool call
  without id or name, a delta of the wrong kind, ...) raise
  :class:`StreamProtocolError`; the adapter base class reports them as
  :class:`~kit.llm.errors.AdapterError` (an adapter bug: no fallback).
* ``MessageEnd(response)`` is emitted only by the adapter base class, after
  accumulation, usage hooks and structured-output validation. Its response is
  authoritative.
* ``StreamRestart(reason)``: everything streamed so far is void; a new attempt
  follows (structured-output repair, or a router falling back mid-stream).
  Consumers rendering live output should clear it.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kit.llm.errors import StreamInterruptedError
from kit.llm.types import (
    Message,
    RawPayload,
    ReasoningBlock,
    Response,
    Role,
    ServiceTier,
    StopReason,
    TextBlock,
    ToolCallBlock,
    Usage,
)

__all__ = [
    "BlockEnd",
    "BlockStart",
    "MessageEnd",
    "MessageStart",
    "MessageStop",
    "ReasoningDelta",
    "StreamAccumulator",
    "StreamEvent",
    "StreamProtocolError",
    "StreamRestart",
    "TextDelta",
    "ToolCallArgsDelta",
    "UsageTracker",
    "UsageUpdate",
    "accumulate",
    "parse_tool_arguments",
]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MessageStart(_Event):
    type: Literal["message_start"] = "message_start"
    provider: str | None = None
    model: str | None = None
    request_id: str | None = None
    service_tier: ServiceTier | None = None


class BlockStart(_Event):
    type: Literal["block_start"] = "block_start"
    index: int
    kind: Literal["text", "reasoning", "tool_call"]
    tool_call_id: str | None = None
    tool_name: str | None = None
    redacted: bool = False
    provider: str | None = None
    raw: RawPayload = None

    @model_validator(mode="after")
    def _tool_identity(self) -> BlockStart:
        if self.kind == "tool_call" and not (self.tool_call_id and self.tool_name):
            raise ValueError("a tool_call BlockStart needs a non-empty tool_call_id and tool_name")
        return self


class TextDelta(_Event):
    type: Literal["text_delta"] = "text_delta"
    index: int
    text: str


class ReasoningDelta(_Event):
    type: Literal["reasoning_delta"] = "reasoning_delta"
    index: int
    text: str


class ToolCallArgsDelta(_Event):
    type: Literal["tool_call_args_delta"] = "tool_call_args_delta"
    index: int
    delta: str
    """A fragment of the JSON-encoded arguments object."""


class BlockEnd(_Event):
    type: Literal["block_end"] = "block_end"
    index: int
    provider: str | None = None
    raw: RawPayload = None
    """If set, replaces the block's raw payload."""


class UsageUpdate(_Event):
    type: Literal["usage"] = "usage"
    usage: Usage


class MessageStop(_Event):
    type: Literal["message_stop"] = "message_stop"
    stop_reason: StopReason
    raw_stop_reason: str | None = None
    service_tier: ServiceTier | None = None
    usage_follows: bool = False
    """The provider reports (final) usage after the stop marker (OpenAI ``include_usage``)."""


class MessageEnd(_Event):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)
    type: Literal["message_end"] = "message_end"
    response: Response


class StreamRestart(_Event):
    type: Literal["stream_restart"] = "stream_restart"
    reason: str


StreamEvent = Annotated[
    MessageStart
    | BlockStart
    | TextDelta
    | ReasoningDelta
    | ToolCallArgsDelta
    | BlockEnd
    | UsageUpdate
    | MessageStop
    | MessageEnd
    | StreamRestart,
    Field(discriminator="type"),
]


class StreamProtocolError(ValueError):
    """The event sequence violates the stream protocol (an adapter bug)."""


@dataclass
class UsageTracker:
    """Derives canonical :class:`Usage` from a provider's raw, piecemeal counts.

    Feed it the provider's own numbers as they arrive (each call may give any
    subset; ``None`` = not reported in this chunk); it keeps the latest value
    per raw field and derives the canonical usage *after* merging::

        tracker = UsageTracker(input_includes_cache=True, output_includes_reasoning=False)
        tracker.update(input=prompt_token_count, cache_read=cached_content_token_count,
                       output=candidates_token_count, reasoning=thoughts_token_count)
        yield UsageUpdate(usage=tracker.usage())

    ``input_includes_cache``: the provider's input count includes cache reads
    and writes (OpenAI, Gemini) rather than excluding them (Anthropic).
    ``output_includes_reasoning``: the provider's output count already includes
    reasoning tokens (OpenAI, Anthropic) rather than reporting them separately
    (Gemini ``thoughtsTokenCount``). Use the same tracker in ``_parse`` so
    streamed and non-streamed usage are derived identically. Input billed at the
    normal rate that a provider reports separately goes into ``input`` (e.g. Gemini
    ``toolUsePromptTokenCount``: add it to ``promptTokenCount``).
    """

    input_includes_cache: bool
    output_includes_reasoning: bool
    _raw: dict[str, int] = field(default_factory=dict)

    def update(
        self,
        *,
        input: int | None = None,  # noqa: A002 - mirrors provider vocabulary
        cache_read: int | None = None,
        cache_write: int | None = None,
        cache_write_long: int | None = None,
        output: int | None = None,
        reasoning: int | None = None,
    ) -> Usage:
        values = {
            "input": input,
            "cache_read": cache_read,
            "cache_write": cache_write,
            "cache_write_long": cache_write_long,
            "output": output,
            "reasoning": reasoning,
        }
        for key, value in values.items():
            if value is not None:
                self._raw[key] = value
        return self.usage()

    def usage(self) -> Usage:
        r = self._raw
        cache_read = r.get("cache_read", 0)
        cache_write = r.get("cache_write", 0)
        cache_write_long = r.get("cache_write_long", 0)
        input_tokens = r.get("input", 0)
        if self.input_includes_cache:
            input_tokens -= cache_read + cache_write + cache_write_long
        reasoning = r.get("reasoning", 0)
        output = r.get("output", 0)
        if not self.output_includes_reasoning:
            output += reasoning
        return Usage(
            input_tokens=max(0, input_tokens),
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cache_write_long_tokens=cache_write_long,
            output_tokens=output,
            reasoning_tokens=reasoning,
        )


@dataclass
class _Building:
    kind: Literal["text", "reasoning", "tool_call"]
    parts: list[str] = field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    redacted: bool = False
    provider: str | None = None
    raw: Any = None


class StreamAccumulator:
    """Folds stream events into a :class:`Response`.

    >>> acc = StreamAccumulator()
    >>> for ev in events: acc.add(ev)       # doctest: +SKIP
    >>> response = acc.build()              # doctest: +SKIP

    If a ``MessageEnd`` was seen, :meth:`build` returns its response unchanged.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._blocks: dict[int, _Building] = {}
        self._usage = Usage()
        self._stop: MessageStop | None = None
        self._start: MessageStart | None = None
        self._final: Response | None = None
        self.events_seen = 0
        self._usage_after_stop = False

    @property
    def service_tier(self) -> ServiceTier | None:
        """The latest service tier reported so far (for partial-usage records)."""
        if self._stop is not None and self._stop.service_tier is not None:
            return self._stop.service_tier
        return self._start.service_tier if self._start is not None else None

    @property
    def usage_incomplete(self) -> bool:
        """The adapter announced usage after the stop marker and none arrived."""
        return self._stop is not None and self._stop.usage_follows and not self._usage_after_stop

    @property
    def usage(self) -> Usage:
        """The latest usage snapshot seen so far (for partial-usage reporting)."""
        return self._usage

    @property
    def request_id(self) -> str | None:
        return self._start.request_id if self._start else None

    def add(self, event: Any) -> None:
        """Fold one event in. Raises :class:`StreamProtocolError` on a protocol violation."""
        self.events_seen += 1
        match event:
            case MessageStart():
                self._start = event
            case BlockStart():
                self._blocks[event.index] = _Building(
                    kind=event.kind,
                    tool_call_id=event.tool_call_id,
                    tool_name=event.tool_name,
                    redacted=event.redacted,
                    provider=event.provider,
                    raw=event.raw,
                )
            case TextDelta():
                self._open(event.index, "text").parts.append(event.text)
            case ReasoningDelta():
                self._open(event.index, "reasoning").parts.append(event.text)
            case ToolCallArgsDelta():
                b = self._blocks.get(event.index)
                if b is None or b.kind != "tool_call":
                    raise StreamProtocolError(
                        f"ToolCallArgsDelta for index {event.index} without a tool_call BlockStart"
                    )
                b.parts.append(event.delta)
            case BlockEnd():
                b = self._blocks.get(event.index)
                if b is None:
                    raise StreamProtocolError(f"BlockEnd for unknown block index {event.index}")
                if event.provider is not None:
                    b.provider = event.provider
                if event.raw is not None:
                    b.raw = event.raw
            case UsageUpdate():
                self._usage = event.usage
                if self._stop is not None:
                    self._usage_after_stop = True
            case MessageStop():
                self._stop = event
            case MessageEnd():
                self._final = event.response
            case StreamRestart():
                self.reset()
            case _:
                raise StreamProtocolError(f"not a stream event: {event!r}")

    def _open(self, index: int, kind: Literal["text", "reasoning"]) -> _Building:
        b = self._blocks.get(index)
        if b is None:
            b = self._blocks[index] = _Building(kind=kind)
        elif b.kind != kind:
            raise StreamProtocolError(f"{kind} delta for index {index}, which is a {b.kind} block")
        return b

    def build(self, *, provider: str | None = None, model: str | None = None) -> Response:
        """Assemble the response. Raises StreamInterruptedError if the stream never stopped."""
        if self._final is not None:
            return self._final
        if self._stop is None:
            raise StreamInterruptedError(
                "stream ended before the provider signalled the end of the message",
                provider=provider,
                model=model,
            )
        content: list[Any] = []
        for idx in sorted(self._blocks):
            b = self._blocks[idx]
            text = "".join(b.parts)
            if b.kind == "text":
                if text == "" and b.raw is None:
                    continue  # empty text block: normalised away (types rule 4)
                content.append(TextBlock(text=text, provider=b.provider, raw=b.raw))
            elif b.kind == "reasoning":
                content.append(
                    ReasoningBlock(text=text, redacted=b.redacted, provider=b.provider, raw=b.raw)
                )
            else:
                if not (b.tool_call_id and b.tool_name):
                    raise StreamProtocolError(f"tool call at index {idx} has no id or name")
                args, invalid = parse_tool_arguments(text)
                content.append(
                    ToolCallBlock(
                        id=b.tool_call_id,
                        name=b.tool_name,
                        arguments=args,
                        invalid_arguments=invalid,
                        arguments_text=text,
                        provider=b.provider,
                        raw=b.raw,
                    )
                )
        start = self._start
        tier = self._stop.service_tier or (start.service_tier if start else None)
        return Response(
            message=Message(role=Role.ASSISTANT, content=content),
            stop_reason=self._stop.stop_reason,
            raw_stop_reason=self._stop.raw_stop_reason,
            usage=self._usage,
            provider=(start.provider if start and start.provider else provider) or "",
            model=(start.model if start and start.model else model) or "",
            request_id=start.request_id if start else None,
            service_tier=tier or "standard",
        )


def parse_tool_arguments(text: str) -> tuple[dict[str, Any], str | None]:
    """Parse JSON tool arguments. Returns ``(args, None)`` or ``({}, raw_text)`` if invalid.

    Empty text means no arguments (``{}``). Adapters use this for non-streamed
    responses too, so invalid arguments are handled identically everywhere.
    """
    if not text.strip():
        return {}, None
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}, text
    if not isinstance(value, dict):
        return {}, text
    return value, None


async def accumulate(events: AsyncIterable[Any]) -> Response:
    """Consume a whole event stream and return its final response."""
    acc = StreamAccumulator()
    async for ev in events:
        acc.add(ev)
    return acc.build()
