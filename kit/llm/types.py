"""Canonical, provider-neutral types for LLM calls.

Every caller in the repo (agents, stages, evals) speaks these types only; each
adapter compiles them to its provider's wire format and parses the answer back.
No provider vocabulary appears here except inside the opaque ``raw`` fields.

Message / role model
--------------------
* ``Request.system`` holds the system prompt. There is **no system role** in
  ``messages``.
* Roles are ``user``, ``assistant`` and ``tool``.
* **Tool results live in ``tool``-role messages**, which contain only
  :class:`ToolResultBlock` s (one or more; parallel calls are answered in a
  single tool message). Adapters map this: Anthropic merges a tool message into
  a ``user`` message of ``tool_result`` blocks (merging with an adjacent user
  message if needed); the OpenAI-compatible adapter (Chat Completions, see
  below) splits it into one ``role="tool"`` message per result; Gemini sends a
  ``user`` content with ``functionResponse`` parts.
* A request's conversation must be well formed (:meth:`Request.validate_conversation`):
  it starts with a user message, and every assistant tool call is answered by
  the very next (tool) message, with matching ids and no extra results.
* Allowed blocks per role (enforced by validation):

  ==========  =====================================================
  user        text, image
  assistant   text, reasoning, tool_call
  tool        tool_result (whose content may hold text and image)
  ==========  =====================================================

Lossless provider round trip (``provider`` + ``raw``)
------------------------------------------------------
Every content block carries ``provider`` (the *raw-compatibility domain* that
produced it, e.g. ``"anthropic"``, ``"openai"``, ``"gemini"``, ``"ollama"``)
and ``raw`` (an opaque, JSON-compatible copy of the provider's own
representation of that block: an Anthropic ``thinking`` block with its
``signature``, a ``redacted_thinking`` block, a Gemini part with its
``thoughtSignature``, an OpenRouter ``reasoning_details`` entry, ...).

The provider id is chosen **per adapter instance** (one OpenAI-compatible
adapter class serves ``openai``, ``openrouter``, ``ollama``, ``vllm``).

Rules, shared by every adapter:

1. When parsing, an adapter sets ``provider`` to its own id and stores in
   ``raw`` everything it needs to send the block back (dump SDK objects with
   ``model_dump(mode="json")`` so ``raw`` survives JSON serialisation, e.g.
   through the LangGraph checkpointer).
2. When compiling, a block whose ``provider`` equals the adapter's provider id
   is sent from ``raw`` when present, **converted to the provider's request
   shape**: a response object's dump is not always a valid request object
   (Anthropic ``ToolUseBlock`` dumps ``caller: null`` / ``toolset_name: null``;
   Ollama tool calls carry a response-only ``index``). Drop ``None`` values
   and response-only keys (e.g. ``model_dump(mode="json", exclude_none=True)``
   or an allowlist of request keys). What is guaranteed is a *semantically
   equivalent* provider payload that keeps every replay-critical artifact
   (signatures, encrypted content) unchanged, not byte-for-byte identity.
3. Blocks from a *different* provider are normalised by the adapter base class
   before the subclass sees them (:func:`strip_foreign_raw`):

   * ``reasoning`` blocks are **dropped**: another vendor's reasoning (often
     encrypted or signed) cannot be replayed, and replaying it as plain text
     would change the conversation's meaning;
   * on every other block, ``raw`` and ``provider`` are cleared, and the block
     is sent from its canonical fields (``text``, ``arguments``, ...).

   Blocks with ``provider=None`` (authored by our code or a user) are always
   sent from canonical fields, except ``ReasoningBlock`` s with
   ``provider=None``: no provider can replay unsigned reasoning, so they are
   dropped like foreign reasoning.

4. **Empty text blocks** (``TextBlock(text="")`` without ``raw``) are
   normalised away at the base-class boundary: dropped from parsed and
   streamed responses and from every outgoing request (including tool-result
   content), and an assistant message left empty is dropped from outgoing
   history. Providers do return them (Ollama ``"content": ""`` next to tool
   calls, Anthropic ``end_turn`` with no content), but several reject them on
   input. A signature that a provider attaches to an empty-text part (Gemini,
   last stream chunk) must be represented as ``ReasoningBlock(text="",
   raw=part)``, never as an empty text block.
5. Tool-call ids: an adapter whose provider may omit ids (Gemini
   ``FunctionCall.id`` is optional) synthesises a deterministic, non-empty id
   (e.g. from the response id and the part index, identical in ``_parse`` and
   the stream) and does not send a synthetic id back where the provider
   matches calls by name/order. Ids from a foreign provider may violate the
   target's id format (Anthropic: ``^[a-zA-Z0-9_-]+$``); the adapter maps them
   deterministically when compiling, applying the same mapping to the call and
   to its result.

   Some providers *require* their own artifacts in a tool loop (Anthropic
   *manual* extended thinking: the final assistant turn must start with a
   thinking block; adaptive thinking relaxes this; Gemini: thought signatures
   on the current turn's function calls). What an adapter does when
   such history came from another provider (router fallback mid-loop) is part
   of the adapter contract; see ``kit/llm/adapters/base.py``.

One provider id per provider API, never per model: ``raw`` compatibility is keyed
by provider id, and all models behind one API share it (``"anthropic"`` for every
Claude model). When a conversation moves between models of one provider (tiering,
fallback), own-provider turns are still sent back exactly as received, and the
provider API itself discards reasoning the current model cannot use (Anthropic
documents this: a thinking block another model or account cannot use is dropped
by the API, never an error). Splitting ids per model would make ``prepare()``
strip the other model's turns from the *middle* of the history, and the gap
invalidates every later thinking block (Anthropic's prefix check), so don't.
The same id is what the price table keys on, together with the model.

Append-only history: within a conversation, every own-provider assistant turn
is replayed exactly as it was received (see the adapter contract in
``kit/llm/adapters/base.py``), and ``Request.system`` / ``Request.tools`` stay
stable. Changing instructions or tools mid-conversation is **not supported**
yet: on Claude models it invalidates all earlier thinking. (A mid-conversation
instruction channel may be added with the context/compaction work.)

Reasoning per provider
----------------------
* Anthropic: ``thinking`` / ``redacted_thinking`` blocks, replayed from ``raw``.
* Gemini: thought summaries (``thought: true`` parts) and ``thoughtSignature``
  on parts (often on function-call parts), replayed from ``raw``.
* OpenAI-compatible adapter (**Chat Completions**, the common denominator of
  OpenAI, OpenRouter, Ollama and vLLM): reasoning text arrives, if at all, in
  host-specific extra fields of the message / stream delta: Ollama
  ``reasoning``, vLLM ``reasoning_content``, OpenRouter ``reasoning`` plus
  ``reasoning_details``. OpenAI itself returns no reasoning content on Chat
  Completions (only ``reasoning_tokens``), so it cannot be carried across
  turns. Reasoning is sent back only where the host documents accepting it
  (e.g. OpenRouter ``reasoning_details``); elsewhere it is kept in history but
  not sent. ``ModelCapabilities.reasoning_replay`` declares which is the case.
  A Responses-API mode for OpenAI proper (``store=false`` +
  ``include=["reasoning.encrypted_content"]``, which makes OpenAI reasoning
  replayable) is a possible later addition, out of scope for now.

Provider-executed tools are unsupported
---------------------------------------
Server-side / provider-executed tool blocks (Anthropic ``server_tool_use`` and
``*_tool_result``, Gemini ``executable_code`` / ``code_execution_result``,
...) have no canonical block type. Adapters never enable those tools; if a
provider returns such a block anyway, the adapter raises
:class:`~kit.llm.errors.AdapterError` (no fallback). Consequently
``StopReason.PAUSE`` (Anthropic ``pause_turn``, which only occurs with server
tools) is never a final answer.

Static types vs. runtime conveniences
-------------------------------------
Fields are typed strictly so consumers never narrow unions (``Message.content`` is
always ``list[ContentBlock]``, ``Request.output_schema`` always ``OutputSchema | None``).
Validation also *accepts* shorthands at runtime (a ``str`` for content, a Pydantic class
or JSON-Schema dict for ``output_schema``, a ``str`` for ``tool_choice``), useful for
YAML/dynamic input; typed code should use the constructors instead:
``Message.user/assistant/tool``, ``ToolResultBlock.of``, ``OutputSchema.from_model`` /
``from_json_schema``, ``ToolChoice.auto/none/required/tool``.

Use one provider id per raw-compatible family: an OpenAI-compatible adapter
pointed at Ollama must use ``"ollama"``, not ``"openai"``.
"""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import re
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

__all__ = [
    "EFFORT_LEVELS",
    "STRUCTURED_OUTPUT_TOOL_NAME",
    "AssistantBlock",
    "CacheBreakpoint",
    "CacheHints",
    "ContentBlock",
    "Effort",
    "ImageBlock",
    "Message",
    "OutputSchema",
    "RawPayload",
    "ReasoningBlock",
    "Request",
    "Response",
    "Role",
    "ServiceTier",
    "StopReason",
    "StrictSchemaError",
    "TextBlock",
    "ToolCallBlock",
    "ToolChoice",
    "ToolResultBlock",
    "ToolSpec",
    "Usage",
    "drop_empty_text",
    "dumps_json",
    "strict_json_schema",
    "strip_foreign_raw",
    "strip_foreign_raw_with_index",
]

#: Name of the synthetic tool used when a model's structured-output mode is
#: ``forced_tool``. Callers must not define a tool with this name.
STRUCTURED_OUTPUT_TOOL_NAME = "emit_structured_output"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


def _json_compatible(value: Any) -> Any:
    if value is not None:
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "raw must be JSON-compatible; dump SDK objects with model_dump(mode='json')"
            ) from exc
    return value


RawPayload = Annotated[Any, AfterValidator(_json_compatible)]
"""Opaque provider payload. Typed ``Any`` for convenience; validated to be JSON-compatible
(so it survives checkpointing and serialisation unchanged)."""


# =========================================================================== content blocks


class _BlockBase(_Model):
    provider: str | None = None
    """Raw-compatibility domain that produced ``raw`` (None = authored locally)."""
    raw: RawPayload = None
    """Opaque, JSON-compatible provider representation of this block, for lossless replay."""


class TextBlock(_BlockBase):
    type: Literal["text"] = "text"
    text: str


class ImageBlock(_BlockBase):
    """An input image, either inline base64 ``data`` or a ``url`` (exactly one)."""

    type: Literal["image"] = "image"
    media_type: str | None = None
    """MIME type, e.g. ``image/png``. Required with ``data``."""
    data: str | None = None
    """Base64-encoded bytes (no ``data:`` prefix)."""
    url: str | None = None

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        if (self.data is None) == (self.url is None):
            raise ValueError("ImageBlock needs exactly one of `data` or `url`")
        if self.data is not None and not self.media_type:
            raise ValueError("ImageBlock with inline `data` needs `media_type`")
        if self.data is not None:
            try:
                base64.b64decode(self.data, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("ImageBlock.data is not valid base64") from exc
        return self

    @classmethod
    def from_bytes(cls, data: bytes, media_type: str) -> ImageBlock:
        return cls(data=base64.b64encode(data).decode("ascii"), media_type=media_type)

    @classmethod
    def from_path(cls, path: str | Path, media_type: str | None = None) -> ImageBlock:
        p = Path(path)
        mt = media_type or mimetypes.guess_type(p.name)[0]
        if not mt:
            raise ValueError(f"cannot guess media type of {p}")
        return cls.from_bytes(p.read_bytes(), mt)

    def bytes(self) -> bytes:
        if self.data is None:
            raise ValueError("ImageBlock is a URL reference; no inline bytes")
        return base64.b64decode(self.data)


class ToolCallBlock(_BlockBase):
    """A tool invocation requested by the model.

    ``arguments`` is always a JSON object. If the model produced arguments that
    are not a valid JSON object, the adapter sets ``arguments={}`` and puts the
    raw text in ``invalid_arguments``; the tool executor must then return an
    error result to the model instead of running the tool.
    """

    type: Literal["tool_call"] = "tool_call"
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    invalid_arguments: str | None = None
    arguments_text: str | None = None
    """The arguments exactly as the provider sent them (a JSON string), when the
    provider sends a string (OpenAI, streamed deltas). Informational; adapters
    compile from ``arguments`` (or ``raw``)."""


class ToolResultBlock(_BlockBase):
    """The result of one tool call. Lives in a ``tool``-role message."""

    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str | None = None
    """Name of the tool that was called. Gemini requires it on the wire; the
    tool executor always sets it. Adapters that need it may also recover it
    from the matching :class:`ToolCallBlock` earlier in the history."""
    content: list[Annotated[TextBlock | ImageBlock, Field(discriminator="type")]] = Field(
        default_factory=list
    )
    is_error: bool = False

    @field_validator("content", mode="before")
    @classmethod
    def _str_content(cls, v: Any) -> Any:
        if isinstance(v, str):
            return [TextBlock(text=v)]
        return v

    @classmethod
    def of(
        cls,
        call: ToolCallBlock,
        content: str | list[TextBlock | ImageBlock],
        *,
        is_error: bool = False,
    ) -> ToolResultBlock:
        """The result answering ``call`` (copies its id and name)."""
        blocks: list[TextBlock | ImageBlock] = (
            [TextBlock(text=content)] if isinstance(content, str) else list(content)
        )
        return cls(tool_call_id=call.id, name=call.name, content=blocks, is_error=is_error)

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.content if isinstance(b, TextBlock))


class ReasoningBlock(_BlockBase):
    """Model reasoning ("thinking"). ``text`` is the visible reasoning or summary (may be
    empty); ``redacted`` marks encrypted/withheld reasoning that exists only in ``raw``."""

    type: Literal["reasoning"] = "reasoning"
    text: str = ""
    redacted: bool = False


ContentBlock = Annotated[
    TextBlock | ImageBlock | ToolCallBlock | ToolResultBlock | ReasoningBlock,
    Field(discriminator="type"),
]
AssistantBlock = TextBlock | ReasoningBlock | ToolCallBlock

_ALLOWED: dict[str, tuple[str, ...]] = {
    "user": ("text", "image"),
    "assistant": ("text", "reasoning", "tool_call"),
    "tool": ("tool_result",),
}


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Message(_Model):
    """One conversation turn. ``content`` may be given as a plain string (→ one TextBlock)."""

    role: Role
    content: list[ContentBlock]

    @field_validator("content", mode="before")
    @classmethod
    def _str_content(cls, v: Any) -> Any:
        if isinstance(v, str):
            return [TextBlock(text=v)]
        return v

    @model_validator(mode="after")
    def _check_blocks(self) -> Self:
        allowed = _ALLOWED[self.role.value]
        for block in self.content:
            if block.type not in allowed:
                raise ValueError(
                    f"{block.type!r} block not allowed in a {self.role.value!r} message "
                    f"(allowed: {', '.join(allowed)})"
                )
        if self.role is Role.TOOL and not self.content:
            raise ValueError("a tool message needs at least one tool_result block")
        return self

    # -- constructors
    @classmethod
    def user(cls, *content: str | TextBlock | ImageBlock) -> Message:
        return cls(role=Role.USER, content=[_coerce(c) for c in content])

    @classmethod
    def assistant(cls, *content: str | TextBlock | ReasoningBlock | ToolCallBlock) -> Message:
        return cls(role=Role.ASSISTANT, content=[_coerce(c) for c in content])

    @classmethod
    def tool(cls, *results: ToolResultBlock) -> Message:
        """A tool-role message answering one or more tool calls."""
        return cls(role=Role.TOOL, content=list(results))

    # -- views
    @property
    def text(self) -> str:
        """Concatenated text of all TextBlocks (reasoning excluded)."""
        return "".join(b.text for b in self.content if isinstance(b, TextBlock))

    @property
    def tool_calls(self) -> list[ToolCallBlock]:
        return [b for b in self.content if isinstance(b, ToolCallBlock)]

    @property
    def tool_results(self) -> list[ToolResultBlock]:
        return [b for b in self.content if isinstance(b, ToolResultBlock)]

    @property
    def reasoning(self) -> list[ReasoningBlock]:
        return [b for b in self.content if isinstance(b, ReasoningBlock)]

    @property
    def images(self) -> list[ImageBlock]:
        out: list[ImageBlock] = []
        for b in self.content:
            if isinstance(b, ImageBlock):
                out.append(b)
            elif isinstance(b, ToolResultBlock):
                out.extend(c for c in b.content if isinstance(c, ImageBlock))
        return out


def _coerce(c: Any) -> Any:
    return TextBlock(text=c) if isinstance(c, str) else c


# =========================================================================== request


_TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class ToolSpec(_Model):
    """A tool the model may call. ``parameters`` is a JSON Schema of type object."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        if not _TOOL_NAME.match(v):
            raise ValueError(f"tool name {v!r} must match {_TOOL_NAME.pattern}")
        return v

    @field_validator("parameters")
    @classmethod
    def _object_schema(cls, v: dict[str, Any]) -> dict[str, Any]:
        if v.get("type") != "object":
            raise ValueError("tool parameters must be a JSON Schema with type 'object'")
        return v


class ToolChoice(_Model):
    """How the model may use tools.

    ``auto``: may call tools or answer; ``none``: must not call tools;
    ``required``: must call at least one tool; ``tool``: must call ``name``.
    A plain string ``"auto" | "none" | "required"`` is accepted where a
    ToolChoice is expected.
    """

    mode: Literal["auto", "none", "required", "tool"] = "auto"
    name: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _from_str(cls, v: Any) -> Any:
        if isinstance(v, str):
            return {"mode": v}
        return v

    @model_validator(mode="after")
    def _name_iff_tool(self) -> Self:
        if (self.mode == "tool") != (self.name is not None):
            raise ValueError("ToolChoice.name is required for mode 'tool' and only for it")
        return self

    @classmethod
    def auto(cls) -> ToolChoice:
        return cls(mode="auto")

    @classmethod
    def none(cls) -> ToolChoice:
        return cls(mode="none")

    @classmethod
    def required(cls) -> ToolChoice:
        return cls(mode="required")

    @classmethod
    def tool(cls, name: str) -> ToolChoice:
        return cls(mode="tool", name=name)


Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
"""Provider-neutral reasoning effort. ``none`` = no reasoning. Adapters compile it to
effort levels (OpenAI ``reasoning_effort``, Anthropic ``effort``, Gemini
``thinking_level``) or to a token budget via ``ModelCapabilities.effort_budgets``."""

EFFORT_LEVELS: tuple[Effort, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
"""All levels, in increasing order."""


class OutputSchema(_Model):
    """Structured-output target. Build with :meth:`from_model` or pass a Pydantic model
    class / JSON-Schema dict wherever an OutputSchema is expected.

    The answer is always re-validated on our side (by ``model`` if given, else by
    ``json_schema`` with ``jsonschema``), with one repair retry.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str
    json_schema: dict[str, Any]
    model: type[BaseModel] | None = Field(default=None, exclude=True, repr=False)
    """The Pydantic class to validate into. **Not serialised**: after a round trip
    through JSON (e.g. the LangGraph checkpointer) it is None, validation falls back to
    ``json_schema`` and ``Response.parsed`` becomes plain JSON instead of a model
    instance. Re-attach it (``OutputSchema.from_model``) when rebuilding a request from
    a checkpoint."""
    strict: bool = True
    """Ask the provider for strict schema adherence where supported."""

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, v: Any) -> Any:
        if isinstance(v, type) and issubclass(v, BaseModel):
            return {"name": v.__name__, "json_schema": v.model_json_schema(), "model": v}
        if isinstance(v, dict) and "json_schema" not in v and "type" in v:
            title = v.get("title")
            name = re.sub(r"[^a-zA-Z0-9_-]", "_", title) if isinstance(title, str) else "output"
            return {"name": name or "output", "json_schema": v}
        return v

    @classmethod
    def from_model(cls, model: type[BaseModel], *, strict: bool = True) -> OutputSchema:
        """Schema from a Pydantic model; answers are validated into instances of it."""
        return cls(
            name=model.__name__, json_schema=model.model_json_schema(), model=model, strict=strict
        )

    @classmethod
    def from_json_schema(
        cls, schema: dict[str, Any], *, name: str = "output", strict: bool = True
    ) -> OutputSchema:
        """Schema from a JSON Schema dict; answers are validated with ``jsonschema``."""
        return cls(name=name, json_schema=schema, strict=strict)


class CacheBreakpoint(_Model):
    """Marks the end of a cacheable prefix.

    The prompt is ordered tools → system → messages. ``after="tools"`` caches
    the tool definitions; ``"system"`` caches tools + system; ``"message"``
    caches everything through ``messages[message_index]`` (negative indexes
    count from the end, so ``-1`` = the whole conversation so far).
    """

    after: Literal["tools", "system", "message"]
    message_index: int | None = None
    ttl: Literal["short", "long"] = "short"
    """``short`` ≈ minutes (provider default); ``long`` ≈ an hour where offered."""

    @model_validator(mode="after")
    def _index_iff_message(self) -> Self:
        if (self.after == "message") != (self.message_index is not None):
            raise ValueError("message_index is required for after='message' and only for it")
        return self


class CacheHints(_Model):
    """Provider-neutral prompt-caching hints.

    Explicit-cache providers (Anthropic) compile breakpoints to cache markers;
    automatic-cache providers (OpenAI, Gemini implicit) need none and may use
    ``key`` as a routing hint (OpenAI ``prompt_cache_key``). Hints never change
    the answer, so a provider without caching ignores them, unless
    ``required=True``, in which case the capability check raises
    :class:`~kit.llm.errors.UnsupportedCapability`.
    """

    breakpoints: list[CacheBreakpoint] = Field(default_factory=list)
    key: str | None = None
    required: bool = False

    @classmethod
    def prefix(
        cls,
        *,
        tools: bool = False,
        system: bool = True,
        through_message: int | None = None,
        ttl: Literal["short", "long"] = "short",
        key: str | None = None,
    ) -> CacheHints:
        """Convenience: breakpoints after tools / system / a message index."""
        bps: list[CacheBreakpoint] = []
        if tools:
            bps.append(CacheBreakpoint(after="tools", ttl=ttl))
        if system:
            bps.append(CacheBreakpoint(after="system", ttl=ttl))
        if through_message is not None:
            bps.append(CacheBreakpoint(after="message", message_index=through_message, ttl=ttl))
        return cls(breakpoints=bps, key=key)


class Request(_Model):
    """Normalised intent for one model call. Never contains provider vocabulary.

    The model is not part of the request: an adapter instance is bound to one
    model, and the router chooses adapters.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    messages: list[Message]
    system: str | None = None
    """Keep it identical across the turns of one conversation (append-only history: a
    changed system prompt invalidates earlier reasoning on some providers; changing it
    mid-conversation is not supported)."""
    tools: list[ToolSpec] = Field(default_factory=list)
    """Keep the set, order and definitions identical across the turns of one conversation
    (same reason as ``system``)."""
    tool_choice: ToolChoice | None = None
    """None = provider default (``auto`` when tools are present)."""
    parallel_tool_calls: bool | None = None
    """None = provider default; False = at most one tool call per turn; True = allow several."""
    effort: Effort | None = None
    """None = provider/model default reasoning behaviour."""
    output_schema: OutputSchema | None = None
    cache_hints: CacheHints | None = None
    max_output_tokens: int | None = Field(default=None, gt=0)
    """None = adapter default (``ModelCapabilities.default_max_output_tokens``, capped at
    ``ModelCapabilities.max_output_tokens``)."""
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, gt=0)
    stop: list[str] = Field(default_factory=list)
    seed: int | None = None
    timeout_s: float | None = Field(default=None, gt=0)
    metadata: dict[str, str] = Field(default_factory=dict)
    """Tags for our own bookkeeping (run id, stage, agent). **Not sent to the provider**;
    passed to usage hooks so the ledger can attribute cost."""

    @field_validator("output_schema", mode="before")
    @classmethod
    def _coerce_schema(cls, v: Any) -> Any:
        if v is None or isinstance(v, OutputSchema):
            return v
        return OutputSchema.model_validate(v)

    @field_validator("tool_choice", mode="before")
    @classmethod
    def _coerce_choice(cls, v: Any) -> Any:
        if isinstance(v, str):
            return ToolChoice(mode=v)  # type: ignore[arg-type]
        return v

    @model_validator(mode="after")
    def _check(self) -> Self:
        names = [t.name for t in self.tools]
        if len(set(names)) != len(names):
            raise ValueError("duplicate tool names")
        if STRUCTURED_OUTPUT_TOOL_NAME in names:
            raise ValueError(f"tool name {STRUCTURED_OUTPUT_TOOL_NAME!r} is reserved")
        choice = self.tool_choice
        if choice and choice.mode == "required" and not names:
            raise ValueError("tool_choice='required' needs at least one tool")
        if choice and choice.mode == "tool" and choice.name not in names:
            raise ValueError(f"tool_choice names unknown tool {choice.name!r}")
        return self

    def conversation_problems(self) -> list[str]:
        """Ways the conversation would be rejected by a real provider (empty = fine).

        Rules: at least one message; the first is from the user; no message has
        empty content; every assistant message with tool calls is followed
        immediately by a tool message answering exactly those calls (matching
        ids, no missing or extra results, no duplicates); every tool message
        follows such an assistant message.
        """
        problems: list[str] = []
        msgs = self.messages
        if not msgs:
            return ["the conversation is empty"]
        if msgs[0].role is not Role.USER:
            problems.append(f"the first message is from {msgs[0].role.value!r}, not 'user'")
        for i, m in enumerate(msgs):
            if not m.content:
                problems.append(f"message {i} ({m.role.value}) has no content")
            if any(_is_empty_text(b) for b in m.content):
                problems.append(f"message {i} ({m.role.value}) has an empty text block")
            if m.role is Role.TOOL:
                prev = msgs[i - 1] if i > 0 else None
                if prev is None or prev.role is not Role.ASSISTANT or not prev.tool_calls:
                    problems.append(
                        f"message {i} (tool) does not follow an assistant message with tool calls"
                    )
            calls = m.tool_calls if m.role is Role.ASSISTANT else []
            if not calls:
                continue
            call_ids = [c.id for c in calls]
            if len(set(call_ids)) != len(call_ids):
                problems.append(f"message {i} has duplicate tool call ids {call_ids}")
            nxt = msgs[i + 1] if i + 1 < len(msgs) else None
            if nxt is None or nxt.role is not Role.TOOL:
                problems.append(
                    f"message {i} has unanswered tool calls {call_ids}: the next message "
                    "must be a tool message with their results"
                )
                continue
            result_ids = [r.tool_call_id for r in nxt.tool_results]
            missing = [c for c in call_ids if c not in result_ids]
            extra = [r for r in result_ids if r not in call_ids]
            if missing:
                problems.append(f"message {i + 1} lacks results for tool calls {missing}")
            if extra:
                problems.append(f"message {i + 1} has results for unknown tool calls {extra}")
            if len(set(result_ids)) != len(result_ids):
                problems.append(f"message {i + 1} answers a tool call twice: {result_ids}")
        return problems

    def validate_conversation(self) -> None:
        """Raise ``ValueError`` listing every :meth:`conversation_problems` entry."""
        problems = self.conversation_problems()
        if problems:
            raise ValueError("invalid conversation: " + "; ".join(problems))

    _output_wrapped: bool = PrivateAttr(default=False)

    @property
    def output_wrapped(self) -> bool:
        """True on a *prepared* request whose structured-output schema the base class
        wrapped as ``{"value": ...}`` (non-object schema, and the model's mode needs an
        object root). The base class unwraps the answer exactly once. Read-only for
        adapters; never set by callers."""
        return self._output_wrapped

    def sampling_params_set(self) -> list[str]:
        """Names of sampling params this request sets (for capability checks)."""
        out = [p for p in ("temperature", "top_p", "top_k", "seed") if getattr(self, p) is not None]
        if self.stop:
            out.append("stop")
        return out


# =========================================================================== response


class StopReason(StrEnum):
    """Why generation stopped, normalised across providers."""

    END_TURN = "end_turn"
    """Natural end of the answer."""
    TOOL_USE = "tool_use"
    """The model wants tool results before continuing."""
    MAX_TOKENS = "max_tokens"
    """Hit ``max_output_tokens``; the answer is truncated."""
    STOP_SEQUENCE = "stop_sequence"
    """Hit one of ``Request.stop``."""
    REFUSAL = "refusal"
    """The model declined (Anthropic ``refusal``, OpenAI ``message.refusal``)."""
    CONTENT_FILTER = "content_filter"
    """A provider safety filter blocked or cut the output (OpenAI ``content_filter``,
    Gemini ``SAFETY`` / ``PROHIBITED_CONTENT`` ...)."""
    CONTEXT_LENGTH = "context_length"
    """Generation stopped because the context window filled up."""
    PAUSE = "pause"
    """Provider paused a turn to be continued (Anthropic ``pause_turn``). Only occurs with
    provider-executed tools, which the kit never enables; never a final answer."""
    OTHER = "other"
    """Anything else; see ``Response.raw_stop_reason``."""


class Usage(_Model):
    """Token accounting for one call, normalised for pricing.

    * ``input_tokens``: input billed at the normal rate (**excludes** cache reads and writes).
    * ``cache_read_tokens``: input served from cache (the "cached input").
    * ``cache_write_tokens``: input written to cache with the default/short TTL
      (Anthropic 5-minute cache creation).
    * ``cache_write_long_tokens``: input written to cache with a long TTL (Anthropic
      1-hour cache creation), priced differently. Disjoint from ``cache_write_tokens``.
    * ``output_tokens``: all billed output **including** reasoning tokens.
    * ``reasoning_tokens``: the part of ``output_tokens`` spent on reasoning (0 if unknown).

    Adapters derive these with :class:`kit.llm.streaming.UsageTracker` from the
    provider's own counts: Anthropic ``input_tokens`` is already uncached;
    OpenAI and Gemini report a total that includes cached tokens, so subtract
    them; Gemini reports thoughts separately from candidates, so add them to
    output.
    """

    input_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    cache_write_long_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)

    @property
    def total_input_tokens(self) -> int:
        return (
            self.input_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
            + self.cache_write_long_tokens
        )

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(**{f: getattr(self, f) + getattr(other, f) for f in Usage.model_fields})


ServiceTier = Literal["standard", "batch", "priority", "flex", "unknown"]
"""Pricing tier the provider actually served the call on (batch APIs, priority/flex tiers).

``"unknown"``: the provider reported a tier this adapter does not recognise (e.g. a newly
documented tier), or did not report one when a non-standard tier was requested. The
ledger must not price it as standard. Adapters report ``"unknown"`` rather than guessing
``"standard"``."""


class Response(_Model):
    """The canonical result of one model call (after any structured-output repair)."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    message: Message
    stop_reason: StopReason
    raw_stop_reason: str | None = None
    """The provider's own stop/finish reason string, for debugging."""
    usage: Usage = Field(default_factory=Usage)
    """Usage of this call. If a structured-output repair retry happened, the sum of
    both calls (each call is also reported separately to usage hooks)."""
    provider: str = ""
    model: str = ""
    """Model id as reported by the provider (falls back to the adapter's configured model;
    the configured id is on ``UsageRecord.model``)."""
    service_tier: ServiceTier = "standard"
    request_id: str | None = None
    latency_ms: float | None = None
    """Wall-clock time of the call(s), measured by the adapter base class."""
    repair_attempts: int = 0
    """1 if a structured-output repair retry was needed, else 0."""
    parsed: Any = Field(default=None, exclude=True)
    """Validated structured output (Pydantic instance, or JSON value for dict schemas).
    Not serialised."""
    raw: RawPayload = None
    """Optional provider response dump, for debugging only. Never sent back."""
    original_message: Message | None = None
    """Set when the base class rewrote the message's *structure* (forced-tool structured
    output): the assistant message exactly as the provider returned it, including the
    synthetic tool call with its ``raw`` and any suppressed text. Not set when only a text
    block's ``text`` was unwrapped (a wrapped native schema): that block's ``raw`` still
    holds the provider's text. Not meant to be put in history."""

    @model_validator(mode="after")
    def _assistant(self) -> Self:
        if self.message.role is not Role.ASSISTANT:
            raise ValueError("Response.message must be an assistant message")
        return self

    @property
    def text(self) -> str:
        return self.message.text

    @property
    def tool_calls(self) -> list[ToolCallBlock]:
        return self.message.tool_calls


# =========================================================================== helpers


def strip_foreign_raw(messages: list[Message], provider: str) -> list[Message]:
    """Normalise history for ``provider`` (see module docstring, rule 3).

    Drops reasoning blocks produced by another provider and clears
    ``provider``/``raw`` on other foreign blocks (including blocks nested in
    tool results). Blocks from ``provider`` itself or with ``provider=None``
    are kept unchanged. Assistant messages left empty are dropped. Returns new
    objects; the input is not mutated.
    """
    return strip_foreign_raw_with_index(messages, provider)[0]


def strip_foreign_raw_with_index(
    messages: list[Message], provider: str
) -> tuple[list[Message], list[int | None]]:
    """Like :func:`strip_foreign_raw`, also returning ``new_index[old_index]``
    (None for a dropped message), so message-indexed hints can be remapped."""
    out: list[Message] = []
    index: list[int | None] = []
    for msg in messages:
        blocks: list[Any] = []
        for block in msg.content:
            if isinstance(block, ReasoningBlock) and block.provider != provider:
                continue  # foreign or unsigned (provider=None) reasoning: not replayable
            cleared = _clear(block, provider)
            if isinstance(cleared, ToolResultBlock):
                inner = [_clear(c, provider) for c in cleared.content]
                cleared = cleared.model_copy(
                    update={"content": [c for c in inner if not _is_empty_text(c)]}
                )
            if _is_empty_text(cleared):
                continue
            blocks.append(cleared)
        if not blocks and msg.role is Role.ASSISTANT:
            index.append(None)
            continue
        index.append(len(out))
        out.append(msg.model_copy(update={"content": blocks}))
    return out, index


def _is_empty_text(block: Any) -> bool:
    return isinstance(block, TextBlock) and block.text == "" and block.raw is None


def drop_empty_text(message: Message) -> Message:
    """``message`` without empty text blocks (see module docstring, rule 4)."""
    if not any(_is_empty_text(b) for b in message.content):
        return message
    return message.model_copy(
        update={"content": [b for b in message.content if not _is_empty_text(b)]}
    )


def _clear[B: BaseModel](block: B, provider: str) -> B:
    bp = getattr(block, "provider", None)
    if bp is None or bp == provider:
        return block
    return block.model_copy(update={"provider": None, "raw": None})


def dumps_json(value: Any) -> str:
    """Compact, key-sorted JSON (stable across runs; used for tool args and diffs)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class StrictSchemaError(ValueError):
    """A schema cannot be put into strict shape without changing what it accepts."""


def strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Copy of ``schema`` in the "strict" shape that OpenAI strict mode and Anthropic
    structured outputs require: every object schema (including nested ones, ``$defs``,
    array items, ``anyOf``/``oneOf``/``allOf`` branches and nullable objects typed
    ``["object", "null"]``) gets ``additionalProperties: false`` and lists **all** its
    properties as required.

    It never silently changes what the schema accepts: an object that allows keys
    beyond its declared ``properties`` (a map such as Pydantic ``dict[str, int]``,
    ``additionalProperties`` true or a sub-schema, ``patternProperties``, or an object
    with no ``properties`` at all) cannot be expressed strictly, so it raises
    :class:`StrictSchemaError`. The adapter then sends the schema non-strict or refuses
    with ``UnsupportedCapability``. The one deliberate shape change: properties with
    defaults become required (the model must always emit them; their meaning is
    unchanged).

    Adapters compiling ``OutputSchema`` (with ``strict=True``) or strict tool
    parameters use this helper rather than re-implementing it. The input is not
    mutated.
    """

    maps = ("properties", "$defs", "definitions")

    def is_object(node: dict[str, Any]) -> bool:
        t = node.get("type")
        if isinstance(t, list):
            return "object" in t
        return t == "object" or ("properties" in node and "type" not in node)

    def walk(node: Any, path: str) -> Any:
        if isinstance(node, list):
            return [walk(n, f"{path}/{i}") for i, n in enumerate(node)]
        if not isinstance(node, dict):
            return node
        out = {
            k: (
                {name: walk(sub, f"{path}/{k}/{name}") for name, sub in v.items()}
                if k in maps and isinstance(v, dict)
                else walk(v, f"{path}/{k}")
            )
            for k, v in node.items()
        }
        if is_object(out):
            extra = out.get("additionalProperties")
            if extra not in (None, False) or out.get("patternProperties"):
                raise StrictSchemaError(
                    f"{path or '/'}: an object with additional/pattern properties (a map) "
                    "cannot be made strict without changing what it accepts"
                )
            if "properties" not in out:
                raise StrictSchemaError(
                    f"{path or '/'}: an object without declared properties accepts any "
                    "keys and cannot be made strict"
                )
            out["additionalProperties"] = False
            out["required"] = list(out["properties"])
        return out

    return walk(schema, "")
