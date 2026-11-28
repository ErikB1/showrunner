"""Three views of one conversation, and pure conversions between them.

================  ===========================================  ===============================
view              what it is for                               shape
================  ===========================================  ===============================
**stored**        What is checkpointed / persisted: the full   :class:`StoredMessage`: the
                  record of the conversation, durable and      canonical blocks (``raw`` and
                  attributable.                                ``provider`` kept, so reasoning
                                                               can be replayed after resume)
                                                               + metadata (id, timestamp,
                                                               agent, stage, usage link);
                                                               heavy inline images may be
                                                               replaced by
                                                               :class:`ArtifactRefBlock` s.
**model**         What is sent to the LLM in a ``Request``.    canonical
                                                               :class:`~kit.llm.types.Message`
                                                               s; metadata stripped; artifact
                                                               refs resolved to images or
                                                               replaced by text placeholders;
                                                               ``raw`` / ``provider`` kept
                                                               (adapters decide what to
                                                               replay).
**API**           What the UI, the SSE stream and external     :class:`ApiMessage`: stable,
                  clients see.                                 JSON-serialisable; no
                                                               ``raw``, signatures, encrypted
                                                               or (by default any) reasoning;
                                                               inline image bytes omitted
                                                               unless asked for.
================  ===========================================  ===============================

Conversions: ``Message`` → :func:`to_stored` → ``StoredMessage`` →
:func:`to_model` (model view) / :func:`to_api` (API view). All are pure: they
never mutate their inputs and only call the injected offloader / resolver
(``to_stored`` defaults ``id`` / ``created_at`` to a fresh uuid / the current
time when not given; ``to_model`` defaults ``now`` to the current time for
expiry checks). Every view is a **deep copy**: no block object is shared between
the input, the stored view and the model view, so in-place edits of one view
(compaction, tool-result clearing) never change another.

Timestamps (``StoredMessage.created_at``, ``ArtifactRef.expires_at``, ``now``)
must be timezone-aware and are normalised to UTC; a naive datetime is rejected
rather than guessed.
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from kit.llm.types import (
    ImageBlock,
    Message,
    RawPayload,
    ReasoningBlock,
    Role,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
)
from kit.messages.refs import ArtifactOffloader, ArtifactRef, ArtifactResolver, require_aware

__all__ = [
    "ApiBlock",
    "ApiImage",
    "ApiMessage",
    "ApiReasoning",
    "ApiText",
    "ApiToolCall",
    "ApiToolResult",
    "ArtifactRefBlock",
    "StoredBlock",
    "StoredMessage",
    "StoredToolResult",
    "artifact_placeholder",
    "collect_artifact_refs",
    "to_api",
    "to_model",
    "to_model_message",
    "to_stored",
]


# =========================================================================== stored view


class ArtifactRefBlock(BaseModel):
    """Stored-view stand-in for an image kept in the artifact store."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["artifact_ref"] = "artifact_ref"
    ref: ArtifactRef


class StoredToolResult(BaseModel):
    """Stored-view tool result: like :class:`ToolResultBlock`, but its images may be refs."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str | None = None
    content: list[
        Annotated[TextBlock | ImageBlock | ArtifactRefBlock, Field(discriminator="type")]
    ] = Field(default_factory=list)
    is_error: bool = False
    provider: str | None = None
    raw: RawPayload = None


StoredBlock = Annotated[
    TextBlock | ImageBlock | ArtifactRefBlock | ToolCallBlock | StoredToolResult | ReasoningBlock,
    Field(discriminator="type"),
]

_STORED_ALLOWED: dict[Role, tuple[str, ...]] = {
    Role.USER: ("text", "image", "artifact_ref"),
    Role.ASSISTANT: ("text", "reasoning", "tool_call"),
    Role.TOOL: ("tool_result",),
}


class StoredMessage(BaseModel):
    """A persisted conversation turn (stored view). JSON round-trips losslessly."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    role: Role
    content: list[StoredBlock]
    created_at: AwareDatetime
    """Timezone-aware; normalised to UTC."""
    agent: str | None = None
    """Which agent produced / received the turn."""
    stage: str | None = None
    """Pipeline stage (interview, script, ...)."""
    usage_id: str | None = None
    """Link to the cost-ledger entry of the call that produced it (e.g. the request id)."""
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("created_at")
    @classmethod
    def _utc(cls, v: datetime) -> datetime:
        return v.astimezone(UTC)

    @model_validator(mode="after")
    def _check_blocks(self) -> Self:
        allowed = _STORED_ALLOWED[self.role]
        bad = [b.type for b in self.content if b.type not in allowed]
        if bad:
            raise ValueError(f"{bad} block(s) not allowed in a stored {self.role.value!r} message")
        return self


def to_stored(
    message: Message,
    *,
    id: str | None = None,  # noqa: A002 - mirrors the field name
    created_at: datetime | None = None,
    agent: str | None = None,
    stage: str | None = None,
    usage_id: str | None = None,
    metadata: Mapping[str, str] | None = None,
    offload: ArtifactOffloader | None = None,
) -> StoredMessage:
    """Canonical message → stored view.

    With ``offload``, every inline (``data``) image, including images inside tool
    results, is handed to it; a returned :class:`ArtifactRef` replaces the image.
    URL images and images the offloader declines (returns None) stay inline.
    """
    content: list[Any] = []
    for block in message.content:
        if isinstance(block, ImageBlock):
            content.append(_offload(block, offload))
        elif isinstance(block, ToolResultBlock):
            content.append(
                StoredToolResult(
                    tool_call_id=block.tool_call_id,
                    name=block.name,
                    content=[
                        _offload(c, offload) if isinstance(c, ImageBlock) else _copy(c)
                        for c in block.content
                    ],
                    is_error=block.is_error,
                    provider=block.provider,
                    raw=copy.deepcopy(block.raw),
                )
            )
        else:
            content.append(_copy(block))
    return StoredMessage(
        id=id or uuid.uuid4().hex,
        role=message.role,
        content=content,
        created_at=created_at or datetime.now(UTC),
        agent=agent,
        stage=stage,
        usage_id=usage_id,
        metadata=dict(metadata or {}),
    )


def _copy[B: BaseModel](block: B) -> B:
    return block.model_copy(deep=True)


def _offload(image: ImageBlock, offload: ArtifactOffloader | None) -> ImageBlock | ArtifactRefBlock:
    if offload is None or image.data is None:
        return _copy(image)
    ref = offload(image)
    return _copy(image) if ref is None else ArtifactRefBlock(ref=ref)


def collect_artifact_refs(messages: Iterable[StoredMessage]) -> list[ArtifactRef]:
    """Every artifact reference in ``messages`` (in order, without duplicates), so an
    async store can load them before calling the pure :func:`to_model`."""
    seen: dict[str, ArtifactRef] = {}
    for m in messages:
        for block in m.content:
            inner = block.content if isinstance(block, StoredToolResult) else [block]
            for b in inner:
                if isinstance(b, ArtifactRefBlock):
                    seen.setdefault(b.ref.artifact_id, b.ref)
    return list(seen.values())


# =========================================================================== model view


def artifact_placeholder(ref: ArtifactRef, reason: Literal["expired", "unavailable"]) -> str:
    """The text shown to the model instead of an image it cannot see."""
    about = f": {ref.description}" if ref.description else ""
    return f"[{ref.kind} {ref.artifact_id} ({ref.media_type}) omitted, {reason}{about}]"


def _resolve(
    ref: ArtifactRef, resolver: ArtifactResolver | None, now: datetime
) -> ImageBlock | TextBlock:
    if ref.expired(now):
        return TextBlock(text=artifact_placeholder(ref, "expired"))
    image = resolver(ref) if resolver is not None else None
    if image is None:
        return TextBlock(text=artifact_placeholder(ref, "unavailable"))
    return _copy(image)


def to_model_message(
    stored: StoredMessage,
    *,
    resolver: ArtifactResolver | None = None,
    now: datetime | None = None,
) -> Message:
    """One stored message → the canonical message sent to the model (see :func:`to_model`)."""
    at = require_aware(now, "now") if now is not None else datetime.now(UTC)
    content: list[Any] = []
    for block in stored.content:
        if isinstance(block, ArtifactRefBlock):
            content.append(_resolve(block.ref, resolver, at))
        elif isinstance(block, StoredToolResult):
            content.append(
                ToolResultBlock(
                    tool_call_id=block.tool_call_id,
                    name=block.name,
                    content=[
                        _resolve(c.ref, resolver, at)
                        if isinstance(c, ArtifactRefBlock)
                        else _copy(c)
                        for c in block.content
                    ],
                    is_error=block.is_error,
                    provider=block.provider,
                    raw=copy.deepcopy(block.raw),
                )
            )
        else:
            content.append(_copy(block))
    return Message(role=stored.role, content=content)


def to_model(
    messages: Sequence[StoredMessage],
    *,
    resolver: ArtifactResolver | None = None,
    now: datetime | None = None,
) -> list[Message]:
    """Stored view → model view (``Request.messages``).

    Metadata is dropped. Artifact references are resolved with ``resolver``; an
    expired reference (``expires_at <= now``) or one the resolver cannot load
    becomes a text placeholder naming the artifact, so the model knows something
    was there. Blocks keep ``provider`` / ``raw``, so reasoning replay works.
    """
    at = require_aware(now, "now") if now is not None else datetime.now(UTC)
    return [to_model_message(m, resolver=resolver, now=at) for m in messages]


# =========================================================================== API view


class _Api(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ApiText(_Api):
    type: Literal["text"] = "text"
    text: str


class ApiReasoning(_Api):
    type: Literal["reasoning"] = "reasoning"
    text: str
    redacted: bool = False


class ApiImage(_Api):
    """An image: by URL, by artifact id, or (only with ``inline_images``) inline data.
    ``omitted`` marks inline bytes that were left out."""

    type: Literal["image"] = "image"
    media_type: str | None = None
    url: str | None = None
    artifact_id: str | None = None
    description: str | None = None
    data: str | None = None
    omitted: bool = False


class ApiToolCall(_Api):
    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, Any]
    invalid_arguments: str | None = None


class ApiToolResult(_Api):
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str | None = None
    is_error: bool = False
    content: list[Annotated[ApiText | ApiImage, Field(discriminator="type")]]


ApiBlock = Annotated[
    ApiText | ApiReasoning | ApiImage | ApiToolCall | ApiToolResult, Field(discriminator="type")
]


class ApiMessage(_Api):
    """Public, stable shape of one turn (``model_dump(mode="json")`` for the wire)."""

    id: str
    role: Literal["user", "assistant", "tool"]
    created_at: datetime
    agent: str | None = None
    stage: str | None = None
    content: list[ApiBlock]


def _api_image(block: ImageBlock | ArtifactRefBlock, inline_images: bool) -> ApiImage:
    if isinstance(block, ArtifactRefBlock):
        ref = block.ref
        return ApiImage(
            media_type=ref.media_type, artifact_id=ref.artifact_id, description=ref.description
        )
    if block.url is not None:
        return ApiImage(media_type=block.media_type, url=block.url)
    if inline_images:
        return ApiImage(media_type=block.media_type, data=block.data)
    return ApiImage(media_type=block.media_type, omitted=True)


def to_api(
    stored: StoredMessage,
    *,
    include_reasoning: bool = False,
    inline_images: bool = False,
) -> ApiMessage:
    """Stored view → API view.

    Always removed: ``raw`` and ``provider`` on every block (signatures,
    encrypted reasoning, provider ids), usage links and free-form metadata.
    Reasoning is left out unless ``include_reasoning``; even then a redacted
    (encrypted) reasoning block shows only ``redacted: true`` with no text.
    Inline image bytes are left out (``omitted: true``) unless ``inline_images``.
    """
    content: list[Any] = []
    for block in stored.content:
        if isinstance(block, TextBlock):
            content.append(ApiText(text=block.text))
        elif isinstance(block, ReasoningBlock):
            if include_reasoning:
                text = "" if block.redacted else block.text
                content.append(ApiReasoning(text=text, redacted=block.redacted))
        elif isinstance(block, ImageBlock | ArtifactRefBlock):
            content.append(_api_image(block, inline_images))
        elif isinstance(block, ToolCallBlock):
            content.append(
                ApiToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=copy.deepcopy(block.arguments),
                    invalid_arguments=block.invalid_arguments,
                )
            )
        else:
            content.append(
                ApiToolResult(
                    tool_call_id=block.tool_call_id,
                    name=block.name,
                    is_error=block.is_error,
                    content=[
                        ApiText(text=c.text)
                        if isinstance(c, TextBlock)
                        else _api_image(c, inline_images)
                        for c in block.content
                    ],
                )
            )
    return ApiMessage(
        id=stored.id,
        role=stored.role.value,
        created_at=stored.created_at,
        agent=stored.agent,
        stage=stored.stage,
        content=content,
    )
