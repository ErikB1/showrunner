"""Stored / model / API views."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import BaseModel

from kit.llm.types import (
    ImageBlock,
    Message,
    ReasoningBlock,
    Request,
    Role,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
)
from kit.messages import (
    ApiMessage,
    ArtifactRef,
    ArtifactRefBlock,
    StoredMessage,
    StoredToolResult,
    artifact_placeholder,
    collect_artifact_refs,
    to_api,
    to_model,
    to_stored,
)

T0 = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
PNG = ImageBlock.from_bytes(b"\x89PNG fake bytes", "image/png")
PNG_DATA = PNG.data or ""
URL_IMG = ImageBlock(url="https://example.invalid/ref.png")


def conversation() -> list[Message]:
    call = ToolCallBlock(
        id="c1",
        name="render",
        arguments={"shot": 1},
        provider="anthropic",
        raw={"type": "tool_use", "id": "c1", "name": "render", "input": {"shot": 1}},
    )
    return [
        Message.user("Make shot 1 like this:", PNG, URL_IMG),
        Message.assistant(
            ReasoningBlock(
                text="plan the shot",
                provider="anthropic",
                raw={"type": "thinking", "thinking": "plan the shot", "signature": "SIG"},
            ),
            ReasoningBlock(
                redacted=True,
                provider="anthropic",
                raw={"type": "redacted_thinking", "data": "ENC"},
            ),
            TextBlock(text="Rendering.", provider="anthropic", raw={"type": "text"}),
            call,
        ),
        Message.tool(ToolResultBlock.of(call, [TextBlock(text="done"), PNG])),
    ]


class FakeStore:
    def __init__(self) -> None:
        self.blobs: dict[str, ImageBlock] = {}

    def offload(self, image: ImageBlock) -> ArtifactRef:
        artifact_id = f"art{len(self.blobs) + 1}"
        self.blobs[artifact_id] = image
        return ArtifactRef(
            artifact_id=artifact_id,
            media_type=image.media_type or "",
            description="reference frame",
            size_bytes=len(image.bytes()),
            expires_at=T0 + timedelta(hours=1),
        )

    def resolve(self, ref: ArtifactRef) -> ImageBlock | None:
        return self.blobs.get(ref.artifact_id)


def stored_conversation(store: FakeStore | None = None) -> list[StoredMessage]:
    return [
        to_stored(
            m,
            id=f"m{i}",
            created_at=T0 + timedelta(seconds=i),
            agent="director",
            stage="storyboard",
            usage_id="req_1" if m.role is Role.ASSISTANT else None,
            metadata={"k": "v"},
            offload=store.offload if store else None,
        )
        for i, m in enumerate(conversation())
    ]


# ----------------------------------------------------------------------- stored


def test_stored_view_keeps_blocks_and_metadata_and_round_trips_json() -> None:
    stored = stored_conversation()
    assert [s.id for s in stored] == ["m0", "m1", "m2"]
    assert stored[1].usage_id == "req_1"
    assert stored[1].agent == "director"
    assert stored[1].stage == "storyboard"
    assert stored[1].content == conversation()[1].content  # raw/provider untouched
    dumped = json.dumps([s.model_dump(mode="json") for s in stored])
    again = [StoredMessage.model_validate(d) for d in json.loads(dumped)]
    assert again == stored


def test_offload_replaces_inline_images_with_refs() -> None:
    store = FakeStore()
    stored = stored_conversation(store)
    user = stored[0].content
    assert isinstance(user[1], ArtifactRefBlock)
    assert user[1].ref.artifact_id == "art1"
    assert user[2] == URL_IMG  # URL images are not offloaded
    result = stored[2].content[0]
    assert isinstance(result, StoredToolResult)
    assert isinstance(result.content[1], ArtifactRefBlock)
    assert PNG_DATA not in json.dumps([s.model_dump(mode="json") for s in stored])
    assert [r.artifact_id for r in collect_artifact_refs(stored)] == ["art1", "art2"]


def test_offloader_may_decline() -> None:
    stored = to_stored(Message.user(PNG), id="x", created_at=T0, offload=lambda img: None)
    assert stored.content == [PNG]


def test_stored_message_rejects_blocks_not_allowed_for_role() -> None:
    ref = ArtifactRefBlock(ref=ArtifactRef(artifact_id="a", media_type="image/png"))
    with pytest.raises(ValueError, match="artifact_ref"):
        StoredMessage(id="x", role=Role.ASSISTANT, content=[ref], created_at=T0)


def test_to_stored_does_not_mutate_input() -> None:
    msgs = conversation()
    before = [m.model_dump() for m in msgs]
    stored_conversation(FakeStore())
    assert [m.model_dump() for m in msgs] == before


# ----------------------------------------------------------------------- model


def test_model_view_round_trip_without_refs_equals_original() -> None:
    model = to_model(stored_conversation(), now=T0)
    assert model == conversation()
    Request(messages=model).validate_conversation()


def test_model_view_preserves_raw_and_strips_metadata() -> None:
    model = to_model(stored_conversation(), now=T0)
    reasoning = model[1].reasoning[0]
    assert reasoning.raw == {"type": "thinking", "thinking": "plan the shot", "signature": "SIG"}
    assert reasoning.provider == "anthropic"
    assert model[1].tool_calls[0].raw is not None
    assert set(Message.model_fields) == {"role", "content"}  # no slot for metadata


def test_model_view_resolves_refs() -> None:
    store = FakeStore()
    model = to_model(stored_conversation(store), resolver=store.resolve, now=T0)
    assert model == conversation()


def test_model_view_placeholders_for_unavailable_and_expired_refs() -> None:
    store = FakeStore()
    stored = stored_conversation(store)
    missing = to_model(stored, now=T0)  # no resolver
    assert missing[0].content[1] == TextBlock(
        text="[image art1 (image/png) omitted, unavailable: reference frame]"
    )
    result = missing[2].tool_results[0]
    assert result.content[1] == TextBlock(
        text="[image art2 (image/png) omitted, unavailable: reference frame]"
    )
    later = to_model(stored, resolver=store.resolve, now=T0 + timedelta(hours=2))
    assert isinstance(later[0].content[1], TextBlock)
    assert "expired" in later[0].content[1].text
    Request(messages=later).validate_conversation()


def test_placeholder_without_description() -> None:
    ref = ArtifactRef(artifact_id="a9", media_type="image/jpeg")
    assert artifact_placeholder(ref, "expired") == "[image a9 (image/jpeg) omitted, expired]"


# ----------------------------------------------------------------------- API


def test_api_view_has_no_provider_internals() -> None:
    api = [to_api(s) for s in stored_conversation()]
    wire = json.dumps([a.model_dump(mode="json") for a in api])
    for secret in ("raw", "provider", "SIG", "ENC", "signature", "usage_id", "req_1", PNG_DATA):
        assert secret not in wire, secret
    assert "anthropic" not in wire
    assistant = api[1].model_dump(mode="json")
    assert assistant["content"] == [
        {"type": "text", "text": "Rendering."},
        {
            "type": "tool_call",
            "id": "c1",
            "name": "render",
            "arguments": {"shot": 1},
            "invalid_arguments": None,
        },
    ]
    assert assistant["id"] == "m1"
    assert assistant["agent"] == "director"
    user = api[0].model_dump(mode="json")["content"]
    assert user[1]["omitted"] is True
    assert user[1]["data"] is None
    assert user[2]["url"] == URL_IMG.url
    tool_result = api[2].model_dump(mode="json")["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["content"][0] == {"type": "text", "text": "done"}


def test_api_view_options_and_refs() -> None:
    stored = stored_conversation()
    api = to_api(stored[1], include_reasoning=True)
    reasoning = [b for b in api.content if b.type == "reasoning"]
    assert [(b.text, b.redacted) for b in reasoning] == [("plan the shot", False), ("", True)]
    inline = to_api(stored[0], inline_images=True).model_dump(mode="json")["content"][1]
    assert inline["data"] == PNG.data
    with_refs = to_api(stored_conversation(FakeStore())[0]).model_dump(mode="json")
    assert with_refs["content"][1]["artifact_id"] == "art1"
    assert with_refs["content"][1]["description"] == "reference frame"
    assert ApiMessage.model_validate_json(api.model_dump_json()) == api


# ----------------------------------------------------------------------- time zones & copies


def test_naive_datetimes_are_rejected_and_aware_ones_normalised_to_utc() -> None:
    with pytest.raises(ValueError, match="timezone"):
        ArtifactRef(artifact_id="a", media_type="image/png", expires_at=datetime(2030, 1, 1))
    with pytest.raises(ValueError, match="timezone"):
        to_stored(Message.user("x"), id="x", created_at=datetime(2026, 1, 1))
    plus2 = timezone(timedelta(hours=2))
    ref = ArtifactRef(
        artifact_id="a", media_type="image/png", expires_at=datetime(2030, 1, 1, 2, tzinfo=plus2)
    )
    assert ref.expires_at == datetime(2030, 1, 1, tzinfo=UTC)
    assert ref.expires_at is not None
    assert ref.expires_at.tzinfo is UTC
    stored = StoredMessage(
        id="x",
        role=Role.USER,
        content=[ArtifactRefBlock(ref=ref)],
        created_at=datetime(2026, 1, 1, tzinfo=plus2),
    )
    assert stored.created_at.tzinfo is UTC
    with pytest.raises(ValueError, match="now must be a timezone-aware"):
        to_model([stored], now=datetime(2026, 1, 1))
    # Aware instants in different zones compare correctly.
    assert ref.expired(datetime(2030, 1, 1, 1, tzinfo=plus2)) is False
    assert ref.expired(datetime(2030, 1, 1, 3, tzinfo=plus2)) is True


def _objects(value: object, out: set[int]) -> set[int]:
    """ids of every pydantic model / container reachable from value."""
    if isinstance(value, BaseModel):
        out.add(id(value))
        for name in type(value).model_fields:
            _objects(getattr(value, name), out)
    elif isinstance(value, dict):
        out.add(id(value))
        for v in value.values():
            _objects(v, out)
    elif isinstance(value, list):
        out.add(id(value))
        for v in value:
            _objects(v, out)
    return out


def test_views_share_no_mutable_objects() -> None:
    original = conversation()
    stored = [to_stored(m, id=str(i), created_at=T0) for i, m in enumerate(original)]
    model = to_model(stored, now=T0)
    api = [to_api(s) for s in stored]
    a, b, c, d = (_objects(x, set()) for x in (original, stored, model, api))
    assert not a & b
    assert not b & c
    assert not a & c
    assert not b & d
    # Mutating the model view leaves the stored view and the input alone.
    block = model[1].content[2]
    assert isinstance(block, TextBlock)
    block.text = "mutated"
    model[1].tool_calls[0].arguments["shot"] = 99
    assert stored[1].content[2].text == "Rendering."  # type: ignore[union-attr]
    assert original[1].tool_calls[0].arguments == {"shot": 1}
    api[1].content[1].arguments["shot"] = 7  # type: ignore[union-attr]
    assert stored[1].content[3].arguments == {"shot": 1}  # type: ignore[union-attr]
