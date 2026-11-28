from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from kit.llm.types import (
    EFFORT_LEVELS,
    STRUCTURED_OUTPUT_TOOL_NAME,
    CacheBreakpoint,
    CacheHints,
    ImageBlock,
    Message,
    OutputSchema,
    ReasoningBlock,
    Request,
    Response,
    Role,
    StopReason,
    StrictSchemaError,
    TextBlock,
    ToolCallBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    Usage,
    drop_empty_text,
    strict_json_schema,
    strip_foreign_raw,
    strip_foreign_raw_with_index,
)

ANTHROPIC_THINKING = {
    "type": "thinking",
    "thinking": "The user wants the weather; call the tool.",
    "signature": "EqQBCkgIARABGAIiQL+opaque+signature==",
}
ANTHROPIC_REDACTED = {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix/LafPsn4a=="}
GEMINI_PART = {
    "functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
    "thoughtSignature": "CiQBVKhc7mBase64Signature==",
}
OPENAI_REASONING = {
    "type": "reasoning",
    "id": "rs_123",
    "summary": [],
    "encrypted_content": "gAAAAABencrypted...",
}


def _conversation() -> list[Message]:
    return [
        Message.user("What's the weather in Paris?", ImageBlock(url="https://example.com/a.png")),
        Message.assistant(
            ReasoningBlock(
                text=ANTHROPIC_THINKING["thinking"], provider="anthropic", raw=ANTHROPIC_THINKING
            ),
            ReasoningBlock(redacted=True, provider="anthropic", raw=ANTHROPIC_REDACTED),
            ToolCallBlock(
                id="toolu_1",
                name="get_weather",
                arguments={"city": "Paris"},
                provider="anthropic",
                raw={"type": "tool_use", "id": "toolu_1"},
            ),
        ),
        Message.tool(
            ToolResultBlock(
                tool_call_id="toolu_1",
                name="get_weather",
                content=[TextBlock(text="18C sunny")],
            )
        ),
        Message.assistant(
            ToolCallBlock(
                id="g1",
                name="get_weather",
                arguments={"city": "Paris"},
                provider="gemini",
                raw=GEMINI_PART,
            ),
            ReasoningBlock(text="", redacted=True, provider="openai", raw=OPENAI_REASONING),
        ),
    ]


class TestRoundTrip:
    def test_message_json_round_trip_preserves_raw_exactly(self) -> None:
        msgs = _conversation()
        dumped = json.dumps([m.model_dump(mode="json") for m in msgs])
        restored = [Message.model_validate(m) for m in json.loads(dumped)]
        assert restored == msgs
        assistant = restored[1]
        assert assistant.reasoning[0].raw == ANTHROPIC_THINKING
        assert assistant.reasoning[1].raw == ANTHROPIC_REDACTED
        assert restored[3].tool_calls[0].raw == GEMINI_PART
        assert restored[3].reasoning[0].raw == OPENAI_REASONING

    def test_response_round_trip_excludes_parsed(self) -> None:
        resp = Response(
            message=_conversation()[1],
            stop_reason=StopReason.TOOL_USE,
            usage=Usage(input_tokens=10, cache_read_tokens=5, output_tokens=7, reasoning_tokens=3),
            provider="anthropic",
            model="m",
            request_id="req_1",
            parsed=object(),
        )
        data = resp.model_dump_json()
        assert "parsed" not in json.loads(data)
        back = Response.model_validate_json(data)
        assert back.message == resp.message
        assert back.usage == resp.usage
        assert back.parsed is None

    def test_request_round_trip_keeps_schema_json(self) -> None:
        class Out(BaseModel):
            x: int

        req = Request(messages=[Message.user("hi")], output_schema=OutputSchema.from_model(Out))
        data = json.loads(req.model_dump_json())
        assert data["output_schema"]["name"] == "Out"
        assert "model" not in data["output_schema"]
        back = Request.model_validate(data)
        assert back.output_schema is not None
        assert back.output_schema.json_schema == Out.model_json_schema()
        assert back.output_schema.model is None


class TestMessageValidation:
    def test_string_content_becomes_text_block(self) -> None:
        m = Message(role=Role.USER, content="hello")  # pyright: ignore[reportArgumentType]
        assert m.content == [TextBlock(text="hello")]
        assert m.text == "hello"

    @pytest.mark.parametrize(
        ("role", "block"),
        [
            ("user", ToolCallBlock(id="1", name="t")),
            ("user", ReasoningBlock(text="x")),
            ("user", ToolResultBlock(tool_call_id="1")),
            ("assistant", ToolResultBlock(tool_call_id="1")),
            ("assistant", ImageBlock(url="https://x/y.png")),
            ("tool", TextBlock(text="x")),
        ],
    )
    def test_blocks_not_allowed_for_role(self, role: str, block: object) -> None:
        with pytest.raises(ValidationError, match="not allowed"):
            Message(role=Role(role), content=[block])  # type: ignore[list-item]

    def test_empty_tool_message_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Message(role=Role.TOOL, content=[])

    def test_views(self) -> None:
        msgs = _conversation()
        assert [c.name for c in msgs[1].tool_calls] == ["get_weather"]
        assert len(msgs[1].reasoning) == 2
        assert msgs[2].tool_results[0].text == "18C sunny"
        assert len(msgs[0].images) == 1

    def test_image_block_sources(self) -> None:
        img = ImageBlock.from_bytes(b"\x89PNG", "image/png")
        assert img.bytes() == b"\x89PNG"
        with pytest.raises(ValidationError):
            ImageBlock(media_type="image/png")
        with pytest.raises(ValidationError):
            ImageBlock(data="AAAA")  # missing media type
        with pytest.raises(ValidationError):
            ImageBlock(data="AAAA", media_type="image/png", url="https://x")


class TestRequest:
    def test_tool_choice_string_shorthand(self) -> None:
        req = Request(
            messages=[Message.user("x")],
            tools=[ToolSpec(name="t")],
            tool_choice="required",  # type: ignore[arg-type]
        )
        assert req.tool_choice == ToolChoice.required()

    def test_required_tool_choice_needs_tools(self) -> None:  # round-2 NIT 3
        with pytest.raises(ValidationError, match="at least one tool"):
            Request(messages=[Message.user("x")], tool_choice=ToolChoice.required())

    def test_tool_choice_specific_requires_known_tool(self) -> None:
        with pytest.raises(ValidationError, match="unknown tool"):
            Request(messages=[Message.user("x")], tool_choice=ToolChoice.tool("nope"))

    def test_tool_choice_name_iff_tool_mode(self) -> None:
        with pytest.raises(ValidationError):
            ToolChoice(mode="tool")
        with pytest.raises(ValidationError):
            ToolChoice(mode="auto", name="x")

    def test_reserved_and_duplicate_tool_names(self) -> None:
        with pytest.raises(ValidationError, match="reserved"):
            Request(messages=[], tools=[ToolSpec(name=STRUCTURED_OUTPUT_TOOL_NAME)])
        with pytest.raises(ValidationError, match="duplicate"):
            Request(messages=[], tools=[ToolSpec(name="a"), ToolSpec(name="a")])

    def test_tool_spec_validation(self) -> None:
        with pytest.raises(ValidationError):
            ToolSpec(name="has space")
        with pytest.raises(ValidationError):
            ToolSpec(name="ok", parameters={"type": "string"})

    def test_output_schema_from_dict_and_model(self) -> None:
        class Weather(BaseModel):
            city: str

        r1 = Request(messages=[], output_schema=Weather)  # pyright: ignore[reportArgumentType]
        assert r1.output_schema is not None
        assert r1.output_schema.model is Weather
        r2 = Request(
            messages=[],
            output_schema={"type": "object", "title": "My Thing"},  # pyright: ignore[reportArgumentType]
        )
        assert r2.output_schema is not None
        assert r2.output_schema.name == "My_Thing"
        assert r2.output_schema.model is None
        assert OutputSchema.from_model(Weather, strict=False).strict is False
        typed = OutputSchema.from_json_schema({"type": "object"}, name="thing")
        assert (typed.name, typed.model) == ("thing", None)

    def test_tool_result_of_call(self) -> None:
        call = ToolCallBlock(id="c9", name="get_weather", arguments={"city": "Oslo"})
        res = ToolResultBlock.of(call, "3C", is_error=True)
        assert (res.tool_call_id, res.name, res.text, res.is_error) == (
            "c9",
            "get_weather",
            "3C",
            True,
        )
        # runtime shorthand still accepted
        assert ToolResultBlock(tool_call_id="x", content="hi").text == "hi"  # pyright: ignore[reportArgumentType]

    def test_raw_must_be_json_compatible(self) -> None:
        with pytest.raises(ValidationError, match="JSON-compatible"):
            ReasoningBlock(raw={"sig": b"bytes"})
        assert ReasoningBlock(raw={"sig": "c2ln"}).raw == {"sig": "c2ln"}

    def test_sampling_params_set(self) -> None:
        req = Request(messages=[], temperature=0.0, stop=["x"])
        assert req.sampling_params_set() == ["temperature", "stop"]

    def test_cache_hints(self) -> None:
        hints = CacheHints.prefix(tools=True, system=True, through_message=-1, ttl="long")
        assert [b.after for b in hints.breakpoints] == ["tools", "system", "message"]
        assert hints.breakpoints[2].message_index == -1
        with pytest.raises(ValidationError):
            CacheBreakpoint(after="message")
        with pytest.raises(ValidationError):
            CacheBreakpoint(after="system", message_index=0)


class TestUsage:
    def test_totals_and_add(self) -> None:
        a = Usage(input_tokens=10, cache_read_tokens=90, cache_write_tokens=5, output_tokens=20)
        b = Usage(input_tokens=1, output_tokens=2, reasoning_tokens=2)
        assert a.total_input_tokens == 105
        assert a.total_tokens == 125
        s = a + b
        assert (s.input_tokens, s.output_tokens, s.reasoning_tokens) == (11, 22, 2)

    def test_long_ttl_cache_writes_are_separate_and_counted(self) -> None:
        u = Usage(input_tokens=1, cache_write_tokens=10, cache_write_long_tokens=100)
        assert u.total_input_tokens == 111
        assert (u + u).cache_write_long_tokens == 200


class TestResponse:
    def test_must_be_assistant(self) -> None:
        with pytest.raises(ValidationError):
            Response(message=Message.user("x"), stop_reason=StopReason.END_TURN)


class TestStripForeignRaw:
    def test_same_provider_untouched(self) -> None:
        msgs = _conversation()[:3]
        assert strip_foreign_raw(msgs, "anthropic") == msgs

    def test_foreign_reasoning_dropped_and_raw_cleared(self) -> None:
        out = strip_foreign_raw(_conversation(), "gemini")
        anth = out[1]
        assert anth.reasoning == []  # anthropic thinking dropped
        call = anth.tool_calls[0]
        assert call.provider is None
        assert call.raw is None
        assert call.arguments == {"city": "Paris"}  # canonical fields kept
        gem = out[3]
        assert gem.tool_calls[0].raw == GEMINI_PART  # own raw kept
        assert gem.reasoning == []  # openai reasoning dropped

    def test_assistant_message_with_only_foreign_reasoning_is_dropped(self) -> None:
        msgs = [
            Message.user("hi"),
            Message.assistant(ReasoningBlock(text="t", provider="anthropic", raw={"a": 1})),
        ]
        assert strip_foreign_raw(msgs, "openai") == [msgs[0]]

    def test_input_not_mutated(self) -> None:
        msgs = _conversation()
        before = [m.model_dump() for m in msgs]
        strip_foreign_raw(msgs, "openai")
        assert [m.model_dump() for m in msgs] == before

    def test_foreign_raw_inside_tool_result_cleared(self) -> None:
        tr = ToolResultBlock(
            tool_call_id="1",
            content=[TextBlock(text="x", provider="gemini", raw={"p": 1})],
            provider="gemini",
            raw={"functionResponse": {}},
        )
        out = strip_foreign_raw([Message.tool(tr)], "anthropic")
        block = out[0].tool_results[0]
        assert block.raw is None
        inner = block.content[0]
        assert isinstance(inner, TextBlock)
        assert inner.raw is None
        assert inner.text == "x"


class TestToolCallIdentity:  # MINOR 13
    @pytest.mark.parametrize(("call_id", "name"), [("", "t"), ("c", "")])
    def test_empty_id_or_name_rejected(self, call_id: str, name: str) -> None:
        with pytest.raises(ValidationError):
            ToolCallBlock(id=call_id, name=name)


def _call(i: str) -> ToolCallBlock:
    return ToolCallBlock(id=i, name="t")


def _result(i: str) -> ToolResultBlock:
    return ToolResultBlock(tool_call_id=i, name="t", content=[TextBlock(text="r")])


class TestConversationValidation:  # MAJOR 7
    def test_valid_tool_loop(self) -> None:
        req = Request(
            messages=[
                Message.user("go"),
                Message.assistant(_call("a"), _call("b")),
                Message.tool(_result("b"), _result("a")),
                Message.assistant("done"),
                Message.user("thanks"),
            ]
        )
        assert req.conversation_problems() == []
        req.validate_conversation()

    @pytest.mark.parametrize(
        ("messages", "problem"),
        [
            ([], "empty"),
            ([Message.assistant("hi")], "first message"),
            ([Message.user()], "no content"),
            ([Message.user("q"), Message.assistant(_call("a"))], "unanswered"),
            (
                [Message.user("q"), Message.assistant(_call("a")), Message.user("next")],
                "unanswered",
            ),
            (
                [
                    Message.user("q"),
                    Message.assistant(_call("a"), _call("b")),
                    Message.tool(_result("a")),
                ],
                "lacks results",
            ),
            (
                [
                    Message.user("q"),
                    Message.assistant(_call("a")),
                    Message.tool(_result("a"), _result("z")),
                ],
                "unknown tool calls",
            ),
            (
                [
                    Message.user("q"),
                    Message.assistant(_call("a")),
                    Message.tool(_result("a"), _result("a")),
                ],
                "twice",
            ),
            (
                [
                    Message.user("q"),
                    Message.assistant(_call("a"), _call("a")),
                    Message.tool(_result("a")),
                ],
                "duplicate",
            ),
            ([Message.user("q"), Message.tool(_result("a"))], "does not follow"),
        ],
    )
    def test_problems(self, messages: list[Message], problem: str) -> None:
        req = Request(messages=messages)
        problems = req.conversation_problems()
        assert any(problem in p for p in problems), problems
        with pytest.raises(ValueError, match="invalid conversation"):
            req.validate_conversation()


class TestStrictSchema:  # MINOR 16
    def test_pydantic_schema_becomes_strict_everywhere(self) -> None:
        class Inner(BaseModel):
            a: int
            b: str = "x"

        class Outer(BaseModel):
            inner: Inner
            items: list[Inner]
            maybe: Inner | None = None
            note: str = ""

        original = Outer.model_json_schema()
        strict = strict_json_schema(original)
        assert strict["additionalProperties"] is False
        assert strict["required"] == ["inner", "items", "maybe", "note"]
        inner = strict["$defs"]["Inner"]
        assert inner["additionalProperties"] is False
        assert inner["required"] == ["a", "b"]
        assert "additionalProperties" not in original  # input not mutated

    def test_property_names_that_look_like_keywords(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "type": {"type": "string"},
                "properties": {"type": "object", "properties": {"x": {"type": "integer"}}},
            },
        }
        strict = strict_json_schema(schema)
        assert strict["required"] == ["type", "properties"]
        assert strict["properties"]["type"] == {"type": "string"}  # not treated as an object
        nested = strict["properties"]["properties"]
        assert nested["required"] == ["x"]
        assert nested["additionalProperties"] is False


def test_strip_index_map() -> None:  # MINOR 12
    msgs = [
        Message.user("a"),
        Message.assistant(ReasoningBlock(text="t", provider="anthropic", raw={"s": 1})),
        Message.user("b"),
    ]
    out, index = strip_foreign_raw_with_index(msgs, "openai")
    assert len(out) == 2
    assert index == [0, None, 1]


# ---------------------------------------------------------------------- review round 2


class TestStrictSchemaNeverChangesMeaning:  # R2 MAJOR 8
    def test_map_field_raises(self) -> None:
        class Counts(BaseModel):
            counts: dict[str, int]

        with pytest.raises(StrictSchemaError, match="map"):
            strict_json_schema(Counts.model_json_schema())

    @pytest.mark.parametrize(
        "schema",
        [
            {"type": "object"},
            {"type": "object", "properties": {}, "additionalProperties": True},
            {"type": "object", "properties": {}, "patternProperties": {"^x": {}}},
        ],
    )
    def test_open_objects_raise(self, schema: dict[str, Any]) -> None:
        with pytest.raises(StrictSchemaError):
            strict_json_schema(schema)

    def test_extra_allow_model_raises(self) -> None:
        class Loose(BaseModel):
            model_config = ConfigDict(extra="allow")
            a: int

        with pytest.raises(StrictSchemaError):
            strict_json_schema(Loose.model_json_schema())

    def test_nullable_object_type_list_is_made_strict(self) -> None:
        schema = {"type": ["object", "null"], "properties": {"a": {"type": "integer"}}}
        out = strict_json_schema(schema)
        assert out["additionalProperties"] is False
        assert out["required"] == ["a"]

    def test_closed_object_without_extra_key_ok(self) -> None:
        out = strict_json_schema(
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "additionalProperties": False,
            }
        )
        assert out["required"] == ["a"]
        assert issubclass(StrictSchemaError, ValueError)


class TestEmptyTextRule:  # R2 MAJOR 6
    def test_conversation_problem(self) -> None:
        req = Request(messages=[Message.user("q"), Message.assistant(""), Message.user("r")])
        assert any("empty text block" in p for p in req.conversation_problems())

    def test_strip_drops_empty_text_and_empty_assistant(self) -> None:
        msgs = [
            Message.user("a", ""),
            Message.assistant(""),
            Message.tool(
                ToolResultBlock(tool_call_id="c", content=[TextBlock(text=""), TextBlock(text="x")])
            ),
        ]
        out, index = strip_foreign_raw_with_index(msgs, "openai")
        assert index == [0, None, 1]
        assert [b.type for b in out[0].content] == ["text"]
        assert out[1].tool_results[0].content == [TextBlock(text="x")]

    def test_empty_text_with_raw_is_kept(self) -> None:
        block = TextBlock(text="", provider="gemini", raw={"thoughtSignature": "s"})
        assert drop_empty_text(Message.assistant(block)).content == [block]


def test_unsigned_reasoning_is_dropped() -> None:  # R2 MINOR 8
    msgs = [Message.user("q"), Message.assistant(ReasoningBlock(text="local"), "answer")]
    out = strip_foreign_raw(msgs, "anthropic")
    assert out[1].reasoning == []
    assert out[1].text == "answer"


def test_image_data_must_be_base64() -> None:  # R2 NIT 3
    with pytest.raises(ValidationError, match="base64"):
        ImageBlock(data="not base64!!", media_type="image/png")


def test_xhigh_effort_level() -> None:  # R2 MINOR 5
    assert EFFORT_LEVELS == ("none", "minimal", "low", "medium", "high", "xhigh", "max")
    assert Request(messages=[Message.user("x")], effort="xhigh").effort == "xhigh"


def test_output_schema_model_not_serialised() -> None:  # R2 NIT 4
    class Out(BaseModel):
        x: int

    schema = OutputSchema.from_model(Out)
    back = OutputSchema.model_validate_json(schema.model_dump_json())
    assert back.model is None
    assert back.json_schema == schema.json_schema
