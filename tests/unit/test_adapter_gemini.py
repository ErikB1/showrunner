"""Unit tests for the Gemini adapter: what the contract suite does not pin down.

All offline: the real ``google-genai`` client runs over an ``httpx2.MockTransport``, so
the request bodies asserted here are exactly what the SDK would put on the wire.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx2
import pytest
from google import genai
from google.genai import types
from pydantic import RootModel

from kit.llm.adapters.gemini import (
    GEMINI_MODELS,
    PLACEHOLDER_THOUGHT_SIGNATURE,
    GeminiAdapter,
    GeminiModelProfile,
    is_hard_quota,
    make_gemini_client,
    retry_delay_seconds,
)
from kit.llm.capabilities import ModelCapabilities, ReasoningControl, StructuredOutputMode
from kit.llm.errors import (
    AdapterError,
    AuthError,
    BadRequestError,
    ContextLengthError,
    LLMConnectionError,
    LLMTimeoutError,
    ModelNotFoundError,
    OverloadedError,
    ProviderError,
    QuotaExhaustedError,
    RateLimitError,
    RefusalError,
    ServerError,
    StreamInterruptedError,
    UnsupportedCapability,
    UnusableAnswerError,
)
from kit.llm.streaming import (
    BlockStart,
    MessageEnd,
    MessageStop,
    ReasoningDelta,
    StreamAccumulator,
    TextDelta,
    ToolCallArgsDelta,
)
from kit.llm.types import (
    CacheHints,
    ImageBlock,
    Message,
    OutputSchema,
    ReasoningBlock,
    Request,
    Response,
    StopReason,
    TextBlock,
    ToolCallBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
)

MODEL = "gemini-3.5-flash-lite"
WEATHER = ToolSpec(
    name="get_weather",
    description="Weather for a city.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)
SIG_A = base64.b64encode(b"\x0a\x01signature-A+/" * 3).decode()
SIG_B = base64.b64encode(b"\x0a\x02signature-B?>" * 3).decode()


def urlsafe(sig: str) -> str:
    """How the SDK re-encodes a signature (bytes field) on the wire."""
    return base64.urlsafe_b64encode(base64.b64decode(sig)).decode()


# ---------------------------------------------------------------------- fake server


class Server:
    """Queue of HTTP answers; records every request body (as JSON) and header."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.bodies: list[dict[str, Any]] = []
        self.urls: list[str] = []
        self.headers: list[dict[str, str]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        self.urls.append(str(request.url))
        self.headers.append({k.lower(): v for k, v in request.headers.items()})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    @property
    def body(self) -> dict[str, Any]:
        return self.bodies[-1]


def adapter(server: Server, model: str = MODEL, **kw: Any) -> GeminiAdapter:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(server))
    return GeminiAdapter(
        client=make_gemini_client(api_key="k", http_client=http), model=model, **kw
    )


def ok(body: dict[str, Any], headers: dict[str, str] | None = None) -> httpx2.Response:
    return httpx2.Response(200, json=body, headers=headers or {})


def sse(*chunks: dict[str, Any], headers: dict[str, str] | None = None) -> httpx2.Response:
    text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return httpx2.Response(
        200, content=text.encode(), headers={"content-type": "text/event-stream", **(headers or {})}
    )


def error(
    status: int, code: str, message: str, details: list[Any] | None = None
) -> httpx2.Response:
    err: dict[str, Any] = {"code": status, "message": message, "status": code}
    if details is not None:
        err["details"] = details
    return httpx2.Response(status, json={"error": err})


def response(
    parts: list[dict[str, Any]],
    finish: str | None = "STOP",
    usage: dict[str, Any] | None = None,
    rid: str | None = "resp-1",
) -> dict[str, Any]:
    cand: dict[str, Any] = {"content": {"role": "model", "parts": parts}, "index": 0}
    if finish:
        cand["finishReason"] = finish
    body: dict[str, Any] = {"candidates": [cand], "modelVersion": MODEL}
    if rid:
        body["responseId"] = rid
    if usage is not None:
        body["usageMetadata"] = usage
    return body


def fc(name: str, args: dict[str, Any], call_id: str | None = None, sig: str | None = None) -> dict:
    part: dict[str, Any] = {"functionCall": {"name": name, "args": args}}
    if call_id:
        part["functionCall"]["id"] = call_id
    if sig:
        part["thoughtSignature"] = sig
    return part


USAGE = {"promptTokenCount": 10, "candidatesTokenCount": 2, "totalTokenCount": 12}


def req(*messages: Message, **kw: Any) -> Request:
    return Request(messages=list(messages), **kw)


def tool_req(*messages: Message, **kw: Any) -> Request:
    return Request(messages=list(messages), tools=[WEATHER], **kw)


async def stream_events(model: GeminiAdapter, request: Request) -> list[Any]:
    return [e async for e in model.stream(request)]


def final(events: list[Any]) -> Response:
    assert isinstance(events[-1], MessageEnd)
    return events[-1].response


# ---------------------------------------------------------------------- construction


class TestConstruction:
    def test_unknown_model_needs_explicit_capabilities(self) -> None:
        with pytest.raises(ValueError, match="never guessed"):
            adapter(Server(), model="gemini-9-ultra")

    def test_explicit_capabilities_for_unknown_model(self) -> None:
        caps = ModelCapabilities(context_window=1000, max_output_tokens=100)
        model = adapter(Server(), model="gemini-9-ultra", capabilities=caps)
        assert model.capabilities is caps

    def test_builtin_profiles(self) -> None:
        lite35 = GEMINI_MODELS["gemini-3.5-flash-lite"]
        lite31 = GEMINI_MODELS["gemini-3.1-flash-lite"]
        for profile in (lite35, lite31):
            caps = profile.capabilities
            assert caps.structured_output is StructuredOutputMode.NATIVE_JSON_SCHEMA
            assert caps.effort_levels == {"minimal", "low", "medium", "high"}
            assert caps.reasoning_replay
            assert caps.context_window == 1_048_576
            assert caps.max_output_tokens == 65_536
            assert not caps.parallel_tool_calls_control
            assert profile.schema_with_tools  # "Gemini 4 and Gemini 3 series models"
        assert lite35.capabilities.sampling_params == {"stop", "seed"}
        assert lite31.capabilities.sampling_params == {
            "temperature",
            "top_p",
            "top_k",
            "stop",
            "seed",
        }
        assert lite35.rejects_prefill
        assert not lite31.rejects_prefill

    def test_sdk_retries_must_be_off(self) -> None:
        client = genai.Client(
            api_key="k",
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=3)),
        )
        with pytest.raises(ValueError, match="retries must be off"):
            GeminiAdapter(client=client, model=MODEL)

    def test_injected_client_must_use_v1(self) -> None:
        client = genai.Client(
            api_key="k",
            http_options=types.HttpOptions(
                api_version="v1beta", httpx_async_client=httpx2.AsyncClient()
            ),
        )
        with pytest.raises(ValueError, match="API version"):
            GeminiAdapter(client=client, model=MODEL)

    def test_client_without_injected_httpx_is_refused(self) -> None:
        """Without an injected httpx client the SDK would use aiohttp whenever it is
        installed, and that path retries by itself."""
        client = genai.Client(api_key="k", http_options=types.HttpOptions(api_version="v1"))
        with pytest.raises(ValueError, match="httpx2 AsyncClient"):
            GeminiAdapter(client=client, model=MODEL)

    async def test_owned_http_client_is_closed(self) -> None:
        model = GeminiAdapter(api_key="k", model=MODEL)
        owned = model._owned_http
        assert owned is not None
        assert not owned.is_closed
        await model.aclose()
        assert owned.is_closed

    async def test_injected_http_client_is_left_alone(self) -> None:
        server = Server()
        model = adapter(server)
        assert model._owned_http is None
        await model.aclose()

    async def test_api_version_pinned(self) -> None:
        server = Server(ok(response([{"text": "hi"}])))
        await adapter(server).complete(req(Message.user("hi")))
        assert server.urls[0] == (
            f"https://generativelanguage.googleapis.com/v1/models/{MODEL}:generateContent"
        )


# ---------------------------------------------------------------------- compile


class TestCompile:
    async def test_roles_and_parts(self) -> None:
        server = Server(ok(response([{"text": "done"}])))
        png = ImageBlock.from_bytes(b"\x89PNG-data", "image/png")
        url_img = ImageBlock(url="https://example.com/cat.jpg")
        call = ToolCallBlock(id="c1", name="get_weather", arguments={"city": "Paris"})
        r = tool_req(
            Message.user("look", png, url_img),
            Message.assistant("calling", call),
            Message.tool(ToolResultBlock.of(call, "18C")),
            Message.user("and now?"),
            system="be brief",
        )
        await adapter(server).complete(r)
        body = server.body
        assert body["systemInstruction"]["parts"] == [{"text": "be brief"}]
        contents = body["contents"]
        assert [c["role"] for c in contents] == ["user", "model", "user"]
        user = contents[0]["parts"]
        assert user[0] == {"text": "look"}
        assert user[1]["inlineData"]["mime_type"] == "image/png"
        assert base64.urlsafe_b64decode(user[1]["inlineData"]["data"]) == b"\x89PNG-data"
        assert user[2] == {
            "fileData": {"file_uri": "https://example.com/cat.jpg", "mime_type": "image/jpeg"}
        }
        assert contents[1]["parts"][0] == {"text": "calling"}
        assert contents[1]["parts"][1]["functionCall"]["id"] == "c1"
        # a user message right after tool results is appended to the function response
        # text (whats-new-gemini-3.5 "Inline instructions in function responses"), not
        # sent as extra parts next to it
        assert contents[2]["parts"] == [
            {
                "functionResponse": {
                    "id": "c1",
                    "name": "get_weather",
                    "response": {"output": "18C\n\nand now?"},
                }
            }
        ]
        assert body["generationConfig"]["maxOutputTokens"] == 8192  # profile default

    async def test_adjacent_user_messages_are_one_content(self) -> None:
        """Continued thread (stored user message + new input) and a multi-message inbox."""
        server = Server(ok(response([{"text": "ok"}])), ok(response([{"text": "ok"}])))
        model = adapter(server)
        png = ImageBlock.from_bytes(b"png", "image/png")
        await model.complete(req(Message.user("stored"), Message.user("new", png)))
        assert [c["role"] for c in server.body["contents"]] == ["user"]
        assert [list(p) for p in server.body["contents"][0]["parts"]] == [
            ["text"],
            ["text"],
            ["inlineData"],
        ]
        await model.complete(
            req(
                Message.user("hi"),
                Message.assistant("hello"),
                Message.user("a"),
                Message.user("b"),
                Message.user("c"),
            )
        )
        assert [(c["role"], len(c["parts"])) for c in server.body["contents"]] == [
            ("user", 1),
            ("model", 1),
            ("user", 3),
        ]

    async def test_repair_after_empty_answer_keeps_roles_alternating(self) -> None:
        """The base class drops an empty answer and appends the repair prompt as a user
        message straight after the user prompt."""
        server = Server(ok(response([], usage=USAGE)), ok(response([{"text": '{"a": 1}'}])))
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
        r = await adapter(server).complete(req(Message.user("give a"), output_schema=schema))
        assert r.parsed == {"a": 1}
        contents = server.bodies[1]["contents"]
        assert [c["role"] for c in contents] == ["user"]
        assert len(contents[0]["parts"]) == 2

    async def test_user_run_after_tool_results_is_folded(self) -> None:
        """tool, user, user: both user messages go into the function response; none is a
        Content next to it."""
        server = Server(ok(response([{"text": "ok"}])))
        call = ToolCallBlock(id="c1", name="get_weather", arguments={})
        await adapter(server).complete(
            tool_req(
                Message.user("go"),
                Message.assistant(call),
                Message.tool(ToolResultBlock.of(call, "18C")),
                Message.user("one"),
                Message.user("two"),
            )
        )
        contents = server.body["contents"]
        assert [c["role"] for c in contents] == ["user", "model", "user"]
        assert contents[2]["parts"] == [
            {
                "functionResponse": {
                    "id": "c1",
                    "name": "get_weather",
                    "response": {"output": "18C\n\none\n\ntwo"},
                }
            }
        ]

    async def test_non_object_root_schema_sent_as_is(self) -> None:
        class Cities(RootModel[list[str]]):
            pass

        server = Server(ok(response([{"text": '["Paris", "Tokyo"]'}])))
        r = await adapter(server).complete(
            req(Message.user("list"), output_schema=OutputSchema.from_model(Cities))
        )
        assert isinstance(r.parsed, Cities)
        assert r.parsed.root == ["Paris", "Tokyo"]
        assert r.text == '["Paris", "Tokyo"]'
        sent = server.body["generationConfig"]["responseJsonSchema"]
        assert sent == Cities.model_json_schema()
        assert sent["type"] == "array"  # not wrapped as {"value": ...}

    async def test_parallel_responses_follow_call_order(self) -> None:
        server = Server(ok(response([{"text": "ok"}])))
        a = ToolCallBlock(id="a", name="get_weather", arguments={"city": "Paris"})
        b = ToolCallBlock(id="b", name="get_weather", arguments={"city": "Tokyo"})
        r = tool_req(
            Message.user("both"),
            Message.assistant(a, b),
            Message.tool(ToolResultBlock.of(b, "25C"), ToolResultBlock.of(a, "18C")),
        )
        await adapter(server).complete(r)
        parts = server.body["contents"][2]["parts"]
        assert [p["functionResponse"]["response"]["output"] for p in parts] == ["18C", "25C"]

    async def test_error_result_and_images_in_function_response(self) -> None:
        server = Server(ok(response([{"text": "ok"}])))
        call = ToolCallBlock(id="a", name="get_weather", arguments={})
        png = ImageBlock.from_bytes(b"img", "image/png")
        r = tool_req(
            Message.user("x"),
            Message.assistant(call),
            Message.tool(ToolResultBlock.of(call, [TextBlock(text="boom"), png], is_error=True)),
        )
        await adapter(server).complete(r)
        response_part = server.body["contents"][2]["parts"][0]["functionResponse"]
        assert response_part["response"] == {"error": "boom"}
        assert response_part["parts"][0]["inline_data"]["mime_type"] == "image/png"

    async def test_tools_use_full_json_schema_field(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "kind": {"const": "a"},
                "value": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
            },
            "additionalProperties": False,
        }
        tool = ToolSpec(name="pick", description="", parameters=schema)
        server = Server(ok(response([{"text": "ok"}])))
        await adapter(server).complete(req(Message.user("x"), tools=[tool]))
        decl = server.body["tools"][0]["functionDeclarations"][0]
        assert decl == {"name": "pick", "parameters_json_schema": schema}
        assert "parameters" not in decl

    @pytest.mark.parametrize(
        ("choice", "expected"),
        [
            (ToolChoice.auto(), {"mode": "AUTO"}),
            (ToolChoice.none(), {"mode": "NONE"}),
            (ToolChoice.required(), {"mode": "ANY"}),
            (
                ToolChoice.tool("get_weather"),
                {"mode": "ANY", "allowedFunctionNames": ["get_weather"]},
            ),
        ],
    )
    async def test_tool_choice(self, choice: ToolChoice, expected: dict[str, Any]) -> None:
        server = Server(ok(response([{"text": "ok"}])))
        await adapter(server).complete(tool_req(Message.user("x"), tool_choice=choice))
        assert server.body["toolConfig"]["functionCallingConfig"] == expected

    async def test_no_tool_config_without_choice(self) -> None:
        server = Server(ok(response([{"text": "ok"}])))
        await adapter(server).complete(tool_req(Message.user("x")))
        assert "toolConfig" not in server.body

    @pytest.mark.parametrize("effort", ["minimal", "low", "medium", "high"])
    async def test_effort_levels(self, effort: str) -> None:
        server = Server(ok(response([{"text": "ok"}])))
        await adapter(server).complete(req(Message.user("x"), effort=effort))
        assert server.body["generationConfig"]["thinkingConfig"] == {
            "include_thoughts": True,
            "thinking_level": effort.upper(),
        }

    @pytest.mark.parametrize("effort", ["none", "xhigh", "max"])
    async def test_unsupported_effort_refused(self, effort: str) -> None:
        server = Server()
        with pytest.raises(UnsupportedCapability) as ei:
            await adapter(server).complete(req(Message.user("x"), effort=effort))
        assert ei.value.capability == "effort"
        assert server.bodies == []

    async def test_no_thinking_config_by_default(self) -> None:
        server = Server(ok(response([{"text": "ok"}])))
        await adapter(server).complete(req(Message.user("x")))
        assert "thinkingConfig" not in server.body["generationConfig"]

    async def test_token_budget_models(self) -> None:
        caps = ModelCapabilities(
            reasoning=ReasoningControl.TOKEN_BUDGET,
            effort_budgets={"none": 0, "low": 1024},
            context_window=1000,
            max_output_tokens=100,
        )
        server = Server(ok(response([{"text": "ok"}])), ok(response([{"text": "ok"}])))
        model = adapter(server, model="gemini-2.5-flash", capabilities=caps)
        await model.complete(req(Message.user("x"), effort="low"))
        assert server.body["generationConfig"]["thinkingConfig"] == {
            "include_thoughts": True,
            "thinking_budget": 1024,
        }
        await model.complete(req(Message.user("x"), effort="none"))
        assert server.body["generationConfig"]["thinkingConfig"] == {
            "include_thoughts": False,
            "thinking_budget": 0,
        }

    async def test_structured_output_native(self) -> None:
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
        server = Server(ok(response([{"text": '{"a": 1}'}])))
        r = await adapter(server).complete(
            req(Message.user("x"), output_schema=OutputSchema.from_json_schema(schema))
        )
        assert r.parsed == {"a": 1}
        gen = server.body["generationConfig"]
        assert gen["responseMimeType"] == "application/json"
        assert gen["responseJsonSchema"] == schema

    async def test_sampling_stop_seed_and_tier(self) -> None:
        server = Server(ok(response([{"text": "ok"}])))
        model = adapter(server, model="gemini-3.1-flash-lite", service_tier="flex")
        await model.complete(
            req(Message.user("x"), temperature=0.2, top_p=0.9, top_k=40, seed=7, stop=["5", "X"])
        )
        gen = server.body["generationConfig"]
        assert (gen["temperature"], gen["topP"], gen["topK"], gen["seed"]) == (0.2, 0.9, 40, 7)
        assert gen["stopSequences"] == ["5", "X"]
        assert server.body["serviceTier"] == "flex"
        assert server.headers[-1]["x-server-timeout"] == "900"  # flex default timeout

    async def test_explicit_timeout_sent(self) -> None:
        server = Server(ok(response([{"text": "ok"}])))
        await adapter(server).complete(req(Message.user("x"), timeout_s=42))
        assert server.headers[-1]["x-server-timeout"] == "42"

    async def test_cache_hints_are_advisory(self) -> None:
        server = Server(ok(response([{"text": "ok"}])), ok(response([{"text": "ok"}])))
        model = adapter(server)
        await model.complete(req(Message.user("x"), system="s"))
        plain = server.body
        hints = CacheHints.prefix(system=True, through_message=-1, ttl="long", key="k")
        await model.complete(
            req(
                Message.user("x"),
                system="s",
                cache_hints=hints.model_copy(update={"required": True}),
            )
        )
        assert server.body == plain


# ---------------------------------------------------------------------- replay


class TestReplay:
    async def test_signatures_go_back_where_they_came_from(self) -> None:
        """A multi-step loop: each step's signed call is replayed on its own part; the
        second parallel call stays unsigned; ids are sent back on calls and responses."""
        step1 = response(
            [
                fc("get_weather", {"city": "Paris"}, "id1", SIG_A),
                fc("get_weather", {"city": "Rome"}, "id2"),
            ]
        )
        step2 = response(
            [
                {"text": "thinking...", "thought": True},
                fc("get_weather", {"city": "Oslo"}, "id3", SIG_B),
            ]
        )
        server = Server(ok(step1), ok(step2), ok(response([{"text": "done"}])))
        model = adapter(server)
        r0 = tool_req(Message.user("weather?"), effort="low")
        r1 = await model.complete(r0)
        h1 = [
            *r0.messages,
            r1.message,
            Message.tool(*(ToolResultBlock.of(c, "x") for c in r1.tool_calls)),
        ]
        r2 = await model.complete(r0.model_copy(update={"messages": h1}))
        h2 = [*h1, r2.message, Message.tool(ToolResultBlock.of(r2.tool_calls[0], "y"))]
        await model.complete(r0.model_copy(update={"messages": h2}))
        contents = server.body["contents"]
        step1_parts = contents[1]["parts"]
        assert step1_parts[0]["thoughtSignature"] == urlsafe(SIG_A)
        assert step1_parts[0]["functionCall"]["id"] == "id1"
        assert "thoughtSignature" not in step1_parts[1]
        assert [p["functionResponse"]["id"] for p in contents[2]["parts"]] == ["id1", "id2"]
        step2_parts = contents[3]["parts"]
        assert step2_parts[0] == {"text": "thinking...", "thought": True}
        assert step2_parts[1]["thoughtSignature"] == urlsafe(SIG_B)
        assert contents[4]["parts"][0]["functionResponse"]["id"] == "id3"

    async def test_synthesised_ids_are_sent_on_call_and_response(self) -> None:
        body = response(
            [fc("get_weather", {"city": "Paris"}), fc("get_weather", {"city": "Rome"})], rid="R9"
        )
        server = Server(ok(body), sse(body), ok(response([{"text": "ok"}])))
        model = adapter(server)
        r0 = tool_req(Message.user("weather?"))
        done = await model.complete(r0)
        assert [c.id for c in done.tool_calls] == ["gemini_R9_0", "gemini_R9_1"]
        streamed = final(await stream_events(model, r0))
        assert [c.id for c in streamed.tool_calls] == ["gemini_R9_0", "gemini_R9_1"]
        history = [
            *r0.messages,
            done.message,
            Message.tool(*(ToolResultBlock.of(c, "v") for c in done.tool_calls)),
        ]
        await model.complete(r0.model_copy(update={"messages": history}))
        calls = server.body["contents"][1]["parts"]
        assert [p["functionCall"]["id"] for p in calls] == ["gemini_R9_0", "gemini_R9_1"]
        responses = server.body["contents"][2]["parts"]
        assert [p["functionResponse"]["id"] for p in responses] == ["gemini_R9_0", "gemini_R9_1"]
        assert done.tool_calls[0].id == history[1].tool_calls[0].id  # unchanged in history

    async def test_ids_without_response_id_never_collide(self) -> None:
        body = response([fc("get_weather", {"city": "Paris"})], rid=None)
        chunks = [response([fc("get_weather", {"city": "Paris"})], rid=None, usage=USAGE)]
        server = Server(ok(body), ok(body), sse(*chunks))
        model = adapter(server)
        a = await model.complete(tool_req(Message.user("x")))
        b = await model.complete(tool_req(Message.user("x")))
        c = final(await stream_events(model, tool_req(Message.user("x"))))
        ids = [a.tool_calls[0].id, b.tool_calls[0].id, c.tool_calls[0].id]
        assert len(set(ids)) == 3
        assert all(i.startswith("gemini_") and i.endswith("_0") for i in ids)

    async def test_foreign_calls_get_literal_placeholder_and_ids(self) -> None:
        server = Server(ok(response([{"text": "ok"}])))
        old = ToolCallBlock(
            id="toolu_old",
            name="get_weather",
            arguments={"city": "A"},
            provider="anthropic",
            raw={"x": 1},
        )
        cur1 = ToolCallBlock(
            id="toolu_1",
            name="get_weather",
            arguments={"city": "B"},
            provider="anthropic",
            raw={"x": 2},
        )
        cur2 = ToolCallBlock(
            id="call:2/odd id", name="get_weather", arguments={"city": "C"}, provider="openai"
        )
        r = tool_req(
            Message.user("first"),
            Message.assistant(
                ReasoningBlock(text="hm", provider="anthropic", raw={"signature": "s"}), old
            ),
            Message.tool(ToolResultBlock.of(old, "a")),
            Message.assistant("It is a."),
            Message.user("second"),
            Message.assistant(cur1, cur2),
            Message.tool(ToolResultBlock.of(cur1, "b"), ToolResultBlock.of(cur2, "c")),
        )
        await adapter(server).complete(r)
        contents = server.body["contents"]
        del contents[3:5]  # the model's answer and the second user message
        # previous turn: not validated, so no placeholder; the id is still sent
        assert contents[1]["parts"] == [
            {"functionCall": {"id": "toolu_old", "name": "get_weather", "args": {"city": "A"}}}
        ]
        assert contents[2]["parts"][0]["functionResponse"]["id"] == "toolu_old"
        current = contents[3]["parts"]
        # the documented literal string on the wire, not its base64 encoding
        assert current[0]["thoughtSignature"] == "skip_thought_signature_validator"
        assert "thoughtSignature" not in current[1]
        odd = current[1]["functionCall"]["id"]
        assert odd.startswith("call_")
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", odd)
        assert [c["functionCall"]["id"] for c in current] == ["toolu_1", odd]
        assert [p["functionResponse"]["id"] for p in contents[4]["parts"]] == ["toolu_1", odd]

    async def test_placeholder_constant_is_the_documented_literal(self) -> None:
        assert PLACEHOLDER_THOUGHT_SIGNATURE == "skip_thought_signature_validator"

    async def test_folded_user_message_keeps_the_current_turn(self) -> None:
        """A user message folded into the function response is no new turn for the API,
        so a foreign call before it is still in the current turn and needs the
        placeholder; its images go inside the function response."""
        server = Server(ok(response([{"text": "ok"}])))
        call = ToolCallBlock(id="t1", name="get_weather", arguments={}, provider="anthropic")
        png = ImageBlock.from_bytes(b"png", "image/png")
        r = tool_req(
            Message.user("go"),
            Message.assistant(call),
            Message.tool(ToolResultBlock.of(call, "done", is_error=True)),
            Message.user("also look", png),
        )
        await adapter(server).complete(r)
        contents = server.body["contents"]
        assert [c["role"] for c in contents] == ["user", "model", "user"]
        assert contents[1]["parts"][0]["thoughtSignature"] == "skip_thought_signature_validator"
        fr = contents[2]["parts"][0]["functionResponse"]
        assert fr["response"] == {"error": "done\n\nalso look"}
        assert fr["parts"][0]["inline_data"]["mime_type"] == "image/png"
        assert len(contents[2]["parts"]) == 1

    async def test_unfolded_user_message_starts_a_new_turn(self) -> None:
        server = Server(ok(response([{"text": "ok"}])))
        call = ToolCallBlock(id="t1", name="get_weather", arguments={}, provider="anthropic")
        r = tool_req(
            Message.user("go"),
            Message.assistant(call),
            Message.tool(ToolResultBlock.of(call, "done")),
            Message.assistant("noted"),
            Message.user("next question"),
        )
        await adapter(server).complete(r)
        contents = server.body["contents"]
        assert "thoughtSignature" not in contents[1]["parts"][0]
        assert contents[-1] == {"role": "user", "parts": [{"text": "next question"}]}

    async def test_own_raw_replay_drops_response_only_keys(self) -> None:
        server = Server(ok(response([{"text": "ok"}])))
        call = ToolCallBlock(
            id="i1",
            name="get_weather",
            arguments={"city": "P"},
            provider="gemini",
            raw={
                "function_call": {
                    "id": "i1",
                    "name": "get_weather",
                    "args": {"city": "P"},
                    "will_continue": None,
                },
                "thought_signature": urlsafe(SIG_A),
                "audio_transcription": {"text": "?"},
            },
        )
        r = tool_req(
            Message.user("x"), Message.assistant(call), Message.tool(ToolResultBlock.of(call, "r"))
        )
        await adapter(server).complete(r)
        part = server.body["contents"][1]["parts"][0]
        assert set(part) == {"functionCall", "thoughtSignature"}
        assert part["thoughtSignature"] == urlsafe(SIG_A)

    async def test_signed_empty_part_is_replayed_as_empty_part(self) -> None:
        chunks = [
            response([{"text": "Hel"}], finish=None),
            response([{"text": "lo"}], finish=None),
            response([{"text": "", "thoughtSignature": SIG_A}], usage=USAGE),
        ]
        server = Server(sse(*chunks), ok(response([{"text": "fine"}])))
        model = adapter(server)
        r0 = req(Message.user("hi"))
        first = final(await stream_events(model, r0))
        assert first.text == "Hello"
        sig_block = first.message.content[1]
        assert isinstance(sig_block, ReasoningBlock)
        assert sig_block.text == ""
        assert sig_block.raw["thought_signature"] == urlsafe(SIG_A)
        await model.complete(req(Message.user("hi"), first.message, Message.user("again")))
        # every streamed chunk goes back as its own part
        assert server.body["contents"][1]["parts"] == [
            {"text": "Hel"},
            {"text": "lo"},
            {"text": "", "thoughtSignature": urlsafe(SIG_A)},
        ]

    async def test_signed_empty_part_in_complete_response(self) -> None:
        """Non-streamed: a signature on an empty text part after a call is kept as an
        empty reasoning block and replayed on an empty part after the call."""
        parts = [
            fc("get_weather", {"city": "P"}, "i1", SIG_A),
            {"text": "", "thoughtSignature": SIG_B},
        ]
        server = Server(ok(response(parts, usage=USAGE)), ok(response([{"text": "ok"}])))
        model = adapter(server)
        r0 = tool_req(Message.user("x"))
        r1 = await model.complete(r0)
        call, sig = r1.message.content
        assert isinstance(call, ToolCallBlock)
        assert isinstance(sig, ReasoningBlock)
        assert sig.text == ""
        assert sig.provider == "gemini"
        assert sig.raw == {"text": "", "thought_signature": urlsafe(SIG_B)}
        history = [*r0.messages, r1.message, Message.tool(ToolResultBlock.of(call, "v"))]
        await model.complete(r0.model_copy(update={"messages": history}))
        assert server.body["contents"][1]["parts"][1] == {
            "text": "",
            "thoughtSignature": urlsafe(SIG_B),
        }


# ---------------------------------------------------------------------- parse


FINISH_CASES = [
    ("STOP", StopReason.END_TURN),
    ("MAX_TOKENS", StopReason.MAX_TOKENS),
    ("SAFETY", StopReason.CONTENT_FILTER),
    ("RECITATION", StopReason.CONTENT_FILTER),
    ("LANGUAGE", StopReason.CONTENT_FILTER),
    ("BLOCKLIST", StopReason.CONTENT_FILTER),
    ("PROHIBITED_CONTENT", StopReason.CONTENT_FILTER),
    ("SPII", StopReason.CONTENT_FILTER),
    ("IMAGE_SAFETY", StopReason.CONTENT_FILTER),
    ("UNEXPECTED_TOOL_CALL", StopReason.OTHER),
    ("TOO_MANY_TOOL_CALLS", StopReason.OTHER),
    ("OTHER", StopReason.OTHER),
    ("FINISH_REASON_UNSPECIFIED", StopReason.OTHER),
    ("CONTINUATION", StopReason.MAX_TOKENS),
]


class TestParse:
    @pytest.mark.parametrize(("finish", "expected"), FINISH_CASES)
    async def test_finish_reasons(self, finish: str, expected: StopReason) -> None:
        parts = [{"text": "partial"}] if finish != "SAFETY" else []
        server = Server(ok(response(parts, finish=finish)))
        r = await adapter(server).complete(req(Message.user("x")))
        assert r.stop_reason is expected
        assert r.raw_stop_reason == finish

    @pytest.mark.parametrize(
        ("finish", "cls"),
        [("MISSING_THOUGHT_SIGNATURE", AdapterError), ("PUP_LIMITED_DISABLED", AuthError)],
    )
    async def test_request_side_finish_reasons_raise(
        self, finish: str, cls: type[Exception]
    ) -> None:
        records: list[Any] = []
        server = Server(
            ok(response([], finish=finish, usage=USAGE)),
            sse(response([{"text": "a"}], finish=None), response([], finish=finish, usage=USAGE)),
        )
        model = adapter(server, usage_hooks=[records.append])
        with pytest.raises(cls):
            await model.complete(req(Message.user("x")))
        with pytest.raises(cls):
            await stream_events(model, req(Message.user("x")))
        # both calls were billed and are reported (partial)
        assert [(r.partial, r.usage.input_tokens) for r in records] == [(True, 10), (True, 10)]

    @pytest.mark.parametrize("finish", ["MALFORMED_FUNCTION_CALL", "MALFORMED_RESPONSE"])
    async def test_malformed_answers_raise_retryable(self, finish: str) -> None:
        records: list[Any] = []
        bad = response([], finish=finish, usage=USAGE)
        server = Server(ok(bad), sse(response([{"text": "a"}], finish=None), bad))
        model = adapter(server, usage_hooks=[records.append])
        with pytest.raises(UnusableAnswerError) as done:
            await model.complete(tool_req(Message.user("x")))
        with pytest.raises(UnusableAnswerError) as streamed:
            await stream_events(model, tool_req(Message.user("x")))
        for err in (done.value, streamed.value):
            assert not isinstance(err, RefusalError)
            assert err.retryable  # a resample usually fixes it
            assert finish in str(err)
        assert [r.partial for r in records] == [True, True]

    def test_finish_message_surfaces(self) -> None:
        """The SDK (3.6.1) does not map ``finishMessage`` for the Developer API
        (``_Candidate_from_mldev``), so this is checked on SDK objects built directly."""
        model = adapter(Server())
        msg = "Malformed function call: print(default_api.get_weather(city='P'"
        bad = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL, finish_message=msg
                )
            ]
        )
        with pytest.raises(UnusableAnswerError, match=re.escape(msg)):
            model._parse(bad)
        other = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=[types.Part(text="part")]),
                    finish_reason=types.FinishReason.OTHER,
                    finish_message="stopped for another reason",
                )
            ]
        )
        parsed = model._parse(other)
        assert parsed.stop_reason is StopReason.OTHER
        assert parsed.raw == {"finish_message": "stopped for another reason"}

    async def test_stop_with_calls_is_tool_use(self) -> None:
        server = Server(
            ok(response([{"text": "let me check"}, fc("get_weather", {"city": "P"}, "i")]))
        )
        r = await adapter(server).complete(tool_req(Message.user("x")))
        assert r.stop_reason is StopReason.TOOL_USE
        assert [b.type for b in r.message.content] == ["text", "tool_call"]
        call = r.tool_calls[0]
        assert call.arguments == {"city": "P"}
        assert call.arguments_text == '{"city":"P"}'
        assert call.provider == "gemini"

    async def test_prompt_blocked(self) -> None:
        blocked = {
            "promptFeedback": {"blockReason": "SAFETY"},
            "usageMetadata": {"promptTokenCount": 7, "totalTokenCount": 7},
            "modelVersion": MODEL,
        }
        server = Server(ok(blocked), ok(blocked))
        model = adapter(server)
        r = await model.complete(req(Message.user("bad")))
        assert r.stop_reason is StopReason.CONTENT_FILTER
        assert r.raw_stop_reason == "prompt_blocked:SAFETY"
        assert r.message.content == []
        assert r.usage.input_tokens == 7
        with pytest.raises(RefusalError):
            await model.complete(
                req(Message.user("bad"), output_schema={"type": "object", "properties": {}})
            )

    async def test_safety_finish_with_schema_raises_refusal(self) -> None:
        """Documented candidate shape when output is blocked: finishReason SAFETY and the
        blocked content not returned (safety-settings guide, "Safety feedback")."""
        blocked = response([], finish="SAFETY", usage=USAGE)
        blocked["candidates"][0]["safetyRatings"] = [
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "probability": "HIGH", "blocked": True}
        ]
        server = Server(ok(blocked))
        with pytest.raises(RefusalError) as ei:
            await adapter(server).complete(
                req(Message.user("bad"), output_schema={"type": "object", "properties": {}})
            )
        assert ei.value.response is not None
        assert ei.value.response.stop_reason is StopReason.CONTENT_FILTER
        assert len(server.bodies) == 1  # no repair retry

    async def test_no_candidates_without_block(self) -> None:
        server = Server(ok({"modelVersion": MODEL}))
        r = await adapter(server).complete(req(Message.user("x")))
        assert (r.stop_reason, r.raw_stop_reason) == (StopReason.OTHER, "no_candidates")

    async def test_thoughts_and_signed_text(self) -> None:
        parts = [
            {"text": "plan", "thought": True},
            {"text": "answer", "thoughtSignature": SIG_A},
        ]
        server = Server(ok(response(parts)))
        r = await adapter(server).complete(req(Message.user("x"), effort="medium"))
        reasoning, text = r.message.content
        assert isinstance(reasoning, ReasoningBlock)
        assert reasoning.text == "plan"
        assert reasoning.raw == {"text": "plan", "thought": True}
        assert isinstance(text, TextBlock)
        assert text.raw == {"text": "answer", "thought_signature": urlsafe(SIG_A)}

    async def test_every_kept_part_has_raw(self) -> None:
        server = Server(ok(response([{"text": "plain"}, {"text": ""}])))
        r = await adapter(server).complete(req(Message.user("x")))
        # the empty unsigned part carries nothing and is not kept
        assert r.message.content == [
            TextBlock(text="plain", provider="gemini", raw={"text": "plain"})
        ]

    async def test_usage_reported_when_parse_fails(self) -> None:
        records: list[Any] = []
        server = Server(ok(response([{"executableCode": {"code": "1"}}], usage=USAGE)))
        model = adapter(server, usage_hooks=[records.append])
        with pytest.raises(AdapterError):
            await model.complete(req(Message.user("x")))
        assert [(r.partial, r.usage.input_tokens, r.usage.output_tokens) for r in records] == [
            (True, 10, 2)
        ]

    @pytest.mark.parametrize(
        "part",
        [
            {"executableCode": {"language": "PYTHON", "code": "print(1)"}},
            {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "1"}},
            {"inlineData": {"mimeType": "image/png", "data": "aGk="}},
        ],
    )
    async def test_unsupported_parts_are_adapter_errors(self, part: dict[str, Any]) -> None:
        server = Server(ok(response([part])))
        with pytest.raises(AdapterError):
            await adapter(server).complete(req(Message.user("x")))

    async def test_identity_and_tier(self) -> None:
        server = Server(
            ok(
                response([{"text": "ok"}], usage=USAGE),
                headers={"x-gemini-service-tier": "standard"},
            )
        )
        r = await adapter(server, service_tier="priority").complete(req(Message.user("x")))
        assert r.model == MODEL
        assert r.request_id == "resp-1"
        assert r.service_tier == "standard"  # downgraded, as the header reports

    @pytest.mark.parametrize(
        ("requested", "header", "expected"),
        [
            (None, None, "standard"),
            ("standard", None, "standard"),
            ("flex", None, "flex"),  # flex is never upgraded: no header still means flex
            ("priority", None, "unknown"),  # may have been downgraded
            ("priority", "standard", "standard"),  # documented downgrade signal
            ("priority", "priority", "priority"),
            ("flex", "flex", "flex"),
            (None, "turbo", "unknown"),  # unrecognised value
        ],
    )
    async def test_service_tier(
        self, requested: str | None, header: str | None, expected: str
    ) -> None:
        headers = {"x-gemini-service-tier": header} if header else None
        server = Server(
            ok(response([{"text": "ok"}]), headers=headers),
            sse(response([{"text": "ok"}], usage=USAGE), headers=headers),
        )
        model = adapter(server, service_tier=requested)
        assert (await model.complete(req(Message.user("x")))).service_tier == expected
        assert final(await stream_events(model, req(Message.user("x")))).service_tier == expected

    @pytest.mark.parametrize(
        ("requested", "expected"), [("flex", "flex"), ("priority", "unknown"), (None, "standard")]
    )
    async def test_tier_of_partial_record_without_header(
        self, requested: str | None, expected: str
    ) -> None:
        records: list[Any] = []
        server = Server(ok(response([{"executableCode": {"code": "1"}}], usage=USAGE)))
        model = adapter(server, service_tier=requested, usage_hooks=[records.append])
        with pytest.raises(AdapterError):
            await model.complete(req(Message.user("x")))
        assert [(r.partial, r.service_tier) for r in records] == [(True, expected)]

    async def test_tier_of_unparseable_response(self) -> None:
        records: list[Any] = []
        server = Server(
            ok(
                response([{"executableCode": {"code": "1"}}], usage=USAGE),
                headers={"x-gemini-service-tier": "flex"},
            )
        )
        model = adapter(server, service_tier="flex", usage_hooks=[records.append])
        with pytest.raises(AdapterError):
            await model.complete(req(Message.user("x")))
        assert [(r.partial, r.service_tier) for r in records] == [(True, "flex")]


# ---------------------------------------------------------------------- usage


class TestUsage:
    async def test_usage_math(self) -> None:
        usage = {
            "promptTokenCount": 1000,
            "cachedContentTokenCount": 600,
            "toolUsePromptTokenCount": 50,
            "candidatesTokenCount": 40,
            "thoughtsTokenCount": 25,
            "totalTokenCount": 1115,
        }
        server = Server(ok(response([{"text": "ok"}], usage=usage)))
        u = (await adapter(server).complete(req(Message.user("x")))).usage
        assert u.input_tokens == 1000 - 600 + 50
        assert u.cache_read_tokens == 600
        assert u.output_tokens == 65
        assert u.reasoning_tokens == 25
        assert u.cache_write_tokens == 0
        assert u.cache_write_long_tokens == 0
        assert u.total_tokens == usage["totalTokenCount"]

    async def test_stream_usage_only_on_last_chunk(self) -> None:
        usage = {"promptTokenCount": 30, "candidatesTokenCount": 3, "totalTokenCount": 33}
        server = Server(
            sse(response([{"text": "a"}], finish=None), response([{"text": "b"}], usage=usage))
        )
        r = final(await stream_events(adapter(server), req(Message.user("x"))))
        assert (r.usage.input_tokens, r.usage.output_tokens) == (30, 3)

    async def test_late_cached_count_does_not_overcount(self) -> None:
        chunks = [
            response([{"text": "a"}], finish=None, usage={"promptTokenCount": 100}),
            response(
                [{"text": "b"}],
                usage={
                    "promptTokenCount": 100,
                    "cachedContentTokenCount": 80,
                    "candidatesTokenCount": 2,
                },
            ),
        ]
        server = Server(sse(*chunks))
        r = final(await stream_events(adapter(server), req(Message.user("x"))))
        assert (r.usage.input_tokens, r.usage.cache_read_tokens) == (20, 80)
        assert r.usage.total_input_tokens == 100


# ---------------------------------------------------------------------- streaming


class TestStreaming:
    async def test_text_chunks_one_block_separate_parts(self) -> None:
        whole = response([{"text": "Hello world"}], usage=USAGE)
        chunks = [
            response([{"text": "Hello"}], finish=None),
            response([{"text": " world"}], usage=USAGE),
        ]
        server = Server(ok(whole), sse(*chunks))
        model = adapter(server)
        done = await model.complete(req(Message.user("x")))
        events = await stream_events(model, req(Message.user("x")))
        streamed = final(events)
        assert [e.text for e in events if isinstance(e, TextDelta)] == ["Hello", " world"]
        # same canonical shape as complete(): one text block with the same text
        assert [(b.type, getattr(b, "text", None)) for b in streamed.message.content] == [
            (b.type, getattr(b, "text", None)) for b in done.message.content
        ]
        assert streamed.usage == done.usage
        # ...but the chunks stay separate parts for replay
        assert streamed.message.content[0].raw == {"parts": [{"text": "Hello"}, {"text": " world"}]}

    async def test_single_chunk_raw_equals_complete(self) -> None:
        body = response([{"text": "pong"}], usage=USAGE)
        server = Server(ok(body), sse(body))
        model = adapter(server)
        done = await model.complete(req(Message.user("x")))
        streamed = final(await stream_events(model, req(Message.user("x"))))
        assert streamed.message == done.message

    async def test_thoughts_merge_and_signed_call(self) -> None:
        chunks = [
            response([{"text": "think ", "thought": True}], finish=None),
            response([{"text": "more", "thought": True}], finish=None),
            response([fc("get_weather", {"city": "P"}, "i1", SIG_A)], usage=USAGE),
        ]
        server = Server(sse(*chunks))
        model = adapter(server)
        events = await stream_events(model, tool_req(Message.user("x"), effort="medium"))
        streamed = final(events)
        assert [e.text for e in events if isinstance(e, ReasoningDelta)] == ["think ", "more"]
        reasoning, call = streamed.message.content
        assert isinstance(reasoning, ReasoningBlock)
        assert reasoning.text == "think more"
        assert reasoning.raw == {
            "parts": [{"text": "think ", "thought": True}, {"text": "more", "thought": True}]
        }
        assert isinstance(call, ToolCallBlock)
        assert call.raw == {
            "function_call": {"id": "i1", "args": {"city": "P"}, "name": "get_weather"},
            "thought_signature": urlsafe(SIG_A),
        }
        assert streamed.stop_reason is StopReason.TOOL_USE

    async def test_calls_in_separate_chunks(self) -> None:
        chunks = [
            response([fc("get_weather", {"city": "P"}, "a", SIG_A)], finish=None),
            response([fc("get_weather", {"city": "T"}, "b")], usage=USAGE),
        ]
        server = Server(sse(*chunks))
        events = await stream_events(adapter(server), tool_req(Message.user("x")))
        starts = [e for e in events if isinstance(e, BlockStart) and e.kind == "tool_call"]
        assert [(s.index, s.tool_call_id) for s in starts] == [(0, "a"), (1, "b")]
        deltas = [e.delta for e in events if isinstance(e, ToolCallArgsDelta)]
        assert deltas == ['{"city":"P"}', '{"city":"T"}']
        r = final(events)
        assert [c.id for c in r.tool_calls] == ["a", "b"]
        assert r.stop_reason is StopReason.TOOL_USE

    async def test_signed_chunk_is_never_merged_with_unsigned_ones(self) -> None:
        """thinking guide: "Don't merge one part with a signature with another part
        without a signature" -- the signed chunk is replayed as its own part."""
        chunks = [
            response([{"text": "one"}], finish=None),
            response([{"text": "two", "thoughtSignature": SIG_A}], finish=None),
            response([{"text": "three"}], usage=USAGE),
        ]
        server = Server(sse(*chunks), ok(response([{"text": "fine"}])))
        model = adapter(server)
        first = final(await stream_events(model, req(Message.user("x"))))
        assert first.text == "onetwothree"
        assert len(first.message.content) == 1
        await model.complete(req(Message.user("x"), first.message, Message.user("again")))
        assert server.body["contents"][1]["parts"] == [
            {"text": "one"},
            {"text": "two", "thoughtSignature": urlsafe(SIG_A)},
            {"text": "three"},
        ]

    async def test_events_accumulate_to_the_final_response(self) -> None:
        chunks = [
            response([{"text": "a", "thought": True}], finish=None),
            response([{"text": "b"}], finish=None),
            response([{"text": "", "thoughtSignature": SIG_B}], usage=USAGE),
        ]
        server = Server(sse(*chunks))
        events = await stream_events(adapter(server), req(Message.user("x"), effort="low"))
        acc = StreamAccumulator()
        for e in events[:-1]:
            acc.add(e)
        assert acc.build().message == final(events).message
        assert sum(isinstance(e, MessageStop) for e in events) == 1

    async def test_prompt_blocked_stream(self) -> None:
        blocked = {
            "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
            "modelVersion": MODEL,
            "responseId": "r",
        }
        server = Server(sse(blocked))
        r = final(await stream_events(adapter(server), req(Message.user("x"))))
        assert r.stop_reason is StopReason.CONTENT_FILTER
        assert r.raw_stop_reason == "prompt_blocked:PROHIBITED_CONTENT"

    async def test_in_stream_error(self) -> None:
        err = {
            "error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}
        }
        server = Server(sse(response([{"text": "a"}], finish=None), err))
        with pytest.raises(OverloadedError) as ei:
            await stream_events(adapter(server), req(Message.user("x")))
        assert ei.value.provider == "gemini"

    async def test_stream_tier_from_header(self) -> None:
        server = Server(
            sse(
                response([{"text": "a"}], usage=USAGE),
                headers={"x-gemini-service-tier": "priority"},
            )
        )
        r = final(
            await stream_events(adapter(server, service_tier="priority"), req(Message.user("x")))
        )
        assert r.service_tier == "priority"


# ---------------------------------------------------------------------- errors


def quota_failure(quota_id: str) -> dict[str, Any]:
    return {
        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
        "violations": [{"quotaMetric": "generativelanguage.googleapis.com/x", "quotaId": quota_id}],
    }


def retry_info(delay: str) -> dict[str, Any]:
    return {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}


ERROR_CASES: list[tuple[str, Callable[[], Any], type[Exception], dict[str, Any]]] = [
    (
        "rate limit with retryDelay",
        lambda: error(
            429,
            "RESOURCE_EXHAUSTED",
            "quota",
            [quota_failure("GenerateRequestsPerMinutePerProjectPerModel"), retry_info("7s")],
        ),
        RateLimitError,
        {"retry_after": 7.0, "retryable": True, "status_code": 429},
    ),
    (
        "rate limit with fractional delay",
        lambda: error(429, "RESOURCE_EXHAUSTED", "quota", [retry_info("0.5s")]),
        RateLimitError,
        {"retry_after": 0.5},
    ),
    (
        "bare 429",
        lambda: error(429, "RESOURCE_EXHAUSTED", "Resource has been exhausted (e.g. check quota)."),
        RateLimitError,
        {"retry_after": None},
    ),
    (
        "daily quota",
        lambda: error(
            429,
            "RESOURCE_EXHAUSTED",
            "quota",
            [quota_failure("GenerateRequestsPerDayPerProjectPerModel-FreeTier"), retry_info("30s")],
        ),
        QuotaExhaustedError,
        {"retryable": False, "fallback_ok": True},
    ),
    (
        "spend cap",
        lambda: error(
            429, "RESOURCE_EXHAUSTED", "Your project has exceeded its monthly spending cap."
        ),
        QuotaExhaustedError,
        {},
    ),
    (
        "prepay depleted",
        lambda: error(402, "RESOURCE_EXHAUSTED", "Your Prepay credit balance is depleted."),
        QuotaExhaustedError,
        {"status_code": 402},
    ),
    (
        "overloaded",
        lambda: error(503, "UNAVAILABLE", "The model is overloaded."),
        OverloadedError,
        {"retryable": True},
    ),
    (
        "internal",
        lambda: error(500, "INTERNAL", "An internal error has occurred."),
        ServerError,
        {"retryable": True},
    ),
    (
        "deadline",
        lambda: error(504, "DEADLINE_EXCEEDED", "Deadline expired."),
        LLMTimeoutError,
        {"retryable": True},
    ),
    (
        "context length",
        lambda: error(
            400,
            "INVALID_ARGUMENT",
            "The input token count (1200000) exceeds the maximum number of tokens "
            "allowed (1048576).",
        ),
        ContextLengthError,
        {"fallback_ok": True},
    ),
    (
        "bad request",
        lambda: error(400, "INVALID_ARGUMENT", "Request contains an invalid argument."),
        BadRequestError,
        {"fallback_ok": False},
    ),
    (
        "invalid api key",
        lambda: error(
            400,
            "INVALID_ARGUMENT",
            "API key not valid.",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                    "reason": "API_KEY_INVALID",
                    "domain": "googleapis.com",
                }
            ],
        ),
        AuthError,
        {"status_code": 400, "retryable": False},
    ),
    (
        "free tier unavailable",
        lambda: error(
            400, "FAILED_PRECONDITION", "Gemini API free tier is not available in your country."
        ),
        AuthError,
        {},
    ),
    (
        "unauthenticated",
        lambda: error(401, "UNAUTHENTICATED", "bad credentials"),
        AuthError,
        {"status_code": 401},
    ),
    (
        "permission",
        lambda: error(403, "PERMISSION_DENIED", "denied"),
        AuthError,
        {"status_code": 403},
    ),
    (
        "deadline exceeded with a non-504 code",
        lambda: error(
            500, "DEADLINE_EXCEEDED", "Deadline expired before operation could complete."
        ),
        LLMTimeoutError,
        {"retryable": True, "status_code": 500},
    ),
    (
        "model not found",
        lambda: error(
            404,
            "NOT_FOUND",
            "models/gemini-x is not found for API version v1, or is not supported for "
            "generateContent.",
        ),
        ModelNotFoundError,
        {"fallback_ok": True},
    ),
    (
        "referenced file not found",
        lambda: error(404, "NOT_FOUND", "File https://example.com/a.png was not found."),
        BadRequestError,
        {"fallback_ok": False, "retryable": False, "status_code": 404},
    ),
    (
        "500 input context too long",
        lambda: error(500, "INTERNAL", "Your input context is too long."),
        ContextLengthError,
        {"retryable": False, "fallback_ok": True},
    ),
    (
        "non-json body",
        lambda: httpx2.Response(502, text="<html>Bad Gateway</html>"),
        ServerError,
        {"status_code": 502},
    ),
    ("read timeout", lambda: httpx2.ReadTimeout("slow"), LLMTimeoutError, {}),
    ("connect error", lambda: httpx2.ConnectError("refused"), LLMConnectionError, {}),
    (
        "dropped connection",
        lambda: httpx2.RemoteProtocolError("peer closed"),
        LLMConnectionError,
        {},
    ),
    ("garbage 200", lambda: httpx2.Response(200, text="not json"), ProviderError, {}),
]


class DroppingStream(httpx2.AsyncByteStream):
    """Delivers some SSE bytes, then the connection drops."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.data
        raise httpx2.ReadError("connection reset by peer")

    async def aclose(self) -> None:
        return None


class TestErrors:
    @pytest.mark.parametrize(
        ("label", "make", "cls", "attrs"), ERROR_CASES, ids=[c[0] for c in ERROR_CASES]
    )
    async def test_complete(
        self, label: str, make: Callable[[], Any], cls: type[Exception], attrs: dict[str, Any]
    ) -> None:
        server = Server(make())
        with pytest.raises(cls) as ei:
            await adapter(server).complete(req(Message.user("x")))
        err = ei.value
        assert getattr(err, "provider", None) == "gemini"
        for name, value in attrs.items():
            assert getattr(err, name) == value, name

    @pytest.mark.parametrize(
        ("label", "make", "cls", "attrs"),
        [c for c in ERROR_CASES if c[0] not in ("garbage 200",)],
        ids=[c[0] for c in ERROR_CASES if c[0] not in ("garbage 200",)],
    )
    async def test_stream(
        self, label: str, make: Callable[[], Any], cls: type[Exception], attrs: dict[str, Any]
    ) -> None:
        server = Server(make())
        with pytest.raises(cls):
            await stream_events(adapter(server), req(Message.user("x")))

    async def test_connection_drop_mid_stream(self) -> None:
        first = f"data: {json.dumps(response([{'text': 'po'}], finish=None))}\n\n".encode()
        dropped = httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, stream=DroppingStream(first)
        )
        server = Server(dropped)
        events: list[Any] = []
        with pytest.raises(StreamInterruptedError) as ei:  # noqa: PT012 - loop under test
            async for e in adapter(server).stream(req(Message.user("x"))):
                events.append(e)
        assert any(isinstance(e, TextDelta) for e in events)
        assert ei.value.retryable
        assert ei.value.provider == "gemini"

    async def test_in_stream_internal_error_is_not_overload(self) -> None:
        err = {
            "error": {
                "code": 500,
                "message": "An internal error has occurred.",
                "status": "INTERNAL",
            }
        }
        server = Server(sse(response([{"text": "a"}], finish=None), err))
        with pytest.raises(ServerError) as ei:
            await stream_events(adapter(server), req(Message.user("x")))
        assert not isinstance(ei.value, OverloadedError)

    def test_retry_delay_parsing(self) -> None:
        assert retry_delay_seconds({"details": [retry_info("12s")]}) == 12.0
        assert retry_delay_seconds({"details": [retry_info("1.250s")]}) == 1.25
        assert (
            retry_delay_seconds(
                {
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": {"seconds": 3, "nanos": 500_000_000},
                        }
                    ]
                }
            )
            == 3.5
        )
        assert retry_delay_seconds({"details": [retry_info("soon")]}) is None
        assert retry_delay_seconds({}) is None

    def test_hard_quota_detection(self) -> None:
        assert is_hard_quota(
            {"details": [quota_failure("GenerateRequestsPerDayPerProjectPerModel")]}
        )
        assert not is_hard_quota(
            {"details": [quota_failure("GenerateContentInputTokensPerModelPerMinute")]}
        )
        assert not is_hard_quota(
            {
                "message": "You exceeded your current quota, please check your plan and "
                "billing details."
            }
        )


# ---------------------------------------------------------------------- refusals before the network


REFUSALS: list[tuple[str, Callable[[], Request], str, str]] = [
    (
        "prefill",
        lambda: req(Message.user("x"), Message.assistant("po")),
        MODEL,
        "assistant_prefill",
    ),
    (
        "temperature on 3.5",
        lambda: req(Message.user("x"), temperature=0.5),
        MODEL,
        "sampling_params.temperature",
    ),
    ("top_k on 3.5", lambda: req(Message.user("x"), top_k=3), MODEL, "sampling_params.top_k"),
    (
        "parallel off",
        lambda: tool_req(Message.user("x"), parallel_tool_calls=False),
        MODEL,
        "parallel_tool_calls_control",
    ),
    ("six stops", lambda: req(Message.user("x"), stop=list("abcdef")), MODEL, "max_stop_sequences"),
    (
        "tool name with a dot",
        lambda: req(Message.user("x"), tools=[WEATHER.model_copy(update={"name": "get.weather"})]),
        MODEL,
        "tool_name",
    ),
    (
        "tool name",
        lambda: req(Message.user("x"), tools=[WEATHER.model_copy(update={"name": "-w"})]),
        MODEL,
        "tool_name",
    ),
    (
        "gif input",
        lambda: req(Message.user(ImageBlock.from_bytes(b"GIF89a", "image/gif"))),
        MODEL,
        "input_modalities.image",
    ),
    (
        "url without type",
        lambda: req(Message.user(ImageBlock(url="https://example.com/img"))),
        MODEL,
        "input_modalities.image",
    ),
    (
        "url image in a folded user message",
        lambda: tool_req(
            Message.user("x"),
            Message.assistant(ToolCallBlock(id="a", name="get_weather")),
            Message.tool(
                ToolResultBlock(tool_call_id="a", name="get_weather", content=[TextBlock(text="r")])
            ),
            Message.user(ImageBlock(url="https://example.com/a.png", media_type="image/png")),
        ),
        MODEL,
        "image_in_tool_results.url",
    ),
    (
        "heic in tool result",
        lambda: tool_req(
            Message.user("x"),
            Message.assistant(ToolCallBlock(id="a", name="get_weather")),
            Message.tool(
                ToolResultBlock(
                    tool_call_id="a",
                    name="get_weather",
                    content=[ImageBlock.from_bytes(b"h", "image/heic")],
                )
            ),
        ),
        MODEL,
        "image_in_tool_results",
    ),
    (
        "url image in tool result",
        lambda: tool_req(
            Message.user("x"),
            Message.assistant(ToolCallBlock(id="a", name="get_weather")),
            Message.tool(
                ToolResultBlock(
                    tool_call_id="a",
                    name="get_weather",
                    content=[ImageBlock(url="https://example.com/a.png", media_type="image/png")],
                )
            ),
        ),
        MODEL,
        "image_in_tool_results.url",
    ),
    (
        "max tokens",
        lambda: req(Message.user("x"), max_output_tokens=65_537),
        MODEL,
        "max_output_tokens",
    ),
]


class TestRefusals:
    @pytest.mark.parametrize(
        ("label", "build", "model", "capability"), REFUSALS, ids=[r[0] for r in REFUSALS]
    )
    async def test_refused_before_any_call(
        self, label: str, build: Callable[[], Request], model: str, capability: str
    ) -> None:
        server = Server()
        gemini = adapter(server, model=model)
        with pytest.raises(UnsupportedCapability) as ei:
            await gemini.complete(build())
        assert ei.value.capability == capability
        with pytest.raises(UnsupportedCapability):
            await stream_events(gemini, build())
        assert server.bodies == []

    async def test_31_accepts_prefill_and_sampling(self) -> None:
        server = Server(ok(response([{"text": "ng"}])))
        r = await adapter(server, model="gemini-3.1-flash-lite").complete(
            req(Message.user("x"), Message.assistant("po"), temperature=0.3)
        )
        assert r.text == "ng"
        assert server.body["contents"][-1] == {"role": "model", "parts": [{"text": "po"}]}

    @pytest.mark.parametrize("name", sorted(GEMINI_MODELS))
    async def test_schema_with_tools_on_flash_lite(self, name: str) -> None:
        server = Server(ok(response([{"text": "{}"}])))
        r = await adapter(server, model=name).complete(
            tool_req(Message.user("x"), output_schema={"type": "object", "properties": {}})
        )
        assert r.parsed == {}
        assert "tools" in server.body
        assert server.body["generationConfig"]["responseJsonSchema"] == {
            "type": "object",
            "properties": {},
        }

    async def test_schema_with_tools_refused_where_profile_forbids(self) -> None:
        caps = GEMINI_MODELS[MODEL].capabilities
        server = Server()
        model = adapter(
            server,
            model="gemini-2.5-flash",
            profile=GeminiModelProfile(capabilities=caps, schema_with_tools=False),
        )
        with pytest.raises(UnsupportedCapability) as ei:
            await model.complete(
                tool_req(Message.user("x"), output_schema={"type": "object", "properties": {}})
            )
        assert ei.value.capability == "structured_output+tools"
        assert server.bodies == []

    async def test_result_without_name_or_call(self) -> None:
        server = Server()
        r = Request(
            messages=[
                Message.user("x"),
                Message.tool(ToolResultBlock(tool_call_id="zz", content=[TextBlock(text="v")])),
            ],
        )
        with pytest.raises(BadRequestError):
            await adapter(server).complete(r)
