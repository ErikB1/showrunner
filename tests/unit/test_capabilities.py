from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from kit.llm.capabilities import (
    CachingMode,
    Modality,
    ModelCapabilities,
    ReasoningControl,
    StructuredOutputMode,
    check_request,
)
from kit.llm.errors import UnsupportedCapability
from kit.llm.types import (
    CacheBreakpoint,
    CacheHints,
    ImageBlock,
    Message,
    Request,
    ToolCallBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
)

IMG = ImageBlock(url="https://example.com/x.png")


class Out(BaseModel):
    x: int


def caps(**kw: Any) -> ModelCapabilities:
    base: dict[str, Any] = {"context_window": 8000, "max_output_tokens": 1000}
    base.update(kw)
    return ModelCapabilities(**base)


def req(**kw: Any) -> Request:
    kw.setdefault("messages", [Message.user("hi")])
    return Request(**kw)


TOOLS = [ToolSpec(name="t")]


@pytest.mark.parametrize(
    ("capabilities", "request_", "capability"),
    [
        (caps(tool_calling=False), req(tools=TOOLS), "tool_calling"),
        (caps(), req(tools=TOOLS, tool_choice=ToolChoice.required()), "forced_tool_choice"),
        (caps(), req(tools=TOOLS, tool_choice=ToolChoice.tool("t")), "forced_tool_choice"),
        (
            caps(parallel_tool_calls=True),
            req(tools=TOOLS, parallel_tool_calls=False),
            "parallel_tool_calls_control",
        ),
        (caps(), req(effort="high"), "effort"),
        (
            caps(reasoning=ReasoningControl.EFFORT_LEVELS, effort_levels=frozenset({"low"})),
            req(effort="high"),
            "effort",
        ),
        (
            caps(reasoning=ReasoningControl.TOKEN_BUDGET, effort_budgets={"low": 1024}),
            req(effort="max"),
            "effort",
        ),
        (
            caps(reasoning=ReasoningControl.TOKEN_BUDGET, effort_budgets={"low": 1024}),
            req(effort="none"),
            "effort",
        ),
        (caps(), req(output_schema=Out), "structured_output"),
        (
            caps(structured_output=StructuredOutputMode.FORCED_TOOL, forced_tool_choice=True),
            req(output_schema=Out, tools=TOOLS, tool_choice=ToolChoice.tool("t")),
            "structured_output",
        ),
        (caps(), req(cache_hints=CacheHints(required=True)), "caching"),
        (
            caps(caching=CachingMode.EXPLICIT, max_cache_breakpoints=1),
            req(cache_hints=CacheHints.prefix(tools=True, system=True)),
            "max_cache_breakpoints",
        ),
        (
            caps(caching=CachingMode.EXPLICIT),
            req(
                cache_hints=CacheHints(
                    breakpoints=[CacheBreakpoint(after="message", message_index=3)]
                )
            ),
            "cache_hints",
        ),
        (caps(), req(seed=1), "sampling_params.seed"),
        (caps(), req(top_k=5), "sampling_params.top_k"),
        (caps(max_stop_sequences=1), req(stop=["a", "b"]), "max_stop_sequences"),
        (caps(), req(max_output_tokens=1001), "max_output_tokens"),
        (caps(), req(messages=[Message.user("see", IMG)]), "input_modalities.image"),
        (
            caps(input_modalities=frozenset({Modality.TEXT, Modality.IMAGE})),
            req(
                messages=[
                    Message.user("x"),
                    Message.assistant(ToolCallBlock(id="1", name="t")),
                    Message.tool(ToolResultBlock(tool_call_id="1", content=[IMG])),
                ]
            ),
            "image_in_tool_results",
        ),
        (
            caps(),
            req(
                messages=[
                    Message.user("x"),
                    Message.assistant(ToolCallBlock(id="1", name="t")),
                    Message.tool(ToolResultBlock(tool_call_id="1", content=[IMG])),
                ]
            ),
            "input_modalities.image",
        ),
    ],
)
def test_unsupported_raises(
    capabilities: ModelCapabilities, request_: Request, capability: str
) -> None:
    with pytest.raises(UnsupportedCapability) as ei:
        check_request(request_, capabilities)
    assert ei.value.capability == capability
    assert ei.value.retryable is False
    assert ei.value.fallback_ok is True


def test_streaming_unsupported() -> None:
    with pytest.raises(UnsupportedCapability) as ei:
        check_request(req(), caps(streaming=False), streaming=True)
    assert ei.value.capability == "streaming"
    check_request(req(), caps(streaming=False))  # non-streaming is fine


@pytest.mark.parametrize(
    ("capabilities", "request_"),
    [
        (caps(), req()),
        (caps(), req(effort="none")),  # no reasoning control: "none" is what you get
        (caps(), req(tools=TOOLS, parallel_tool_calls=False)),  # never parallel anyway
        (caps(), req(tools=TOOLS, parallel_tool_calls=True)),  # a permission (round-2 MINOR 6)
        (caps(), req(cache_hints=CacheHints.prefix())),  # advisory hints are ignorable
        (caps(), req(temperature=0.2, top_p=0.9, stop=["x"])),
        (caps(), req(max_output_tokens=1000)),
        (
            caps(
                reasoning=ReasoningControl.TOKEN_BUDGET,
                effort_budgets={"none": 0, "low": 1024, "high": 8192},
            ),
            req(effort="none"),
        ),
        (
            caps(structured_output=StructuredOutputMode.PROMPT_ONLY),
            req(output_schema=Out),
        ),
        (
            caps(caching=CachingMode.EXPLICIT, max_cache_breakpoints=4),
            req(cache_hints=CacheHints.prefix(tools=True, through_message=-1)),
        ),
    ],
)
def test_supported_passes(capabilities: ModelCapabilities, request_: Request) -> None:
    check_request(request_, capabilities)


def test_budget_for() -> None:
    c = caps(reasoning=ReasoningControl.TOKEN_BUDGET, effort_budgets={"low": 1024})
    assert c.budget_for("low") == 1024
    with pytest.raises(UnsupportedCapability):
        c.budget_for("high")


@pytest.mark.parametrize(
    "kw",
    [
        {"sampling_params": frozenset({"frequency_penalty"})},
        {"structured_output": StructuredOutputMode.FORCED_TOOL, "forced_tool_choice": False},
        {"reasoning": ReasoningControl.EFFORT_LEVELS},
        {"reasoning": ReasoningControl.TOKEN_BUDGET},
    ],
)
def test_inconsistent_capabilities_rejected(kw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        caps(**kw)


def test_url_images_need_image_urls() -> None:  # R3 MINOR 6
    vision = caps(input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}))
    assert vision.image_urls is True  # default keeps existing declarations valid
    check_request(req(messages=[Message.user("see", IMG)]), vision)
    no_urls = vision.model_copy(update={"image_urls": False})
    with pytest.raises(UnsupportedCapability) as ei:
        check_request(req(messages=[Message.user("see", IMG)]), no_urls)
    assert ei.value.capability == "input_modalities.image_url"
    inline = ImageBlock(data="iVBORw0KGgo=", media_type="image/png")
    check_request(req(messages=[Message.user("see", inline)]), no_urls)
    in_tool = req(
        messages=[
            Message.user("x"),
            Message.assistant(ToolCallBlock(id="1", name="t")),
            Message.tool(ToolResultBlock(tool_call_id="1", content=[IMG])),
        ]
    )
    with pytest.raises(UnsupportedCapability, match="by URL"):
        check_request(in_tool, no_urls.model_copy(update={"image_in_tool_results": True}))
