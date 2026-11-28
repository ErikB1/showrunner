"""What a model can do, and the check that refuses requests it can't serve.

Each adapter declares one :class:`ModelCapabilities` per model it is bound to.
The adapter base class calls :func:`check_request` before every call, so a
request asking for something the model can't do raises
:class:`~kit.llm.errors.UnsupportedCapability` *before any network call*
instead of being silently degraded (e.g. dropping an image, ignoring a forced
tool choice, or pretending to honour an effort level).

What is *not* an error: cache hints on a model without caching (hints never
change the answer) unless ``CacheHints.required`` is set; ``effort="none"`` on
a model without reasoning control; ``parallel_tool_calls=False`` on a model
that never makes parallel calls anyway; ``parallel_tool_calls=True`` (a
permission) on a model that makes at most one call per turn.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kit.llm.errors import UnsupportedCapability
from kit.llm.types import Effort, ImageBlock, Request, ToolResultBlock

__all__ = [
    "CachingMode",
    "Modality",
    "ModelCapabilities",
    "ReasoningControl",
    "StructuredOutputMode",
    "check_request",
]


class StructuredOutputMode(StrEnum):
    """How the model can be made to emit JSON matching a schema."""

    NATIVE_JSON_SCHEMA = "native_json_schema"
    """Provider accepts a JSON Schema for the response (OpenAI ``response_format``,
    Gemini ``responseJsonSchema``, Anthropic structured outputs). The adapter compiles
    ``Request.output_schema`` itself."""
    FORCED_TOOL = "forced_tool"
    """Emulated by the base class: a synthetic tool whose parameters are the schema, with a
    forced tool choice. Requires ``forced_tool_choice``."""
    PROMPT_ONLY = "prompt_only"
    """Emulated by the base class: schema instructions appended to the system prompt."""
    NONE = "none"
    """Structured output requests are refused."""


class ReasoningControl(StrEnum):
    NONE = "none"
    """No control (the model may or may not reason internally)."""
    EFFORT_LEVELS = "effort_levels"
    """Discrete levels; supported ones are listed in ``effort_levels``."""
    TOKEN_BUDGET = "token_budget"
    """A thinking-token budget; ``effort_budgets`` maps each supported effort to tokens."""


class CachingMode(StrEnum):
    NONE = "none"
    EXPLICIT = "explicit"
    """Caller-placed breakpoints (Anthropic ``cache_control``)."""
    AUTOMATIC = "automatic"
    """Provider caches prefixes by itself (OpenAI, Gemini implicit caching)."""


class Modality(StrEnum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    DOCUMENT = "document"


SAMPLING_PARAMS = frozenset({"temperature", "top_p", "top_k", "stop", "seed"})


class ModelCapabilities(BaseModel):
    """Declared capabilities of one model behind one adapter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    structured_output: StructuredOutputMode = StructuredOutputMode.NONE
    structured_output_object_root: bool = False
    """The provider's native/prompt-only structured output needs an object at the schema
    root (e.g. OpenAI strict mode, Anthropic structured outputs). Then the base class
    wraps a non-object schema (arrays, ``RootModel[...]``, scalars) as ``{"value": ...}``
    before ``_compile`` and unwraps the answer exactly once; the adapter sends the schema
    it is given and never wraps or unwraps itself. ``FORCED_TOOL`` mode always wraps
    (tool parameters are objects). False: non-object schemas are sent as they are and the
    answer is used as it is (and streamed incrementally)."""
    tool_calling: bool = True
    forced_tool_choice: bool = False
    """Supports tool_choice ``required`` and ``tool`` (a specific tool)."""
    parallel_tool_calls: bool = False
    """The model can return several tool calls in one turn."""
    parallel_tool_calls_control: bool = False
    """``Request.parallel_tool_calls=False`` can be enforced (only meaningful if parallel)."""
    image_in_tool_results: bool = False
    """Tool results may contain images."""
    reasoning: ReasoningControl = ReasoningControl.NONE
    effort_levels: frozenset[Effort] = frozenset()
    effort_budgets: dict[Effort, int] = Field(default_factory=dict)
    reasoning_replay: bool = False
    """The model returns reasoning artifacts (reasoning blocks and/or signatures on other
    blocks, in ``raw``) and the adapter sends them back unchanged on later turns. False
    for e.g. OpenAI on Chat Completions (no reasoning content is returned) and for hosts
    that return reasoning text but do not accept it back."""
    caching: CachingMode = CachingMode.NONE
    max_cache_breakpoints: int | None = None
    """Upper bound on ``CacheHints.breakpoints`` for EXPLICIT caching (None = unlimited)."""
    sampling_params: frozenset[str] = frozenset({"temperature", "top_p", "stop"})
    max_stop_sequences: int | None = None
    input_modalities: frozenset[Modality] = frozenset({Modality.TEXT})
    image_urls: bool = True
    """Images given by URL (``ImageBlock(url=...)``) are accepted, i.e. the provider fetches
    http(s) URLs itself (Anthropic URL image sources, OpenAI ``image_url``, Gemini
    ``file_uri`` with a public or signed HTTPS URL). Only meaningful with
    ``Modality.IMAGE``. Default True so existing declarations keep their meaning; a
    provider or host that only takes inline image data (e.g. Ollama) declares False and
    the request is refused before the call (capability ``input_modalities.image_url``)."""
    streaming: bool = True
    context_window: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    """Hard ceiling for ``Request.max_output_tokens``."""
    default_max_output_tokens: int = Field(default=4096, gt=0)
    """Used when ``Request.max_output_tokens`` is None (capped at ``max_output_tokens``).
    Deliberately not the ceiling: a ceiling-sized budget makes some SDKs refuse
    non-streaming calls (Anthropic requires streaming or an explicit timeout above
    ~21k tokens) and reserves needless context."""

    @model_validator(mode="after")
    def _consistent(self) -> ModelCapabilities:
        unknown = self.sampling_params - SAMPLING_PARAMS
        if unknown:
            raise ValueError(f"unknown sampling params: {sorted(unknown)}")
        if (
            self.structured_output is StructuredOutputMode.FORCED_TOOL
            and not self.forced_tool_choice
        ):
            raise ValueError("FORCED_TOOL structured output requires forced_tool_choice")
        if self.reasoning is ReasoningControl.EFFORT_LEVELS and not self.effort_levels:
            raise ValueError("EFFORT_LEVELS reasoning needs effort_levels")
        if self.reasoning is ReasoningControl.TOKEN_BUDGET and not self.effort_budgets:
            raise ValueError("TOKEN_BUDGET reasoning needs effort_budgets")
        return self

    def budget_for(self, effort: Effort) -> int:
        """Thinking-token budget for ``effort`` (TOKEN_BUDGET models)."""
        try:
            return self.effort_budgets[effort]
        except KeyError:
            raise UnsupportedCapability(
                f"effort {effort!r} has no token budget", capability="effort"
            ) from None


def check_request(request: Request, caps: ModelCapabilities, *, streaming: bool = False) -> None:
    """Raise :class:`UnsupportedCapability` if ``caps`` cannot serve ``request`` faithfully."""

    def fail(capability: str, message: str) -> None:
        raise UnsupportedCapability(message, capability=capability)

    if streaming and not caps.streaming:
        fail("streaming", "model does not support streaming")

    # -- tools
    if request.tools and not caps.tool_calling:
        fail("tool_calling", "model does not support tool calling")
    choice = request.tool_choice
    if choice and choice.mode in ("required", "tool") and not caps.forced_tool_choice:
        fail("forced_tool_choice", f"model cannot force tool_choice={choice.mode!r}")
    # parallel_tool_calls=True is a permission ("several calls allowed"), which a
    # single-call model trivially honours, so it is never refused.
    # Tool-only settings on a request without tools are never sent (``prepare()`` drops
    # them), so they are not refused either.
    if (
        request.tools
        and request.parallel_tool_calls is False
        and caps.parallel_tool_calls
        and not caps.parallel_tool_calls_control
    ):
        fail("parallel_tool_calls_control", "model cannot be limited to one tool call per turn")

    # -- reasoning
    effort = request.effort
    if effort is not None and effort != "none":
        if caps.reasoning is ReasoningControl.NONE:
            fail("effort", f"model has no reasoning control (effort={effort!r})")
        if caps.reasoning is ReasoningControl.EFFORT_LEVELS and effort not in caps.effort_levels:
            fail("effort", f"effort {effort!r} not in {sorted(caps.effort_levels)}")
        if caps.reasoning is ReasoningControl.TOKEN_BUDGET and effort not in caps.effort_budgets:
            fail("effort", f"effort {effort!r} has no token budget")
    if effort == "none" and caps.reasoning is not ReasoningControl.NONE:
        allowed = caps.effort_levels | frozenset(caps.effort_budgets)
        if "none" not in allowed:
            fail("effort", "model cannot turn reasoning off (effort='none')")

    # -- structured output
    if request.output_schema is not None:
        mode = caps.structured_output
        if mode is StructuredOutputMode.NONE:
            fail("structured_output", "model does not support structured output")
        if (
            mode is StructuredOutputMode.FORCED_TOOL
            and choice
            and choice.mode in ("required", "tool")
        ):
            fail(
                "structured_output",
                "forced-tool structured output cannot be combined with a forced tool_choice",
            )

    # -- caching
    hints = request.cache_hints
    if hints is not None:
        if hints.required and caps.caching is CachingMode.NONE:
            fail("caching", "caching required but the model has no prompt caching")
        if (
            caps.caching is CachingMode.EXPLICIT
            and caps.max_cache_breakpoints is not None
            and len(hints.breakpoints) > caps.max_cache_breakpoints
        ):
            fail(
                "max_cache_breakpoints",
                f"{len(hints.breakpoints)} cache breakpoints > max {caps.max_cache_breakpoints}",
            )
        n = len(request.messages)
        for bp in hints.breakpoints:
            if bp.message_index is not None and not -n <= bp.message_index < n:
                fail(
                    "cache_hints",
                    f"cache breakpoint message_index {bp.message_index} out of "
                    f"range for {n} messages",
                )

    # -- sampling
    for param in request.sampling_params_set():
        if param not in caps.sampling_params:
            fail(f"sampling_params.{param}", f"model does not support sampling param {param!r}")
    if caps.max_stop_sequences is not None and len(request.stop) > caps.max_stop_sequences:
        fail(
            "max_stop_sequences",
            f"{len(request.stop)} stop sequences > max {caps.max_stop_sequences}",
        )

    # -- limits
    if request.max_output_tokens is not None and request.max_output_tokens > caps.max_output_tokens:
        fail(
            "max_output_tokens",
            f"max_output_tokens {request.max_output_tokens} > model max {caps.max_output_tokens}",
        )

    # -- modalities
    for msg in request.messages:
        for image in msg.images:
            if (
                image.url is not None
                and Modality.IMAGE in caps.input_modalities
                and (not caps.image_urls)
            ):
                fail("input_modalities.image_url", "model does not accept images by URL")
        for block in msg.content:
            if isinstance(block, ImageBlock) and Modality.IMAGE not in caps.input_modalities:
                fail("input_modalities.image", "model does not accept image input")
            if isinstance(block, ToolResultBlock) and any(
                isinstance(c, ImageBlock) for c in block.content
            ):
                if Modality.IMAGE not in caps.input_modalities:
                    fail("input_modalities.image", "model does not accept image input")
                if not caps.image_in_tool_results:
                    fail("image_in_tool_results", "model does not accept images in tool results")
