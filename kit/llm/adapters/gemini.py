"""Gemini adapter: the official ``google-genai`` SDK against the Gemini Developer API.

Which API, and why
------------------
Google now offers two APIs for its models (docs checked 2026-11-25):

* the **Interactions API**, "Generally Available and the recommended interface for all
  new projects" (https://aistudio.google.com/docs/interactions-overview);
* ``generateContent`` / ``streamGenerateContent``, which "while it is now considered
  legacy ... remains fully supported" (same page; also
  https://aistudio.google.com/docs/migrate-to-interactions: "While generateContent
  remains fully supported, we recommend the Interactions API for all new development").

This adapter deliberately uses **generateContent** (``client.aio.models.generate_content``
and ``generate_content_stream``):

1. The kit owns the conversation: canonical history is stored by us (LangGraph
   checkpointer) and every call is stateless. generateContent is stateless by design;
   the Interactions API stores requests server-side by default (``store=true``) and its
   stateless mode moves reasoning into separate ``thought`` steps, a second history
   format we would have to carry.
2. The Batch API, which the plan's eval runs use (the price table has batch prices for
   both Flash-Lite models), is listed as "not yet available in the Interactions API"
   (interactions-overview, Limitations). Explicit context caching is also
   generateContent-only, but it is ``v1beta``-only too and this adapter pins ``v1``, so it
   is not a reason here.
3. The cheap-tier models targeted here (``gemini-3.5-flash-lite``,
   ``gemini-3.1-flash-lite``) are "core mainline family" models, which keep launching on
   generateContent ("new models and capabilities beyond the core mainline family ...
   will launch on the Interactions API", interactions-overview).

The cost is that new non-mainline features will not reach this adapter; an Interactions
API adapter (``store=false``) is the natural follow-up if they are needed.

API version: pinned to ``v1`` (GA). The installed SDK (3.6.1) defaults to ``v1`` as well,
but honours ``GOOGLE_GENAI_API_VERSION``; :func:`make_gemini_client` pins it so the wire
format (and cassettes) do not depend on the environment. Everything used here
(function calling, structured output, thinking, service tiers) is listed as supported in
``v1`` (https://aistudio.google.com/api-reference/api-versions).

How canonical intent compiles (docs: https://aistudio.google.com/docs/<page>.md?generate-content=true)
------------------------------------------------------------------------------------------------------
* ``system`` → ``systemInstruction``; ``user`` → ``user`` contents; ``assistant`` →
  ``model`` contents; a ``tool`` message → one ``user`` content holding every
  ``functionResponse`` part, ordered like the calls they answer (the API returns 400 for
  "FC1, FR1, FC2, FR2" interleaving; thought-signatures FAQ).
* A ``user`` message that directly follows a ``tool`` message (and any further user
  messages in that run) is **not** sent as extra parts or Contents next to the function
  responses: whats-new-gemini-3.5 ("Inline instructions in function responses", all 3.x
  models) calls that an anti-pattern ("can lead to unexpected model behavior (e.g.
  thought leakage)") and prescribes appending such text "to the end of the function
  response text separated by two newlines". The adapter does exactly that on the last
  function response (its images go into that response's ``parts``, "include multimodal
  content inside the function response"). Such a folded message is no new user turn for
  the API, so it does not reset the current turn used by the thought-signature rule.

  **Trade-off (deliberate):** the docs only cover *instructions accompanying results*.
  The adapter cannot tell those from a genuine new user turn that follows tool results
  without a model answer in between (e.g. the agent loop closing dangling calls with
  error results and then appending the user's next request). Such a turn is folded too,
  possibly into an ``error`` field: the user's words reach the model presented as tool
  output, and the API's current turn stretches back over the earlier tool loop. That is
  consistent (no 400), but role attribution is lost; callers that need a clean new turn
  should let the model answer the tool results first. Live-check item 14.
* Other adjacent user messages are merged into one ``user`` Content ("The role for each
  Content object should alternate between user and model", text-generation guide).
* Tool results: ``response = {"output": text}`` or ``{"error": text}`` for ``is_error``
  (the SDK's ``FunctionResponse.response`` contract); images go into
  ``functionResponse.parts`` as ``inlineData`` (multimodal function responses, Gemini 3
  series; png/jpeg/webp).
* Images: ``inlineData`` (base64) or, for URLs, ``fileData.fileUri`` (file-input-methods:
  public/signed HTTPS URLs are accepted in ``file_uri``).
* Tools: ``functionDeclarations`` with ``parametersJsonSchema`` (full JSON Schema; the
  ``parameters`` field is the OpenAPI-subset ``Schema`` type). Tool choice:
  ``auto``→AUTO, ``none``→NONE, ``required``→ANY, ``tool(x)``→ANY +
  ``allowedFunctionNames=[x]`` (API reference, FunctionCallingConfig).
* ``effort`` → ``thinkingConfig.thinkingLevel`` (MINIMAL/LOW/MEDIUM/HIGH/XHIGH) for
  level models, or ``thinkingBudget`` for budget models (caller-supplied capabilities);
  ``includeThoughts=true`` is sent with it so thought summaries come back as reasoning
  blocks. ``effort=None`` sends no thinking config (model default: ``minimal`` on both
  Flash-Lite models). Gemini 3 Flash-Lite cannot switch thinking off ("the minimal setting
  means the model likely will not think (though it still potentially can)"), so
  ``effort="none"`` is refused, not approximated.
* Non-object ``output_schema`` roots (arrays, ``RootModel[list[...]]``, scalars) are sent
  as they are (``structured_output_object_root=False``): the structured-output guide lists
  ``array``, ``string``, ``integer`` ... as supported ``type`` values with no object-root
  requirement, unlike ``parametersJsonSchema``, which "must describe an object".
* Finish reasons that are not answers raise instead of returning ``StopReason.OTHER``:
  ``MALFORMED_FUNCTION_CALL`` / ``MALFORMED_RESPONSE`` → ``UnusableAnswerError`` with
  ``retryable=True`` (function-calling guide: calls "may occasionally fail with
  Malformed_Function_Call"; a resample is the remedy), ``MISSING_THOUGHT_SIGNATURE`` →
  ``AdapterError`` (our request was wrong), ``PUP_LIMITED_DISABLED`` → ``AuthError``. The
  candidate's ``finishMessage`` goes into the error message, and into ``Response.raw`` of a
  non-streamed response, *when the SDK provides it*: SDK 3.6.1 drops ``finishMessage`` for
  the Developer API (``models._Candidate_from_mldev`` does not map it), so today only the
  finish reason itself is available.
* ``output_schema`` → ``responseMimeType: application/json`` + ``responseJsonSchema``
  (structured-output guide: "set response_json_schema ... in the generation
  configuration"). Combining it with function declarations is documented for "Gemini 4
  and Gemini 3 series models" (function-calling guide, "Function calling with Structured
  output"; a preview per the structured-output guide), which includes both Flash-Lite
  3.x models (``schema_with_tools=True``). Profiles that leave it False (the default for
  caller-supplied capabilities, e.g. Gemini 2.5) refuse the combination before the call.
* ``cache_hints``: advisory only. Gemini 2.5+ models cache prefixes implicitly ("You don't
  need to configure anything", caching guide); explicit caching is a separate
  ``cachedContents`` resource with a storage price per hour, which this adapter does not
  create. Breakpoints, TTLs and ``key`` are therefore ignored; ``caching`` is declared
  ``AUTOMATIC``. Hits show up as ``cachedContentTokenCount``.
* Sampling: ``temperature``/``topP``/``topK`` are "deprecated and ignored" starting with
  Gemini 3.5 Flash-Lite (whats-new-gemini-3.6), so that model does not declare them and
  they are refused instead of being silently dropped. ``stopSequences`` (max 5) and
  ``seed`` are sent as given.
* Service tier: chosen per adapter instance (``service_tier=``), sent as ``serviceTier``;
  the tier actually used is read from the ``x-gemini-service-tier`` response header
  (priority-inference guide: priority traffic may be downgraded to standard). Without the
  header: ``flex`` when flex was requested (flex is never upgraded; it fails instead),
  ``"unknown"`` when priority was requested (it may have been downgraded), ``standard``
  otherwise. The v1 reference
  also documents ``usageMetadata.serviceTier``, but the installed SDK (3.6.1) has no such
  field and drops it while parsing, so the header is the only source.
* ``max_output_tokens`` default 8,192 (profile) includes thinking tokens ("including
  thought tokens", thinking guide); callers using ``effort="high"`` on long tasks should
  raise it.
* SDK behaviour switched off per call: automatic function calling, automatic
  continuation (long decode), and SDK retries (``HttpOptions.retry_options`` unset;
  retries belong to ``kit/llm/retry.py``). Every call carries an explicit timeout.

Replay of thought signatures (thought-signatures guide)
-------------------------------------------------------
Every part is parsed into one canonical block whose ``raw`` is the SDK ``Part`` dump
(``model_dump(mode="json", exclude_none=True)``), and own-provider blocks are sent back
from ``raw`` in order (append-only history): the signature goes back on the exact part
it came on, the function-call ``id`` with its call. In a stream, consecutive text (or
thought) chunks form **one canonical block** (so ``stream()`` and ``complete()`` agree
on block kinds), but every chunk stays a **separate part** in ``raw``
(``{"parts": [part, part, ...]}`` when there is more than one) and is replayed as such:
the thinking guide says "Don't concatenate parts with signatures together. Don't merge
one part with a signature with another part without a signature", and the SDK's own
chat keeps every streamed chunk separate. Empty unsigned text parts carry nothing and
are dropped (deliberate deviation from "replay empty-text blocks": they hold no
artifact). A signature on an empty text part (the last stream chunk, thought-signatures
FAQ 3) becomes ``ReasoningBlock(text="", raw=part)`` and is replayed as that empty part.
Note: the SDK
encodes ``bytes`` fields (signatures, inline images) as **URL-safe** base64 on the wire
(``google.genai._common.encode_unserializable_types``); protobuf's JSON mapping accepts
both alphabets, so the bytes are identical even where the text differs from the
response.

Foreign history: function-call parts the model did not produce (router fallback
mid-loop, or calls authored by our code) have no signature. In the *current turn*
(everything after the last user message with ordinary content) the first function call
of each model step gets the documented placeholder ``skip_thought_signature_validator``
(thought-signatures FAQ: "you can set the following dummy signatures of either
"context_engineering_is_the_way_to_go" or "skip_thought_signature_validator" in the
thought signature field to skip validation"). It must reach the wire as that literal
string: ``Part.thought_signature`` is ``bytes`` and the SDK base64-encodes it, so the
adapter stores the bytes whose URL-safe base64 encoding *is* the literal. Older turns
are not validated and are sent as they are.

Tool-call ids: Gemini 3 "always returns a unique id with every functionCall", and for all
3.x models "Every FunctionResponse must include the id from the corresponding
FunctionCall" (whats-new-gemini-3.5, "Function calling: strict response matching";
mismatches give "empty responses with finish_reason: STOP"). So every call is sent with
an id and its response with the same id: the API's own id for own calls, otherwise the
canonical id (synthesised or foreign), sanitised to ``[A-Za-z0-9_-]{1,64}`` (longer or
other ids become ``call_<sha256 prefix>``), identically on call and response. Where a
response carries no id, one is synthesised: ``gemini_<responseId>_<n>`` (identical in
``complete()`` and ``stream()``), or, without a ``responseId``, ``gemini_<nonce>_<n>``
with a random per-response nonce, so identical calls in different turns never collide.
"""

from __future__ import annotations

import base64
import hashlib
import mimetypes
import os
import re
import uuid
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from kit.llm.adapters.base import LLMAdapter, UsageHook
from kit.llm.capabilities import (
    CachingMode,
    Modality,
    ModelCapabilities,
    ReasoningControl,
    StructuredOutputMode,
)
from kit.llm.errors import (
    AdapterError,
    AuthError,
    BadRequestError,
    ErrorFlags,
    LLMError,
    ProviderError,
    UnsupportedCapability,
    UnusableAnswerError,
    error_from_status,
    flags_for_error_type,
)
from kit.llm.streaming import (
    BlockEnd,
    BlockStart,
    MessageStart,
    MessageStop,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCallArgsDelta,
    UsageTracker,
    UsageUpdate,
    parse_tool_arguments,
)
from kit.llm.types import (
    Effort,
    ImageBlock,
    Message,
    ReasoningBlock,
    Request,
    Response,
    Role,
    ServiceTier,
    StopReason,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    Usage,
    dumps_json,
)

__all__ = [
    "GEMINI_MODELS",
    "PLACEHOLDER_THOUGHT_SIGNATURE",
    "GeminiAdapter",
    "GeminiModelProfile",
    "GeminiPayload",
    "make_gemini_client",
]

#: Documented dummy signature for function calls the model did not produce
#: (https://aistudio.google.com/docs/thought-signatures.md?generate-content=true, FAQ 1).
PLACEHOLDER_THOUGHT_SIGNATURE = "skip_thought_signature_validator"
#: The bytes the SDK encodes (``base64.urlsafe_b64encode``) to exactly the literal above.
_PLACEHOLDER_BYTES = base64.urlsafe_b64decode(PLACEHOLDER_THOUGHT_SIGNATURE)
assert base64.urlsafe_b64encode(_PLACEHOLDER_BYTES).decode() == PLACEHOLDER_THOUGHT_SIGNATURE

API_VERSION = "v1"
DEFAULT_TIMEOUT_S = 600.0
"""Generous default when ``Request.timeout_s`` is None (thinking calls can be long)."""
FLEX_TIMEOUT_S = 900.0
"""Flex requests may queue; the flex-inference guide recommends 10 minutes or more."""

TIER_HEADER = "x-gemini-service-tier"
_TIERS: dict[str, ServiceTier] = {"standard": "standard", "flex": "flex", "priority": "priority"}

_LEVELS: dict[Effort, types.ThinkingLevel] = {
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
    "xhigh": types.ThinkingLevel.XHIGH,
}

#: Image types accepted as input (image-understanding guide, "Supported image formats").
USER_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/heic", "image/heif"})
#: Image types accepted inside function responses (function-calling guide, multimodal).
TOOL_RESULT_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})

#: Function names: the v1 reference allows dots and colons in declarations but only
#: "a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 128" for
#: FunctionCall/FunctionResponse names; the SDK adds "Must start with a letter or an
#: underscore". The intersection is used.
_FUNCTION_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,127}$")
#: Ids sent on functionCall / functionResponse; anything else is hashed into this shape.
_WIRE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

#: Part keys that are valid on input; everything else in a response dump is dropped on
#: replay (types rule 2).
_REQUEST_PART_KEYS = frozenset(
    {"text", "thought", "thought_signature", "function_call", "inline_data", "file_data"}
)
_FUNCTION_CALL_KEYS = frozenset({"id", "name", "args"})

#: The SDK's other exception classes (automatic function calling, interactions); none
#: should occur with AFC off, but every SDK error must be recognised (base contract).
_SDK_ERRORS: tuple[type[Exception], ...] = (
    genai_errors.UnknownFunctionCallArgumentError,
    genai_errors.UnsupportedFunctionError,
    genai_errors.FunctionInvocationError,
    genai_errors.ContinuationInterruptedError,
)


# ====================================================================== model profiles


@dataclass(frozen=True)
class GeminiModelProfile:
    """Capabilities of one Gemini model plus the combination rules ``ModelCapabilities``
    cannot express."""

    capabilities: ModelCapabilities
    schema_with_tools: bool = False
    """``output_schema`` may be combined with function declarations ("Gemini 4 and Gemini 3
    series models"; False refuses the combination before the call)."""
    rejects_prefill: bool = False
    """A request ending with a model turn is a 400 (Gemini 3.6 Flash / 3.5 Flash-Lite and
    later: "Prefilled model turn validation")."""


def _flash_lite_caps(sampling: Iterable[str]) -> ModelCapabilities:
    return ModelCapabilities(
        structured_output=StructuredOutputMode.NATIVE_JSON_SCHEMA,
        # responseJsonSchema takes non-object roots as they are (module docstring)
        structured_output_object_root=False,
        tool_calling=True,
        forced_tool_choice=True,
        parallel_tool_calls=True,
        # No request field limits a turn to one call (FunctionCallingConfig has none).
        parallel_tool_calls_control=False,
        image_in_tool_results=True,
        reasoning=ReasoningControl.EFFORT_LEVELS,
        effort_levels=frozenset({"minimal", "low", "medium", "high"}),
        reasoning_replay=True,
        caching=CachingMode.AUTOMATIC,
        sampling_params=frozenset(sampling),
        max_stop_sequences=5,
        input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
        # Public / signed HTTPS URLs go in fileData.fileUri and are fetched by the API
        # (file-input-methods, "External HTTP / Signed URLs"; Gemini 2.0 excluded).
        image_urls=True,
        streaming=True,
        context_window=1_048_576,
        max_output_tokens=65_536,
        default_max_output_tokens=8_192,
    )


#: Built-in profiles (sources: model pages https://aistudio.google.com/docs/models/<id>,
#: thinking guide level table, whats-new-gemini-3.6, function-calling supported models,
#: structured-output supported models; checked 2026-11-25). Other models need explicit
#: ``capabilities=`` (or ``profile=``): nothing is guessed.
GEMINI_MODELS: dict[str, GeminiModelProfile] = {
    "gemini-3.5-flash-lite": GeminiModelProfile(
        # temperature / top_p / top_k: "deprecated and ignored" from this model on.
        capabilities=_flash_lite_caps({"stop", "seed"}),
        schema_with_tools=True,
        rejects_prefill=True,
    ),
    "gemini-3.1-flash-lite": GeminiModelProfile(
        capabilities=_flash_lite_caps({"temperature", "top_p", "top_k", "stop", "seed"}),
        schema_with_tools=True,
        rejects_prefill=False,
    ),
}


def make_gemini_client(
    *,
    http_client: httpx2.AsyncClient,
    api_key: str | None = None,
) -> genai.Client:
    """A Gemini Developer API client the adapter can use: API version pinned to ``v1``,
    SDK retries off (``retry_options`` unset), and the given ``httpx2.AsyncClient`` so the
    SDK never falls back to aiohttp, whose path has an implicit retry. The caller owns
    ``http_client`` and closes it (``GeminiAdapter`` does so for the one it creates)."""
    key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ValueError("no Gemini API key: pass api_key= or set GEMINI_API_KEY")
    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(api_version=API_VERSION, httpx_async_client=http_client),
    )


@dataclass(frozen=True)
class GeminiPayload:
    """The compiled call: ``generate_content`` keyword arguments."""

    model: str
    contents: list[types.Content]
    config: types.GenerateContentConfig


# ====================================================================== the adapter


class GeminiAdapter(LLMAdapter[GeminiPayload, types.GenerateContentResponse]):
    """Gemini Developer API (generateContent) adapter. See the module docstring."""

    default_provider = "gemini"

    def __init__(
        self,
        *,
        model: str,
        client: genai.Client | None = None,
        api_key: str | None = None,
        capabilities: ModelCapabilities | None = None,
        profile: GeminiModelProfile | None = None,
        service_tier: Literal["standard", "flex", "priority"] | None = None,
        provider: str | None = None,
        usage_hooks: Sequence[UsageHook] = (),
    ) -> None:
        if profile is None:
            if capabilities is not None:
                profile = GeminiModelProfile(capabilities=capabilities)
            elif model in GEMINI_MODELS:
                profile = GEMINI_MODELS[model]
            else:
                raise ValueError(
                    f"no built-in capability profile for Gemini model {model!r} "
                    f"(known: {sorted(GEMINI_MODELS)}); pass capabilities= or profile= "
                    "explicitly: capabilities are never guessed"
                )
        elif capabilities is not None:
            raise ValueError("pass either capabilities= or profile=, not both")
        super().__init__(
            model=model,
            capabilities=profile.capabilities,
            provider=provider,
            usage_hooks=usage_hooks,
        )
        self._profile = profile
        self._owned_http: httpx2.AsyncClient | None = None
        if client is None:
            self._owned_http = httpx2.AsyncClient()
            client = make_gemini_client(api_key=api_key, http_client=self._owned_http)
        elif api_key is not None:
            raise ValueError("pass either client= or api_key=, not both")
        _check_client(client)
        self._client = client
        self._service_tier = service_tier

    @property
    def profile(self) -> GeminiModelProfile:
        return self._profile

    async def aclose(self) -> None:
        """Close the HTTP client this adapter created (an injected client is the caller's)."""
        if self._owned_http is not None:
            await self._owned_http.aclose()

    # ------------------------------------------------------------------ checks

    def _check_request(self, request: Request) -> None:
        def refuse(capability: str, message: str) -> None:
            raise UnsupportedCapability(message, capability=capability)

        if (
            request.output_schema is not None
            and request.tools
            and not (self._profile.schema_with_tools)
        ):
            refuse(
                "structured_output+tools",
                f"{self.model}: this profile does not allow a response JSON schema together "
                "with function declarations (documented for Gemini 3 / 4 series models)",
            )
        if (
            self._profile.rejects_prefill
            and request.messages
            and request.messages[-1].role is Role.ASSISTANT
        ):
            refuse(
                "assistant_prefill",
                f"{self.model} rejects requests that end with a model turn (prefill)",
            )
        for tool in request.tools:
            if not _FUNCTION_NAME.match(tool.name):
                refuse(
                    "tool_name",
                    "Gemini function names must start with a letter or underscore and use "
                    f"only letters, digits, '_' and '-': {tool.name!r}",
                )
        calls: dict[str, ToolCallBlock] = {}
        for msg, folded in zip(request.messages, _folded_flags(request.messages), strict=True):
            for block in msg.content:
                if isinstance(block, ImageBlock) and folded:
                    # sent inside the last function response (see the module docstring)
                    if block.url is not None:
                        refuse(
                            "image_in_tool_results.url",
                            "an image URL in a user message right after tool results would "
                            "go inside a function response, where URLs are not documented",
                        )
                    _check_image(block, TOOL_RESULT_IMAGE_TYPES, "image_in_tool_results")
                elif isinstance(block, ImageBlock):
                    _check_image(block, USER_IMAGE_TYPES, "input_modalities.image")
                elif isinstance(block, ToolCallBlock):
                    calls[block.id] = block
                elif isinstance(block, ToolResultBlock):
                    if block.name is None and block.tool_call_id not in calls:
                        raise BadRequestError(
                            f"tool result {block.tool_call_id!r} has no name and answers no "
                            "earlier tool call (Gemini needs the function name)"
                        )
                    for inner in block.content:
                        if isinstance(inner, ImageBlock):
                            if inner.url is not None:
                                # documented only for Files API URIs ("Return files by URI")
                                refuse(
                                    "image_in_tool_results.url",
                                    "images by URL inside a Gemini function response are not "
                                    "documented; send inline data",
                                )
                            _check_image(inner, TOOL_RESULT_IMAGE_TYPES, "image_in_tool_results")

    # ------------------------------------------------------------------ compile

    def _compile(self, request: Request) -> GeminiPayload:
        caps = self.capabilities
        config: dict[str, Any] = {
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
            "automatic_continuation": False,
            "http_options": types.HttpOptions(timeout=self._timeout_ms(request)),
            "max_output_tokens": request.max_output_tokens,
        }
        if request.system:
            config["system_instruction"] = request.system
        for name in ("temperature", "top_p", "top_k", "seed"):
            value = getattr(request, name)
            if value is not None:
                config[name] = value
        if request.stop:
            config["stop_sequences"] = list(request.stop)
        if request.tools:
            config["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description or None,
                            parameters_json_schema=t.parameters,
                        )
                        for t in request.tools
                    ]
                )
            ]
            choice = request.tool_choice
            if choice is not None:
                mode = {
                    "auto": types.FunctionCallingConfigMode.AUTO,
                    "none": types.FunctionCallingConfigMode.NONE,
                    "required": types.FunctionCallingConfigMode.ANY,
                    "tool": types.FunctionCallingConfigMode.ANY,
                }[choice.mode]
                config["tool_config"] = types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode=mode,
                        allowed_function_names=[choice.name] if choice.name else None,
                    )
                )
        if request.effort is not None:
            config["thinking_config"] = self._thinking_config(request.effort, caps)
        if request.output_schema is not None:
            config["response_mime_type"] = "application/json"
            config["response_json_schema"] = request.output_schema.json_schema
        if self._service_tier is not None:
            config["service_tier"] = types.ServiceTier(self._service_tier)
        return GeminiPayload(
            model=self.model,
            contents=self._contents(request.messages),
            config=types.GenerateContentConfig(**config),
        )

    def _timeout_ms(self, request: Request) -> int:
        seconds = request.timeout_s
        if seconds is None:
            seconds = FLEX_TIMEOUT_S if self._service_tier == "flex" else DEFAULT_TIMEOUT_S
        return max(1, int(seconds * 1000))

    @staticmethod
    def _thinking_config(effort: Effort, caps: ModelCapabilities) -> types.ThinkingConfig:
        if caps.reasoning is ReasoningControl.TOKEN_BUDGET:
            budget = caps.budget_for(effort)
            return types.ThinkingConfig(thinking_budget=budget, include_thoughts=budget > 0)
        if caps.reasoning is ReasoningControl.EFFORT_LEVELS and effort in _LEVELS:
            return types.ThinkingConfig(thinking_level=_LEVELS[effort], include_thoughts=True)
        # check_request already refused anything else; reaching here is an adapter bug.
        raise UnsupportedCapability(
            f"effort {effort!r} has no Gemini thinking setting", capability="effort"
        )

    def _contents(self, messages: list[Message]) -> list[types.Content]:
        folded = _folded_flags(messages)
        # The API's current turn starts after the last user content with ordinary parts;
        # folded user messages are not one.
        current_turn_start = 1 + max(
            (i for i, m in enumerate(messages) if m.role is Role.USER and not folded[i]),
            default=-1,
        )
        wire_ids: dict[str, str] = {}
        call_order: dict[str, int] = {}
        call_names: dict[str, str] = {}
        out: list[types.Content] = []
        for i, msg in enumerate(messages):
            if msg.role is Role.USER and folded[i]:
                out[-1] = _fold_user_message(out[-1], msg)
                continue
            if msg.role is Role.USER:
                parts = [_user_part(b) for b in msg.content]
                if i and messages[i - 1].role is Role.USER and out and out[-1].role == "user":
                    # adjacent plain user messages: one Content, so roles alternate
                    # ("The role for each Content object should alternate between user
                    # and model", text-generation guide)
                    out[-1] = out[-1].model_copy(update={"parts": [*(out[-1].parts or []), *parts]})
                    continue
                role = "user"
            elif msg.role is Role.ASSISTANT:
                parts = []
                for n, block in enumerate(msg.content):
                    block_parts = self._assistant_parts(block)
                    if isinstance(block, ToolCallBlock):
                        part, wire_id = _with_call_id(block_parts[0], block.id)
                        block_parts = [part]
                        wire_ids[block.id] = wire_id
                        call_order[block.id] = n
                        call_names[block.id] = block.name
                    parts.extend(block_parts)
                if i >= current_turn_start:
                    _sign_first_call(parts)
                role = "model"
            else:
                results = sorted(
                    msg.tool_results, key=lambda r: call_order.get(r.tool_call_id, 1 << 30)
                )
                parts = [
                    _function_response_part(
                        r,
                        wire_ids.get(r.tool_call_id) or _wire_id(r.tool_call_id),
                        r.name or call_names[r.tool_call_id],
                    )
                    for r in results
                ]
                role = "user"
            if parts:
                out.append(types.Content(role=role, parts=parts))
        return out

    def _assistant_parts(self, block: Any) -> list[types.Part]:
        own = block.provider == self.provider and block.raw is not None
        if isinstance(block, ReasoningBlock):
            # Only own reasoning reaches here (the base class drops the rest); without raw
            # there is nothing the API could verify, so it is not sent.
            return _parts_from_raw(block.raw) if own else []
        if isinstance(block, TextBlock):
            return _parts_from_raw(block.raw) if own else [types.Part(text=block.text)]
        if isinstance(block, ToolCallBlock):
            if own:
                parts = _parts_from_raw(block.raw)
                if len(parts) != 1 or parts[0].function_call is None:
                    raise AdapterError(f"Gemini raw of tool call {block.id!r} is not one call")
                return parts
            return [
                types.Part(
                    function_call=types.FunctionCall(name=block.name, args=dict(block.arguments))
                )
            ]
        raise AdapterError(f"unexpected block in an assistant message: {block.type}")

    # ------------------------------------------------------------------ send / parse

    async def _send(self, payload: GeminiPayload) -> types.GenerateContentResponse:
        return await self._client.aio.models.generate_content(
            model=payload.model, contents=payload.contents, config=payload.config
        )

    def _parse(self, raw: types.GenerateContentResponse) -> Response:
        usage = _usage(raw.usage_metadata, _GeminiUsage())
        tier = self._tier(raw)
        model = raw.model_version or self.model
        if not raw.candidates:
            stop, raw_stop = _no_candidate_stop(raw)
            return Response(
                message=Message(role=Role.ASSISTANT, content=[]),
                stop_reason=stop,
                raw_stop_reason=raw_stop,
                usage=usage,
                model=model,
                request_id=raw.response_id,
                service_tier=tier,
            )
        candidate = raw.candidates[0]
        parts = (candidate.content.parts if candidate.content else None) or []
        id_seed = raw.response_id or _nonce()
        blocks: list[Any] = []
        ordinal = 0
        for part in parts:
            _reject_unsupported(part)
            if part.function_call is not None:
                blocks.append(self._call_block(part, id_seed, ordinal))
                ordinal += 1
                continue
            text = part.text or ""
            if part.thought or (not text and part.thought_signature is not None):
                # thought summary, or a signature on an empty text part (types rule 4)
                blocks.append(
                    ReasoningBlock(text=text, provider=self.provider, raw=_dump_part(part))
                )
            elif text:
                blocks.append(TextBlock(text=text, provider=self.provider, raw=_dump_part(part)))
            # an empty, unsigned text part carries nothing and is not kept
        stop, raw_stop = _finish(
            candidate.finish_reason, has_calls=ordinal > 0, message=candidate.finish_message
        )
        return Response(
            message=Message(role=Role.ASSISTANT, content=blocks),
            stop_reason=stop,
            raw_stop_reason=raw_stop,
            usage=usage,
            model=model,
            request_id=raw.response_id,
            service_tier=tier,
            # debugging only (never sent back): the provider's explanation of the stop
            raw={"finish_message": candidate.finish_message} if candidate.finish_message else None,
        )

    def _call_block(self, part: types.Part, id_seed: str, ordinal: int) -> ToolCallBlock:
        fc = part.function_call
        assert fc is not None
        args_text = dumps_json(fc.args or {})
        args, invalid = parse_tool_arguments(args_text)
        return ToolCallBlock(
            id=fc.id or f"gemini_{id_seed}_{ordinal}",
            name=fc.name or "",
            arguments=args,
            invalid_arguments=invalid,
            arguments_text=args_text,
            provider=self.provider,
            raw=_dump_part(part),
        )

    def _tier(self, response: types.GenerateContentResponse) -> ServiceTier:
        """The tier the call was served on.

        * ``x-gemini-service-tier`` present: that tier (``"unknown"`` if unrecognised).
        * absent, flex requested: ``flex``. A successful flex call cannot have run on
          another tier ("the system won't automatically upgrade a Flex request to the
          Standard tier", flex-inference guide; it fails with 503/429 instead).
        * absent, priority requested: ``"unknown"``. Priority may be downgraded to
          standard and the header is how the priority-inference guide says to detect it,
          so neither tier can be assumed.
        * absent, no tier (or standard) requested: ``standard``.
        """
        headers = response.sdk_http_response.headers if response.sdk_http_response else None
        reported = {k.lower(): v for k, v in (headers or {}).items()}.get(TIER_HEADER)
        if reported:
            return _TIERS.get(reported.strip().lower(), "unknown")
        if self._service_tier == "flex":
            return "flex"
        if self._service_tier == "priority":
            return "unknown"
        return "standard"

    def _service_tier_of(self, raw: Any) -> ServiceTier | None:
        if isinstance(raw, types.GenerateContentResponse):
            return self._tier(raw)
        return None

    # ------------------------------------------------------------------ stream

    async def _stream_events(self, payload: GeminiPayload) -> AsyncIterator[StreamEvent]:
        stream = await self._client.aio.models.generate_content_stream(
            model=payload.model, contents=payload.contents, config=payload.config
        )
        state = _StreamState(self)
        try:
            async for chunk in stream:
                events, error = state.feed(chunk)
                for event in events:
                    yield event
                if error is not None:
                    raise error
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()

    # ------------------------------------------------------------------ errors

    def _map_error(self, exc: Exception) -> LLMError | None:
        """SDK exceptions only. Raw ``httpx2``/``httpx`` transport errors (which the SDK
        raises unwrapped) are classified by the base class, which knows whether stream
        events were already seen (``StreamInterruptedError``)."""
        if isinstance(exc, genai_errors.APIError):
            return _map_api_error(exc)
        if isinstance(exc, genai_errors.UnknownApiResponseError):
            return ProviderError(f"unparseable Gemini response: {exc}")
        if isinstance(exc, _SDK_ERRORS):
            return ProviderError(f"google-genai error: {type(exc).__name__}: {exc}")
        return None

    def _usage_of(self, raw: Any) -> Usage | None:
        meta = getattr(raw, "usage_metadata", None)
        return _usage(meta, _GeminiUsage()) if meta is not None else None


# ====================================================================== streaming state


@dataclass
class _OpenBlock:
    index: int
    kind: Literal["text", "reasoning"]
    parts: list[types.Part] = field(default_factory=list)


class _StreamState:
    """Turns ``streamGenerateContent`` chunks into canonical events.

    Consecutive text chunks form one text block and consecutive thought chunks one
    reasoning block (as ``complete()`` returns one part for them), but each chunk's part is
    kept separately in ``raw`` and replayed separately: signed parts are never merged with
    others (thinking guide, "Signatures"). A signature on an empty text part is its own
    ``ReasoningBlock(text="")``. Function calls arrive whole (``partialArgs`` "is not
    supported in Gemini API", SDK FunctionCall) and become start + one args delta + end.
    """

    def __init__(self, adapter: GeminiAdapter) -> None:
        self.adapter = adapter
        self.provider = adapter.provider
        self.started = False
        self.stopped = False
        self.next_index = 0
        self.open: _OpenBlock | None = None
        self.ordinal = 0
        self.id_seed: str | None = None
        self.usage = _GeminiUsage()

    def feed(
        self, chunk: types.GenerateContentResponse
    ) -> tuple[list[StreamEvent], LLMError | None]:
        """Events for one chunk, plus an error to raise after yielding them (a finish
        reason that is not an answer: the usage in the same chunk is reported first)."""
        events: list[StreamEvent] = []
        if self.id_seed is None:
            self.id_seed = chunk.response_id or _nonce()
        if not self.started:
            self.started = True
            events.append(
                MessageStart(
                    provider=self.provider,
                    model=chunk.model_version,
                    request_id=chunk.response_id,
                    service_tier=self.adapter._tier(chunk),
                )
            )
        candidate = chunk.candidates[0] if chunk.candidates else None
        parts = (candidate.content.parts if candidate and candidate.content else None) or []
        for part in parts:
            events.extend(self._part(part))
        if chunk.usage_metadata is not None:
            events.append(UsageUpdate(usage=_usage(chunk.usage_metadata, self.usage)))
        if self.stopped:
            return events, None
        if candidate is not None and candidate.finish_reason is not None:
            events.extend(self._close())
            try:
                stop, raw_stop = _finish(
                    candidate.finish_reason,
                    has_calls=self.ordinal > 0,
                    message=candidate.finish_message,
                )
            except LLMError as exc:
                return events, exc
            events.append(MessageStop(stop_reason=stop, raw_stop_reason=raw_stop))
            self.stopped = True
        elif candidate is None and chunk.prompt_feedback is not None:
            stop, raw_stop = _no_candidate_stop(chunk)
            events.extend(self._close())
            events.append(MessageStop(stop_reason=stop, raw_stop_reason=raw_stop))
            self.stopped = True
        return events, None

    def _part(self, part: types.Part) -> list[StreamEvent]:
        _reject_unsupported(part)
        events: list[StreamEvent] = []
        if part.function_call is not None:
            fc = part.function_call
            if fc.partial_args or fc.will_continue:
                raise AdapterError("streamed partial function-call arguments are not supported")
            events.extend(self._close())
            assert self.id_seed is not None
            block = self.adapter._call_block(part, self.id_seed, self.ordinal)
            self.ordinal += 1
            index = self._take_index()
            events.append(
                BlockStart(
                    index=index,
                    kind="tool_call",
                    tool_call_id=block.id,
                    tool_name=block.name,
                    provider=self.provider,
                )
            )
            events.append(ToolCallArgsDelta(index=index, delta=block.arguments_text or "{}"))
            events.append(BlockEnd(index=index, provider=self.provider, raw=block.raw))
            return events
        text = part.text or ""
        if part.thought:
            kind: Literal["text", "reasoning"] = "reasoning"
        elif text:
            kind = "text"
        elif part.thought_signature is not None:
            # signature on an empty text part: its own (empty) reasoning block
            events.extend(self._close())
            index = self._take_index()
            events.append(BlockStart(index=index, kind="reasoning", provider=self.provider))
            events.append(BlockEnd(index=index, provider=self.provider, raw=_dump_part(part)))
            return events
        else:
            return events  # an empty, unsigned text part carries nothing
        block = self.open
        if block is None or block.kind != kind:
            events.extend(self._close())
            block = self.open = _OpenBlock(index=self._take_index(), kind=kind)
            events.append(BlockStart(index=block.index, kind=kind, provider=self.provider))
        block.parts.append(part)
        if text:
            events.append(
                ReasoningDelta(index=block.index, text=text)
                if kind == "reasoning"
                else TextDelta(index=block.index, text=text)
            )
        return events

    def _close(self) -> list[StreamEvent]:
        block = self.open
        if block is None:
            return []
        self.open = None
        dumps = [_dump_part(p) for p in block.parts]
        raw = dumps[0] if len(dumps) == 1 else {"parts": dumps}
        return [BlockEnd(index=block.index, provider=self.provider, raw=raw)]

    def _take_index(self) -> int:
        index = self.next_index
        self.next_index += 1
        return index


# ====================================================================== helpers


def _check_client(client: genai.Client) -> None:
    api = getattr(client, "_api_client", None)
    if getattr(api, "vertexai", False):
        raise ValueError("GeminiAdapter targets the Gemini Developer API; got a Vertex AI client")
    options = getattr(api, "_http_options", None)
    if getattr(options, "retry_options", None) is not None:
        raise ValueError(
            "the genai client has HttpOptions.retry_options set: SDK retries must be off "
            "(kit/llm/retry.py owns retries)"
        )
    if getattr(options, "httpx_async_client", None) is None:
        # Without an injected httpx client the SDK uses aiohttp whenever it is importable,
        # and that path retries connection errors by itself (_api_client._use_aiohttp).
        raise ValueError(
            "the genai client has no injected httpx2 AsyncClient (HttpOptions."
            "httpx_async_client); build it with make_gemini_client"
        )
    version = getattr(options, "api_version", None)
    if version != API_VERSION:
        raise ValueError(
            f"the genai client uses API version {version!r}; GeminiAdapter needs "
            f"{API_VERSION!r} (build it with make_gemini_client)"
        )


def _check_image(block: ImageBlock, allowed: frozenset[str], capability: str) -> None:
    media_type = block.media_type or (
        mimetypes.guess_type(block.url)[0] if block.url is not None else None
    )
    if media_type is None:
        raise UnsupportedCapability(
            "image URL without media_type (Gemini fileData needs a MIME type)",
            capability=capability,
        )
    if media_type.lower() not in allowed:
        raise UnsupportedCapability(
            f"image type {media_type!r} not accepted here (allowed: {sorted(allowed)})",
            capability=capability,
        )


def _image_mime(block: ImageBlock) -> str:
    mime = block.media_type or (mimetypes.guess_type(block.url or "")[0])
    if mime is None:  # _check_request refuses this before compile
        raise UnsupportedCapability("image without media type", capability="input_modalities")
    return mime


def _user_part(block: Any) -> types.Part:
    if isinstance(block, TextBlock):
        return types.Part(text=block.text)
    if isinstance(block, ImageBlock):
        if block.data is not None:
            return types.Part(
                inline_data=types.Blob(mime_type=_image_mime(block), data=block.bytes())
            )
        return types.Part(
            file_data=types.FileData(file_uri=block.url, mime_type=_image_mime(block))
        )
    raise AdapterError(f"unexpected block in a user message: {block.type}")


def _folded_flags(messages: Sequence[Message]) -> list[bool]:
    """For each message: is it a user message appended to the preceding function
    responses (whats-new-gemini-3.5, "Inline instructions in function responses")? That is
    every user message in an unbroken run of user messages right after a tool message, so
    no user Content is ever sent next to a function-response Content."""
    out: list[bool] = []
    for i, message in enumerate(messages):
        previous = messages[i - 1] if i else None
        out.append(
            message.role is Role.USER
            and previous is not None
            and (previous.role is Role.TOOL or (previous.role is Role.USER and out[i - 1]))
        )
    return out


def _fold_user_message(content: types.Content, message: Message) -> types.Content:
    """Append ``message`` to the last function response of ``content``: its text "to the
    end of the function response text separated by two newlines", its images into that
    response's ``parts``."""
    parts = list(content.parts or [])
    last = parts[-1].function_response if parts else None
    if last is None:
        raise AdapterError("a folded user message must follow function responses")
    response = dict(last.response or {})
    key = "error" if "error" in response else "output"
    texts = [b.text for b in message.content if isinstance(b, TextBlock)]
    if texts:
        current = str(response.get(key, ""))
        response[key] = "\n\n".join([current, *texts]) if current else "\n\n".join(texts)
    media = list(last.parts or [])
    media.extend(_function_response_media(b) for b in message.content if isinstance(b, ImageBlock))
    parts[-1] = types.Part(
        function_response=last.model_copy(update={"response": response, "parts": media or None})
    )
    return content.model_copy(update={"parts": parts})


def _function_response_media(block: ImageBlock) -> types.FunctionResponsePart:
    if block.data is not None:
        return types.FunctionResponsePart(
            inline_data=types.FunctionResponseBlob(mime_type=_image_mime(block), data=block.bytes())
        )
    return types.FunctionResponsePart(
        file_data=types.FunctionResponseFileData(file_uri=block.url, mime_type=_image_mime(block))
    )


def _wire_id(call_id: str) -> str:
    """A tool-call id in a shape the API accepts, deterministic for the same input."""
    if _WIRE_ID.match(call_id):
        return call_id
    return "call_" + hashlib.sha256(call_id.encode()).hexdigest()[:24]


def _with_call_id(part: types.Part, call_id: str) -> tuple[types.Part, str]:
    """``part`` with an id on its function call (the API's own id if the part has one,
    else the sanitised canonical id), and that id for the matching response."""
    fc = part.function_call
    assert fc is not None
    if fc.id:
        return part, fc.id
    wire = _wire_id(call_id)
    return part.model_copy(update={"function_call": fc.model_copy(update={"id": wire})}), wire


def _nonce() -> str:
    """Per-response id seed when the API sent no ``responseId``."""
    return uuid.uuid4().hex[:16]


def _function_response_part(result: ToolResultBlock, call_id: str, name: str) -> types.Part:
    texts = [b.text for b in result.content if isinstance(b, TextBlock)]
    media = [_function_response_media(b) for b in result.content if isinstance(b, ImageBlock)]
    key = "error" if result.is_error else "output"
    return types.Part(
        function_response=types.FunctionResponse(
            id=call_id,
            name=name,
            response={key: "\n".join(texts)},
            parts=media or None,
        )
    )


def _sign_first_call(parts: list[types.Part]) -> None:
    """Current turn: the first function call of a model step must carry a signature; give
    calls the model did not sign the documented placeholder."""
    for i, part in enumerate(parts):
        if part.function_call is None:
            continue
        if part.thought_signature is None:
            # bytes whose (URL-safe base64) wire form is the documented literal string
            parts[i] = part.model_copy(update={"thought_signature": _PLACEHOLDER_BYTES})
        return


def _parts_from_raw(raw: Any) -> list[types.Part]:
    """Request parts from an own block's ``raw``: one Part dump, or ``{"parts": [...]}``
    for a streamed block whose chunks stay separate parts."""
    if isinstance(raw, Mapping) and isinstance(raw.get("parts"), list):
        return [_part_from_raw(p) for p in raw["parts"]]
    return [_part_from_raw(raw)]


def _part_from_raw(raw: Any) -> types.Part:
    if not isinstance(raw, Mapping):
        raise AdapterError(f"Gemini raw block is not a Part mapping: {raw!r}")
    data = {k: v for k, v in raw.items() if k in _REQUEST_PART_KEYS and v is not None}
    call = data.get("function_call")
    if isinstance(call, Mapping):
        data["function_call"] = {
            k: v for k, v in call.items() if k in _FUNCTION_CALL_KEYS and v is not None
        }
    return types.Part.model_validate(data)


def _dump_part(part: types.Part) -> dict[str, Any]:
    return part.model_dump(mode="json", exclude_none=True)


def _reject_unsupported(part: types.Part) -> None:
    for name in ("executable_code", "code_execution_result", "tool_call", "tool_response"):
        if getattr(part, name, None) is not None:
            raise AdapterError(
                f"Gemini returned a provider-executed tool part ({name}); the kit never "
                "enables server-side tools"
            )
    for name in ("inline_data", "file_data"):
        if getattr(part, name, None) is not None:
            raise AdapterError(
                f"Gemini returned a {name} output part; only text output is supported"
            )


#: Finish reasons a retry (a fresh sample) usually fixes.
_RESAMPLE_REASONS = frozenset({"MALFORMED_FUNCTION_CALL", "MALFORMED_RESPONSE"})

_FILTER_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "LANGUAGE",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
        "ESCALATION",
        "MODEL_ARMOR",
    }
)


def _finish(
    reason: Any, *, has_calls: bool, message: str | None = None
) -> tuple[StopReason, str | None]:
    """``finishReason`` → canonical stop. Gemini reports STOP (not a tool reason) when it
    returns function calls, so calls make it ``TOOL_USE``. STOP also covers stop
    sequences (SDK FinishReason.STOP: "natural stopping point or a configured stop
    sequence"), so ``STOP_SEQUENCE`` is never reported. ``message`` is the candidate's
    ``finishMessage``, carried into the errors raised here."""
    raw = _enum_name(reason)
    detail = f" (finishMessage: {message})" if message else ""
    if raw == "STOP":
        return (StopReason.TOOL_USE if has_calls else StopReason.END_TURN), raw
    if raw in ("MAX_TOKENS", "CONTINUATION"):
        return StopReason.MAX_TOKENS, raw
    if raw in _FILTER_REASONS:
        return StopReason.CONTENT_FILTER, raw
    if raw == "MISSING_THOUGHT_SIGNATURE":
        # "Request has at least one thought signature missing": our request was wrong
        raise AdapterError(
            "Gemini finished with MISSING_THOUGHT_SIGNATURE: the request lacked a required "
            f"thought signature (adapter bug){detail}"
        )
    if raw == "PUP_LIMITED_DISABLED":
        # "the user account is limited or disabled due to Prohibited Use Policy violations"
        raise AuthError(
            f"Gemini finished with PUP_LIMITED_DISABLED: the account is limited or disabled{detail}"
        )
    if raw in _RESAMPLE_REASONS:
        # "the tool call may occasionally fail with Malformed_Function_Call"
        # (function-calling guide): a stochastic failure that a resample usually fixes,
        # so retryable (instance override) for kit/llm/retry.py.
        raise UnusableAnswerError(
            f"Gemini finished with {raw}: no usable answer{detail}", retryable=True
        )
    # Other answer-side reasons (the request was fine, the answer is not usable as such):
    # UNEXPECTED_TOOL_CALL, TOO_MANY_TOOL_CALLS, OTHER, unknown values. With an
    # output_schema the base class raises UnusableAnswerError for them.
    return StopReason.OTHER, raw


def _no_candidate_stop(response: types.GenerateContentResponse) -> tuple[StopReason, str]:
    feedback = response.prompt_feedback
    reason = _enum_name(feedback.block_reason) if feedback is not None else None
    if reason:
        return StopReason.CONTENT_FILTER, f"prompt_blocked:{reason}"
    return StopReason.OTHER, "no_candidates"


def _enum_name(value: Any) -> str | None:
    if value is None:
        return None
    return str(getattr(value, "value", value))


@dataclass
class _GeminiUsage:
    """Latest raw Gemini counts (they may arrive on several chunks), fed to a
    ``UsageTracker`` so derived values never overcount when a count arrives late."""

    prompt: int | None = None
    tool_use: int | None = None
    tracker: UsageTracker = field(
        default_factory=lambda: UsageTracker(
            input_includes_cache=True, output_includes_reasoning=False
        )
    )


def _usage(meta: types.GenerateContentResponseUsageMetadata | None, acc: _GeminiUsage) -> Usage:
    """Gemini usage → canonical: ``promptTokenCount`` includes cached tokens (subtract
    ``cachedContentTokenCount``); ``toolUsePromptTokenCount`` is input billed at the normal
    rate; ``candidatesTokenCount`` excludes thoughts (``totalTokenCount`` is the sum of
    prompt, candidates, tool-use prompt and thoughts), so thoughts are added to output.
    No cache-write count exists for Gemini, so none is ever reported."""
    if meta is None:
        return acc.tracker.usage()
    if meta.prompt_token_count is not None:
        acc.prompt = meta.prompt_token_count
    if meta.tool_use_prompt_token_count is not None:
        acc.tool_use = meta.tool_use_prompt_token_count
    total_input = (
        None
        if acc.prompt is None and acc.tool_use is None
        else (acc.prompt or 0) + (acc.tool_use or 0)
    )
    return acc.tracker.update(
        input=total_input,
        cache_read=meta.cached_content_token_count,
        output=meta.candidates_token_count,
        reasoning=meta.thoughts_token_count,
    )


# ---------------------------------------------------------------------- error mapping

_CONTEXT_LENGTH = re.compile(
    r"input token count.*exceeds the maximum|exceeds the maximum number of tokens|"
    r"context (window|length)|context is too long|too many tokens|request.*too long",
    re.IGNORECASE | re.DOTALL,
)
_MODEL_NOT_FOUND = re.compile(
    r"\bmodels/|is not found for API version|not supported for generateContent|\bmodel\b",
    re.IGNORECASE,
)
_HARD_QUOTA_TEXT = re.compile(r"spend(ing)? cap|prepay|credit balance", re.IGNORECASE)
_AUTH_REASONS = frozenset(
    {"API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_SERVICE_BLOCKED", "ACCESS_TOKEN_EXPIRED"}
)
_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)s\s*$")


def _error_body(exc: genai_errors.APIError) -> dict[str, Any]:
    details = exc.details
    if isinstance(details, Mapping):
        inner = details.get("error", details)
        if isinstance(inner, Mapping):
            return dict(inner)
    return {}


def _detail_entries(body: Mapping[str, Any], type_suffix: str) -> list[Mapping[str, Any]]:
    entries = body.get("details")
    if not isinstance(entries, list):
        return []
    return [
        e
        for e in entries
        if isinstance(e, Mapping) and str(e.get("@type", "")).endswith(type_suffix)
    ]


def retry_delay_seconds(body: Mapping[str, Any]) -> float | None:
    """``google.rpc.RetryInfo.retryDelay`` (a protobuf Duration string such as ``"7s"`` or
    ``"0.5s"``) from an error body, in seconds."""
    for entry in _detail_entries(body, "google.rpc.RetryInfo"):
        delay = entry.get("retryDelay")
        if isinstance(delay, str):
            match = _DURATION.match(delay)
            if match:
                return float(match.group(1))
        elif isinstance(delay, Mapping):  # {"seconds": ..., "nanos": ...} form
            seconds = float(delay.get("seconds", 0) or 0)
            return seconds + float(delay.get("nanos", 0) or 0) / 1e9
    return None


def is_hard_quota(body: Mapping[str, Any]) -> bool:
    """A 429 that waiting a few seconds will not fix: a per-day quota violation
    (``QuotaFailure.violations[].quotaId`` like ``GenerateRequestsPerDayPerProjectPerModel``)
    or a spend cap / prepay balance message."""
    for entry in _detail_entries(body, "google.rpc.QuotaFailure"):
        for violation in entry.get("violations") or []:
            if not isinstance(violation, Mapping):
                continue
            ident = f"{violation.get('quotaId', '')} {violation.get('quotaMetric', '')}"
            if "perday" in ident.lower().replace("_", "").replace("-", ""):
                return True
    return bool(_HARD_QUOTA_TEXT.search(str(body.get("message", ""))))


#: google.rpc status strings → classification flags (api-errors table).
_STATUS_FLAGS: dict[str, ErrorFlags] = {
    "unavailable": {"overloaded": True},
    "internal": {"server_error": True},
    "unauthenticated": {"auth": True},
    "permission_denied": {"auth": True},
    # "Gemini API free tier is not available in your country. Please enable billing"
    # (api-errors): an account-configuration problem, like auth.
    "failed_precondition": {"auth": True},
    "invalid_argument": {"bad_request": True},
    "deadline_exceeded": {"timeout": True},
}


def _map_api_error(exc: genai_errors.APIError) -> LLMError:
    body = _error_body(exc)
    status = str(exc.status or body.get("status") or "").upper()
    code = int(exc.code or body.get("code") or 0)
    message = str(exc.message or body.get("message") or exc)
    response = getattr(exc, "response", None)
    raw_headers = getattr(response, "headers", None)
    headers: dict[str, str] | None = (
        {str(k): str(v) for k, v in raw_headers.items()} if raw_headers is not None else None
    )
    text = f"{status or code}: {message}"
    flags = flags_for_error_type(status, extra=_STATUS_FLAGS)
    reasons = {str(e.get("reason", "")) for e in _detail_entries(body, "google.rpc.ErrorInfo")}
    if code == 402:
        flags = ErrorFlags(quota_exhausted=True)
    elif status == "RESOURCE_EXHAUSTED" or code == 429:
        flags = (
            ErrorFlags(quota_exhausted=True)
            if is_hard_quota(body)
            else ErrorFlags(rate_limited=True)
        )
    elif reasons & _AUTH_REASONS:  # e.g. 400 INVALID_ARGUMENT / API_KEY_INVALID
        flags = ErrorFlags(auth=True)
    elif code in (400, 500) and _CONTEXT_LENGTH.search(message):
        # 500 INTERNAL is also documented for "Your input context is too long" (api-errors)
        flags = ErrorFlags(context_length=True)
    elif status == "NOT_FOUND" or code == 404:
        # Only a 404 about the model is ModelNotFound; e.g. "An image, audio, or video file
        # referenced in your request was not found" (api-errors) is our request's fault.
        flags = (
            ErrorFlags(model_not_found=True)
            if _MODEL_NOT_FOUND.search(message)
            else ErrorFlags(bad_request=True)
        )
    return error_from_status(
        code,
        text,
        headers=headers,
        body=exc.details,
        retry_after=retry_delay_seconds(body),
        **flags,
    )
