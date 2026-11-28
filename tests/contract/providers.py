"""Providers registered with the contract suite.

To add a provider: create ``tests/contract/provider_<name>.py`` exposing
``PROVIDERS: list[ProviderUnderTest]`` (each with a ``build`` function); modules matching
``provider_*.py`` are discovered automatically and appended to ``PROVIDERS`` here, so
adapters never edit this file. Drop cassettes into
``tests/contract/fixtures/<name>/<scenario>.yaml``; list any fixture you knowingly lack in
``expected_missing`` (with a reason): every other missing fixture fails the suite. See
README.md.
"""

from __future__ import annotations

import importlib
from pathlib import Path

from kit.llm.adapters.base import ChatModel
from kit.llm.adapters.scripted import ScriptedModel
from kit.llm.errors import UnsupportedCapability
from kit.llm.types import Request, ToolChoice
from tests.contract.harness import BuildArgs, ProviderUnderTest
from tests.contract.scenarios import tool_turn1_request
from tests.contract.scripted_scripts import SCRIPTS


def refuse_thinking_with_forced_tools(request: Request) -> None:
    """A made-up combination constraint ("no reasoning effort together with a forced tool
    choice") so the suite exercises ``must_refuse``. It is of the kind Anthropic's *manual*
    extended thinking has; it does not claim to mirror any current model (current Claude
    models either allow forced tool use with adaptive thinking or reject it on every
    request, which is a flat capability)."""
    forced = request.tool_choice is not None and request.tool_choice.mode in ("required", "tool")
    if forced and request.effort not in (None, "none"):
        raise UnsupportedCapability(
            "reasoning effort cannot be combined with a forced tool choice",
            capability="effort+tool_choice",
        )


def build_scripted(args: BuildArgs) -> ChatModel:
    return ScriptedModel(SCRIPTS[args.scenario](), request_check=refuse_thinking_with_forced_tools)


def scripted_requests(model: ChatModel) -> list[Request]:
    assert isinstance(model, ScriptedModel)
    return model.requests


PROVIDERS: list[ProviderUnderTest] = [
    ProviderUnderTest(
        name="scripted",
        build=build_scripted,
        uses_cassettes=False,
        deterministic=True,
        sent_requests=scripted_requests,
        must_refuse={
            "effort+tool_choice": lambda: tool_turn1_request().model_copy(
                update={"effort": "medium", "tool_choice": ToolChoice.required()}
            ),
        },
    ),
    # Example for a cassette-backed provider (added with its adapter):
    #
    # def build_openai(args: BuildArgs) -> ChatModel:
    #     client = openai.AsyncOpenAI(
    #         api_key=os.environ.get("OPENAI_API_KEY", "test-key"),
    #         http_client=args.http_client, max_retries=0)
    #     return OpenAICompatAdapter(client=client, model="...", provider="openai")
    #
    # ProviderUnderTest(
    #     name="openai",
    #     build=build_openai,
    #     structural_refusal_without_schema=False,   # message.refusal needs a schema
    #     expected_missing={"stop_sequence": "Chat Completions reports finish_reason="
    #                                        "'stop' for stop sequences too"},
    #     body_check=check_openai_body,   # asserts tool_choice / stop / sampling / ...
    # ),
]


def _discovered() -> list[ProviderUnderTest]:
    """Providers declared in sibling ``provider_<name>.py`` modules, in file-name order."""
    found: list[ProviderUnderTest] = []
    for path in sorted(Path(__file__).parent.glob("provider_*.py")):
        module = importlib.import_module(f"tests.contract.{path.stem}")
        found.extend(module.PROVIDERS)
    return found


PROVIDERS.extend(_discovered())
