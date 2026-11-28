"""Plumbing for the adapter contract suite: scenario/provider records, fixture policy, report.

See ``tests/contract/README.md`` for how to add a provider.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx2

from kit.llm.adapters.base import ChatModel
from kit.llm.capabilities import ModelCapabilities
from kit.llm.types import Request

FIXTURES = Path(__file__).parent / "fixtures"
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ScenarioContext:
    """What a scenario's ``run`` gets besides the model."""

    provider: str
    scenario: str
    deterministic: bool
    """True for ScriptedModel: complete() and stream() return identical content, so
    scenarios may compare text exactly. Real providers are compared structurally."""
    sent_requests: Callable[[], list[Request]] | None = None
    """In-process providers: the canonical requests the provider received (after
    prepare()), one per provider call."""
    sent_bodies: Callable[[], list[Any]] | None = None
    """Cassette providers: the HTTP request bodies the adapter actually sent (parsed JSON),
    one per HTTP call, captured by the transport independently of the fixture."""
    must_refuse: Mapping[str, Callable[[], Request]] = field(default_factory=dict)
    """Provider-declared request combinations that must raise ``UnsupportedCapability``."""
    body_check: BodyCheck | None = None
    """Cassette providers: the provider's ``body_check`` (see ``ProviderUnderTest``)."""


BodyCheck = Callable[[str, int, Any], None]
"""``(scenario, call_index, sent_body)``: asserts that the provider-specific request body
encodes the scenario's canonical intent (e.g. ``tool_choice`` none → Anthropic
``{"type": "none"}``). Raises AssertionError otherwise."""


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    run: Callable[[ChatModel, ScenarioContext], Awaitable[None]]
    needs_fixture: bool = True
    """False: the scenario must not touch the network at all (e.g. unsupported_capability)."""
    requires: Callable[[ModelCapabilities], str | None] = field(default=lambda _caps: None)
    """Returns a skip reason if the model's declared capabilities make the scenario moot."""


@dataclass(frozen=True)
class BuildArgs:
    scenario: str
    http_client: httpx2.AsyncClient | None
    """httpx2 client backed by the scenario's cassette (None for in-process providers)."""


@dataclass(frozen=True)
class ProviderUnderTest:
    """A provider registered with the contract suite.

    ``build`` returns a fresh ChatModel for one scenario. Cassette providers must pass
    ``args.http_client`` into their SDK client and disable SDK retries. In replay mode
    use a dummy API key; in record mode read the real key from the environment.
    """

    name: str
    build: Callable[[BuildArgs], ChatModel]
    uses_cassettes: bool = True
    deterministic: bool = False
    sent_requests: Callable[[ChatModel], list[Request]] | None = None
    expected_missing: Mapping[str, str] = field(default_factory=dict)
    """scenario → reason, for fixtures that are knowingly absent. Every other missing
    fixture **fails** the suite. Listed in the terminal summary."""
    structural_refusal_without_schema: bool = True
    """False if the provider has no structural refusal signal without an output schema
    (e.g. OpenAI Chat Completions: ``message.refusal`` only with structured outputs).
    ``refusal`` is then skipped (reported) and ``refusal_structured`` covers it."""
    must_refuse: Mapping[str, Callable[[], Request]] = field(default_factory=dict)
    """Requests the adapter's ``_check_request`` must refuse (combination constraints),
    keyed by a label. Checked by ``unsupported_capability``."""
    body_check: BodyCheck | None = None
    """Required for cassette providers that run the compile-intent scenarios
    (``COMPILE_CHECK_SCENARIOS``): the suite cannot know each wire format, so the
    provider asserts that its sent body encodes the intent. Missing → those cases fail."""

    @property
    def fixture_dir(self) -> Path:
        return FIXTURES / self.name  # module global, read at call time (tests patch it)

    def fixture(self, scenario: str) -> Path:
        return self.fixture_dir / f"{scenario}.yaml"


Decision = tuple[Literal["run", "skip", "fail"], str]


def fixture_decision(provider: ProviderUnderTest, scenario: Scenario, mode: str) -> Decision:
    """Whether a (provider, scenario) case runs, is skipped (declared) or fails up front."""
    if not provider.uses_cassettes or not scenario.needs_fixture or mode != "replay":
        return "run", ""
    path = provider.fixture(scenario.name)
    shown = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
    declared = provider.expected_missing.get(scenario.name)
    if path.exists():
        if declared is not None:
            return "fail", (
                f"{shown} exists but {provider.name}.expected_missing still lists "
                f"{scenario.name!r}; remove that entry"
            )
        return "run", ""
    if declared is not None:
        return "skip", f"expected missing: {declared}"
    return "fail", (
        f"missing fixture {shown}. Author it (SHOWRUNNER_CASSETTES=capture, see "
        f"tests/contract/README.md) or declare it in {provider.name}.expected_missing "
        "with a reason"
    )


#: (provider, scenario, notes) of fixtures with ``source: authored-from-docs`` that ran in
#: this session; printed in the terminal summary as "needs a live re-record".
AUTHORED_FIXTURES: list[tuple[str, str, str]] = []
#: (provider, scenario, reason) of declared skips (expected-missing fixtures, no structural
#: refusal); printed in the terminal summary.
DECLARED_SKIPS: list[tuple[str, str, str]] = []
#: (provider, scenario, reason) of scenarios skipped because the model's declared
#: capabilities rule them out; printed in the terminal summary.
CAPABILITY_SKIPS: list[tuple[str, str, str]] = []


def no_network_client() -> httpx2.AsyncClient:
    """Client for scenarios that must not make any HTTP request."""

    def refuse(request: httpx2.Request) -> Any:
        raise AssertionError(
            f"scenario must not call the provider, but sent {request.method} {request.url}"
        )

    return httpx2.AsyncClient(transport=httpx2.MockTransport(refuse))
