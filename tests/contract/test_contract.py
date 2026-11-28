"""The adapter contract suite: every registered provider × every scenario.

Fixture policy (``harness.fixture_decision``): a cassette provider's missing fixture
**fails**, unless the provider declares it in ``expected_missing`` (then it is skipped
and listed in the terminal summary). Scenarios whose capability the model doesn't
declare are skipped with the reason. Fixtures with ``source: authored-from-docs`` run
normally and are listed in the terminal summary.
"""

from __future__ import annotations

from pathlib import Path

import httpx2
import pytest

from kit.llm.adapters.base import ChatModel
from kit.testing import ScriptedModel
from kit.testing.cassettes import CassetteTransport, cassette_mode
from tests.contract.harness import (
    AUTHORED_FIXTURES,
    CAPABILITY_SKIPS,
    DECLARED_SKIPS,
    FIXTURES,
    BuildArgs,
    ProviderUnderTest,
    Scenario,
    ScenarioContext,
    fixture_decision,
    no_network_client,
)
from tests.contract.providers import PROVIDERS
from tests.contract.scenarios import SCENARIO_NAMES, SCENARIOS, text_basic
from tests.contract.scripted_scripts import SCRIPTS


def _cases() -> list[pytest.param]:  # type: ignore[valid-type]
    return [
        pytest.param(provider, scenario, id=f"{provider.name}-{scenario.name}")
        for provider in PROVIDERS
        for scenario in SCENARIOS
    ]


@pytest.mark.parametrize(("provider", "scenario"), _cases())
async def test_contract(provider: ProviderUnderTest, scenario: Scenario) -> None:
    mode = cassette_mode()
    # A declared structural-refusal skip applies before the fixture check: the
    # declaration alone suffices (an extra expected_missing entry is harmless).
    if scenario.name == "refusal" and not provider.structural_refusal_without_schema:
        reason = "no structural refusal without a schema; covered by refusal_structured"
        DECLARED_SKIPS.append((provider.name, scenario.name, reason))
        pytest.skip(reason)
    verdict, reason = fixture_decision(provider, scenario, mode)
    if verdict == "fail":
        pytest.fail(reason)
    if verdict == "skip":
        DECLARED_SKIPS.append((provider.name, scenario.name, reason))
        pytest.skip(reason)

    transport: CassetteTransport | None = None
    http: httpx2.AsyncClient | None = None
    if provider.uses_cassettes:
        if scenario.needs_fixture:
            transport = CassetteTransport(
                provider.fixture(scenario.name), provider=provider.name, scenario=scenario.name
            )
            http = httpx2.AsyncClient(transport=transport)
        else:
            http = no_network_client()
    model: ChatModel = provider.build(BuildArgs(scenario=scenario.name, http_client=http))
    skip_reason = scenario.requires(model.capabilities)
    if skip_reason:
        CAPABILITY_SKIPS.append((provider.name, scenario.name, skip_reason))
        pytest.skip(f"{provider.name} declares {skip_reason}")
    sent = provider.sent_requests
    ctx = ScenarioContext(
        provider=provider.name,
        scenario=scenario.name,
        deterministic=provider.deterministic,
        sent_requests=(lambda: sent(model)) if sent is not None else None,
        sent_bodies=(lambda: transport.captured_bodies) if transport is not None else None,
        must_refuse=provider.must_refuse,
        body_check=provider.body_check,
    )
    try:
        await scenario.run(model, ctx)
    finally:
        if http is not None:
            await http.aclose()
        if transport is not None and mode != "replay":
            transport.finish()  # record/capture: write the cassette even if the run failed
    if transport is not None and mode == "replay":
        transport.finish()
        if transport.source == "authored-from-docs":
            AUTHORED_FIXTURES.append((provider.name, scenario.name, transport.cassette.notes or ""))
    if isinstance(model, ScriptedModel):
        model.assert_exhausted()  # every scripted step was consumed by the scenario


# ---------------------------------------------------------------------- suite self-checks


def test_every_scenario_has_a_script() -> None:
    assert sorted(SCRIPTS) == sorted(SCENARIO_NAMES)


def test_scenario_names_unique_and_documented() -> None:
    assert len(set(SCENARIO_NAMES)) == len(SCENARIO_NAMES)
    readme = (Path(__file__).parent / "README.md").read_text()
    missing = [n for n in SCENARIO_NAMES if f"`{n}`" not in readme]
    assert missing == [], f"scenarios missing from tests/contract/README.md: {missing}"


def test_fixture_dirs_belong_to_registered_providers() -> None:
    registered = {p.name for p in PROVIDERS}
    dirs = {p.name for p in FIXTURES.iterdir() if p.is_dir()} if FIXTURES.exists() else set()
    assert dirs <= registered, f"fixture dirs without a registered provider: {dirs - registered}"


def test_fixture_files_name_known_scenarios() -> None:
    unknown = [str(f) for f in FIXTURES.glob("*/*.yaml") if f.stem not in SCENARIO_NAMES]
    assert unknown == [], f"fixtures for unknown scenarios: {unknown}"


def test_expected_missing_names_known_scenarios() -> None:
    for p in PROVIDERS:
        unknown = set(p.expected_missing) - set(SCENARIO_NAMES)
        assert not unknown, f"{p.name}.expected_missing names unknown scenarios {unknown}"


class TestFixturePolicy:
    """MAJOR 6b: missing fixtures fail unless declared."""

    @pytest.fixture
    def fixtures(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
        import tests.contract.harness as harness

        monkeypatch.setattr(harness, "FIXTURES", tmp_path)
        return tmp_path

    SCENARIO = Scenario("text_basic", "", text_basic)
    NO_FIXTURE = Scenario("unsupported_capability", "", text_basic, needs_fixture=False)

    def provider(self, **kw: object) -> ProviderUnderTest:
        return ProviderUnderTest(name="fake", build=lambda a: ScriptedModel(), **kw)  # type: ignore[arg-type]

    def test_missing_fixture_fails(self, fixtures: Path) -> None:
        verdict, reason = fixture_decision(self.provider(), self.SCENARIO, "replay")
        assert verdict == "fail"
        assert "missing fixture" in reason
        assert "expected_missing" in reason

    def test_declared_missing_is_skipped(self, fixtures: Path) -> None:
        p = self.provider(expected_missing={"text_basic": "no in-stream errors"})
        assert fixture_decision(p, self.SCENARIO, "replay") == (
            "skip",
            "expected missing: no in-stream errors",
        )

    def test_stale_declaration_fails(self, fixtures: Path) -> None:
        (fixtures / "fake").mkdir()
        (fixtures / "fake" / "text_basic.yaml").write_text("source: recorded\n")
        p = self.provider(expected_missing={"text_basic": "old reason"})
        verdict, reason = fixture_decision(p, self.SCENARIO, "replay")
        assert verdict == "fail"
        assert "remove that entry" in reason

    def test_present_fixture_runs(self, fixtures: Path) -> None:
        (fixtures / "fake").mkdir()
        (fixtures / "fake" / "text_basic.yaml").write_text("source: recorded\n")
        assert fixture_decision(self.provider(), self.SCENARIO, "replay") == ("run", "")

    def test_capture_mode_and_fixture_free_scenarios_run(self, fixtures: Path) -> None:
        assert fixture_decision(self.provider(), self.SCENARIO, "capture")[0] == "run"
        assert fixture_decision(self.provider(), self.NO_FIXTURE, "replay")[0] == "run"


def test_summary_reports_authored_and_declared() -> None:
    from tests.contract.conftest import pytest_terminal_summary

    class Reporter:
        def __init__(self) -> None:
            self.lines: list[str] = []

        def section(self, title: str) -> None:
            self.lines.append(f"== {title}")

        def write_line(self, line: str) -> None:
            self.lines.append(line)

    capability = ("demo", "image_input", "no image input")
    CAPABILITY_SKIPS.append(capability)
    authored = ("demo", "text_basic", "from docs page X")
    declared = ("demo", "refusal", "no structural refusal")
    AUTHORED_FIXTURES.append(authored)
    DECLARED_SKIPS.append(declared)
    try:
        rep = Reporter()
        pytest_terminal_summary(rep)
    finally:
        AUTHORED_FIXTURES.remove(authored)
        CAPABILITY_SKIPS.remove(capability)
        DECLARED_SKIPS.remove(declared)
    assert "== contract fixtures authored from docs (need a live re-record)" in rep.lines
    assert "demo/text_basic  (from docs page X)" in rep.lines
    assert "== contract scenarios skipped by provider declaration" in rep.lines
    assert "demo/refusal: no structural refusal" in rep.lines
    assert "== contract scenarios skipped by declared capabilities" in rep.lines
    assert "demo/image_input: no image input" in rep.lines


def test_readme_states_the_fixture_policy_the_code_implements() -> None:  # R2 MINOR 10
    readme = (Path(__file__).parent / "README.md").read_text()
    assert "The fixture check runs **first**" in readme
    # and the code agrees: a missing fixture fails even for a capability-ruled-out scenario
    import tests.contract.harness as harness

    ruled_out = next(s for s in SCENARIOS if s.name == "reasoning_across_turns")
    provider = ProviderUnderTest(name="no-such-provider", build=lambda a: ScriptedModel())
    assert harness.fixture_decision(provider, ruled_out, "replay")[0] == "fail"


async def test_capability_skip_is_recorded_by_the_contract_test() -> None:  # R4 nit
    """Runs the real ``test_contract`` body: a capability-ruled-out scenario must land in
    ``CAPABILITY_SKIPS`` (this fails if the append in ``test_contract`` is removed)."""
    from kit.llm.capabilities import Modality, ModelCapabilities

    caps = ModelCapabilities(
        context_window=1000, max_output_tokens=100, input_modalities=frozenset({Modality.TEXT})
    )
    provider = ProviderUnderTest(
        name="textonly", build=lambda a: ScriptedModel(capabilities=caps), uses_cassettes=False
    )
    image = next(s for s in SCENARIOS if s.name == "image_input")
    before = len(CAPABILITY_SKIPS)
    with pytest.raises(pytest.skip.Exception):
        await test_contract(provider, image)
    try:
        assert CAPABILITY_SKIPS[before:] == [("textonly", "image_input", "no image input")]
    finally:
        del CAPABILITY_SKIPS[before:]


async def test_structural_refusal_declaration_beats_missing_fixture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:  # R4 Gemini item 3
    import tests.contract.harness as harness

    monkeypatch.setattr(harness, "FIXTURES", tmp_path)
    refusal = next(s for s in SCENARIOS if s.name == "refusal")
    for expected_missing in ({}, {"refusal": "also listed"}):
        provider = ProviderUnderTest(
            name="norefusal",
            build=lambda a: ScriptedModel(),
            structural_refusal_without_schema=False,
            expected_missing=expected_missing,
        )
        before = len(DECLARED_SKIPS)
        with pytest.raises(pytest.skip.Exception, match="no structural refusal"):
            await test_contract(provider, refusal)
        del DECLARED_SKIPS[before:]
