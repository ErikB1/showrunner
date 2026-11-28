"""The agent demo check, offline: the same tool-using agent on four providers, cost per run.

**These are replays, not live runs.** Every model response comes from a cassette in
``tests/integration/fixtures/agent_demo/`` (test ids say ``replay-<provider>``):

* ``ollama.yaml`` was **recorded live** against a local Ollama server (qwen3:8b) with
  ``showrunner agent-demo --provider ollama --record`` (``source: recorded``);
* ``anthropic.yaml``, ``gemini.yaml`` and ``openai.yaml`` were **written by hand from each
  provider's API documentation** (``source: authored-from-docs``; no API keys existed):
  the requests were captured from the adapters, the responses authored from the API
  references cited in each file's ``notes``. They show that our stack handles the
  documented wire format; they prove nothing about the live APIs. The opt-in tests in
  ``tests/integration/live/`` run the same agent for real once keys exist.

Nothing here assumes which cassettes are authored: each test reads the file's own
``source`` and takes turns and token counts from the cassette, so re-recording a cassette
live (``showrunner agent-demo --provider <p> --record``) keeps the suite green; only the
hand-computed dollar constants are tied to the authored files (and skipped, before any
replay starts, once a file is a live recording). The terminal summary lists every
cassette replayed in the session and its kind.

What runs for real in every test: the factory (adapter construction, boot price check,
rate limit → breaker → retry stack, route, ledger attachment), the adapter's request
compilation and response parsing, the agent loop, the tool executor running the demo's
tools, and the ledger pricing each call from ``kit/llm/prices.yaml``. The cassette
transport fails the test if any request the adapter sends differs from the cassette.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from examples.agent_demo import (
    EXPECTED_ANSWER,
    EXPECTED_SKUS,
    build_agent,
    check_result,
    run_demo_agent,
    tool_calls_of,
)
from kit.agents import AgentResult, StopReason
from kit.llm.ledger import Ledger, TokenCounts
from kit.runtime import MemoryEventSink, ToolCallFinished
from kit.testing.cassettes import Cassette
from serve.cli import app, cassette_path
from tests.integration.demo_cassettes import (
    DEMO_PROVIDERS,
    cassette_usage,
    is_authored,
    load_cassette,
    replay,
    replay_id,
)

PRICED = ("anthropic", "gemini", "openai")

#: Hand-computed from the AUTHORED cassettes' usage and kit/llm/prices.yaml (USD per 1M
#: tokens), the whole run (3 calls):
#: anthropic claude-haiku-5-5: input (557 + 672 + 739) = 1968 x $0.10 = $0.0001968,
#:     output (98 + 62 + 24) = 184 x $0.50 = $0.0000920, total $0.0002888
#:     (input = the documented 286-token tool-use system prompt + ~270 tokens of content)
#: gemini gemini-3.5-flash-lite: input (236 + 318 + 361) = 915 x $0.30 = $0.0002745,
#:     output (32 + 20 + 19) = 71 x $2.50 = $0.0001775, total $0.0004520
#: openai gpt-6-luna: input (211 + 301 + 348) = 860 x $0.10 = $0.0000860,
#:     output (46 + 22 + 17) = 85 x $0.50 = $0.0000425, total $0.0001285
HAND_COMPUTED: dict[str, tuple[TokenCounts, Decimal, Decimal]] = {
    "anthropic": (TokenCounts(input=1968, output=184), Decimal("0.0001968"), Decimal("0.000092")),
    "gemini": (TokenCounts(input=915, output=71), Decimal("0.0002745"), Decimal("0.0001775")),
    "openai": (TokenCounts(input=860, output=85), Decimal("0.000086"), Decimal("0.0000425")),
}

#: USD per 1M tokens (input, cache read, output) copied by hand from kit/llm/prices.yaml
#: for the demo's default models; Ollama is a declared free provider.
RATES: dict[str, tuple[Decimal, Decimal, Decimal]] = {
    "anthropic": (Decimal("0.10"), Decimal("0.01"), Decimal("0.50")),  # claude-haiku-5-5
    "gemini": (Decimal("0.30"), Decimal("0.03"), Decimal("2.50")),  # gemini-3.5-flash-lite
    "openai": (Decimal("0.10"), Decimal("0.01"), Decimal("0.50")),  # gpt-6-luna
    "ollama": (Decimal(0), Decimal(0), Decimal(0)),
}


def expected_cost(provider: str, path: Path | None = None) -> Decimal:
    """The cassette's own tokens x the listed rates (holds for a live re-recording too)."""
    usage = sum(cassette_usage(provider, load_cassette(provider, path)), TokenCounts())
    assert usage.cache_write == usage.cache_write_long == 0
    rate_in, rate_cached, rate_out = RATES[provider]
    return (
        usage.input * rate_in + usage.cache_read * rate_cached + usage.output * rate_out
    ) / Decimal(1_000_000)


def assert_intended_behaviour(result: AgentResult, events: MemoryEventSink) -> None:
    """Tool use with the expected arguments, the correct number, a clean stop."""
    assert result.stop_reason is StopReason.COMPLETED, result.stop
    calls = tool_calls_of(result)
    lookups = {str(c.arguments["sku"]) for c in calls if c.name == "lookup_item"}
    assert lookups == EXPECTED_SKUS
    conversions = [c for c in calls if c.name == "convert_units"]
    assert any(
        (c.arguments["from_unit"], c.arguments["to_unit"]) == ("kg", "lb") for c in conversions
    )
    assert EXPECTED_ANSWER in result.text
    assert check_result(result).ok
    # The executor really ran the tools (the results are not in any cassette response).
    finished = events.of_type(ToolCallFinished)
    assert [e.tool for e in finished] == [c.name for c in calls]
    assert all(e.outcome == "ok" for e in finished)
    assert all(not e.is_error for e in finished)
    assert all(not c.is_error for c in calls)
    for c in calls:
        if c.name == "lookup_item":
            assert "weight" in c.result
            assert "kg" in c.result


def assert_ledger_matches(provider: str, ledger: Ledger, result: AgentResult) -> None:
    """One ledger entry per model call, with the cassette's token counts."""
    per_call = cassette_usage(provider)
    entries = [e for e in ledger.entries if e.run_id == result.run_id]
    assert len(entries) == len(per_call) == result.turns
    assert [e.tokens for e in entries] == per_call
    assert all(e.cost is not None for e in entries)
    assert all(e.cost_error is None for e in entries)
    totals = ledger.totals(run_id=result.run_id)
    assert totals.calls == len(per_call)
    assert totals.cost_complete
    assert totals.tokens == sum(per_call, TokenCounts())
    assert result.usage.input_tokens == totals.tokens.input
    assert result.usage.output_tokens == totals.tokens.output


# --------------------------------------------------------------- the exit check


@pytest.mark.parametrize("provider", DEMO_PROVIDERS, ids=replay_id)
async def test_same_agent_runs_unchanged_on_every_provider_replayed(provider: str) -> None:
    """The exit check: identical agent definition and task; only the provider differs.
    (Replayed: see the module docstring for which cassettes are live recordings.)"""
    rp = replay(provider)
    events = MemoryEventSink()
    try:
        result = await run_demo_agent(rp.setup.model, ledger=rp.setup.ledger, sinks=[events])
        assert_intended_behaviour(result, events)
        assert_ledger_matches(provider, rp.setup.ledger, result)
    finally:
        await rp.close()  # strict: every interaction played, every request matched


async def test_agent_definition_is_identical_for_every_provider() -> None:
    """ "Unchanged" pinned: the agent built for each provider differs only in its model."""

    def config(agent: Any) -> dict[str, Any]:
        return {
            "name": agent.name,
            "system": agent.system,
            "tools": [s.model_dump() for s in agent.tool_specs],
            "policies": [agent.tools[n].policy for n in agent.tools.names],
            "budget": agent.budget,
            "effort": agent.effort,
            "max_output_tokens": agent.max_output_tokens,
            "temperature": agent.temperature,
            "parallel_tool_calls": agent.parallel_tool_calls,
            "output_schema": agent.output_schema,
            "cache_hints": agent.cache_hints,
            "streaming": agent.streaming,
            "on_max_tokens": agent.on_max_tokens,
            "loop_detection": agent.loop_detection,
            "history_transform": agent.history_transform,
        }

    seen = []
    for provider in DEMO_PROVIDERS:
        rp = replay(provider)
        try:
            for kw in ({}, {"max_dollars": Decimal("0.01"), "max_output_tokens": 512}):
                agent = build_agent(rp.setup.model, ledger=rp.setup.ledger, **kw)
                assert agent.model is rp.setup.model
                seen.append((tuple(kw), config(agent)))
        finally:
            await rp.setup.close()
            await rp.http.aclose()
    for kw in ({}, {"max_dollars": 0, "max_output_tokens": 0}):
        configs = [c for k, c in seen if k == tuple(kw)]
        assert len(configs) == len(DEMO_PROVIDERS)
        assert all(c == configs[0] for c in configs)


# --------------------------------------------------------------- costs


@pytest.mark.parametrize("provider", DEMO_PROVIDERS, ids=replay_id)
async def test_replay_costs_follow_the_price_table(provider: str) -> None:
    rp = replay(provider)
    try:
        result = await run_demo_agent(rp.setup.model, ledger=rp.setup.ledger)
        assert rp.setup.ledger.cost(run_id=result.run_id) == expected_cost(provider)
    finally:
        await rp.close()


@pytest.mark.parametrize("provider", PRICED, ids=replay_id)
async def test_authored_replay_costs_match_hand_computed_prices(provider: str) -> None:
    """Replay of an AUTHORED cassette: the ledger's dollars equal the hand-computed ones."""
    if not is_authored(provider):  # decided before any replay starts
        pytest.skip(f"{provider} was re-recorded live; the constants describe the authored one")
    rp = replay(provider)
    try:
        result = await run_demo_agent(rp.setup.model, ledger=rp.setup.ledger)
        tokens, input_cost, output_cost = HAND_COMPUTED[provider]
        totals = rp.setup.ledger.totals(run_id=result.run_id)
        assert totals.tokens == tokens
        assert totals.cost.input == input_cost
        assert totals.cost.output == output_cost
        assert totals.cost_total == input_cost + output_cost
        assert all(e.cost is not None and not e.cost.free for e in rp.setup.ledger.entries)
    finally:
        await rp.close()


async def test_ollama_replay_is_free_by_declaration() -> None:
    """$0 because the price table declares Ollama free, not because a price was missing."""
    rp = replay("ollama")
    try:
        assert any(fp.provider == "ollama" for fp in rp.setup.prices.free_providers)
        result = await run_demo_agent(rp.setup.model, ledger=rp.setup.ledger)
        entries = rp.setup.ledger.entries
        assert entries
        for e in entries:
            assert e.cost is not None, e.cost_error  # priced, not unknown
            assert e.cost.free
            assert e.cost.total == 0
        totals = rp.setup.ledger.totals(run_id=result.run_id)
        assert totals.cost_complete
        assert totals.unknown_cost_calls == 0
        assert totals.cost_total == 0
        assert totals.tokens == sum(cassette_usage("ollama"), TokenCounts())
        assert totals.tokens.total > 0
    finally:
        await rp.close()


# --------------------------------------------------------------- the CLI


@pytest.mark.parametrize("provider", DEMO_PROVIDERS, ids=replay_id)
def test_cli_replay_prints_answer_tools_stop_and_cost_summary(provider: str) -> None:
    cassette = load_cassette(provider)
    out = CliRunner().invoke(app, ["agent-demo", "--provider", provider, "--replay"])
    assert out.exit_code == 0, out.output
    text = out.output
    assert text.startswith("=" * 78)
    assert "REPLAY: every model response below is replayed from the cassette" in text
    if cassette.source == "authored-from-docs":
        assert "AUTHORED BY HAND" in text
        assert "NOT a live run" in text
    else:
        assert f"RECORDED LIVE from {provider}" in text
    assert "Answer: " in text
    assert EXPECTED_ANSWER in text
    assert "lookup_item(sku='A-100')" in text
    assert "lookup_item(sku='B-200')" in text
    assert "convert_units(" in text
    assert "Stop reason: completed" in text
    assert "Check: ok" in text
    assert "Cost / latency (from the ledger)" in text
    assert "cache_read" in text  # tokens by component
    assert "Model used: " in text
    assert f"Turns: {len(cassette.interactions)}   " in text
    assert "wall time:" in text
    exact = format(expected_cost(provider).normalize(), "f") if provider != "ollama" else "0"
    assert f"Dollars (exact): ${exact}" in text
    if provider == "ollama":
        assert "(provider declared free in the price table)" in text


def test_cli_replay_refuses_options_the_cassette_cannot_answer(tmp_path: Path) -> None:
    runner = CliRunner()
    for extra, needle in (
        (["--stream"], "drop --stream"),
        (["--task", "Something else"], "drop --task"),
        (["--model", "claude-sonnet-5-5"], "drop --model / --max-output-tokens"),
        (["--max-output-tokens", "512"], "drop --model / --max-output-tokens"),
        (["--record"], "mutually exclusive"),
    ):
        out = runner.invoke(app, ["agent-demo", "-p", "anthropic", "--replay", *extra])
        assert out.exit_code == 2, out.output
        assert needle in out.output
    missing = tmp_path / "none.yaml"
    out = runner.invoke(app, ["agent-demo", "-p", "ollama", "--replay", "--cassette", str(missing)])
    assert out.exit_code == 2
    assert out.output.startswith("error: cassette")
    assert "does not exist" in out.output


def test_cli_replay_outside_a_checkout_says_where_the_cassettes_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("serve.cli.CASSETTE_DIR", tmp_path / "not-installed")
    out = CliRunner().invoke(app, ["agent-demo", "-p", "openai", "--replay"])
    assert out.exit_code == 2
    assert "live in the repository checkout" in out.output
    assert "--cassette PATH" in out.output


def _tampered(tmp_path: Path, provider: str, change: Any) -> Path:
    data = yaml.safe_load(cassette_path(provider).read_text())
    change(data)
    path = tmp_path / f"{provider}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path


def _cli_replay(provider: str, path: Path) -> Any:
    return CliRunner().invoke(
        app, ["agent-demo", "-p", provider, "--replay", "--cassette", str(path)]
    )


def test_cli_replay_reports_a_body_mismatch(tmp_path: Path) -> None:
    def change(data: dict[str, Any]) -> None:
        data["interactions"][0]["request"]["body"]["max_completion_tokens"] = 999

    out = _cli_replay("openai", _tampered(tmp_path, "openai", change))
    assert out.exit_code == 5, out.output
    assert "did not match the cassette" in out.output


def test_cli_replay_reports_a_header_mismatch_the_loop_absorbed(tmp_path: Path) -> None:
    """A semantic-header mismatch surfaces as a model error inside the loop; only the
    post-run check of the transport's failures turns it into exit 5."""

    def change(data: dict[str, Any]) -> None:
        data["interactions"][0]["request"]["headers"]["anthropic-version"] = "2023-06-01"

    out = _cli_replay("anthropic", _tampered(tmp_path, "anthropic", change))
    assert out.exit_code == 5, out.output
    assert "did not match the cassette" in out.output
    assert "anthropic-version" in out.output


def test_cli_replay_fails_when_a_completed_run_leaves_calls_unplayed(tmp_path: Path) -> None:
    def change(data: dict[str, Any]) -> None:
        data["interactions"].append(data["interactions"][-1])

    out = _cli_replay("gemini", _tampered(tmp_path, "gemini", change))
    assert out.exit_code == 5, out.output
    assert "Stop reason: completed" in out.output
    assert "1 of 4 recorded call(s)" in out.output
    assert "never requested" in out.output


@pytest.mark.parametrize("provider", ["anthropic", "ollama"], ids=replay_id)
def test_cli_replay_ignores_the_environment(provider: str) -> None:
    """Keys and base-URL overrides in the shell must not change a replayed request."""
    env = {
        "SHOWRUNNER_OLLAMA_URL": "http://127.0.0.1:9/v1",
        "SHOWRUNNER_ANTHROPIC_URL": "http://127.0.0.1:9",
        "ANTHROPIC_API_KEY": "sk-from-the-shell",
    }
    out = CliRunner(env=env).invoke(app, ["agent-demo", "-p", provider, "--replay"])
    assert out.exit_code == 0, out.output
    assert "Check: ok" in out.output


def test_suite_survives_a_live_rerecord(tmp_path: Path) -> None:
    """The README's re-record path: a cassette that turns into a live recording (new
    source, other token counts, no ``authored`` flags) is handled from its own content."""

    def rerecord(data: dict[str, Any]) -> None:
        data["source"] = "recorded"
        data["recorded_at"] = "2026-12-01"
        for interaction in data["interactions"]:
            interaction.pop("authored", None)
            interaction["response"]["body"]["usage"]["input_tokens"] += 123
            interaction["response"]["body"]["usage"]["output_tokens"] += 7

    path = _tampered(tmp_path, "anthropic", rerecord)
    assert Cassette.load(path).source == "recorded"
    assert not is_authored("anthropic", path)
    out = _cli_replay("anthropic", path)
    assert out.exit_code == 0, out.output
    assert "RECORDED LIVE from anthropic on 2026-12-01" in out.output
    exact = format(expected_cost("anthropic", path).normalize(), "f")
    assert f"Dollars (exact): ${exact}" in out.output
    assert expected_cost("anthropic", path) != expected_cost("anthropic")
