"""Opt-in LIVE runs of the demo agent: the exit check for real, one provider at a time.

Skipped by default; the default ``pytest`` run stays offline. Like ``tests/live/``, an
enabled module overrides the suite-wide network guard for its own tests only.

* Ollama (local, free): ``SHOWRUNNER_LIVE_OLLAMA=1``
  (``SHOWRUNNER_OLLAMA_URL`` overrides ``http://127.0.0.1:11434/v1``)::

      SHOWRUNNER_LIVE_OLLAMA=1 uv run pytest tests/integration/live -v -s

* Hosted providers (cost money, a few hundredths of a cent per run, each attempt capped by
  the agent's dollar budget): ``SHOWRUNNER_LIVE_HOSTED=1`` **and** the provider's key.
  The explicit switch keeps a developer who merely has a key in their shell from going
  online (and paying) on a plain ``pytest``::

      SHOWRUNNER_LIVE_HOSTED=1 ANTHROPIC_API_KEY=... GEMINI_API_KEY=... OPENAI_API_KEY=... \\
          uv run pytest tests/integration/live -v -s

Models are non-deterministic (small local ones especially): each test retries up to
``ATTEMPTS`` times until the run shows the intended behaviour (both lookups, a kg → lb
conversion, 8.82 in the answer) and prints every attempt's stop reason and tool calls.
Assertions are on tool use and the number, never on wording.
"""

from __future__ import annotations

import os
from decimal import Decimal

import pytest
from typer.testing import CliRunner

from examples.agent_demo import check_result, run_demo_agent, tool_calls_of
from kit.agents import AgentResult
from kit.llm.factory import PROVIDERS, build_model
from serve.cli import app

ATTEMPTS = 3
MAX_DOLLARS = Decimal("0.02")
LIVE_OLLAMA = os.environ.get("SHOWRUNNER_LIVE_OLLAMA") == "1"
LIVE_HOSTED = os.environ.get("SHOWRUNNER_LIVE_HOSTED") == "1"


@pytest.fixture(autouse=True)
def _block_network() -> None:
    """Overrides the suite-wide guard for this module only (every test is opt-in)."""


def _describe(result: AgentResult) -> str:
    calls = "; ".join(str(c) for c in tool_calls_of(result))
    return f"stop={result.stop_reason} turns={result.turns} calls=[{calls}] text={result.text!r}"


async def _run_until_ok(provider: str) -> None:
    last = ""
    for attempt in range(1, ATTEMPTS + 1):
        async with build_model(provider) as setup:
            result = await run_demo_agent(setup.model, ledger=setup.ledger, max_dollars=MAX_DOLLARS)
            totals = setup.ledger.totals(run_id=result.run_id)
            print(
                f"\n[live {provider}] attempt {attempt}/{ATTEMPTS} "
                f"(check {'ok' if check_result(result).ok else 'FAILED'}): {_describe(result)}\n"
                f"  ledger: {totals.calls} call(s), {totals.tokens.total} tokens, "
                f"${totals.cost_total}"
            )
            # Whatever the model did, the ledger saw every call, priced.
            assert totals.calls == result.turns
            assert totals.cost_complete
            assert totals.cost_total <= MAX_DOLLARS + Decimal("0.01")  # one call may overshoot
            if PROVIDERS[provider].local:
                assert all(e.cost is not None and e.cost.free for e in setup.ledger.entries)
            if check_result(result).ok:
                print(f"[live {provider}] passed on attempt {attempt}/{ATTEMPTS}")
                return
            last = _describe(result)
    pytest.fail(f"{provider}: intended behaviour in 0/{ATTEMPTS} attempts; last: {last}")


@pytest.mark.skipif(not LIVE_OLLAMA, reason="set SHOWRUNNER_LIVE_OLLAMA=1 to run")
async def test_live_ollama_demo_run() -> None:
    await _run_until_ok("ollama")


@pytest.mark.skipif(not LIVE_OLLAMA, reason="set SHOWRUNNER_LIVE_OLLAMA=1 to run")
def test_live_ollama_cli_stream_prints_the_summary() -> None:
    last = ""
    for attempt in range(1, ATTEMPTS + 1):
        out = CliRunner().invoke(app, ["agent-demo", "--provider", "ollama", "--stream"])
        print(f"\n[live ollama --stream] attempt {attempt}: exit {out.exit_code}")
        assert "Cost / latency (from the ledger)" in out.output, out.output
        assert "Dollars (exact): $0 (provider declared free in the price table)" in out.output
        if out.exit_code == 0 and "Check: ok" in out.output:
            assert "[tool lookup_item: ok]" in out.output
            return
        last = out.output
    pytest.fail(f"no good streamed run in {ATTEMPTS} attempts; last output:\n{last}")


@pytest.mark.parametrize("provider", ["anthropic", "gemini", "openai"])
async def test_live_hosted_demo_run(provider: str) -> None:
    spec = PROVIDERS[provider]
    if not LIVE_HOSTED:
        pytest.skip("set SHOWRUNNER_LIVE_HOSTED=1 (and the provider's API key) to run")
    if not any(os.environ.get(v) for v in spec.api_key_env):
        pytest.skip(f"set {spec.api_key_env[0]} to run against {provider}")
    await _run_until_ok(provider)
