"""The CLI's outcomes beyond a clean run: the per-run dollar budget (typed stop, exit 3),
``max_tokens`` (exit 4), a completed run that fails the demo's check (exit 6), Ctrl-C
(exit 130, cost printed first), ``--max-output-tokens``, and the ``--ledger`` JSONL file.

Model responses come from a ScriptedModel posing as claude-haiku-5-5 (priced from the
real table), from replays of the bundled cassettes (see test_agent_demo_replay.py for
which are live recordings), or from a fake Ollama endpoint (``FakeOllama``): none of these
is a live run."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from examples.agent_demo import TASK, run_demo_agent
from kit.agents import StopReason
from kit.llm.factory import build_model
from kit.llm.ledger import JsonlSink, Ledger, TokenCounts
from kit.llm.types import Usage
from kit.runtime import BudgetTripped, MemoryEventSink, ToolCallFinished
from kit.testing import ScriptedModel, reply, tool_call
from serve.cli import (
    EXIT_BUDGET,
    EXIT_CHECK_FAILED,
    EXIT_INTERRUPTED,
    EXIT_STOPPED,
    DemoOptions,
    app,
    run_agent_demo,
)
from tests.integration.demo_cassettes import (
    CONVERT,
    LOOKUPS,
    FakeOllama,
    cassette_usage,
    ollama_completion,
    replay_id,
)


async def test_dollar_budget_stops_the_run_with_a_typed_reason() -> None:
    # 50,000 input tokens on claude-haiku-5-5 at $0.10/M = $0.005 per call.
    usage = Usage(input_tokens=50_000, output_tokens=0)
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("lookup_item", {"sku": "A-100"})], usage=usage),
            reply(tool_calls=[tool_call("lookup_item", {"sku": "B-200"})], usage=usage),
            reply("never reached", usage=usage),
        ],
        provider="anthropic",
        model="claude-haiku-5-5",
    )
    events = MemoryEventSink()
    async with build_model(model) as setup:
        result = await run_demo_agent(
            setup.model, ledger=setup.ledger, max_dollars=Decimal("0.008"), sinks=[events]
        )
        assert result.stop_reason is StopReason.BUDGET_DOLLARS
        trip = result.stop.budget_trip if result.stop else None
        assert trip is not None
        assert trip.used == Decimal("0.01")
        assert model.calls == 2  # the third call was never made
        # the first batch ran; the second was stopped before its tool ran
        assert [e.outcome for e in events.of_type(ToolCallFinished)] == ["ok", "not_executed"]
        assert events.of_type(BudgetTripped)[0].where == "before_tools"
        assert setup.ledger.cost(run_id=result.run_id) == Decimal("0.01")


@pytest.mark.parametrize("provider", ["anthropic", "gemini", "openai"], ids=replay_id)
def test_cli_budget_trip_exits_with_the_budget_code(provider: str) -> None:
    """Replays (not live runs): every priced provider's first call exceeds $0.0000001."""
    out = CliRunner().invoke(
        app, ["agent-demo", "-p", provider, "--replay", "--max-dollars", "0.0000001"]
    )
    assert out.exit_code == EXIT_BUDGET == 3, out.output
    assert "Stop reason: budget_dollars" in out.output
    assert "Budget trip:" in out.output
    assert "Turns: 1   model calls: 1" in out.output
    assert "REPLAY: every model response" in out.output


def test_cli_rejects_a_bad_dollar_budget_and_output_budget() -> None:
    runner = CliRunner()
    for value in ("abc", "-1", "nan"):
        out = runner.invoke(app, ["agent-demo", "-p", "ollama", "--max-dollars", value])
        assert out.exit_code == 2, (value, out.output)
        assert out.output.startswith("error: --max-dollars")
    out = runner.invoke(app, ["agent-demo", "-p", "ollama", "--max-output-tokens", "0"])
    assert out.exit_code == 2


# --------------------------------------------------------------- the --ledger file


async def test_ledger_file_reloads_to_the_same_totals_and_summaries_are_per_run(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ledger.jsonl"
    runs = []
    for provider in ("anthropic", "openai"):  # the second run appends to the same file
        lines: list[str] = []
        opts = DemoOptions(provider=provider, replay=True, ledger_path=path)
        outcome = await run_agent_demo(opts, lines.append)
        assert outcome.exit_code == 0, "\n".join(lines)
        assert outcome.result is not None
        assert outcome.ledger is not None
        totals = outcome.ledger.totals(run_id=outcome.result.run_id)
        runs.append((outcome.result.run_id, totals))
        # The printed summary is this run's alone, although the file holds earlier runs.
        text = "\n".join(lines)
        exact = format(totals.cost_total.normalize(), "f")
        assert f"Dollars (exact): ${exact}" in text
        assert f"model calls: {len(cassette_usage(provider))}   " in text
        assert totals.calls == len(cassette_usage(provider))

    whole = runs[0][1].cost_total + runs[1][1].cost_total
    assert f"Dollars (exact): ${format(whole.normalize(), 'f')}" not in text
    entries = JsonlSink(path).load()
    assert len(entries) == sum(len(cassette_usage(p)) for p in ("anthropic", "openai"))
    with Ledger.restore(JsonlSink(path)) as reloaded:
        for run_id, totals in runs:
            again = reloaded.totals(run_id=run_id)
            assert again.calls == totals.calls
            assert again.tokens == totals.tokens
            assert again.cost == totals.cost
        assert reloaded.cost() == whole
        assert len(reloaded.runs()) == 2


def test_cli_ledger_option_writes_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    out = CliRunner().invoke(app, ["agent-demo", "-p", "openai", "--replay", "--ledger", str(path)])
    assert out.exit_code == 0, out.output
    with Ledger.restore(JsonlSink(path)) as reloaded:
        totals = reloaded.totals()
        assert totals.calls == len(cassette_usage("openai"))
        assert totals.tokens == sum(cassette_usage("openai"), TokenCounts())
        exact = format(totals.cost_total.normalize(), "f")
    assert f"Dollars (exact): ${exact}\n" in out.output
    assert TASK in out.output


# --------------------------------------------------------------- other outcomes (fake Ollama)


async def _demo(fake: FakeOllama, **options: Any) -> tuple[Any, str]:
    lines: list[str] = []
    client = fake.client()
    try:
        opts = DemoOptions(provider="ollama", http_client=client, **options)
        outcome = await run_agent_demo(opts, lines.append)
    finally:
        await client.aclose()
    return outcome, "\n".join(lines)


async def test_max_tokens_stop_exits_4_with_a_hint() -> None:
    fake = FakeOllama([ollama_completion(content="", finish="length", completion_tokens=2048)])
    outcome, text = await _demo(fake)
    assert outcome.exit_code == EXIT_STOPPED == 4, text
    assert "Stop reason: max_tokens" in text
    assert "Raise it with --max-output-tokens N" in text
    assert "Check: FAILED" in text
    assert outcome.ledger is not None
    assert outcome.ledger.totals().tokens.output == 2048  # the billed call is in the ledger


async def test_completed_run_that_fails_the_check_exits_6() -> None:
    fake = FakeOllama([LOOKUPS, CONVERT, ollama_completion(content="It weighs 8.81 lb.")])
    outcome, text = await _demo(fake)
    assert outcome.exit_code == EXIT_CHECK_FAILED == 6, text
    assert "Stop reason: completed" in text
    assert "Check: FAILED (the answer does not contain 8.82)" in text


async def test_correct_run_exits_0_and_a_custom_task_is_not_checked() -> None:
    fake = FakeOllama([LOOKUPS, CONVERT, ollama_completion(content="That is 8.82 lb.")])
    outcome, text = await _demo(fake)
    assert outcome.exit_code == 0, text
    assert "Check: ok" in text
    fake = FakeOllama([ollama_completion(content="Hello!")])
    outcome, text = await _demo(fake, task="Say hello.")
    assert outcome.exit_code == 0, text
    assert "Check: skipped (custom task)" in text


async def test_max_output_tokens_reaches_every_request() -> None:
    fake = FakeOllama([LOOKUPS, CONVERT, ollama_completion(content="8.82 lb")])
    outcome, text = await _demo(fake, max_output_tokens=777)
    assert outcome.exit_code == 0, text
    assert [r["max_tokens"] for r in fake.requests] == [777, 777, 777]
    assert "max output tokens: 777" in text


async def test_ctrl_c_prints_the_cost_so_far_then_stops() -> None:
    fake = FakeOllama([LOOKUPS, "cancel"])
    lines: list[str] = []
    client = fake.client()
    task = asyncio.create_task(
        run_agent_demo(DemoOptions(provider="ollama", http_client=client), lines.append)
    )
    fake.cancel_target = task
    with pytest.raises(asyncio.CancelledError):
        await task
    await client.aclose()
    text = "\n".join(lines)
    assert "Interrupted: the cost of the calls completed so far:" in text
    assert "model calls: 1   " in text


def test_cli_ctrl_c_exits_130(monkeypatch: pytest.MonkeyPatch) -> None:
    async def interrupted(opts: DemoOptions, echo: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr("serve.cli.run_agent_demo", interrupted)
    out = CliRunner().invoke(app, ["agent-demo", "-p", "ollama"])
    assert out.exit_code == EXIT_INTERRUPTED == 130
    assert "Interrupted." in out.output
