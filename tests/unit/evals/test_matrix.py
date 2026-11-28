"""The cross-provider matrix (``evals/matrix.py``): providers without keys become "not run"
rows (no number on them), the table from rows that ran, and the subset."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from evals.datasets import load_briefs
from evals.matrix import (
    MATRIX_SUBSET,
    ProviderRow,
    StageResult,
    matrix_report,
    run_provider,
)
from kit.llm.adapters.base import UsageRecord
from kit.llm.ledger import Ledger
from kit.llm.pricing import default_price_table
from kit.llm.types import Usage


async def test_a_provider_without_its_key_is_a_not_run_row() -> None:
    for name, var in (
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
    ):
        row = await run_provider(name, retriever=None, retrieval_label="-", env={})
        assert not row.ran
        assert row.status == f"not run: no API key ({var})"
        assert row.missing_key == var
        assert row.stages == {}
        assert row.model != "-"  # the cheap tier's model id
    bad = await run_provider("nosuch", retriever=None, retrieval_label="-", env={})
    assert bad.status.startswith("not run: ")
    assert bad.missing_key is None


def test_the_subset_is_in_the_brief_dataset() -> None:
    ids = {c.id for c in load_briefs().cases}
    for stage, chosen in MATRIX_SUBSET.items():
        assert set(chosen) <= ids, stage
    assert len(MATRIX_SUBSET["interview"]) == 6


def _entries(n: int, latency_ms: float) -> list:
    led = Ledger(table=default_price_table())
    for _ in range(n):
        led.record(
            UsageRecord(
                provider="ollama",
                model="qwen3:8b",
                provider_model="qwen3:8b",
                usage=Usage(input_tokens=10, output_tokens=5),
                request_id=None,
                latency_ms=latency_ms,
                metadata={"run_id": "r", "stage": "plot"},
                purpose="primary",
                streamed=False,
            )
        )
    return list(led.entries)


def test_the_table_has_numbers_only_on_rows_that_ran() -> None:
    ran = ProviderRow("ollama", "qwen3:8b", "ran")
    ran.stages = {
        "interview": StageResult(
            [("brief fields matching the ground truth", 45, 48), ("valid brief", 6, 6)],
            [8.0, 10.0, 12.0],
            _entries(3, 2000.0),
        ),
        "script": StageResult(
            [("offered scripts passing all code checks", 3, 4)], [40.0, 50.0], _entries(2, 9000.0)
        ),
        "storyboard": StageResult([], [], [], error="boom"),
    }
    missing = ProviderRow(
        "anthropic",
        "claude-haiku-5-5",
        "not run: no API key (ANTHROPIC_API_KEY)",
        missing_key="ANTHROPIC_API_KEY",
    )
    report = matrix_report(
        [ran, missing], started=datetime(2026, 11, 27, tzinfo=UTC), retrieval_label="r"
    )
    main = report.tables[0]
    by_provider = {row[0]: row for row in main.rows}
    assert by_provider["ollama/qwen3:8b"][1:6] == [
        "ran",
        "45/48 (94%)",
        "3/4 (75%)",
        "failed: boom",
        "$0.0000",
    ]
    assert by_provider["ollama/qwen3:8b"][6] == "5"  # calls
    assert by_provider["ollama/qwen3:8b"][7] == "2.0 / 9.0"  # call s p50 / p95
    assert by_provider["ollama/qwen3:8b"][8] == "12.0 / 50.0"  # case s p50 / p95
    assert by_provider["anthropic/claude-haiku-5-5"][1] == "not run: no API key (ANTHROPIC_API_KEY)"
    assert set(by_provider["anthropic/claude-haiku-5-5"][2:]) == {"-"}
    assert any(
        "ANTHROPIC_API_KEY=... uv run python -m evals.run matrix --providers anthropic" in n
        and "never been run" in n
        for n in report.notes
    )
    assert report.summary["providers"]["ollama/qwen3:8b"]["dollars"] == "0"
    assert ran.dollars == Decimal(0)


def test_the_report_keeps_every_call_and_case_so_the_numbers_can_be_recomputed() -> None:
    ran = ProviderRow("ollama", "qwen3:8b", "ran")
    ran.stages = {
        "interview": StageResult(
            [("fields", 1, 1)], [8.0, 12.0], _entries(2, 1500.0), case_ids=["b01", "b02"]
        )
    }
    report = matrix_report([ran], started=datetime(2026, 11, 27, tzinfo=UTC), retrieval_label="r")
    (stage,) = report.cases
    assert stage["provider"] == "ollama/qwen3:8b"
    assert stage["stage"] == "interview"
    assert stage["cases"] == [
        {"id": "b01", "wall_seconds": 8.0},
        {"id": "b02", "wall_seconds": 12.0},
    ]
    assert [c["latency_ms"] for c in stage["calls"]] == [1500.0, 1500.0]
    assert stage["calls"][0]["dollars"] == "0"
