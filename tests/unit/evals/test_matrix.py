"""The cross-provider matrix (``evals/matrix.py``): providers without keys become "not run"
rows (no number on them), the table from rows that ran, and the subset."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from evals.datasets import load_briefs
from evals.matrix import (
    MATRIX_SUBSET,
    ProviderRow,
    StageResult,
    _case_errors,
    _row_status,
    _script_quality,
    matrix_report,
    redact,
    run_provider,
)
from evals.report import EvalReport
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
            [("offered scripts passing all code checks", 3, 3), ("script offered", 3, 4)],
            [40.0, 50.0],
            _entries(2, 9000.0),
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
    assert by_provider["ollama/qwen3:8b"][1:7] == [
        "ran",
        "45/48 (94%)",
        "3/3 (100%); offered 3/4",
        "failed: boom",
        "0/0",  # case errors (no case ids in this fixture)
        "$0.0000",
    ]
    assert by_provider["ollama/qwen3:8b"][7] == "5"  # calls
    assert by_provider["ollama/qwen3:8b"][8] == "2.0 / 9.0"  # call s p50 / p95
    assert by_provider["ollama/qwen3:8b"][9] == "12.0 / 50.0"  # case s p50 / p95
    assert by_provider["anthropic/claude-haiku-5-5"][1] == "not run: no API key (ANTHROPIC_API_KEY)"
    assert set(by_provider["anthropic/claude-haiku-5-5"][2:]) == {"-"}
    assert any(
        "ANTHROPIC_API_KEY=... uv run python -m evals.run matrix --providers anthropic" in n
        for n in report.notes
    )
    assert not any("never been run" in n for n in report.notes)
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


AUTH = "AuthError: openai: 401 - Incorrect API key provided"


def _report(cases: list[dict[str, Any]], summary: dict[str, Any] | None = None) -> EvalReport:
    return EvalReport(
        eval="x", title="x", subject="x", stamp={}, tables=[], summary=summary or {}, cases=cases
    )


def test_case_errors_are_read_from_each_eval_s_case_records() -> None:
    interview = _report([{"id": "b01", "error": AUTH}, {"id": "b02", "error": None}])
    script = _report(
        [
            {"id": "b01", "failed_stage": "plot", "error": "PlotError: truncated"},
            {"id": "b03", "failed_stage": None, "error": None},
        ]
    )
    storyboard = _report([{"id": "b09", "failed": "StoryboardError: x"}, {"id": "b11"}])
    assert _case_errors("interview", interview) == [("b01", AUTH)]
    assert _case_errors("script", script) == [("b01", "plot failed: PlotError: truncated")]
    assert _case_errors("storyboard", storyboard) == [("b09", "StoryboardError: x")]


def test_the_script_quality_ends_with_the_unjudged_rounds() -> None:
    report = _report(
        [{"id": "b01", "best_scores": [], "outcome": "failed"}],
        {"rounds": 3, "rounds_unjudged": 2},
    )
    quality = _script_quality(report)
    assert quality[0][0] == "offered scripts passing all code checks"
    assert quality[-1] == ("rounds left unjudged (the critic call failed)", 2, 3)


def _errored(ids: list[str], text: str = AUTH) -> StageResult:
    return StageResult(
        [("q", 0, len(ids))],
        [0.1] * len(ids),
        [],
        case_ids=ids,
        case_errors=[(i, text) for i in ids],
    )


def test_row_status() -> None:
    every = {"interview": _errored(["b01", "b02"]), "script": _errored(["b01"])}
    assert _row_status(every) == f"failed: every case ended in an error: {AUTH}"
    raised = {
        "interview": StageResult([], [], [], error="ConnectError: refused"),
        "script": _errored(["b01"]),
    }
    assert _row_status(raised) == "failed: every case ended in an error: ConnectError: refused"
    one_done = {
        "interview": _errored(["b01"]),
        "script": StageResult(
            [("q", 1, 2)], [1.0, 2.0], [], case_ids=["b01", "b03"], case_errors=[("b01", AUTH)]
        ),
    }
    assert _row_status(one_done) == "ran"
    assert _row_status({}) == "ran"


def test_case_errors_are_counted_in_both_tables_and_listed_grouped_in_the_notes() -> None:
    ran = ProviderRow("openai", "gpt-6-luna", "ran")
    ran.stages = {
        "interview": StageResult(
            [("fields", 40, 48), ("valid", 5, 6)],
            [1.0] * 6,
            _entries(6, 1000.0),
            case_ids=["b01", "b02", "b03", "b04", "b05", "b07"],
        ),
        "script": StageResult(
            [("code", 2, 2), ("offered", 2, 4), ("accepted", 0, 2), ("unjudged", 0, 2)],
            [5.0] * 4,
            _entries(8, 2000.0),
            case_ids=["b01", "b03", "b05", "b09"],
            case_errors=[
                ("b01", "plot failed: PlotError: truncated (max_tokens)"),
                ("b05", "plot failed: PlotError: truncated (max_tokens)"),
            ],
        ),
        "storyboard": StageResult([], [], [], error="no scripts"),
    }
    report = matrix_report([ran], started=datetime(2026, 12, 10, tzinfo=UTC), retrieval_label="r")
    main, per_stage = report.tables
    assert main.columns[3:6] == [
        "script: code checks pass; offered",
        "storyboard: continuity",
        "case errors",
    ]
    (row,) = main.rows
    assert row[3] == "2/2 (100%); offered 2/4"
    assert row[5] == "2/10"  # the storyboard raised: its cases are not counted
    by_stage = {r[1]: r for r in per_stage.rows}
    assert per_stage.columns[3] == "case errors"
    assert (by_stage["interview"][3], by_stage["script"][3], by_stage["storyboard"][3]) == (
        "0/6",
        "2/4",
        "-",
    )
    assert (
        "openai/gpt-6-luna script: plot failed: PlotError: truncated (max_tokens) (cases: b01, b05)"
        in report.notes
    )
    assert "openai/gpt-6-luna storyboard: stage failed: no scripts" in report.notes
    assert "Case errors" in (main.note or "")
    (script,) = [c for c in report.cases if c["stage"] == "script"]
    assert script["case_errors"][0] == {
        "id": "b01",
        "error": "plot failed: PlotError: truncated (max_tokens)",
    }
    stages = report.summary["providers"]["openai/gpt-6-luna"]["stages"]
    assert len(stages["script"]["case_errors"]) == 2
    assert stages["interview"]["case_errors"] == []


def test_a_failed_row_shows_its_status_case_errors_calls_and_dollars() -> None:
    failed = ProviderRow("openai", "gpt-6-luna", "-")
    failed.stages = {
        "interview": StageResult(
            [("fields", 0, 48)],
            [0.2, 0.3],
            _entries(2, 100.0),
            case_ids=["b01", "b02"],
            case_errors=[("b01", AUTH), ("b02", AUTH)],
        ),
        "script": _errored(["b01"]),
    }
    failed.status = _row_status(failed.stages)
    assert failed.status.startswith("failed: every case ended in an error: AuthError")
    report = matrix_report(
        [failed], started=datetime(2026, 12, 10, tzinfo=UTC), retrieval_label="r"
    )
    main, per_stage = report.tables
    (row,) = main.rows
    assert row[1] == failed.status
    assert row[2:5] == ["-", "-", "-"]
    assert row[5] == "3/3"
    assert row[6] == "$0.0000"
    assert row[7] == "2"
    assert row[8] == "0.1 / 0.1"
    assert [r[1] for r in per_stage.rows] == ["interview", "script"]
    assert f"openai/gpt-6-luna interview: {AUTH} (cases: b01, b02)" in report.notes
    assert not any(n.startswith("openai: failed") for n in report.notes)


def test_key_like_text_is_redacted_before_it_reaches_the_report() -> None:
    echo = "Error code: 401 - Incorrect API key provided: sk-pro**********wxyz. You can find"
    assert redact(echo) == (
        "Error code: 401 - Incorrect API key provided: [redacted]. You can find"
    )
    assert redact("sent sk-proj-ABCDEFGHIJKL and AIzaSyA-123456789_abc") == (
        "sent [key redacted] and [key redacted]"
    )
    interview = _report([{"id": "b01", "error": f"AuthError: {echo}"}])
    assert "wxyz" not in _case_errors("interview", interview)[0][1]


def test_case_errors_that_differ_only_in_request_id_share_one_note() -> None:
    row = ProviderRow("openai", "gpt-6-luna", "ran")
    row.stages = {
        "interview": StageResult(
            [("fields", 0, 16)],
            [0.1, 0.1],
            [],
            case_ids=["b01", "b02"],
            case_errors=[
                ("b01", f"{AUTH} status=401 request_id=req_1"),
                ("b02", f"{AUTH} status=401 request_id=req_2"),
            ],
        )
    }
    report = matrix_report([row], started=datetime(2026, 12, 10, tzinfo=UTC), retrieval_label="r")
    assert f"openai/gpt-6-luna interview: {AUTH} status=401 (cases: b01, b02)" in report.notes
    (case,) = report.cases
    assert case["case_errors"][1]["error"].endswith("request_id=req_2")
