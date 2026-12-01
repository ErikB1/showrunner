"""The run's dollar ceiling across the whole pipeline, end to end on the CLI.

Real ``showrunner`` processes on Postgres and the offline test model: an unbounded run
measures what each stage costs; a run whose ``--max-dollars`` is exactly the interview's
and the plot's spend stops in the script stage with exit code 3 before its first call;
a resume with the same ceiling spends nothing; a resume with ``--max-dollars 2`` finishes,
and every stage made the same calls as the unbounded run (nothing paid twice).
"""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from pathlib import Path

from evals.trajectory import check_run, within_budget
from kit.llm.ledger import Ledger
from kit.runtime import read_events_jsonl
from serve.cli import EXIT_BUDGET, EXIT_OK
from studio.budgets import STAGE_BUDGETS
from tests.postgres.test_pipeline_cli import (
    ANSWERS,
    FIELDS,
    REQUEST,
    Cli,
    _job_schema,  # noqa: F401 - autouse fixture: a job table of the test's own
    approve_both,
    run_ledger,
)
from tests.postgres.test_pipeline_cli import pytestmark as pytestmark


def per_stage(ledger: Ledger) -> tuple[Counter[str], dict[str, Decimal]]:
    calls = Counter(e.stage or "" for e in ledger.entries if not e.cache_hit)
    cost = {k[0]: v.cost_total for k, v in ledger.group_by("stage").items()}
    return calls, cost


def read(cwd: Path, run_id: str) -> Ledger:
    ledger = run_ledger(cwd, run_id)
    ledger.close()
    return ledger


async def test_the_ceiling_stops_the_script_stage_and_a_resume_with_more_finishes(
    tmp_path: Path,
) -> None:
    free_dir, dir_ = tmp_path / "free", tmp_path / "bounded"
    free_dir.mkdir()
    dir_.mkdir()
    # fixed research: the stage costs below count the other stages' calls
    free = Cli(free_dir, "run", "--provider", "offline", "--research", "fixed", REQUEST)
    free_id = free.wait_for("Run id: ").removeprefix("Run id: ").strip()
    approve_both(free)
    out = free.finish()
    assert free.proc.returncode == EXIT_OK, out
    assert "Budget (spent / ceiling, from the ledger)" in out
    calls, cost = per_stage(read(free_dir, free_id))
    ceiling = cost["interview"] + cost["plot"]

    first = Cli(
        dir_,
        "run",
        "--provider",
        "offline",
        "--research",
        "fixed",
        "--max-dollars",
        str(ceiling),
        REQUEST,
    )
    run_id = first.wait_for("Run id: ").removeprefix("Run id: ").strip()
    for _ in FIELDS:
        first.answer(ANSWERS[first.question()[1]])
    first.wait_for(
        "Budget reached: the run stopped before the script stage (dollars budget of scope 'run'"
    )
    out = first.finish()
    assert first.proc.returncode == EXIT_BUDGET, out
    assert f"showrunner resume {run_id} --max-dollars" in out
    stopped = read(dir_, run_id)
    assert per_stage(stopped)[0] == Counter(
        {k: v for k, v in calls.items() if k in ("interview", "plot")}
    )
    assert within_budget(stopped.entries, ceiling) == []

    again = Cli(dir_, "resume", run_id)  # the same ceiling: stops again, spends nothing
    again.wait_for("Budget reached: the run stopped before the script stage")
    out = again.finish()
    assert again.proc.returncode == EXIT_BUDGET, out
    assert len(read(dir_, run_id).entries) == len(stopped.entries)

    last = Cli(dir_, "resume", run_id, "--max-dollars", "2")
    last.approval()
    last.answer("approve")
    last.storyboard()
    last.answer("approve")
    out = last.finish()
    assert last.proc.returncode == EXIT_OK, out
    summary = out[out.index("Budget (spent / ceiling, from the ledger)") :]
    assert "run " in summary
    assert "/ $2" in summary

    ledger = read(dir_, run_id)
    assert per_stage(ledger)[0] == calls  # every stage's calls made exactly once
    events = read_events_jsonl(dir_ / "runs" / "events" / f"{run_id}.jsonl")
    stage_ceilings = {k: b.max_dollars for k, b in STAGE_BUDGETS.items()}
    assert check_run(events, ledger.entries, Decimal(2), stage_ceilings) == {
        "scored_before_accepted": [],
        "no_media_before_approval": [],
        "within_budget": [],
    }
