"""The cross-provider matrix: one small, fixed subset of the stage evals on each provider,
one quality / cost / latency table.

``python -m evals.run matrix --providers ollama,anthropic,gemini,openai`` runs, per
provider (its cheap tier, :data:`kit.llm.factory.PROVIDERS`), the interview eval on
:data:`MATRIX_SUBSET`'s interview cases, the script eval (research → plot → script, the
real retrieval stack) on its script cases and the storyboard eval (on the approved
scripts of the committed qwen3:8b script report, so every provider storyboards the same
scripts) on its storyboard cases: about 5 minutes on the local model. A provider whose
API key is not set is a row that says so ("not run: no API key"); a provider that fails
to configure says why. Nothing is estimated or replayed: a row has numbers only if that
provider ran today, in this command.

Per provider: quality per stage with its denominator (interview: brief fields matching
the ground truth; script: scripts offered for approval whose four code-checked criteria
all pass, and the stage critic's acceptance, an uncalibrated self-assessment; storyboard:
storyboards that pass the continuity check after the feedback rounds), the ledger's
dollars, model-call latency p50 / p95 (each provider call, from the ledger) and case
latency p50 / p95 (each case's wall time, per stage).

The subset (interview-briefs v2 ids): the first six interview cases by id; for the script
and the storyboard, the first entries of the CI gate's ``stage-cheap`` lists
(``evals/datasets/stage-subset.yaml``), the storyboard ones the short briefs.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from evals.datasets import BriefDataset, load_briefs
from evals.interview import run_interview_eval
from evals.latency import percentile
from evals.report import EvalReport, Table, source_hash
from evals.script import ScriptRuns, script_rubric_report
from evals.storyboard import StoryboardRun, run_storyboard_eval
from kit.llm.factory import (
    CHEAP,
    PROVIDERS,
    ConfigurationError,
    MissingAPIKeyError,
    ModelRef,
    build_model,
)
from kit.llm.ledger import LedgerEntry
from kit.llm.pricing import PricingError
from kit.llm.types import Effort
from studio.rag import Retriever
from studio.stages.script import CODE_CRITERIA

__all__ = [
    "DEFAULT_PROVIDERS",
    "MATRIX_SUBSET",
    "ProviderRow",
    "matrix_report",
    "run_matrix",
    "run_provider",
]

DEFAULT_PROVIDERS = ("ollama", "anthropic", "gemini", "openai")
MATRIX_SUBSET: Mapping[str, tuple[str, ...]] = {
    "interview": (
        "b01-vague-fox",
        "b02-vague-bakery",
        "b03-vague-saving",
        "b04-vague-music-video",
        "b05-vague-birthday",
        "b07-halloween-kids",
    ),
    "script": ("b01-vague-fox", "b03-vague-saving", "b05-vague-birthday", "b09-budget-app"),
    "storyboard": ("b09-budget-app", "b11-running-shoe", "b19-coffee-shop"),
}
SUBSET_LABEL = "matrix@v1"
STAGES = ("interview", "script", "storyboard")


@dataclass
class StageResult:
    quality: list[tuple[str, int, int]]
    """(metric, numerator, denominator)."""
    case_seconds: list[float]
    calls: list[LedgerEntry]
    error: str | None = None
    case_ids: list[str] = field(default_factory=list)


@dataclass
class ProviderRow:
    provider: str
    model: str
    status: str
    """``ran``, ``not run: ...`` or ``failed: ...``."""
    stages: dict[str, StageResult] = field(default_factory=dict)
    wall_seconds: float = 0.0
    missing_key: str | None = None
    """The API key variable that was not set (a row not run for that reason)."""

    @property
    def ran(self) -> bool:
        return self.status == "ran"

    @property
    def entries(self) -> list[LedgerEntry]:
        return [e for s in self.stages.values() for e in s.calls]

    @property
    def dollars(self) -> Decimal | None:
        costs = [e.cost_total for e in self.entries]
        return None if None in costs else sum((c for c in costs if c), Decimal(0))


def _subset(dataset: BriefDataset, stage: str) -> list[str]:
    known = {c.id for c in dataset.cases}
    missing = [i for i in MATRIX_SUBSET[stage] if i not in known]
    if missing:
        raise ValueError(f"matrix subset ids not in {dataset.dataset}: {missing}")
    return list(MATRIX_SUBSET[stage])


def _interview_quality(report: EvalReport) -> list[tuple[str, int, int]]:
    s = report.summary
    return [
        ("brief fields matching the ground truth", s["fields_matched"], s["fields_total"]),
        ("valid brief reached", s["valid_brief"], s["cases"]),
    ]


def _script_quality(report: EvalReport) -> list[tuple[str, int, int]]:
    cases = report.cases
    offered = [c for c in cases if c.get("best_scores") is not None]
    code_ok = sum(
        all(s["passed"] for s in c["best_scores"] if s["criterion"] in CODE_CRITERIA)
        for c in offered
    )
    accepted = sum(c.get("outcome") == "accepted" for c in offered)
    return [
        ("offered scripts passing all code checks", code_ok, len(offered)),
        ("script offered for approval", len(offered), len(cases)),
        ("critic accepted (uncalibrated)", accepted, len(offered)),
    ]


def _storyboard_quality(report: EvalReport) -> list[tuple[str, int, int]]:
    s = report.summary
    return [
        ("continuity passed after feedback", s.get("passed_final", 0), s.get("offered", 0)),
        ("shot durations fit the script", s.get("duration_fit", 0), s.get("offered", 0)),
    ]


Progress = Callable[[str], None]


async def run_provider(
    name: str,
    *,
    retriever: Retriever | None,
    retrieval_label: str,
    dataset: BriefDataset | None = None,
    effort: Effort | None = None,
    env: Mapping[str, str] | None = None,
    progress: Progress | None = None,
) -> ProviderRow:
    """The matrix row of provider ``name`` (``provider`` or ``provider/model``)."""
    say = progress or (lambda _line: None)
    dataset = dataset or load_briefs()
    try:
        ref = ModelRef.parse(name).resolve(CHEAP)
    except ConfigurationError as exc:
        return ProviderRow(name, "-", f"not run: {exc}")
    label = str(ref)
    try:
        setup = build_model(ref, env=env)
    except MissingAPIKeyError as exc:
        return ProviderRow(
            ref.provider,
            ref.model or "-",
            f"not run: no API key ({exc.env_var})",
            missing_key=exc.env_var,
        )
    except (ConfigurationError, PricingError) as exc:
        return ProviderRow(ref.provider, ref.model or "-", f"not run: {exc}")
    spec = PROVIDERS.get(ref.provider)
    chosen = effort if effort is not None else ("none" if spec and spec.local else None)
    row = ProviderRow(ref.provider, ref.model or "-", "ran")
    started = time.monotonic()
    try:
        ledger = setup.ledger

        async def stage(key: str, run: Any, quality: Callable[[EvalReport], Any]) -> None:
            first = len(ledger.entries)
            say(f"  {label}: {key} ({len(MATRIX_SUBSET[key])} cases)")
            try:
                report = await run()
            except Exception as exc:  # noqa: BLE001 - a failed stage is a result of the row
                row.stages[key] = StageResult([], [], list(ledger.entries[first:]), str(exc))
                return
            seconds = [float(c.get("wall_seconds") or 0) for c in report.cases]
            ids = [str(c.get("id")) for c in report.cases]
            calls = list(ledger.entries[first:])
            row.stages[key] = StageResult(quality(report), seconds, calls, case_ids=ids)

        await stage(
            "interview",
            lambda: run_interview_eval(
                setup.model,
                ledger,
                dataset=dataset,
                model_label=label,
                effort=chosen,
                cases=[c for c in dataset.cases if c.id in _subset(dataset, "interview")],
            ),
            _interview_quality,
        )
        if retriever is None:
            row.stages["script"] = StageResult([], [], [], "no retrieval stack (Postgres + ml)")
        else:
            runs = ScriptRuns(
                model=setup.model,
                ledger=ledger,
                retriever=retriever,
                dataset=dataset,
                model_label=label,
                effort=chosen,
                retrieval_label=retrieval_label,
                ids=_subset(dataset, "script"),
                subset_label=SUBSET_LABEL,
            )
            await stage("script", lambda: script_rubric_report(runs), _script_quality)
        story = StoryboardRun(
            model=setup.model,
            ledger=ledger,
            dataset=dataset,
            model_label=label,
            effort=chosen,
            ids=_subset(dataset, "storyboard"),
            subset_label=SUBSET_LABEL,
        )
        await stage("storyboard", lambda: run_storyboard_eval(story), _storyboard_quality)
    finally:
        row.wall_seconds = time.monotonic() - started
        await setup.close()
    return row


async def run_matrix(
    providers: Sequence[str],
    *,
    retriever: Retriever | None,
    retrieval_label: str,
    progress: Progress | None = None,
) -> EvalReport:
    started = datetime.now(UTC)
    rows = [
        await run_provider(
            p, retriever=retriever, retrieval_label=retrieval_label, progress=progress
        )
        for p in providers
    ]
    return matrix_report(rows, started=started, retrieval_label=retrieval_label)


def _rate(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "0/0 (-)"


def _secs(values: Sequence[float]) -> str:
    p50, p95 = percentile(values, 50), percentile(values, 95)
    return "-" if p50 is None or p95 is None else f"{p50:.1f} / {p95:.1f}"


def _quality(row: ProviderRow, stage: str, index: int = 0) -> str:
    s = row.stages.get(stage)
    if s is None:
        return "-"
    if s.error is not None:
        return f"failed: {s.error[:60]}"
    name, n, d = s.quality[index]
    del name
    return _rate(n, d)


def matrix_report(
    rows: Sequence[ProviderRow], *, started: datetime, retrieval_label: str
) -> EvalReport:
    """The one table (and a per-stage latency table) over ``rows``."""
    main_rows = []
    for r in rows:
        if not r.ran:
            main_rows.append([f"{r.provider}/{r.model}", r.status, *["-"] * 7])
            continue
        calls = [e.latency_ms / 1000 for e in r.entries if e.latency_ms is not None]
        cases = [x for s in r.stages.values() for x in s.case_seconds]
        main_rows.append(
            [
                f"{r.provider}/{r.model}",
                "ran",
                _quality(r, "interview"),
                _quality(r, "script"),
                _quality(r, "storyboard"),
                "unknown" if r.dollars is None else f"${r.dollars:.4f}",
                str(len(r.entries)),
                _secs(calls),
                _secs(cases),
            ]
        )
    stage_rows = []
    for r in rows:
        if not r.ran:
            continue
        for key in STAGES:
            s = r.stages.get(key)
            if s is None:
                continue
            calls = [e.latency_ms / 1000 for e in s.calls if e.latency_ms is not None]
            costs = [e.cost_total for e in s.calls]
            dollars = None if None in costs else sum((c for c in costs if c), Decimal(0))
            stage_rows.append(
                [
                    f"{r.provider}/{r.model}",
                    key,
                    "; ".join(f"{name}: {_rate(n, d)}" for name, n, d in s.quality)
                    or f"failed: {s.error}",
                    str(len(s.calls)),
                    "unknown" if dollars is None else f"${dollars:.4f}",
                    _secs(calls),
                    _secs(s.case_seconds),
                ]
            )
    sizes = ", ".join(f"{k} {len(v)}" for k, v in MATRIX_SUBSET.items())
    tables = [
        Table(
            "Quality / cost / latency per provider",
            [
                "provider/model",
                "status",
                "interview: fields matched",
                "script: code checks pass",
                "storyboard: continuity",
                "dollars",
                "calls",
                "call s p50 / p95",
                "case s p50 / p95",
            ],
            main_rows,
            note=(
                f"Cases per stage: {sizes} ({SUBSET_LABEL}; denominators in each cell). "
                "A provider without its API key is listed as not run: no number on such a "
                "row was measured. Latency p95 is by nearest rank (the slowest of a few)."
            ),
        ),
        Table(
            "Per stage",
            [
                "provider/model",
                "stage",
                "quality",
                "calls",
                "dollars",
                "call s p50 / p95",
                "case s p50 / p95",
            ],
            stage_rows or [["(no provider ran)", "-", "-", "-", "-", "-", "-"]],
        ),
    ]
    not_run = [r for r in rows if not r.ran]
    notes = [
        "The script critic's acceptance is the stage judging itself on the same model; it "
        "is not calibrated against human labels.",
        "The storyboard stage storyboards the approved scripts of the committed qwen3:8b "
        "script report, so every provider gets the same input scripts.",
        *(
            f"{r.provider}: not run, no API key; it has never been run. The day a key "
            f"exists: `{r.missing_key}=... uv run python -m evals.run matrix --providers "
            f"{r.provider}` (Postgres and the ml extra for the script stage, as for ollama)."
            for r in not_run
            if r.missing_key
        ),
        *(f"{r.provider}: {r.status}" for r in not_run if not r.missing_key),
    ]
    return EvalReport(
        eval="matrix",
        title="Cross-provider matrix",
        subject="providers",
        stamp={
            "date": started.strftime("%Y-%m-%d %H:%M UTC"),
            "providers": [f"{r.provider}/{r.model}: {r.status}" for r in rows],
            "dataset": f"interview-briefs, subset {SUBSET_LABEL} ({sizes})",
            "retrieval": retrieval_label,
            "code": source_hash(
                [
                    "evals/matrix.py",
                    "evals/interview.py",
                    "evals/script.py",
                    "evals/storyboard.py",
                    "studio/stages/*.py",
                    "studio/prompts/**/*.j2",
                ]
            ),
        },
        tables=tables,
        summary={
            "providers": {
                f"{r.provider}/{r.model}": {
                    "status": r.status,
                    "dollars": None if r.dollars is None else str(r.dollars),
                    "stages": {
                        k: {"quality": s.quality, "error": s.error, "calls": len(s.calls)}
                        for k, s in r.stages.items()
                    },
                    "wall_seconds": round(r.wall_seconds, 1),
                }
                for r in rows
            }
        },
        cases=[
            {
                "provider": f"{r.provider}/{r.model}",
                "stage": key,
                "error": s.error,
                "cases": [
                    {"id": i, "wall_seconds": w}
                    for i, w in zip(
                        s.case_ids or [""] * len(s.case_seconds), s.case_seconds, strict=True
                    )
                ],
                "calls": [
                    {
                        "agent": e.agent,
                        "prompt": e.labels.get("prompt"),
                        "purpose": e.purpose,
                        "latency_ms": e.latency_ms,
                        "input_tokens": e.tokens.total_input,
                        "output_tokens": e.tokens.output,
                        "dollars": None if e.cost_total is None else str(e.cost_total),
                    }
                    for e in s.calls
                ],
            }
            for r in rows
            for key, s in r.stages.items()
        ],
        notes=notes,
    )
