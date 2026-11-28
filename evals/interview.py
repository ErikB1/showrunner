"""Interview eval: the real interview stage against a deterministic simulated user.

For each case of the brief dataset (:mod:`evals.datasets`), the stage
(:class:`studio.stages.interview.InterviewStage`) runs on the given model; every question
is answered by :class:`SimulatedUser`, which is code, not a model: it answers the field the
question is about with the case's next answer for that field.

Per case, and aggregated over the dataset:

* **valid brief**: the stage ended ``complete`` (a :class:`~studio.schemas.CreativeBrief`
  validated within the question cap).
* **completeness**: brief fields (8) matching the ground truth by the rules of
  :func:`evals.metrics.field_matches`, read from the final draft (so an incomplete or
  failed interview still gets credit for what it collected).
* **questions**: asked, against the open fields (askable fields the request does not
  state) and the ideal count (:func:`evals.datasets.ideal_question_count`: open fields,
  plus a re-ask after each answer marked invalid, minus fields an earlier answer also
  gave). **Unnecessary**: a question about a field the user had already given (stated in
  the request, or in an earlier valid answer, ``also`` included). **Re-asks**: a question
  about a field asked before; those after an answer marked invalid are expected.
* **cost**: stage model calls (from the result), and from the ledger by the case's run
  id: provider calls (repairs and retries included), tokens, model seconds and dollars;
  plus wall-clock seconds.

A model call that fails (``InterviewError`` / ``LLMError``) ends the case as ``error``;
it counts as no valid brief, and completeness is read from the last checkpointed draft.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from evals.datasets import ASKABLE_FIELDS, BriefCase, BriefDataset, ideal_question_count
from evals.metrics import field_matches
from evals.report import EvalReport, Table, source_hash
from kit.llm.adapters.base import ChatModel
from kit.llm.errors import LLMError
from kit.llm.ledger import Ledger
from kit.llm.types import Effort
from kit.runtime import new_id
from studio.schemas import BriefDraft
from studio.stages.interview import (
    InterviewError,
    InterviewQuestion,
    InterviewResult,
    InterviewStage,
)

STAGE_CODE = ("studio/stages/*.py", "studio/schemas.py")
"""The code the interview eval exercises (its hash is stamped on the report)."""

MATCHING_LIMITS = (
    "Known limits of the matching rule: only a plural 's' is stripped, so a right value "
    "in another word form misses (e.g. 'gory content' for 'gore'); negation words are "
    "stop words; an extra item the request does ask for still counts as invented."
)

__all__ = [
    "MATCHING_LIMITS",
    "STAGE_CODE",
    "SimulatedUser",
    "Turn",
    "run_case",
    "run_interview_eval",
]


@dataclass(frozen=True)
class Turn:
    """One question the stage asked and what the simulated user answered."""

    number: int
    field: str
    question: str
    answer: str
    unnecessary: bool
    """The user had already given this field (request or an earlier valid answer)."""
    reask: bool
    """The field was asked before."""
    after_invalid: bool
    """A re-ask whose previous answer for the field was marked invalid (expected)."""


@dataclass
class SimulatedUser:
    """Answers each question from the case: the next answer for the question's field
    (the last one repeats once they run out)."""

    case: BriefCase
    turns: list[Turn] = field(default_factory=list)
    _asked: Counter[str] = field(default_factory=Counter)
    _delivered: set[str] = field(default_factory=set)
    _last_invalid: dict[str, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._delivered = set(self.case.stated)

    def answer(self, question: InterviewQuestion) -> str:
        name = question.field
        entries = self.case.answers_for(name)
        asked = self._asked[name]
        entry = entries[min(asked, len(entries) - 1)]
        self.turns.append(
            Turn(
                number=question.number,
                field=name,
                question=question.question,
                answer=entry.text,
                unnecessary=name in self._delivered,
                reask=asked > 0,
                after_invalid=asked > 0 and self._last_invalid.get(name, False),
            )
        )
        self._asked[name] += 1
        self._last_invalid[name] = entry.invalid
        if not entry.invalid:
            self._delivered |= {name, *entry.also}
        return entry.text


async def run_case(
    stage: InterviewStage, case: BriefCase, ledger: Ledger, *, run_id: str
) -> dict[str, Any]:
    """Run one case to the end; its per-case result (JSON-ready)."""
    user = SimulatedUser(case)
    result: InterviewResult | None = None
    error: str | None = None
    started = time.monotonic()
    try:
        step = await stage.run(case.request, thread_id=run_id, run_id=run_id)
        while step.question is not None:
            step = await stage.resume(run_id, user.answer(step.question))
        result = step.result
        if result is None:
            error = "the stage stopped without a question or a result"
    except (InterviewError, LLMError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    seconds = time.monotonic() - started

    if result is not None:
        draft, defaulted = result.draft, list(result.defaulted)
    else:  # read what the stage had collected from its checkpoint
        values = (await stage.graph.aget_state({"configurable": {"thread_id": run_id}})).values
        draft = BriefDraft.model_validate((values or {}).get("interview_draft") or {})
        defaulted = list((values or {}).get("interview_defaulted") or [])

    fields: dict[str, bool] = {}
    for name in ASKABLE_FIELDS:
        if name in case.delegated:
            fields[name] = name in defaulted
        else:
            fields[name] = field_matches(name, case.truth[name], getattr(draft, name))

    totals = ledger.totals(run_id=run_id)
    turns = user.turns
    return {
        "id": case.id,
        "outcome": result.outcome if result is not None else "error",
        "error": error,
        "valid_brief": result is not None and result.outcome == "complete",
        "fields": fields,
        "fields_matched": sum(fields.values()),
        "open_fields": len(case.open_fields),
        "ideal_questions": ideal_question_count(case),
        "questions": len(turns),
        "unnecessary_questions": sum(t.unnecessary for t in turns),
        "reasks": sum(t.reask for t in turns),
        "reasks_after_invalid": sum(t.after_invalid for t in turns),
        "stage_model_calls": result.model_calls if result is not None else None,
        "ledger_calls": totals.calls,
        "repair_calls": totals.repair_calls,
        "input_tokens": totals.tokens.total_input,
        "output_tokens": totals.tokens.output,
        "model_seconds": round(totals.latency_ms / 1000, 3),
        "wall_seconds": round(seconds, 3),
        "dollars": str(totals.cost_total),
        "cost_complete": totals.cost_complete,
        "defaulted": defaulted,
        "draft": draft.model_dump(mode="json"),
        "transcript": [t.__dict__ for t in turns],
        "run_id": run_id,
    }


def _pct(n: int | float, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else f"{n}/0"


async def run_interview_eval(
    model: ChatModel,
    ledger: Ledger,
    *,
    dataset: BriefDataset,
    model_label: str,
    effort: Effort | None,
    cases: Sequence[BriefCase] | None = None,
) -> EvalReport:
    """Run the interview eval on ``model`` (recorded by ``ledger``) over ``dataset`` (or
    the given subset of its ``cases``)."""
    started = datetime.now(UTC)
    stage = InterviewStage(model, effort=effort)
    token = new_id()[:8]
    chosen = list(cases if cases is not None else dataset.cases)
    results = [
        await run_case(stage, case, ledger, run_id=f"eval-{token}-{case.id}") for case in chosen
    ]
    return _report(results, dataset, stage, model_label, effort, started, len(chosen))


def _report(
    results: list[dict[str, Any]],
    dataset: BriefDataset,
    stage: InterviewStage,
    model_label: str,
    effort: Effort | None,
    started: datetime,
    n: int,
) -> EvalReport:
    prompts = [
        f"{p.name}@{p.version}" + (f" ({p.source}, revision {p.revision})" if p.revision else "")
        for p in (stage.extract_prompt, stage.question_prompt, stage.default_prompt)
    ]
    valid = sum(r["valid_brief"] for r in results)
    errors = sum(r["outcome"] == "error" for r in results)
    full = sum(r["fields_matched"] == len(ASKABLE_FIELDS) for r in results)
    field_total = n * len(ASKABLE_FIELDS)
    matched = sum(r["fields_matched"] for r in results)
    questions = sum(r["questions"] for r in results)
    ideal = sum(r["ideal_questions"] for r in results)
    open_fields = sum(r["open_fields"] for r in results)
    unnecessary = sum(r["unnecessary_questions"] for r in results)
    reasks = sum(r["reasks"] for r in results)
    reasks_invalid = sum(r["reasks_after_invalid"] for r in results)
    calls = sum(r["ledger_calls"] for r in results)
    repairs = sum(r["repair_calls"] for r in results)
    tokens_in = sum(r["input_tokens"] for r in results)
    tokens_out = sum(r["output_tokens"] for r in results)
    wall = sum(r["wall_seconds"] for r in results)
    dollars = sum((Decimal(r["dollars"]) for r in results), start=Decimal(0))
    cost_complete = all(r["cost_complete"] for r in results)
    over = sum(max(0, r["questions"] - r["ideal_questions"]) for r in results)

    summary = {
        "cases": n,
        "valid_brief": valid,
        "errors": errors,
        "fields_matched": matched,
        "fields_total": field_total,
        "cases_all_fields_matched": full,
        "per_field_matched": {f: sum(r["fields"][f] for r in results) for f in ASKABLE_FIELDS},
        "questions": questions,
        "ideal_questions": ideal,
        "open_fields": open_fields,
        "questions_over_ideal": over,
        "unnecessary_questions": unnecessary,
        "cases_with_unnecessary_questions": sum(r["unnecessary_questions"] > 0 for r in results),
        "reasks": reasks,
        "reasks_after_invalid": reasks_invalid,
        "ledger_calls": calls,
        "repair_calls": repairs,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "wall_seconds": round(wall, 1),
        "dollars": str(dollars),
        "cost_complete": cost_complete,
    }
    headline = Table(
        title="Summary",
        note=(
            f"Denominators: {n} cases; {field_total} brief fields ({n} cases x "
            f"{len(ASKABLE_FIELDS)}). Questions are totals over all cases. Matching rule "
            "(evals/metrics.py): duration and aspect ratio exact; text and list fields by "
            "word overlap with the ground truth (at least half of its content words); "
            "characters by count and names."
        ),
        columns=["metric", "value"],
        rows=[
            ["valid brief reached", _pct(valid, n)],
            ["model-call errors (case ended early)", _pct(errors, n)],
            [
                "brief fields matching the ground truth (delegated fields have none: matched "
                "when the stage recorded a default)",
                _pct(matched, field_total),
            ],
            ["cases with all 8 fields matching", _pct(full, n)],
            ["questions asked / ideal / open fields", f"{questions} / {ideal} / {open_fields}"],
            ["questions beyond the ideal count (sum over cases)", str(over)],
            ["unnecessary questions (field already given)", str(unnecessary)],
            [
                "cases with at least one unnecessary question",
                _pct(summary["cases_with_unnecessary_questions"], n),
            ],
            ["re-asks (of which after an invalid answer)", f"{reasks} ({reasks_invalid})"],
            ["provider calls (repair calls)", f"{calls} ({repairs})"],
            ["tokens in / out", f"{tokens_in:,} / {tokens_out:,}"],
            ["wall seconds total / mean per case", f"{wall:.1f} / {wall / n:.1f}" if n else "-"],
            ["dollars (ledger)", f"${dollars:.4f}" + ("" if cost_complete else " (INCOMPLETE)")],
        ],
    )
    per_field = Table(
        title="Fields matching the ground truth",
        note=f"Out of {n} cases per field.",
        columns=["field", "matched"],
        rows=[[f, _pct(summary["per_field_matched"][f], n)] for f in ASKABLE_FIELDS],
    )
    per_case = Table(
        title="Per case",
        note="questions: asked / ideal / open fields. unneeded: unnecessary questions.",
        columns=[
            "case",
            "outcome",
            "fields",
            "questions",
            "unneeded",
            "re-asks",
            "calls",
            "tokens in/out",
            "seconds",
            "missed fields",
        ],
        rows=[
            [
                r["id"],
                r["outcome"],
                f"{r['fields_matched']}/{len(ASKABLE_FIELDS)}",
                f"{r['questions']} / {r['ideal_questions']} / {r['open_fields']}",
                str(r["unnecessary_questions"]),
                str(r["reasks"]),
                str(r["ledger_calls"]),
                f"{r['input_tokens']:,} / {r['output_tokens']:,}",
                f"{r['wall_seconds']:.1f}",
                ", ".join(f for f, ok in r["fields"].items() if not ok) or "-",
            ]
            for r in results
        ],
    )
    notes = [MATCHING_LIMITS, *(f"{r['id']}: {r['error']}" for r in results if r["error"])]
    return EvalReport(
        eval="interview",
        title=f"Interview eval: {model_label}",
        subject=model_label,
        stamp={
            "date": started.strftime("%Y-%m-%d %H:%M UTC"),
            "dataset": f"{dataset.label} ({n} of {len(dataset.cases)} cases)",
            "model": model_label,
            "effort": effort or "model default",
            "prompts": prompts,
            "question cap": stage.max_questions,
            "simulated user": "deterministic (evals.interview.SimulatedUser)",
            "code": source_hash(STAGE_CODE),
        },
        tables=[headline, per_field, per_case],
        summary=summary,
        cases=results,
        notes=notes,
    )
