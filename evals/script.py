"""Script rubric eval and faithfulness eval, on one pipeline run per brief.

For each case of the brief dataset, the ground-truth brief (:func:`evals.datasets.case_brief`)
goes through the real stages: research (:class:`studio.stages.research.ResearchStage`,
the retriever given, in the pipeline's default mode :data:`studio.graph.DEFAULT_RESEARCH_MODE`:
the research agent on the same model), plot (:class:`~studio.stages.plot.PlotStage`) and script
(:class:`~studio.stages.script.ScriptStage`, its writer/critic loop on the rubric, then
the approval pause). The eval approves the first script offered, with no revisions, and
records what the stage reports: the loop's own outcome (``accepted`` / ``max_rounds`` /
``budget`` / ``failed``), every round's verdict, the open problems, and the passages
retrieved. A stage that raises (``PlotError``, ``ScriptError``, ``LLMError``) is recorded
as a failure of that stage. The runs are made once per :class:`ScriptRuns` and shared by
both reports.

Script rubric report (:func:`script_rubric_report`): outcome distribution, rounds used,
per rubric criterion (judged by code or by the stage's critic model, as the rubric data
says) the pass rate and mean score on the draft offered for approval, how often code
rejected a round and for which criterion, stage failures, and cost from the ledger.

Faithfulness report (:func:`faithfulness_report`), no judge of its own: citation validity
(cited numbers that are passages retrieved for the run), citation coverage (scenes with a
citation; retrieved passages cited), and the critic's ``grounded`` criterion as the only
semantic signal.

The model-judged criteria are the stage's own critic judging its own writer (the same
model, here), not calibrated against human labels (calibration needs the hand labels).
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from evals.datasets import BriefCase, BriefDataset, case_brief
from evals.metrics import citation_stats, criterion_stats, mean
from evals.report import EvalReport, Table, source_hash
from kit.llm.adapters.base import ChatModel
from kit.llm.errors import LLMError
from kit.llm.ledger import Ledger
from kit.llm.types import Effort, Usage
from kit.runtime import new_id
from studio.graph import DEFAULT_RESEARCH_MODE
from studio.rag import Retriever
from studio.schemas import BriefDraft, CreativeBrief
from studio.stages.interview import InterviewResult
from studio.stages.plot import PlotError, PlotStage
from studio.stages.research import ResearchMode, ResearchResult, ResearchStage
from studio.stages.script import (
    ScriptError,
    ScriptResult,
    ScriptStage,
    pending_approval,
)

STAGE_CODE = ("studio/stages/*.py", "studio/schemas.py", "studio/rag/*.py")
"""The code the script evals exercise (research uses the retriever)."""

__all__ = [
    "STAGE_CODE",
    "ScriptRuns",
    "faithfulness_report",
    "run_script_case",
    "script_rubric_report",
]


def uncalibrated(model_criteria: Sequence[str]) -> str:
    """The caveat on the model-judged criteria (named from the rubric)."""
    return (
        f"The model-judged criteria ({', '.join(model_criteria)}) are the script stage's own "
        "critic judging its own writer, on the same model; they are not calibrated against "
        "human labels (calibration needs the hand labels). Read them as the stage's "
        "self-assessment, "
        "not as measured quality."
    )


def _interview_json(brief: CreativeBrief, run_id: str) -> dict[str, Any]:
    """A complete interview's result for ``brief``, as the pipeline state holds it."""
    return InterviewResult(
        outcome="complete",
        brief=brief,
        draft=BriefDraft.model_validate(brief.model_dump()),
        missing=[],
        transcript=[],
        defaulted=[],
        run_id=run_id,
        usage=Usage(),
        model_calls=0,
        prompts=[],
    ).model_dump(mode="json")


def _failure(stage: str, exc: BaseException) -> dict[str, Any]:
    return {"failed_stage": stage, "error": f"{type(exc).__name__}: {exc}"}


async def run_script_case(
    case: BriefCase,
    *,
    research_stage: ResearchStage,
    plot_stage: PlotStage,
    script_stage: ScriptStage,
    ledger: Ledger,
    run_id: str,
    research_mode: ResearchMode = DEFAULT_RESEARCH_MODE,
) -> dict[str, Any]:
    """Research (in ``research_mode``) → plot → script for one case, approving the first
    script; the per-case record (JSON-ready)."""
    brief = case_brief(case)
    started = time.monotonic()
    record: dict[str, Any] = {"id": case.id, "run_id": run_id, "failed_stage": None, "error": None}
    research: ResearchResult = await research_stage.research(
        brief, run_id=run_id, mode=research_mode
    )
    record["retrieved"] = [
        {"number": p.number, "chunk_id": p.chunk_id, "query": p.query} for p in research.passages
    ]
    result: ScriptResult | None = None
    try:
        plot = await plot_stage.outline(brief, research, run_id=run_id)
        record["outline"] = plot.outline.model_dump(mode="json")
    except (PlotError, LLMError) as exc:
        record |= _failure("plot", exc)
    else:
        graph = script_stage.builder().compile(checkpointer=InMemorySaver())
        config: Any = {"configurable": {"thread_id": run_id}}
        state = {
            "run_id": run_id,
            "interview_result": _interview_json(brief, run_id),
            "research_result": research.model_dump(mode="json"),
            "plot_result": plot.model_dump(mode="json"),
        }
        try:
            await graph.ainvoke(state, config, durability="sync")
            pending = await pending_approval(graph, config)
            if pending is None:
                raise ScriptError("the script stage did not pause for approval")
            out = await graph.ainvoke(
                pending.resume({"decision": "approve"}), config, durability="sync"
            )
            result = ScriptResult.model_validate(out["script_result"])
        except (ScriptError, LLMError) as exc:
            record |= _failure("script", exc)
    record["wall_seconds"] = round(time.monotonic() - started, 3)

    totals = ledger.totals(run_id=run_id)
    record |= {
        "ledger_calls": totals.calls,
        "repair_calls": totals.repair_calls,
        "input_tokens": totals.tokens.total_input,
        "output_tokens": totals.tokens.output,
        "model_seconds": round(totals.latency_ms / 1000, 3),
        "dollars": str(totals.cost_total),
        "cost_complete": totals.cost_complete,
    }
    if result is None:
        record["outcome"] = f"{record['failed_stage']} failed"
        return record

    draft = result.drafts[0]
    best = next(r for r in draft.rounds if r.round == draft.best_round)
    stats = citation_stats(
        [s.citations for s in result.script.scenes], [p.number for p in research.passages]
    )
    record |= {
        "outcome": draft.refine_outcome,
        "rounds": len(draft.rounds),
        "best_round": draft.best_round,
        "best_scores": [s.model_dump(mode="json") for s in best.scores],
        "best_critic_called": best.critic_called,
        "round_records": [
            {
                "round": r.round,
                "score": r.score,
                "accepted": r.accepted,
                "critic_called": r.critic_called,
                "judged": bool(r.scores),
                "failed": [s.criterion for s in r.scores if not s.passed],
            }
            for r in draft.rounds
        ],
        "open_problems": draft.open_problems,
        "citations": stats.__dict__,
        "script": result.script.model_dump(mode="json"),
        "stage_model_calls": result.model_calls,
    }
    return record


@dataclass
class ScriptRuns:
    """The pipeline runs both reports read, made once (:meth:`get`)."""

    model: ChatModel
    ledger: Ledger
    retriever: Retriever
    dataset: BriefDataset
    model_label: str
    effort: Effort | None
    retrieval_label: str
    limit: int | None = None
    """Run only the first ``limit`` cases by id."""
    ids: Sequence[str] | None = None
    """Run only these cases (before ``limit``); e.g. a fixed subset of the dataset."""
    subset_label: str | None = None
    """How the ``ids`` were chosen, for the stamp (e.g. ``stage-cheap@v1``)."""
    _cases: list[dict[str, Any]] | None = None
    _stamp: dict[str, Any] = field(default_factory=dict)
    criteria: list[tuple[str, str]] = field(default_factory=list)
    """The rubric's ``(criterion, judged_by)`` in rubric order (set by :meth:`get`)."""

    @property
    def chosen(self) -> list[BriefCase]:
        cases = sorted(self.dataset.cases, key=lambda c: c.id)
        if self.ids is not None:
            wanted = set(self.ids)
            cases = [c for c in cases if c.id in wanted]
        return cases if self.limit is None else cases[: self.limit]

    async def get(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """The per-case records and the shared stamp (runs the pipeline the first time)."""
        if self._cases is None:
            started = datetime.now(UTC)
            research = ResearchStage(self.retriever, self.model, effort=self.effort)
            plot = PlotStage(self.model, effort=self.effort)
            script = ScriptStage(self.model, effort=self.effort)
            token = new_id()[:8]
            chosen = self.chosen
            self._cases = [
                await run_script_case(
                    case,
                    research_stage=research,
                    plot_stage=plot,
                    script_stage=script,
                    ledger=self.ledger,
                    run_id=f"eval-{token}-{case.id}",
                )
                for case in chosen
            ]
            self.criteria = [(c.name, c.judged_by) for c in script.rubric.criteria]
            assert research.agent_prompt is not None
            prompts = [
                research.agent_prompt,
                plot.outline_prompt,
                script.write_prompt,
                script.critic_prompt,
            ]
            refs = [f"{p.name}@{p.version}" for p in prompts]
            refs.append(f"{script.rubric_prompt.name}@{script.rubric_prompt.version}")
            n, total = len(chosen), len(self.dataset.cases)
            subset = (
                f", subset {self.subset_label or 'by id'}"
                if self.ids is not None
                else ""
                if n == total
                else f", the first {n} by id"
            )
            self._stamp = {
                "date": started.strftime("%Y-%m-%d %H:%M UTC"),
                "dataset": f"{self.dataset.label} ({n} of {total} cases{subset}; ground-truth "
                "briefs, delegated fields filled with fixed values)",
                "model": self.model_label,
                "effort": self.effort or "model default",
                "prompts": refs,
                "rubric": ", ".join(f"{c.name} ({c.judged_by})" for c in script.rubric.criteria),
                "writer/critic rounds (max)": script.max_rounds,
                "approval": "the first script offered is approved (no revisions)",
                "retrieval": self.retrieval_label,
                "code": source_hash(STAGE_CODE),
            }
        return self._cases, self._stamp


def _pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else f"{n}/0"


def _cost_rows(cases: Sequence[dict[str, Any]]) -> list[list[str]]:
    n = len(cases)
    calls = sum(c["ledger_calls"] for c in cases)
    repairs = sum(c["repair_calls"] for c in cases)
    t_in = sum(c["input_tokens"] for c in cases)
    t_out = sum(c["output_tokens"] for c in cases)
    wall = sum(c["wall_seconds"] for c in cases)
    dollars = sum((Decimal(c["dollars"]) for c in cases), start=Decimal(0))
    complete = all(c["cost_complete"] for c in cases)
    return [
        ["provider calls, plot + script (repair calls)", f"{calls} ({repairs})"],
        ["tokens in / out", f"{t_in:,} / {t_out:,}"],
        ["wall seconds total / mean per case", f"{wall:.1f} / {wall / n:.1f}" if n else "-"],
        ["dollars (ledger)", f"${dollars:.4f}" + ("" if complete else " (INCOMPLETE)")],
    ]


async def script_rubric_report(runs: ScriptRuns) -> EvalReport:
    cases, stamp = await runs.get()
    n = len(cases)
    done = [c for c in cases if c["failed_stage"] is None]
    outcomes = Counter(c["outcome"] for c in cases)
    rounds = [r for c in done for r in c["round_records"]]
    code_criteria = [name for name, judge in runs.criteria if judge == "code"]
    model_criteria = [name for name, judge in runs.criteria if judge == "model"]
    code_rejected = [r for r in rounds if set(r["failed"]) & set(code_criteria)]
    unjudged = [r for r in rounds if not r["judged"]]
    caveat = uncalibrated(model_criteria)
    judges = dict(runs.criteria)
    names = list(judges)
    best = criterion_stats([c["best_scores"] for c in done], names)
    reached_critic = sum(c["best_critic_called"] for c in done)

    summary_rows = [
        ["cases run", str(n)],
        ["a script was offered for approval", _pct(len(done), n)],
        *[
            [
                f"loop outcome: {o}"
                + (" (needs the critic's uncalibrated pass)" if o == "accepted" else ""),
                _pct(outcomes[o], n),
            ]
            for o in ("accepted", "max_rounds", "budget", "failed")
        ],
        *[[f"stage failure: {o}", _pct(k, n)] for o, k in outcomes.items() if " " in o],
        ["rounds used, mean (offered scripts)", f"{mean(c['rounds'] for c in done):.2f}"],
        *[
            [
                f"scripts that used {k} round(s)",
                _pct(sum(c["rounds"] == k for c in done), len(done)),
            ]
            for k in range(1, max((c["rounds"] for c in done), default=0) + 1)
        ],
        [
            "rounds rejected by code (critic model not called)",
            _pct(len(code_rejected), len(rounds)),
        ],
        ["rounds left unjudged (the critic call failed)", _pct(len(unjudged), len(rounds))],
        *_cost_rows(cases),
    ]
    summary = Table(
        title="Summary",
        note=(
            f"Denominators: {n} cases; {len(done)} scripts offered for approval; "
            f"{len(rounds)} writer/critic rounds in those runs."
        ),
        columns=["metric", "value"],
        rows=summary_rows,
    )
    criteria = Table(
        title="Rubric criteria on the script offered for approval",
        note=(
            f"The round offered for approval in each run ({len(done)} scripts). Code criteria are "
            f"judged in every round; model criteria only when every code criterion passed "
            f"({reached_critic} of {len(done)} offered rounds reached the critic). Scores 1-5. "
            + caveat
        ),
        columns=["criterion", "judged by", "judged", "passed", "mean score"],
        rows=[
            [
                name,
                "code" if judges[name] == "code" else "critic model (uncalibrated)",
                str(best[name].judged),
                _pct(best[name].passed, best[name].judged),
                "-" if best[name].mean_score is None else f"{best[name].mean_score:.2f}",
            ]
            for name in names
        ],
    )
    rejections = Table(
        title="Code rejections by criterion",
        note=(
            f"Over all {len(rounds)} rounds: rounds in which the code check failed (several "
            "can fail in one round). A round rejected by code never reaches the critic model."
        ),
        columns=["criterion", "rounds failed"],
        rows=[
            [name, _pct(sum(name in r["failed"] for r in rounds), len(rounds))]
            for name in code_criteria
        ],
    )
    per_case = Table(
        title="Per case",
        note="failed: criteria failed in the round offered for approval.",
        columns=[
            "case",
            "outcome",
            "rounds",
            "best score",
            "failed",
            "open problems",
            "calls",
            "seconds",
        ],
        rows=[
            [
                c["id"],
                c["outcome"],
                str(c.get("rounds", "-")),
                _score(c),
                ", ".join(s["criterion"] for s in c.get("best_scores", []) if not s["passed"])
                or "-",
                str(len(c.get("open_problems", []))),
                str(c["ledger_calls"]),
                f"{c['wall_seconds']:.1f}",
            ]
            for c in cases
        ],
    )
    notes = [f"{c['id']}: {c['failed_stage']} failed: {c['error']}" for c in cases if c["error"]]
    return EvalReport(
        eval="script",
        title=f"Script rubric eval: {runs.model_label}",
        subject=runs.model_label,
        stamp=stamp,
        tables=[summary, criteria, rejections, per_case],
        summary={
            "cases": n,
            "offered": len(done),
            "outcomes": dict(outcomes),
            "rounds": len(rounds),
            "rounds_rejected_by_code": len(code_rejected),
            "rounds_unjudged": len(unjudged),
            "criteria_best_round": {k: v.__dict__ for k, v in best.items()},
        },
        cases=cases,
        notes=[caveat, *notes],
    )


def _score(case: dict[str, Any]) -> str:
    rounds = case.get("round_records") or []
    best = next((r for r in rounds if r["round"] == case.get("best_round")), None)
    return "-" if best is None or best["score"] is None else f"{best['score']:.2f}"


FAITHFULNESS_SCOPE = (
    "What this measures: whether each script cites only passages retrieved for its run "
    "(validity; true by construction, since the stage refuses to offer a script that "
    "does not), how much of the script cites anything and how much of the retrieved "
    "material is cited (coverage), and the critic model's own 'grounded' judgement. What "
    "it does not measure: whether a cited passage actually supports the scene that cites "
    "it. No independent judge or human label checks that yet; 'grounded' is the stage's "
    "critic judging its own writer, uncalibrated (calibration needs the hand labels)."
)


async def faithfulness_report(runs: ScriptRuns) -> EvalReport:
    cases, stamp = await runs.get()
    n = len(cases)
    done = [c for c in cases if c["failed_stage"] is None]
    total = {
        k: sum(c["citations"][k] for c in done)
        for k in (
            "scenes",
            "scenes_cited",
            "citations",
            "citations_valid",
            "retrieved",
            "retrieved_cited",
        )
    }
    citing = sum(c["citations"]["citations"] > 0 for c in done)
    grounded = criterion_stats([c["best_scores"] for c in done], ["grounded"])["grounded"]
    rows = [
        ["scripts offered (denominator for the rest)", _pct(len(done), n)],
        [
            "citation validity: cited numbers that are retrieved passages",
            _pct(total["citations_valid"], total["citations"]),
        ],
        ["scripts citing at least one passage", _pct(citing, len(done))],
        ["scenes with at least one citation", _pct(total["scenes_cited"], total["scenes"])],
        [
            "retrieved passages cited by the script",
            _pct(total["retrieved_cited"], total["retrieved"]),
        ],
        [
            "critic 'grounded' passed (uncalibrated; of offered rounds that reached the critic)",
            _pct(grounded.passed, grounded.judged),
        ],
        [
            "critic 'grounded' mean score, 1-5 (uncalibrated)",
            "-" if grounded.mean_score is None else f"{grounded.mean_score:.2f}",
        ],
    ]
    summary = Table(
        title="Summary",
        note=(
            f"Denominators: {n} cases; {len(done)} scripts; {total['scenes']} scenes; "
            f"{total['citations']} citation entries; {total['retrieved']} passages retrieved "
            f"across those runs. " + FAITHFULNESS_SCOPE
        ),
        columns=["metric", "value"],
        rows=rows,
    )

    def grounded_of(c: dict[str, Any]) -> str:
        found = [s for s in c["best_scores"] if s["criterion"] == "grounded"]
        if not found:
            return "not judged"
        return f"{found[0]['score']} ({'passed' if found[0]['passed'] else 'failed'})"

    per_case = Table(
        title="Per case",
        columns=["case", "scenes cited", "retrieved cited", "valid citations", "grounded"],
        rows=[
            [
                c["id"],
                f"{c['citations']['scenes_cited']}/{c['citations']['scenes']}",
                f"{c['citations']['retrieved_cited']}/{c['citations']['retrieved']}",
                f"{c['citations']['citations_valid']}/{c['citations']['citations']}",
                grounded_of(c),
            ]
            for c in done
        ],
    )
    return EvalReport(
        eval="faithfulness",
        title=f"Faithfulness eval: {runs.model_label}",
        subject=runs.model_label,
        stamp=stamp,
        tables=[summary, per_case],
        summary={
            "cases": n,
            "offered": len(done),
            "citations": total,
            "grounded": grounded.__dict__,
            "scripts_citing": citing,
        },
        cases=[
            {
                k: c.get(k)
                for k in (
                    "id",
                    "run_id",
                    "outcome",
                    "failed_stage",
                    "citations",
                    "retrieved",
                    "script",
                    "best_scores",
                )
            }
            for c in cases
        ],
        notes=[FAITHFULNESS_SCOPE],
    )
