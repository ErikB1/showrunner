"""Trajectory assertions over a run's recorded events and ledger (the plan's "assertions on
the event log": scorer called before a frame is accepted, no media spend before approval,
stayed in budget).

Pure functions; each returns the problems it found (an empty list: the assertion holds).
The inputs are what a run records: its event log (``runs/events/<run_id>.jsonl``, read with
:func:`kit.runtime.read_events_jsonl`, in the order written, across every process of the
run) and its ledger entries (``runs/ledger/<run_id>.jsonl``).

* :func:`scored_before_accepted`: every :class:`~kit.runtime.ArtifactAccepted` has a
  :class:`~kit.runtime.ScoreRecorded` for the same artifact earlier in the log (a second
  keyframes pass reuses the first pass's scores, so over the run's whole log its
  acceptances are preceded by the first pass's scores).
* :func:`no_media_before_approval`: no :class:`~kit.runtime.MediaJobStarted` (the event
  right before a provider is called) before the :class:`~kit.runtime.ApprovalDecided` of
  the storyboard approval. That event is emitted by the storyboard's review node with the
  answer the human gave at the pause (:func:`studio.stages.common.emit_gate_decision`;
  a ``revise`` answer is recorded too and does not count), so the check reads the decision
  actually taken. (Run logs written before 2026-11-27's change carry the event from the
  keyframes stage's start node instead, which emitted it unconditionally.)
* :func:`within_budget`: no billed call was made once the run's spend had reached its
  dollar ceiling, nor a call of a stage once that stage's spend had reached the stage's
  ceiling (``stage_ceilings``, e.g. from :data:`studio.budgets.STAGE_BUDGETS`): every
  stage's LLM calls and media jobs count. The ceilings are checked before each call and a
  call's cost is known only after it, so a total may exceed its ceiling by the last call
  (the kit's documented semantics); what must never happen is a call started at or past
  a ceiling. (Calls running in parallel, the storyboard's shot writers, are checked when
  they start and recorded when they finish, so a parallel call can look "late" here.)

:func:`check_run` runs all three and returns ``{assertion: problems}``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal

from kit.llm.ledger import LedgerEntry
from kit.runtime import ApprovalDecided, ArtifactAccepted, Event, MediaJobStarted, ScoreRecorded

__all__ = [
    "STORYBOARD_GATE",
    "check_run",
    "no_media_before_approval",
    "scored_before_accepted",
    "within_budget",
]

STORYBOARD_GATE = "storyboard_approval"


def scored_before_accepted(events: Sequence[Event]) -> list[str]:
    scored: set[str] = set()
    problems = []
    for e in events:
        if isinstance(e, ScoreRecorded):
            scored.add(e.artifact)
        elif isinstance(e, ArtifactAccepted) and e.artifact not in scored:
            problems.append(
                f"{e.subject}: artifact {e.artifact[:16]} accepted with no score recorded before"
            )
    return problems


def _approves(e: Event, gate: str) -> bool:
    return isinstance(e, ApprovalDecided) and any(
        d.get("gate") == gate and d.get("decision") == "approve" for d in e.decisions
    )


def no_media_before_approval(events: Sequence[Event], gate: str = STORYBOARD_GATE) -> list[str]:
    problems = []
    for e in events:
        if _approves(e, gate):
            return problems
        if isinstance(e, MediaJobStarted):
            problems.append(f"media job {e.job_key[:16]} started before the {gate}")
    return problems


def within_budget(
    entries: Sequence[LedgerEntry],
    max_dollars: Decimal | None,
    stage_ceilings: Mapping[str, Decimal | None] | None = None,
) -> list[str]:
    stages = {k: v for k, v in (stage_ceilings or {}).items() if v is not None}
    if max_dollars is None and not stages:
        return []
    spent = Decimal(0)
    by_stage: dict[str, Decimal] = {}
    problems = []
    for e in entries:
        cost = e.cost.total if e.cost is not None else None
        if cost is None:
            problems.append(f"a call of {e.provider}/{e.model} has no known cost")
            continue
        stage = e.stage or ""
        if cost > 0 and max_dollars is not None and spent >= max_dollars:
            problems.append(
                f"a {e.purpose} call of {e.provider}/{e.model} (${cost}, stage {stage or '-'}) "
                f"was made after the run had spent ${spent} of its ${max_dollars} ceiling"
            )
        ceiling = stages.get(stage)
        used = by_stage.get(stage, Decimal(0))
        if cost > 0 and ceiling is not None and used >= ceiling:
            problems.append(
                f"a {e.purpose} call of {e.provider}/{e.model} (${cost}) was made after the "
                f"{stage} stage had spent ${used} of its ${ceiling} ceiling"
            )
        spent += cost
        by_stage[stage] = used + cost
    return problems


def check_run(
    events: Sequence[Event],
    entries: Sequence[LedgerEntry],
    max_dollars: Decimal | None,
    stage_ceilings: Mapping[str, Decimal | None] | None = None,
) -> dict[str, list[str]]:
    return {
        "scored_before_accepted": scored_before_accepted(events),
        "no_media_before_approval": no_media_before_approval(events),
        "within_budget": within_budget(entries, max_dollars, stage_ceilings),
    }
