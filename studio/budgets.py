"""Budgets of a pipeline run: the run's ceiling and each stage's, in one place.

Every stage step opens a :class:`~kit.runtime.BudgetScope` for its stage under one for the
run (:meth:`RunBudgets.scope`) and runs its agents inside it
(``RunContext(budget_parent=scope)``); the keyframes stage checks the run scope before
every image. Both scopes read the run's **ledger** (:func:`kit.runtime.ledger_run_meter`:
every priced LLM call and media job labelled with the run id, and the stage), so they are
exact across processes, resumes and parallel workers, with no budget state of their own
in the checkpoint.

=============  ===============================================================================
ceiling        how it is measured
=============  ===============================================================================
dollars        the ledger's spend of the run (``run`` scope) / of the stage in the run
tokens         the ledger's tokens (input incl. cache, output) of the run / the stage
turns          model calls of the stage: the ledger's LLM calls of the stage when the step
               starts plus the step's own calls (a structured-output repair is one more ledger
               call, not a turn)
wall-clock     running time of one step of the stage in this process (a step is one node
               execution: one interview question, one writer/critic loop, one shot writer;
               human waits and time between processes are not counted)
=============  ===============================================================================

A ceiling trips when usage **reaches** it, checked before each model call (and each image);
one call can overshoot by its own cost (the kit's semantics, ``kit/runtime/budgets.py``).
When a stage's agent stops on the run's or the stage's ceiling, the stage raises
:class:`BudgetStopped` (typed: which stage, which ceiling) before spending anything else.
The step writes nothing, so the run keeps its last checkpoint and continues where it
stopped when resumed with a higher ceiling (``showrunner resume <run> --max-dollars N``);
calls finished before the stop are not repeated (each node's earlier work is
checkpointed; within the stopped step, the call that tripped is the last one paid).

The run's dollar ceiling is the state's ``max_dollars`` (recorded when the run starts)
unless the process overrides it (:attr:`RunBudgets.max_dollars`, set from
``--max-dollars`` on resume; the pipeline writes the effective ceiling into the state
before the keyframes stage starts, which reads it from there). The research stage makes
no model call in its fixed mode (local retrieval); its ceiling bounds the research agent
(agent mode: up to 8 calls per attempt, 16 over the run, so a re-run after a crash is
bounded too). The research stage never raises :class:`BudgetStopped`: when its ceiling
is reached it skips the agent and returns the fixed searches' result, which costs
nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from kit.llm.ledger import Ledger
from kit.runtime import (
    Budget,
    BudgetScope,
    BudgetSnapshot,
    BudgetTrip,
    BudgetUsage,
    StopInfo,
    UsageReading,
    ledger_run_meter,
)

__all__ = [
    "RUN_SCOPE",
    "STAGE_BUDGETS",
    "BudgetStopped",
    "RunBudgets",
    "stage_scope_name",
]

RUN_SCOPE = "run"

STAGE_BUDGETS: Mapping[str, Budget] = {
    "interview": Budget(
        max_dollars=Decimal("0.25"), max_tokens=300_000, max_turns=60, max_seconds=600
    ),
    "research": Budget(
        max_dollars=Decimal("0.10"), max_tokens=60_000, max_turns=16, max_seconds=300
    ),
    "plot": Budget(max_dollars=Decimal("0.10"), max_tokens=60_000, max_turns=6, max_seconds=600),
    "script": Budget(
        max_dollars=Decimal("0.50"), max_tokens=400_000, max_turns=40, max_seconds=1200
    ),
    "storyboard": Budget(
        max_dollars=Decimal("0.50"), max_tokens=600_000, max_turns=80, max_seconds=1200
    ),
    "keyframes": Budget(max_dollars=Decimal("1.50"), max_tokens=100_000, max_turns=60),
    "audio": Budget(max_dollars=Decimal("0.25")),
    "clips": Budget(max_dollars=Decimal("1.00")),
    "assemble": Budget(max_dollars=Decimal("0.05")),
}
"""Default per-stage ceilings (dollars at hosted cheap-tier prices; a local model costs
$0). Turns are model calls of the stage over the whole run; wall-clock is per step. The
media tail makes no model calls; its dollars are for
hosted fallbacks: TTS and music (``audio``), image-to-video at about $0.005-0.025 a second
for a short of up to 60 s (``clips``), and the local ffmpeg render (``assemble``, $0)."""


def stage_scope_name(stage: str) -> str:
    return f"stage:{stage}"


class BudgetStopped(RuntimeError):
    """A stage stopped because the run's or the stage's ceiling was reached. The run is
    saved at its last checkpoint; resume it with a higher ceiling."""

    def __init__(self, stage: str, trip: BudgetTrip, *, started: bool = False) -> None:
        super().__init__(f"the {stage} stage stopped: {trip}")
        self.stage = stage
        self.trip = trip
        self.started = started
        """True: stopped inside a step that had begun spending; False: stopped before the
        step's first call (the ceiling was reached earlier, possibly by the stage before:
        a writer/critic loop keeps its best draft when a ceiling stops it)."""


def _from_zero(turns: int = 0) -> BudgetSnapshot:
    """A scope whose usage starts at the ledger's absolute totals (the whole run so far)."""
    return BudgetSnapshot(usage=BudgetUsage(turns=turns), source_mark=UsageReading())


@dataclass
class RunBudgets:
    """The ceilings of one pipeline (see the module docstring)."""

    ledger: Ledger
    stages: Mapping[str, Budget] = field(default_factory=lambda: dict(STAGE_BUDGETS))
    max_dollars: Decimal | None = None
    """The run's dollar ceiling for this process (None: the state's ``max_dollars``)."""
    max_tokens: int | None = None
    """The run's token ceiling (None: none)."""

    def ceiling(self, state: Mapping[str, Any]) -> Decimal | None:
        """The run's effective dollar ceiling."""
        if self.max_dollars is not None:
            return self.max_dollars
        raw = state.get("max_dollars")
        return Decimal(str(raw)) if raw else None

    def run_scope(self, state: Mapping[str, Any]) -> BudgetScope:
        run_id = str(state.get("run_id") or "")
        return BudgetScope(
            Budget(max_dollars=self.ceiling(state), max_tokens=self.max_tokens),
            name=RUN_SCOPE,
            source=ledger_run_meter(self.ledger, run_id=run_id),
            source_covers_descendants=True,
            snapshot=_from_zero(),
        )

    def scope(self, state: Mapping[str, Any], stage: str, *, check: bool = True) -> BudgetScope:
        """A step's scope: the stage's ceilings under the run's, both read from the ledger.
        Raises :class:`BudgetStopped` when a ceiling is already reached (nothing spent),
        unless ``check=False`` (a caller that handles trips itself)."""
        run_id = str(state.get("run_id") or "")
        totals = self.ledger.totals(run_id=run_id, stage=stage)
        scope = BudgetScope(
            self.stages.get(stage),
            name=stage_scope_name(stage),
            parent=self.run_scope(state),
            source=ledger_run_meter(self.ledger, run_id=run_id, stage=stage),
            source_covers_descendants=True,
            snapshot=_from_zero(turns=totals.calls - totals.media_calls),
        )
        trip = scope.check() if check else None
        if trip is not None:
            raise BudgetStopped(stage, trip)
        scope.start()
        return scope

    def check_stop(self, stop: StopInfo | None, scope: BudgetScope | None, stage: str) -> None:
        """Raise :class:`BudgetStopped` when an agent run stopped on this step's (or the
        run's) ceiling, or stopped otherwise (e.g. an answer cut at an output budget the
        loop clamped to the tokens left) with one of those ceilings now reached; an
        agent's own per-call ceiling is the stage's business."""
        if stop is None or scope is None:
            return
        trip = stop.budget_trip
        if trip is not None and trip.scope in {s.name for s in scope.chain()}:
            raise BudgetStopped(stage, trip, started=True)
        if stop.reason != "completed":
            trip = scope.check()
            if trip is not None:
                raise BudgetStopped(stage, trip, started=True)
