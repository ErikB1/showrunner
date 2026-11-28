"""What the media-tail stages (audio, clips, assemble) share: one :class:`MediaCall` per
stage run holds the stage's budget scope, labels and event emitter and runs each media
request through the job table.

Budget: in the pipeline (``budgets`` given) the scope is the stage's ceilings under the
run's (:meth:`studio.budgets.RunBudgets.scope`), checked when the stage starts (a reached
ceiling raises :class:`~studio.budgets.BudgetStopped` before anything runs) and by the job
runner before every provider call. Outside the pipeline (a further pass) only the run's
dollar ceiling (``max_dollars``) applies. Either way a reached ceiling raises
``BudgetStopped`` (resumable: completed jobs come back from the job table at $0).

Labels on every ledger entry: ``run_id``, ``stage``, ``media_pass`` (1 in the pipeline,
then 2, 3, ... for further passes), ``role`` and the caller's (``scene``, ``shot``).
Events go under invocation ``<stage>:<run>:p<pass>``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, TypedDict

from kit.runtime import (
    Budget,
    BudgetScope,
    BudgetSnapshot,
    EventEmitter,
    EventSink,
    ledger_meter,
)
from studio.budgets import BudgetStopped, RunBudgets
from studio.media.jobs import JobResult, JobRunner, MediaBudgetExceeded
from studio.media.types import MediaProvider, MediaRequest

__all__ = ["MediaCall", "MediaState", "Progress", "money"]

Progress = Callable[[str], None]


class MediaState(TypedDict, total=False):
    """The pipeline channels the media-tail nodes read and write (JSON values)."""

    run_id: str
    max_dollars: str
    files: str
    interview_result: dict[str, Any] | None
    script_result: dict[str, Any] | None
    storyboard_result: dict[str, Any] | None
    keyframes_result: dict[str, Any] | None
    audio_result: dict[str, Any] | None
    clips_result: dict[str, Any] | None
    assemble_result: dict[str, Any] | None


def money(value: Decimal) -> str:
    """Dollars as a plain decimal string ("0", "0.0125")."""
    return format(value.normalize(), "f") if value else "0"


@dataclass
class MediaCall:
    """One run of one media stage (see the module docstring)."""

    stage: str
    run_id: str
    pass_number: int
    runner: JobRunner
    budgets: RunBudgets | None = None
    state: dict[str, Any] = field(default_factory=dict)
    """The pipeline state (``run_id``, ``max_dollars``) the budget scope is read from."""
    max_dollars: str | None = None
    """Outside the pipeline: the run's dollar ceiling (decimal string; None: none)."""
    event_sinks: Sequence[EventSink] = ()
    progress: Progress | None = None
    generated: int = 0
    cache_hits: int = 0
    charged: Decimal = Decimal(0)

    def __post_init__(self) -> None:
        inv = f"{self.stage}:{self.run_id}:p{self.pass_number}"
        self.span = inv
        self.events = EventEmitter(
            envelope={
                "run_id": self.run_id,
                "invocation_id": inv,
                "root_invocation_id": inv,
                "agent": self.stage,
                "stage": self.stage,
            },
            seq=0,
            sinks=tuple(self.event_sinks),
        )
        self.scope = self._scope()

    def _scope(self) -> BudgetScope | None:
        if self.budgets is not None:
            state = {"max_dollars": "", **self.state, "run_id": self.run_id}
            return self.budgets.scope(state, self.stage)  # raises BudgetStopped
        if not self.max_dollars:
            return None
        scope = BudgetScope(
            Budget(max_dollars=Decimal(self.max_dollars)),
            name="run",
            dollars=ledger_meter(self.runner.ledger, run_id=self.run_id),
            snapshot=BudgetSnapshot(dollar_baseline=Decimal(0)),  # the run's whole spend
        )
        trip = scope.check()
        if trip is not None:
            raise BudgetStopped(self.stage, trip)
        return scope

    def say(self, line: str) -> None:
        if self.progress is not None:
            self.progress(line)

    def labels(self, role: str, **extra: str) -> dict[str, str]:
        return {
            "run_id": self.run_id,
            "stage": self.stage,
            "media_pass": str(self.pass_number),
            "role": role,
            **extra,
        }

    async def job(
        self, request: MediaRequest, provider: MediaProvider, role: str, **labels: str
    ) -> JobResult:
        """``request`` through the job table (a reached ceiling: ``BudgetStopped``)."""
        try:
            result = await self.runner.run(
                request,
                provider,
                labels=self.labels(role, **labels),
                budget=self.scope,
                events=self.events,
                parent_span_id=self.span,
            )
        except MediaBudgetExceeded as exc:
            raise BudgetStopped(self.stage, exc.trip, started=True) from exc
        if result.cache_hit:
            self.cache_hits += 1
        else:
            self.generated += 1
            self.charged += result.charged
        return result
