"""A global spend cap over every run a server starts, on top of each run's own ceiling.

A public server must not spend more than its operator allows, whatever visitors or a leaked
operator token do. :class:`SpendGuard` holds two dollar caps (per UTC day and in total)
and a limit on concurrent live actions. It has no counter of its own: what has been
spent is read from the **ledgers** (``<files>/ledger/*.jsonl``, one per run, appended
before a call's result is used; see :mod:`kit.llm.ledger`) every time it is asked, so a
restart resets nothing and a run started by another process with the same files
directory counts too.

How it holds
------------
Before an action runs a run's pipeline (start, answer, review, continue),
:meth:`SpendGuard.reserve` grants it a dollar ceiling, under one lock, so parallel
starts are served one at a time:

    room  = min(total cap − all spend, day cap − today's spend) − what the other running
            actions may still spend (each one's grant minus its spend so far)
    grant = this run's spend so far + min(room, what the run's own ceiling leaves)

and refuses (:class:`SpendCapError`) when there is no room, when as many actions as
allowed are running, or when a ledger holds a call of unknown cost (the cap could not be
trusted). The action runs with the grant as the run's dollar ceiling
(``Pipeline(max_dollars=...)``), which the pipeline's own budgets check **before every
model call and every media job** (:mod:`studio.budgets`): a ceiling trips when reached,
and a call can overshoot by its own cost (the kit's semantics). So all running actions
together stay within the caps up to the cost of the calls in flight when the ceiling is
reached: one per action, or one per parallel worker where a stage fans out (the
storyboard's scene workers). The grant is released
when the action ends (:meth:`SpendGuard.release`); what it spent stays in the ledger.

One server process is assumed: grants live in its memory (spend in the ledgers is seen
by every process).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

from kit.llm.ledger import JsonlSink, LedgerError

__all__ = ["DEFAULT_CAPS", "Spend", "SpendCapError", "SpendCaps", "SpendGuard"]


def _usd(amount: Decimal) -> str:
    cents = amount.quantize(Decimal("0.01"))
    return f"${cents:.2f}" if cents == amount else f"${amount:.4f}"


class SpendCapError(RuntimeError):
    """An action refused by the global cap; ``code`` is ``spend_cap`` or
    ``too_many_runs`` and ``str(err)`` says why (no paths, no secrets)."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


@dataclass(frozen=True)
class SpendCaps:
    day_dollars: Decimal
    total_dollars: Decimal
    max_live_runs: int = 1

    def __post_init__(self) -> None:
        if self.day_dollars < 0 or self.total_dollars < 0 or self.max_live_runs < 1:
            raise ValueError("caps must be >= 0 and max_live_runs >= 1")


DEFAULT_CAPS = SpendCaps(day_dollars=Decimal("1.00"), total_dollars=Decimal("5.00"))
"""A public server's caps unless configured: $1 a day, $5 in total, one live action."""


@dataclass(frozen=True)
class Spend:
    """What the ledgers say has been spent."""

    total: Decimal = Decimal(0)
    today: Decimal = Decimal(0)
    unknown_calls: int = 0
    by_run: dict[str, Decimal] = field(default_factory=dict)


class SpendGuard:
    """See the module docstring. ``now`` is injectable (tests move the day)."""

    def __init__(
        self,
        ledger_dir: Path,
        caps: SpendCaps,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.ledger_dir = ledger_dir
        self.caps = caps
        self.now = now
        self._grants: dict[str, Decimal] = {}
        self._lock = asyncio.Lock()

    def _entries(self) -> Iterator[tuple[str, datetime, Decimal | None]]:
        if not self.ledger_dir.is_dir():
            return
        for path in sorted(self.ledger_dir.glob("*.jsonl")):
            try:
                entries = JsonlSink(path).load()
            except (OSError, LedgerError):
                yield (path.stem, self.now(), None)  # unreadable: unknown, refuse
                continue
            for e in entries:
                yield (e.run_id or path.stem, e.at, e.cost_total)

    def spent(self) -> Spend:
        """All spend in the ledgers now (UTC days)."""
        today: date = self.now().astimezone(UTC).date()
        total = day = Decimal(0)
        unknown = 0
        by_run: dict[str, Decimal] = {}
        for run_id, at, cost in self._entries():
            if cost is None:
                unknown += 1
                continue
            total += cost
            by_run[run_id] = by_run.get(run_id, Decimal(0)) + cost
            if at.astimezone(UTC).date() == today:
                day += cost
        return Spend(total=total, today=day, unknown_calls=unknown, by_run=by_run)

    def status(self) -> dict[str, str | int]:
        """For an operator's health view: spend and room (decimal strings)."""
        spend = self.spent()
        return {
            "day_cap": str(self.caps.day_dollars),
            "total_cap": str(self.caps.total_dollars),
            "spent_today": str(spend.today),
            "spent_total": str(spend.total),
            "unknown_cost_calls": spend.unknown_calls,
            "live_actions": len(self._grants),
            "max_live_runs": self.caps.max_live_runs,
        }

    async def reserve(self, run_id: str, own_ceiling: Decimal | None) -> Decimal:
        """Grant ``run_id``'s next action a dollar ceiling (absolute: the run's whole
        spend), or raise :class:`SpendCapError`. ``own_ceiling``: the run's own (None:
        none)."""
        async with self._lock:
            if run_id in self._grants:
                raise SpendCapError("too_many_runs", f"run {run_id} already has a running action")
            if len(self._grants) >= self.caps.max_live_runs:
                raise SpendCapError(
                    "too_many_runs",
                    f"{len(self._grants)} live action(s) running; this server allows "
                    f"{self.caps.max_live_runs} at a time",
                )
            spend = self.spent()
            if spend.unknown_calls:
                raise SpendCapError(
                    "spend_cap",
                    f"the ledgers hold {spend.unknown_calls} call(s) of unknown cost, so the "
                    "spend cap cannot be checked; no live action until that is resolved",
                )
            outstanding = sum(
                (max(Decimal(0), grant - spend.by_run.get(other, Decimal(0)))
                 for other, grant in self._grants.items()),
                Decimal(0),
            )  # fmt: skip
            room = (
                min(
                    self.caps.total_dollars - spend.total,
                    self.caps.day_dollars - spend.today,
                )
                - outstanding
            )
            if room <= 0:
                raise SpendCapError(
                    "spend_cap",
                    f"the server's spend cap is reached (today {_usd(spend.today)} of "
                    f"{_usd(self.caps.day_dollars)}, in total {_usd(spend.total)} of "
                    f"{_usd(self.caps.total_dollars)}, {_usd(outstanding)} held by running "
                    "actions)",
                )
            own_spent = spend.by_run.get(run_id, Decimal(0))
            allowance = room
            if own_ceiling is not None:
                allowance = min(room, max(Decimal(0), own_ceiling - own_spent))
            grant = own_spent + allowance
            self._grants[run_id] = grant
            return grant

    def release(self, run_id: str) -> None:
        self._grants.pop(run_id, None)

    def granted(self, run_id: str) -> Decimal | None:
        return self._grants.get(run_id)
