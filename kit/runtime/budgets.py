"""Budgets: ceilings on turns, tokens, dollars and wall-clock time, in nested scopes.

A :class:`Budget` is a set of ceilings (any subset). A :class:`BudgetScope` measures
usage against one budget and may have a parent scope: a pipeline run holds a run scope,
each stage a child scope, each agent invocation a child of that. :meth:`BudgetScope.check`
looks at the scope **and every ancestor**, so a stage can exceed neither its own ceiling
nor what is left of the run's. The result is a typed :class:`BudgetTrip` naming the
scope, the ceiling and by how much it was exceeded; a trip is a normal outcome, never an
exception (the agent loop turns it into a typed stop reason).

What is measured, per scope
---------------------------
``turns``
    Model calls charged with :meth:`BudgetScope.charge`. Turns are an anti-runaway bound
    of *one agent*, so they are **local by default**: a charge counts in the scope it is
    made in and only in ancestors created with ``count_descendant_turns=True`` (explicit
    run / stage scopes, the default for scopes you create; the agent loop creates its own
    scope with ``False``). A sub-agent's turns therefore never use up its parent agent's
    ``max_turns``, but do count toward a run-level turn ceiling.
``tokens`` and ``dollars``
    Charged with :meth:`charge` and propagated to **every** ancestor (a parent agent pays
    for its sub-agents). Where the charges come from:

    * a **usage source** (:data:`UsageMeter`, e.g. :func:`ledger_usage_meter`: the
      ledger's totals for one agent invocation, read, never re-priced): :meth:`sync`
      charges whatever the source gained since the last sync. This counts everything
      the ledger saw for the invocation, including structured-output repair calls and
      the partial usage of failed or restarted streams. A **root** agent's source
      covers its whole tree (``source_covers_descendants``: the ledger label
      ``root_invocation_id``), so its sub-agents' spend counts even when the step that
      ran them crashed before committing; descendants' in-memory charges stop at such a
      scope instead of being counted twice. An inner agent counts its sub-agents
      in memory only (exact unless its own step crashes; the root stays exact);
    * without a source, the caller charges what it knows (the agent loop: accepted
      responses plus the partial usage it saw on streams). Dollars are then unknown,
      so a dollar ceiling needs a source (or a measuring meter, below).

    A scope may instead **measure** dollars itself with a ``dollars=`` meter
    (:func:`ledger_meter`: the ledger's running total for a run or a run+stage, minus
    the value when the scope started). Dollar charges skip such a scope (its meter
    already sees them).
``seconds``
    Wall-clock time **while the scope is running** (:meth:`start` / :meth:`stop`
    segments on the injected :class:`~kit.llm.clock.Clock`). Each scope measures its own
    time; nothing propagates (a parent is running whenever its child is).

Ceilings trip when usage **reaches** them (``used >= limit``): the check runs *before*
spending more (before a model call, before a tool batch), so a turn ceiling of 3 allows
exactly 3 model calls. Token and dollar usage of a call is only known after it, so one
call can overshoot: ``BudgetTrip.over_by`` says by how much (the agent loop clamps
``max_output_tokens`` to the tokens left, which bounds the overshoot to the input).

Checkpoint / resume
-------------------
:meth:`snapshot` returns a JSON-compatible :class:`BudgetSnapshot` (usage so far with the
running segment folded in, the measuring meter's baseline, the usage source's mark);
:meth:`BudgetScope.restore` continues from it.

* **Time** across a resume is the sum of the *committed running segments*: time paused
  at an interrupt or dead between a process kill and the resume is not counted, and
  neither is the time of a step that never reached a checkpoint.
* **Meters must not go backwards.** A meter that reads less than the snapshot recorded
  (a ledger that was not restored after a restart reads 0) would silently hand out a
  whole new budget, so restoring raises :class:`BudgetMeterError` instead of guessing:
  restore the ledger (``Ledger.restore(sink)``) before resuming.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from kit.llm.clock import SYSTEM_CLOCK, Clock
from kit.llm.ledger import Ledger

__all__ = [
    "AGENT_LEDGER_LABELS",
    "INVOCATION_LABEL",
    "ROOT_LABEL",
    "Budget",
    "BudgetKind",
    "BudgetMeterError",
    "BudgetScope",
    "BudgetSnapshot",
    "BudgetTrip",
    "BudgetUsage",
    "DollarMeter",
    "UsageMeter",
    "UsageReading",
    "ledger_meter",
    "ledger_run_meter",
    "ledger_usage_meter",
    "require_invocation_index",
]

DollarMeter = Callable[[], Decimal]
"""Returns the absolute spend of a scope so far (e.g. a ledger's run running total)."""


class BudgetMeterError(RuntimeError):
    """A meter reads less than a checkpoint already recorded (e.g. the ledger was not
    restored after a restart). Raised instead of silently re-granting the budget."""


class BudgetKind(StrEnum):
    TURNS = "turns"
    TOKENS = "tokens"
    DOLLARS = "dollars"
    TIME = "time"


class Budget(BaseModel):
    """Ceilings; ``None`` = unlimited. Immutable and JSON-serialisable."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_turns: int | None = Field(default=None, gt=0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_dollars: Decimal | None = Field(default=None, ge=0)
    max_seconds: float | None = Field(default=None, gt=0)

    @property
    def unlimited(self) -> bool:
        return all(
            v is None for v in (self.max_turns, self.max_tokens, self.max_dollars, self.max_seconds)
        )

    def limit(self, kind: BudgetKind) -> Decimal | None:
        value: Any = {
            BudgetKind.TURNS: self.max_turns,
            BudgetKind.TOKENS: self.max_tokens,
            BudgetKind.DOLLARS: self.max_dollars,
            BudgetKind.TIME: self.max_seconds,
        }[kind]
        return None if value is None else Decimal(str(value))


class BudgetUsage(BaseModel):
    """Usage of one scope (JSON-serialisable; dollars as a decimal string)."""

    model_config = ConfigDict(extra="forbid")

    turns: int = 0
    tokens: int = 0
    dollars: Decimal = Decimal(0)
    seconds: float = 0.0

    def amount(self, kind: BudgetKind) -> Decimal:
        value: Any = {
            BudgetKind.TURNS: self.turns,
            BudgetKind.TOKENS: self.tokens,
            BudgetKind.DOLLARS: self.dollars,
            BudgetKind.TIME: self.seconds,
        }[kind]
        return Decimal(str(value))


class UsageReading(BaseModel):
    """An absolute reading of a usage source (tokens and dollars so far)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tokens: int = 0
    dollars: Decimal = Decimal(0)


UsageMeter = Callable[[], UsageReading]
"""Absolute usage of one source so far (e.g. one agent invocation in the ledger)."""


class BudgetTrip(BaseModel):
    """A ceiling that was reached: which one, in which scope, and by how much."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: BudgetKind
    scope: str
    """Name of the scope whose ceiling tripped (the agent's own, or an ancestor's)."""
    limit: Decimal
    used: Decimal

    @property
    def over_by(self) -> Decimal:
        """How far usage went past the ceiling (0 when it exactly reached it)."""
        return self.used - self.limit

    def __str__(self) -> str:
        return (
            f"{self.kind.value} budget of scope {self.scope!r} reached: "
            f"used {self.used} of {self.limit} (over by {self.over_by})"
        )


class BudgetSnapshot(BaseModel):
    """Persistable state of a scope (see "Checkpoint / resume")."""

    model_config = ConfigDict(extra="forbid")

    usage: BudgetUsage = Field(default_factory=BudgetUsage)
    dollar_baseline: Decimal | None = None
    """Measuring dollar meter: its reading when the scope started."""
    source_mark: UsageReading | None = None
    """Usage source: its reading at the last :meth:`BudgetScope.sync`."""


def ledger_meter(ledger: Ledger, *, run_id: str, stage: str | None = None) -> DollarMeter:
    """A measuring meter: the ledger's running total for ``run_id`` (and ``stage``), O(1)."""

    def meter() -> Decimal:
        return ledger.cost(run_id=run_id, stage=stage)

    return meter


def ledger_run_meter(ledger: Ledger, *, run_id: str, stage: str | None = None) -> UsageMeter:
    """A usage source: the ledger's tokens and dollars for ``run_id`` (and ``stage``), O(1),
    LLM calls and media jobs alike. For pipeline run / stage scopes (with
    ``source_covers_descendants=True``, so the agents inside them are not counted twice)."""

    def meter() -> UsageReading:
        totals = ledger.totals(run_id=run_id, stage=stage)
        return UsageReading(tokens=totals.tokens.total, dollars=totals.cost_total)

    return meter


INVOCATION_LABEL = "invocation_id"
"""The request-metadata label of an agent invocation (see ``RunInfo.metadata``)."""
ROOT_LABEL = "root_invocation_id"
"""The request-metadata label of the outermost agent invocation of a tree."""
AGENT_LEDGER_LABELS: tuple[str, ...] = (INVOCATION_LABEL, ROOT_LABEL)
"""The labels a ledger given to an agent must index (``Ledger(index_labels=...)``)."""


def require_invocation_index(ledger: Ledger) -> None:
    """Raise ``ValueError`` unless ``ledger`` keeps O(1) totals per invocation and per
    root invocation (:data:`AGENT_LEDGER_LABELS`)."""
    missing = [label for label in AGENT_LEDGER_LABELS if label not in ledger.index_labels]
    if missing:
        raise ValueError(
            f"agent budgets read the ledger's running totals by {missing}: build it with "
            f"Ledger(..., index_labels={AGENT_LEDGER_LABELS!r}) "
            "(kit.runtime.AGENT_LEDGER_LABELS; pass the same to Ledger.restore)"
        )


def ledger_usage_meter(ledger: Ledger, *, invocation_id: str, subtree: bool = False) -> UsageMeter:
    """A usage source: the ledger's tokens and dollars for one agent invocation (entries
    labelled ``invocation_id``) or, with ``subtree=True`` for a **root** invocation, for it
    and every sub-agent under it (entries labelled ``root_invocation_id``), from the
    ledger's O(1) per-label running totals. The ledger must index both labels
    (:func:`require_invocation_index`); it never falls back to a scan."""
    require_invocation_index(ledger)
    label = (ROOT_LABEL if subtree else INVOCATION_LABEL, invocation_id)

    def meter() -> UsageReading:
        totals = ledger.totals(label=label)
        return UsageReading(tokens=totals.tokens.total, dollars=totals.cost_total)

    return meter


class BudgetScope:
    """Measures usage against one :class:`Budget`, inside an optional parent scope."""

    def __init__(
        self,
        budget: Budget | None = None,
        *,
        name: str,
        parent: BudgetScope | None = None,
        clock: Clock | None = None,
        dollars: DollarMeter | None = None,
        source: UsageMeter | None = None,
        source_covers_descendants: bool = False,
        count_descendant_turns: bool = True,
        snapshot: BudgetSnapshot | None = None,
    ) -> None:
        self.budget = budget or Budget()
        if dollars is not None and source is not None:
            raise ValueError("a scope measures dollars with a meter or a source, not both")
        self.name = name
        self.parent = parent
        self.clock: Clock = clock or (parent.clock if parent is not None else SYSTEM_CLOCK)
        self.count_descendant_turns = count_descendant_turns
        self.source_covers_descendants = source is not None and source_covers_descendants
        self._meter = dollars
        self._source = source
        snap = snapshot or BudgetSnapshot()
        self._turns = snap.usage.turns
        self._tokens = snap.usage.tokens
        self._seconds = snap.usage.seconds
        self._dollars = snap.usage.dollars
        self._baseline = snap.dollar_baseline
        self._mark = snap.source_mark
        if self._meter is not None:
            now = self._meter()
            if self._baseline is None:
                self._baseline = now - self._dollars
            elif now < self._baseline + self._dollars:
                raise BudgetMeterError(
                    f"budget scope {name!r}: the dollar meter reads {now}, but "
                    f"{self._baseline + self._dollars} was already recorded before the "
                    "checkpoint. The ledger was probably not restored after a restart: "
                    "restore it (Ledger.restore(sink)) before resuming."
                )
        if self._source is not None:
            reading = self._source()
            if self._mark is None:
                self._mark = reading
            elif reading.tokens < self._mark.tokens or reading.dollars < self._mark.dollars:
                raise BudgetMeterError(
                    f"budget scope {name!r}: the usage source reads {reading.tokens} tokens / "
                    f"${reading.dollars}, but {self._mark.tokens} tokens / "
                    f"${self._mark.dollars} were already recorded before the checkpoint. "
                    "The ledger was probably not restored after a restart: restore it "
                    "(Ledger.restore(sink)) before resuming."
                )
        if self.budget.max_dollars is not None and not self.measures_dollars:
            raise ValueError(
                f"budget scope {name!r} has max_dollars but no way to know dollars "
                "(pass dollars=ledger_meter(...) or source=ledger_usage_meter(...))"
            )
        self._since: float | None = None

    @classmethod
    def restore(
        cls,
        budget: Budget | None,
        snapshot: BudgetSnapshot | dict[str, Any] | None,
        *,
        name: str,
        parent: BudgetScope | None = None,
        clock: Clock | None = None,
        dollars: DollarMeter | None = None,
        source: UsageMeter | None = None,
        source_covers_descendants: bool = False,
        count_descendant_turns: bool = True,
    ) -> BudgetScope:
        snap = BudgetSnapshot.model_validate(snapshot) if isinstance(snapshot, dict) else snapshot
        return cls(
            budget,
            name=name,
            parent=parent,
            clock=clock,
            dollars=dollars,
            source=source,
            source_covers_descendants=source_covers_descendants,
            count_descendant_turns=count_descendant_turns,
            snapshot=snap,
        )

    def child(
        self,
        budget: Budget | None = None,
        *,
        name: str,
        dollars: DollarMeter | None = None,
        source: UsageMeter | None = None,
        count_descendant_turns: bool = True,
    ) -> BudgetScope:
        """A nested scope (it cannot exceed this scope's remaining budget)."""
        return BudgetScope(
            budget,
            name=name,
            parent=self,
            clock=self.clock,
            dollars=dollars,
            source=source,
            count_descendant_turns=count_descendant_turns,
        )

    def __repr__(self) -> str:
        return f"BudgetScope({self.name!r}, {self.budget!r}, used={self.used()!r})"

    @property
    def measures_dollars(self) -> bool:
        """Whether dollars are known here: a measuring meter, a source, or a descendant's
        source charging into this scope cannot be known in advance, so only the first
        two count."""
        return self._meter is not None or self._source is not None

    @property
    def has_source(self) -> bool:
        return self._source is not None

    # ------------------------------------------------------------------ time

    @property
    def running(self) -> bool:
        return self._since is not None

    def start(self) -> None:
        """Begin a running segment (idempotent)."""
        if self._since is None:
            self._since = self.clock.now()

    def stop(self) -> None:
        """End the running segment, folding its duration into the usage."""
        if self._since is not None:
            self._seconds += max(0.0, self.clock.now() - self._since)
            self._since = None

    # ------------------------------------------------------------------ usage

    def charge(self, *, turns: int = 0, tokens: int = 0, dollars: Decimal | int = 0) -> None:
        """Count model turns here (and in ancestors that count descendants' turns), and
        tokens / dollars here and in every ancestor (dollars skip measuring scopes). An
        ancestor whose usage source covers its descendants already sees their tokens and
        dollars through the ledger: those stop there (its own sync propagates them on)."""
        dollars = Decimal(dollars)
        if turns < 0 or tokens < 0 or dollars < 0:
            raise ValueError("charges must be non-negative")
        covered = False  # tokens / dollars already seen by a covering ancestor's ledger
        for i, scope in enumerate(self.chain()):
            if i == 0 or scope.count_descendant_turns:
                scope._turns += turns
            if i > 0 and scope.source_covers_descendants:
                covered = True
            if covered:
                continue
            scope._tokens += tokens
            if scope._meter is None:
                scope._dollars += dollars

    def _sync_covering(self) -> None:
        """Bring ancestors that meter their descendants from the ledger up to date, so a
        sub-agent's spend trips the parent's ceiling while the sub-agent runs (charges
        stop at such an ancestor; its ledger already has them)."""
        for scope in self.chain():
            if scope.source_covers_descendants:
                scope.sync()

    def sync(self) -> None:
        """Charge what the usage source gained since the last sync (no-op without one)."""
        if self._source is None or self._mark is None:
            return
        reading = self._source()
        tokens = max(0, reading.tokens - self._mark.tokens)
        dollars = max(Decimal(0), reading.dollars - self._mark.dollars)
        self._mark = reading
        self.charge(tokens=tokens, dollars=dollars)

    def used(self) -> BudgetUsage:
        seconds = self._seconds
        if self._since is not None:
            seconds += max(0.0, self.clock.now() - self._since)
        dollars = self._dollars
        if self._meter is not None and self._baseline is not None:
            dollars = self._meter() - self._baseline
        return BudgetUsage(turns=self._turns, tokens=self._tokens, dollars=dollars, seconds=seconds)

    def chain(self) -> Iterator[BudgetScope]:
        """This scope, then its ancestors up to the root."""
        scope: BudgetScope | None = self
        while scope is not None:
            yield scope
            scope = scope.parent

    def check(self, kinds: frozenset[BudgetKind] | None = None) -> BudgetTrip | None:
        """The first ceiling reached in this scope or an ancestor (None: within budget).

        Order: this scope first, then ancestors; within a scope turns, tokens, dollars,
        time. ``kinds`` restricts which ceilings are checked.
        """
        self._sync_covering()
        for scope in self.chain():
            used = scope.used()
            for kind in BudgetKind:
                if kinds is not None and kind not in kinds:
                    continue
                limit = scope.budget.limit(kind)
                if limit is None:
                    continue
                amount = used.amount(kind)
                if amount >= limit:
                    return BudgetTrip(kind=kind, scope=scope.name, limit=limit, used=amount)
        return None

    def remaining_seconds(self) -> float | None:
        """Time left before the tightest time ceiling in the chain (None: no ceiling)."""
        left: float | None = None
        for scope in self.chain():
            if scope.budget.max_seconds is None:
                continue
            rest = scope.budget.max_seconds - scope.used().seconds
            left = rest if left is None else min(left, rest)
        return left

    def remaining_tokens(self) -> int | None:
        """Tokens left before the tightest token ceiling in the chain (None: no ceiling)."""
        self._sync_covering()
        left: int | None = None
        for scope in self.chain():
            if scope.budget.max_tokens is None:
                continue
            rest = scope.budget.max_tokens - scope.used().tokens
            left = rest if left is None else min(left, rest)
        return left

    def time_trip(self) -> BudgetTrip | None:
        """The time ceiling that is (now) reached, if any."""
        return self.check(frozenset({BudgetKind.TIME}))

    def deadline_trip(self) -> BudgetTrip:
        """The trip to report when a deadline from :meth:`remaining_seconds` expired: the
        reached time ceiling, or (if the clock reads a hair under it) the tightest one."""
        reached = self.time_trip()
        if reached is not None:
            return reached
        tightest: tuple[float, BudgetScope] | None = None
        for scope in self.chain():
            if scope.budget.max_seconds is None:
                continue
            rest = scope.budget.max_seconds - scope.used().seconds
            if tightest is None or rest < tightest[0]:
                tightest = (rest, scope)
        if tightest is None:
            raise ValueError("no time ceiling in this scope chain")
        scope = tightest[1]
        limit = scope.budget.limit(BudgetKind.TIME)
        assert limit is not None
        used = max(limit, scope.used().amount(BudgetKind.TIME))
        return BudgetTrip(kind=BudgetKind.TIME, scope=scope.name, limit=limit, used=used)

    def snapshot(self) -> BudgetSnapshot:
        """Persistable state; a running segment is included up to now (and keeps running)."""
        if self._since is not None:
            now = self.clock.now()
            self._seconds += max(0.0, now - self._since)
            self._since = now
        return BudgetSnapshot(
            usage=self.used(), dollar_baseline=self._baseline, source_mark=self._mark
        )
