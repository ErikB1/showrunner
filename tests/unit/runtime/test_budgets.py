"""Budget scopes: ceilings, nesting, time on a fake clock, dollars from a ledger, snapshots."""

from __future__ import annotations

from decimal import Decimal

import pytest

from kit.llm.adapters.base import UsageRecord
from kit.llm.ledger import Ledger
from kit.llm.pricing import PriceTable, parse_price_data
from kit.llm.types import Usage
from kit.runtime import (
    Budget,
    BudgetKind,
    BudgetScope,
    BudgetSnapshot,
    ledger_meter,
)
from kit.testing.clock import ManualClock

D = Decimal


def test_unlimited_budget_never_trips() -> None:
    scope = BudgetScope(name="run")
    scope.charge(turns=1000, tokens=10**9)
    assert scope.check() is None
    assert Budget().unlimited


def test_turn_ceiling_trips_when_reached() -> None:
    scope = BudgetScope(Budget(max_turns=2), name="agent")
    assert scope.check() is None
    scope.charge(turns=1)
    assert scope.check() is None
    scope.charge(turns=1)
    trip = scope.check()
    assert trip is not None
    assert trip.kind is BudgetKind.TURNS
    assert (trip.limit, trip.used, trip.over_by) == (D(2), D(2), D(0))
    assert trip.scope == "agent"


def test_token_overshoot_is_reported() -> None:
    scope = BudgetScope(Budget(max_tokens=100), name="agent")
    scope.charge(tokens=130)
    trip = scope.check()
    assert trip is not None
    assert trip.kind is BudgetKind.TOKENS
    assert trip.over_by == D(30)
    assert "over by 30" in str(trip)


def test_child_cannot_exceed_what_is_left_of_the_parent() -> None:
    run = BudgetScope(Budget(max_tokens=1000), name="run")
    stage_a = run.child(Budget(max_tokens=800), name="stage:a")
    stage_a.charge(tokens=700)  # also charged to the run
    assert run.used().tokens == 700
    stage_b = run.child(Budget(max_tokens=800), name="stage:b")
    assert stage_b.check() is None
    stage_b.charge(tokens=300)  # b is within its own 800, but the run is now at 1000
    trip = stage_b.check()
    assert trip is not None
    assert trip.scope == "run"
    assert stage_a.check() is not None  # the run's ceiling applies to every child


def test_time_counts_only_running_segments() -> None:
    clock = ManualClock(start=100.0, autojump=False)
    scope = BudgetScope(Budget(max_seconds=10), name="agent", clock=clock)
    scope.start()
    clock._now = 104.0
    scope.stop()
    clock._now = 500.0  # paused (e.g. waiting for a human): not counted
    assert scope.used().seconds == pytest.approx(4.0)
    scope.start()
    clock._now = 507.0
    assert scope.remaining_seconds() == pytest.approx(-1.0)
    trip = scope.check()
    assert trip is not None
    assert trip.kind is BudgetKind.TIME
    assert trip.used == D("11.0")


def test_remaining_seconds_is_the_tightest_in_the_chain() -> None:
    clock = ManualClock(autojump=False)
    run = BudgetScope(Budget(max_seconds=30), name="run", clock=clock)
    run.start()
    clock._now = 25.0
    child = run.child(Budget(max_seconds=60), name="child")
    child.start()
    assert child.remaining_seconds() == pytest.approx(5.0)
    assert BudgetScope(name="free").remaining_seconds() is None


def test_snapshot_restore_round_trips_through_json() -> None:
    clock = ManualClock(autojump=False)
    scope = BudgetScope(Budget(max_turns=5, max_seconds=60), name="agent", clock=clock)
    scope.start()
    scope.charge(turns=2, tokens=50)
    clock._now = 3.0
    snap = scope.snapshot()
    assert scope.running  # snapshot keeps the segment running
    data = snap.model_dump(mode="json")
    restored = BudgetScope.restore(
        Budget(max_turns=5, max_seconds=60), data, name="agent", clock=clock
    )
    used = restored.used()
    assert (used.turns, used.tokens, used.seconds) == (2, 50, 3.0)
    # Time between the snapshot and the restore (process dead / paused) is not counted.
    clock._now = 1000.0
    assert restored.used().seconds == 3.0
    assert BudgetSnapshot.model_validate(data) == snap


def _record(run_id: str, stage: str | None, tokens: int) -> UsageRecord:
    md = {"run_id": run_id} | ({"stage": stage} if stage else {})
    return UsageRecord(
        provider="scripted",
        model="scripted-model",
        provider_model="scripted-model",
        usage=Usage(input_tokens=tokens),
        request_id=None,
        latency_ms=1.0,
        metadata=md,
        purpose="primary",
        streamed=False,
    )


PRICES = {
    "schema_version": 1,
    "models": [
        {
            "provider": "scripted",
            "model": "scripted-model",
            "prices": [
                {
                    "effective_from": "2020-01-01",
                    "source": "https://example.com/p",
                    "checked": "2026-11-25",
                    "tokens": {"input": "1", "output": "1"},
                }
            ],
        }
    ],
}


def test_dollars_are_read_from_the_ledger_since_the_scope_started() -> None:
    ledger = Ledger(table=PriceTable.from_files([parse_price_data(PRICES)]))
    ledger.record(_record("r1", "s", 1_000_000))  # $1 spent before the scope existed
    scope = BudgetScope(
        Budget(max_dollars=D("2")), name="stage", dollars=ledger_meter(ledger, run_id="r1")
    )
    assert scope.used().dollars == 0
    ledger.record(_record("r1", "s", 1_500_000))
    assert scope.used().dollars == D("1.5")
    assert scope.check() is None
    ledger.record(_record("r1", None, 600_000))
    trip = scope.check()
    assert trip is not None
    assert trip.kind is BudgetKind.DOLLARS
    assert trip.over_by == D("0.1")
    # The baseline survives a snapshot: dollars stay "since the scope started".
    again = BudgetScope.restore(
        Budget(max_dollars=D("2")),
        scope.snapshot().model_dump(mode="json"),
        name="stage",
        dollars=ledger_meter(ledger, run_id="r1"),
    )
    assert again.used().dollars == D("2.1")


def test_dollar_ceiling_without_meter_is_a_config_error() -> None:
    with pytest.raises(ValueError, match="no way to know dollars"):
        BudgetScope(Budget(max_dollars=D(1)), name="x")


def test_check_can_be_restricted_to_kinds() -> None:
    scope = BudgetScope(Budget(max_turns=1, max_tokens=10), name="x")
    scope.charge(turns=1, tokens=20)
    trip = scope.check(frozenset({BudgetKind.TOKENS}))
    assert trip is not None
    assert trip.kind is BudgetKind.TOKENS
    with pytest.raises(ValueError, match="non-negative"):
        scope.charge(turns=-1)


def test_deadline_trip_reports_the_tightest_ceiling_even_a_hair_early() -> None:
    clock = ManualClock(autojump=False)
    run = BudgetScope(Budget(max_seconds=30), name="run", clock=clock)
    child = run.child(Budget(max_seconds=10), name="child")
    run.start()
    child.start()
    clock._now = 9.9999
    trip = child.deadline_trip()
    assert trip.scope == "child"
    assert trip.kind is BudgetKind.TIME
    assert trip.used == trip.limit == D(10)
    with pytest.raises(ValueError, match="no time ceiling"):
        BudgetScope(name="free").deadline_trip()


def test_a_covering_ancestor_is_synced_before_a_descendant_checks() -> None:
    """A root that meters its tree from the ledger stops a descendant while it runs."""
    from kit.runtime import UsageReading

    spent = [UsageReading()]
    root = BudgetScope(
        Budget(max_tokens=500),
        name="root",
        source=lambda: spent[0],
        source_covers_descendants=True,
    )
    child = root.child(Budget(), name="child")
    child.charge(tokens=600)  # stops at the covering root: its ledger sees the spend
    spent[0] = UsageReading(tokens=600)
    trip = child.check()
    assert trip is not None
    assert trip.scope == "root"
    assert trip.used == D(600)
    assert child.remaining_tokens() == -100
