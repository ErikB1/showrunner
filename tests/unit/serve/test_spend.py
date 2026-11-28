"""The global spend cap (``serve/spend.py``) offline: spend read from ledger files, the
day and total caps, the grant a run gets, parallel reservations, a restart (a new guard
on the same files), the live-action limit and calls of unknown cost."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from kit.llm.ledger import JsonlSink, Ledger
from kit.llm.pricing import default_price_table
from serve.spend import SpendCapError, SpendCaps, SpendGuard

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
CAPS = SpendCaps(day_dollars=Decimal("1.00"), total_dollars=Decimal("3.00"), max_live_runs=4)


def spend(ledger_dir: Path, run_id: str, dollars: str, at: datetime = NOW) -> None:
    """Append one priced media call of ``dollars`` to the run's ledger file."""
    path = ledger_dir / f"{run_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    sink = JsonlSink(path)
    if path.exists() and not sink.is_empty():
        ledger = Ledger.restore(sink, table=default_price_table())
    else:
        ledger = Ledger(table=default_price_table(), sinks=[sink])
    n = len(ledger)
    ledger.record_media(
        provider="test",
        model="m",
        kind="image",
        job_key=f"{run_id}-{n}",
        cost=Decimal(dollars),
        labels={"run_id": run_id, "stage": "keyframes"},
        at=at,
    )
    ledger.close()


def guard(tmp_path: Path, caps: SpendCaps = CAPS, now: datetime = NOW) -> SpendGuard:
    return SpendGuard(tmp_path / "ledger", caps, now=lambda: now)


def test_spend_is_read_from_every_ledger_by_utc_day(tmp_path: Path) -> None:
    spend(tmp_path / "ledger", "run-a", "0.25")
    spend(tmp_path / "ledger", "run-a", "0.50", at=NOW - timedelta(days=1))
    spend(tmp_path / "ledger", "run-b", "0.10")
    got = guard(tmp_path).spent()
    assert got.total == Decimal("0.85")
    assert got.today == Decimal("0.35")
    assert got.by_run == {"run-a": Decimal("0.75"), "run-b": Decimal("0.10")}
    assert guard(tmp_path, now=NOW + timedelta(days=1)).spent().today == 0


async def test_a_grant_is_the_room_left_capped_by_the_runs_own_ceiling(tmp_path: Path) -> None:
    spend(tmp_path / "ledger", "run-a", "0.70")
    g = guard(tmp_path)
    # run-a spent 0.70; the day has 0.30 left: its ceiling becomes 0.70 + 0.30
    assert await g.reserve("run-a", Decimal("2.00")) == Decimal("1.00")
    g.release("run-a")
    # its own ceiling binds when it is lower than the room
    assert await g.reserve("run-a", Decimal("0.80")) == Decimal("0.80")
    g.release("run-a")
    assert await g.reserve("run-new", None) == Decimal("0.30")


async def test_the_cap_refuses_at_the_ceiling_and_a_restart_does_not_reset_it(
    tmp_path: Path,
) -> None:
    spend(tmp_path / "ledger", "run-a", "1.00")
    with pytest.raises(SpendCapError) as err:
        await guard(tmp_path).reserve("run-b", Decimal("2.00"))
    assert err.value.code == "spend_cap"
    assert "$1.00 of $1.00" in str(err.value)
    # "restart": a new guard reads the same ledgers; the next day has room again ...
    tomorrow = guard(tmp_path, now=NOW + timedelta(days=1))
    assert await tomorrow.reserve("run-b", Decimal("2.00")) == Decimal("1.00")
    # ... until the total cap: 3.00 spent over three days
    spend(tmp_path / "ledger", "run-c", "1.00", at=NOW + timedelta(days=1))
    spend(tmp_path / "ledger", "run-d", "1.00", at=NOW + timedelta(days=2))
    later = guard(tmp_path, now=NOW + timedelta(days=3))
    with pytest.raises(SpendCapError, match=r"in total \$3\.00 of \$3\.00"):
        await later.reserve("run-e", None)


async def test_parallel_reservations_never_grant_more_than_the_room(tmp_path: Path) -> None:
    caps = SpendCaps(day_dollars=Decimal("1.00"), total_dollars=Decimal("9"), max_live_runs=8)
    g = guard(tmp_path, caps)
    results = await asyncio.gather(
        *(g.reserve(f"run-{i}", Decimal("0.30")) for i in range(8)), return_exceptions=True
    )
    grants = [r for r in results if isinstance(r, Decimal)]
    refused = [r for r in results if isinstance(r, SpendCapError)]
    assert sum(grants) <= Decimal("1.00")
    assert grants == [Decimal("0.30")] * 3 + [Decimal("0.10")]
    assert len(refused) == 4
    assert all(r.code == "spend_cap" for r in refused)
    # a run's spend counts against its own grant, not twice
    spend(tmp_path / "ledger", "run-0", "0.30")
    with pytest.raises(SpendCapError):
        await g.reserve("run-9", None)
    g.release("run-1")
    assert await g.reserve("run-9", None) == Decimal("0.30")


async def test_the_live_action_limit(tmp_path: Path) -> None:
    caps = SpendCaps(day_dollars=Decimal("5"), total_dollars=Decimal("5"), max_live_runs=1)
    g = guard(tmp_path, caps)
    await g.reserve("run-a", Decimal("1"))
    with pytest.raises(SpendCapError) as err:
        await g.reserve("run-b", Decimal("1"))
    assert err.value.code == "too_many_runs"
    with pytest.raises(SpendCapError):
        await g.reserve("run-a", Decimal("1"))  # the same run twice
    g.release("run-a")
    assert await g.reserve("run-b", Decimal("1")) == Decimal("1")
    assert g.status()["live_actions"] == 1


async def test_a_call_of_unknown_cost_or_an_unreadable_ledger_stops_live_actions(
    tmp_path: Path,
) -> None:
    spend(tmp_path / "ledger", "run-a", "0.10")
    path = tmp_path / "ledger" / "run-a.jsonl"
    entry = json.loads(path.read_text().splitlines()[0])
    entry.update(seq=1, cost=None, cost_error="unpriced model")
    path.write_text(path.read_text() + json.dumps(entry) + "\n")
    with pytest.raises(SpendCapError, match="unknown cost"):
        await guard(tmp_path).reserve("run-b", None)
    path.write_text("not json\n{}\n")
    with pytest.raises(SpendCapError, match="unknown cost"):
        await guard(tmp_path).reserve("run-b", None)


def test_caps_are_checked() -> None:
    with pytest.raises(ValueError, match="caps must be"):
        SpendCaps(day_dollars=Decimal(-1), total_dollars=Decimal(1))
    with pytest.raises(ValueError, match="max_live_runs"):
        SpendCaps(day_dollars=Decimal(1), total_dollars=Decimal(1), max_live_runs=0)
