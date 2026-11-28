"""The trajectory assertions on hand-built event logs and ledgers (holding and violated)."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from evals.trajectory import (
    check_run,
    no_media_before_approval,
    scored_before_accepted,
    within_budget,
)
from kit.llm.ledger import Ledger
from kit.llm.pricing import PriceTable
from kit.runtime import (
    ApprovalDecided,
    ArtifactAccepted,
    Event,
    EventEmitter,
    MediaJobStarted,
    MemoryEventSink,
    ScoreRecorded,
)

A, B = "a" * 64, "b" * 64


def log(*items: tuple[type[Any], dict[str, Any]]) -> list[Event]:
    sink = MemoryEventSink()
    emitter = EventEmitter(
        envelope={
            "run_id": "r",
            "invocation_id": "i",
            "root_invocation_id": "i",
            "agent": "keyframes",
            "stage": "keyframes",
        },
        seq=0,
        sinks=[sink],
        now=lambda: datetime(2026, 11, 27, tzinfo=UTC),
    )
    for cls, fields in items:
        emitter.emit(cls, span_id="s", parent_span_id=None, **fields)
    return sink.events


def approved() -> tuple[type[Any], dict[str, Any]]:
    return ApprovalDecided, {
        "turn": 0,
        "decisions": [{"gate": "storyboard_approval", "decision": "approve", "version": 1}],
    }


def started(key: str = A) -> tuple[type[Any], dict[str, Any]]:
    return MediaJobStarted, {
        "job_key": key,
        "kind": "image",
        "provider": "fake",
        "model": "fake-image",
        "attempt": 1,
        "reason": "new",
    }


def scored(artifact: str) -> tuple[type[Any], dict[str, Any]]:
    return ScoreRecorded, {
        "artifact": artifact,
        "namespace": "scores",
        "scores": {"alignment": 0.5},
        "models": {"alignment": "m"},
    }


def accepted(artifact: str) -> tuple[type[Any], dict[str, Any]]:
    return ArtifactAccepted, {
        "artifact": artifact,
        "subject": "sc01-sh01",
        "passed": True,
        "attempt": 1,
    }


def test_holding_logs_have_no_problems() -> None:
    events = log(approved(), started(), scored(A), accepted(A))
    assert scored_before_accepted(events) == []
    assert no_media_before_approval(events) == []


def test_an_acceptance_without_an_earlier_score_is_reported() -> None:
    events = log(approved(), started(), accepted(A), scored(A), scored(B), accepted(B))
    (problem,) = scored_before_accepted(events)
    assert A[:16] in problem


def test_media_before_the_approval_is_reported() -> None:
    events = log(started(A), approved(), started(B))
    (problem,) = no_media_before_approval(events)
    assert A[:16] in problem
    assert no_media_before_approval(log(started(A))) != []  # never approved
    other = (ApprovalDecided, {"turn": 0, "decisions": [{"gate": "x", "decision": "approve"}]})
    assert no_media_before_approval(log(other, started(A))) != []


def ledger(*costs: str) -> Ledger:
    led = Ledger(table=PriceTable())
    for i, cost in enumerate(costs):
        led.record_media(
            provider="fake",
            model="fake-image",
            kind="image",
            job_key=f"{i:064x}",
            cost=Decimal(cost),
            cache_hit=Decimal(cost) == 0,
            labels={"run_id": "r", "stage": "keyframes"},
        )
    return led


def test_a_call_after_the_ceiling_was_reached_is_reported() -> None:
    # the last call may take the total past the ceiling; one more paid call may not
    assert within_budget(ledger("0.4", "0.4", "0.4").entries, Decimal("1.0")) == []
    (problem,) = within_budget(ledger("0.5", "0.5", "0.1").entries, Decimal("1.0"))
    assert "after the run had spent $1.0" in problem
    assert within_budget(ledger("0.5", "0.5", "0").entries, Decimal("1.0")) == []  # a hit
    assert within_budget(ledger("5").entries, None) == []


def test_a_call_after_its_stage_ceiling_was_reached_is_reported() -> None:
    led = Ledger(table=PriceTable())
    for i, (stage, cost) in enumerate([("script", "0.3"), ("script", "0.3"), ("plot", "0.3")]):
        led.record_media(
            provider="fake",
            model="fake-image",
            kind="image",
            job_key=f"{i:064x}",
            cost=Decimal(cost),
            cache_hit=False,
            labels={"run_id": "r", "stage": stage},
        )
    ceilings = {"script": Decimal("0.3"), "plot": Decimal("0.3"), "interview": None}
    (problem,) = within_budget(led.entries, None, ceilings)
    assert "after the script stage had spent $0.3 of its $0.3 ceiling" in problem
    assert within_budget(led.entries, None, {"script": Decimal("0.6")}) == []


def test_check_run_runs_all_three() -> None:
    events = log(approved(), started(), scored(A), accepted(A))
    assert check_run(events, ledger("0.1").entries, Decimal(1)) == {
        "scored_before_accepted": [],
        "no_media_before_approval": [],
        "within_budget": [],
    }
