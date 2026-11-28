"""The approval gates record the human's answer in the run's event log, where the answer
arrives (the review node), so "no media before the approval" is checked against the
decision actually taken (``studio.stages.common.emit_gate_decision``)."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from evals.trajectory import no_media_before_approval
from kit.llm.ledger import Ledger
from kit.runtime import (
    AGENT_LEDGER_LABELS,
    ApprovalDecided,
    MediaJobStarted,
    MemoryEventSink,
    tracer_provider,
)
from kit.testing import ScriptedModel
from serve.offline import offline_responder
from studio.graph import INTERVIEW, Pipeline, hold_run, run_config
from studio.stages.common import emit_gate_decision
from tests.unit.studio.stage_fakes import BRIEF, retriever


def _gates(events: MemoryEventSink) -> list[tuple[str, dict[str, Any]]]:
    return [(e.stage or "", d) for e in events.of_type(ApprovalDecided) for d in e.decisions]


async def test_each_answer_at_a_gate_is_logged_with_its_decision_and_version() -> None:
    from evals.security import complete_interview  # the brief as a complete interview

    events = MemoryEventSink()
    saver = InMemorySaver()
    pipeline = Pipeline(
        ScriptedModel([offline_responder()] * 100),
        ledger=Ledger(index_labels=AGENT_LEDGER_LABELS),
        tracer=tracer_provider(exporter=InMemorySpanExporter()),
        checkpointer=saver,
        retriever=retriever(),
        event_sinks=[events],
    )
    await pipeline.graph.aupdate_state(
        run_config("r1"),
        {
            "run_id": "r1",
            "request": BRIEF.request,
            "interview_result": complete_interview(BRIEF, "r1"),
        },
        as_node=INTERVIEW,
    )
    async with hold_run(saver, "r1") as lease:
        run = pipeline.run(lease)
        state = await run.proceed()
        assert state.pause is not None
        assert _gates(events) == []  # waiting at the gate: nothing decided yet
        state = await run.answer(state.pause, {"decision": "revise", "notes": "more rain"})
        assert state.pause is not None
        state = await run.answer(state.pause, {"decision": "approve"})
        assert state.pause is not None
        assert state.pause.type == "storyboard_approval"
        assert _gates(events) == [
            ("script", {"gate": "script_approval", "decision": "revise", "version": 1}),
            ("script", {"gate": "script_approval", "decision": "approve", "version": 2}),
        ]
        # an unanswered storyboard gate: a media job would be "before the approval"
        assert no_media_before_approval(events.events) == []
        state = await run.answer(state.pause, {"decision": "approve"})
    assert _gates(events)[-1] == (
        "storyboard",
        {"gate": "storyboard_approval", "decision": "approve", "version": 1},
    )


def test_a_revise_is_not_an_approval_for_the_media_check() -> None:
    events = MemoryEventSink()
    emit_gate_decision(
        [events],
        run_id="r",
        stage="storyboard",
        gate="storyboard_approval",
        version=1,
        decision="revise",
    )
    from kit.runtime import EventEmitter

    EventEmitter(
        envelope={
            "run_id": "r",
            "invocation_id": "k",
            "root_invocation_id": "k",
            "agent": "keyframes",
            "stage": "keyframes",
        },
        seq=0,
        sinks=[events],
    ).emit(
        MediaJobStarted,
        span_id="k",
        parent_span_id=None,
        job_key="a" * 64,
        kind="image",
        provider="fake",
        model="fake-image",
        attempt=1,
        reason="new",
    )
    assert no_media_before_approval(events.events) != []
    emit_gate_decision([], run_id="r", stage="s", gate="g", version=1, decision="approve")
