"""Run and stage ceilings across the whole pipeline (``studio/budgets.py``), offline.

The offline test model (a priced ``ScriptedModel``, fictional prices) and the fake image
provider (fictional $0.004 per image) run the pipeline on the in-memory checkpointer. A
first, unbounded run measures what each stage costs; then the same run with a ceiling must
stop in the stage where the ceiling is reached, spend nothing after the stop, and finish
when resumed with a higher ceiling without paying for anything twice.
"""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import serve.offline as offline
from evals.trajectory import within_budget
from kit.artifacts import FilesystemArtifactStore
from kit.llm.adapters.base import UsageRecord
from kit.llm.ledger import Ledger
from kit.llm.types import Usage
from kit.runtime import AGENT_LEDGER_LABELS, Budget, BudgetKind, StopInfo, tracer_provider
from serve.offline import (
    OFFLINE_MODEL,
    offline_images,
    offline_model,
    offline_price_table,
    offline_scorer,
)
from serve.runs import OFFLINE_KEYFRAMES
from studio.budgets import STAGE_BUDGETS, BudgetStopped, RunBudgets
from studio.graph import KeyframesSetup, Pipeline, RunState, hold_run
from studio.media import JobRunner, MemoryJobStore
from studio.stages.interview import DEFAULT_PROMPT, EXTRACT_PROMPT
from tests.unit.studio.stage_fakes import retriever

ANSWERS = {
    "audience": "kids",
    "tone": "cosy",
    "style_references": "Ghibli",
    "duration_s": "30 s",
    "aspect_ratio": "9:16",
    "characters": "none",
    "must_have": "snow",
    "must_avoid": "none",
}
APPROVE = {"decision": "approve"}


class World:
    """What survives a process: checkpointer, ledger, job table, artifacts."""

    def __init__(self, tmp: Path) -> None:
        self.saver = InMemorySaver()
        self.ledger = Ledger(table=offline_price_table(), index_labels=AGENT_LEDGER_LABELS)
        self.store = FilesystemArtifactStore(tmp)
        self.jobs = MemoryJobStore()

    def pipeline(self, **kw: Any) -> Pipeline:
        return Pipeline(
            offline_model(),
            ledger=self.ledger,
            tracer=tracer_provider(exporter=InMemorySpanExporter()),
            checkpointer=self.saver,
            retriever=retriever(),
            keyframes=KeyframesSetup(
                images=offline_images(),
                scorer=offline_scorer(self.store),
                runner=JobRunner(self.jobs, self.store, self.ledger),
                config=OFFLINE_KEYFRAMES,
            ),
            **kw,
        )


async def drive(pipeline: Pipeline, *, start: str | None = None) -> RunState:
    """Run (or continue) run ``r`` to its end, answering every pause."""
    async with hold_run(pipeline.checkpointer, "r") as lease:
        run = pipeline.run(lease)
        state = await (
            run.start("A fox in the snow.", max_dollars=start, research_mode="fixed")
            if start is not None
            else run.proceed()
        )
        while not state.finished:
            assert state.pause is not None, "stopped without a pause"
            if state.pause.type.endswith("approval"):
                state = await run.answer(state.pause, APPROVE)
            else:
                state = await run.answer(state.pause, ANSWERS[state.pause.value["field"]])
        return state


def spend(ledger: Ledger) -> dict[str, Decimal]:
    return {k[0]: v.cost_total for k, v in ledger.group_by("stage", run_id="r").items()}


def calls(ledger: Ledger) -> Counter[str]:
    return Counter(e.stage or "" for e in ledger.entries if e.purpose != "cache_hit")


@pytest.fixture
async def unbounded(tmp_path: Path) -> Ledger:
    """A full run with no ceiling: what each stage costs."""
    world = World(tmp_path / "free")
    state = await drive(world.pipeline(), start="")
    assert state.keyframes is not None
    return world.ledger


async def stop_then_resume(
    tmp: Path,
    ceiling: Decimal,
    *,
    stages: dict[str, Budget] | None = None,
    raised: dict[str, Budget] | None = None,
) -> tuple[BudgetStopped, World, Counter[str], RunState]:
    world = World(tmp)
    with pytest.raises(BudgetStopped) as stopped:
        await drive(world.pipeline(stage_budgets=stages), start=str(ceiling))
    at_stop = calls(world.ledger)
    # nothing more is spent by a second attempt with the same ceiling
    with pytest.raises(BudgetStopped):
        await drive(world.pipeline(stage_budgets=stages))
    assert calls(world.ledger) == at_stop
    state = await drive(world.pipeline(stage_budgets=raised, max_dollars=Decimal(100)))
    return stopped.value, world, at_stop, state


async def test_the_run_ceiling_stops_the_script_stage_and_a_resume_finishes(
    tmp_path: Path, unbounded: Ledger
) -> None:
    cost = spend(unbounded)
    ceiling = cost["interview"] + cost["plot"]  # reached before the script's first call
    stopped, world, at_stop, state = await stop_then_resume(tmp_path, ceiling)
    assert stopped.stage == "script"
    assert stopped.trip.kind is BudgetKind.DOLLARS
    assert stopped.trip.scope == "run"
    assert at_stop == Counter(
        {k: v for k, v in calls(unbounded).items() if k in ("interview", "plot")}
    )
    assert state.keyframes is not None
    assert calls(world.ledger) == calls(unbounded)  # every call paid exactly once
    assert world.ledger.totals(run_id="r").cost_total == unbounded.totals(run_id="r").cost_total
    assert within_budget(world.ledger.entries[: sum(at_stop.values())], ceiling) == []


async def test_the_run_ceiling_stops_before_any_image(tmp_path: Path, unbounded: Ledger) -> None:
    cost = spend(unbounded)
    ceiling = sum((v for k, v in cost.items() if k != "keyframes"), Decimal(0))
    stopped, world, at_stop, state = await stop_then_resume(tmp_path, ceiling)
    assert stopped.stage == "keyframes"
    assert "keyframes" not in at_stop  # no image, no LLM call of the stage
    assert state.keyframes is not None
    assert [s.status for s in state.keyframes.shots] == ["passed"] * len(state.keyframes.shots)
    assert calls(world.ledger) == calls(unbounded)
    assert state.values["max_dollars"] == "100"  # the raised ceiling reached the keyframes


async def test_a_stage_ceiling_stops_its_stage_and_spares_the_others(
    tmp_path: Path, unbounded: Ledger
) -> None:
    cost = spend(unbounded)
    bible = min(e.cost_total or Decimal(0) for e in unbounded.entries if e.stage == "storyboard")
    tight = {**STAGE_BUDGETS, "storyboard": Budget(max_dollars=Decimal(bible))}  # the bible only
    stopped, world, at_stop, state = await stop_then_resume(tmp_path, Decimal(100), stages=tight)
    assert stopped.stage == "storyboard"
    assert stopped.trip.scope == "stage:storyboard"
    assert at_stop["storyboard"] == 1  # the bible; no shot writer started
    assert state.storyboard is not None
    assert calls(world.ledger) == calls(unbounded)
    assert world.ledger.totals(run_id="r").cost_total == sum(cost.values())
    problems = within_budget(
        world.ledger.entries[: sum(at_stop.values())], None, {"storyboard": Decimal(bible)}
    )
    assert problems == []


def test_a_stage_turn_ceiling_counts_the_ledgers_calls() -> None:
    ledger = Ledger(table=offline_price_table(), index_labels=AGENT_LEDGER_LABELS)
    budgets = RunBudgets(ledger, stages={"plot": Budget(max_turns=1)})
    budgets.scope({"run_id": "r"}, "plot")  # no call yet: within the ceiling
    ledger.record(
        UsageRecord(
            provider="offline",
            model=OFFLINE_MODEL,
            provider_model=OFFLINE_MODEL,
            usage=Usage(input_tokens=10),
            request_id=None,
            latency_ms=1.0,
            metadata={"run_id": "r", "stage": "plot"},
            purpose="primary",
            streamed=False,
        )
    )
    with pytest.raises(BudgetStopped) as stopped:  # a later process sees the call
        budgets.scope({"run_id": "r"}, "plot")
    assert stopped.value.trip.kind is BudgetKind.TURNS


async def test_a_stop_between_extraction_and_default_proposal_pays_nothing_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The interview's default proposal is its own step: a ceiling reached right after
    the extraction of a "you decide" answer keeps that extraction (paid once)."""
    rules = offline._RULES
    extract = rules[EXTRACT_PROMPT]
    monkeypatch.setitem(
        rules,
        EXTRACT_PROMPT,
        lambda prompt, text: (
            {"client_leaves_it_to_you": True} if "you decide" in text else extract(prompt, text)
        ),
    )
    monkeypatch.setitem(ANSWERS, "tone", "you decide")

    free = World(tmp_path / "free")
    await drive(free.pipeline(), start="")
    prompts = [e.labels.get("prompt") for e in free.ledger.entries]
    i = next(k for k, p in enumerate(prompts) if p == DEFAULT_PROMPT) - 1
    assert prompts[i] == EXTRACT_PROMPT
    ceiling = sum((e.cost_total or Decimal(0) for e in free.ledger.entries[: i + 1]), Decimal(0))

    world = World(tmp_path / "bounded")
    with pytest.raises(BudgetStopped) as stopped:
        await drive(world.pipeline(), start=str(ceiling))
    assert stopped.value.stage == "interview"
    await drive(world.pipeline(max_dollars=Decimal(100)))

    def by_prompt(ledger: Ledger) -> Counter[str]:
        return Counter(e.labels.get("prompt", "") for e in ledger.entries if not e.cache_hit)

    assert by_prompt(world.ledger) == by_prompt(free.ledger)


def test_an_answer_cut_at_the_clamped_output_budget_is_a_budget_stop() -> None:
    """The loop clamps max_output_tokens to the tokens left; the cut answer (max_tokens)
    that reached the ceiling is reported as the budget stop it is, not a stage failure."""
    ledger = Ledger(table=offline_price_table(), index_labels=AGENT_LEDGER_LABELS)
    budgets = RunBudgets(ledger, stages={"plot": Budget(max_tokens=40)})
    scope = budgets.scope({"run_id": "r"}, "plot")
    ledger.record(
        UsageRecord(
            provider="offline",
            model=OFFLINE_MODEL,
            provider_model=OFFLINE_MODEL,
            usage=Usage(input_tokens=30, output_tokens=10),
            request_id=None,
            latency_ms=1.0,
            metadata={"run_id": "r", "stage": "plot"},
            purpose="primary",
            streamed=False,
        )
    )
    budgets.check_stop(StopInfo(reason="completed"), scope, "plot")  # an answer: no stop
    with pytest.raises(BudgetStopped) as stopped:
        budgets.check_stop(StopInfo(reason="max_tokens"), scope, "plot")
    assert stopped.value.trip.kind is BudgetKind.TOKENS
    assert stopped.value.started


@pytest.mark.parametrize("share", ["0.1", "0.5", "0.9"])
async def test_a_ceiling_inside_the_keyframes_stage_is_a_resumable_stop(
    tmp_path: Path, unbounded: Ledger, share: str
) -> None:
    """Images made before the stop come back from the job table at $0; the resume with a
    higher ceiling makes every missing keyframe and pays for every image once."""
    cost = spend(unbounded)
    before = sum((v for k, v in cost.items() if k != "keyframes"), Decimal(0))
    ceiling = before + cost["keyframes"] * Decimal(share)
    stopped, world, at_stop, state = await stop_then_resume(tmp_path, ceiling)
    assert stopped.stage == "keyframes"
    assert stopped.started
    assert 0 < at_stop["keyframes"] < calls(unbounded)["keyframes"]
    assert state.keyframes is not None
    assert [s.status for s in state.keyframes.shots] == ["passed"] * len(state.keyframes.shots)
    assert state.keyframes.budget_trip is None
    assert calls(world.ledger) == calls(unbounded)  # every image and LLM call paid once
    assert world.ledger.totals(run_id="r").cost_total == sum(cost.values())


async def test_the_keyframes_stage_ceiling_is_checked_inside_the_stage(
    tmp_path: Path, unbounded: Ledger
) -> None:
    half = spend(unbounded)["keyframes"] / 2
    tight = {**STAGE_BUDGETS, "keyframes": Budget(max_dollars=half)}
    stopped, world, _, state = await stop_then_resume(tmp_path, Decimal(100), stages=tight)
    assert stopped.stage == "keyframes"
    assert stopped.trip.scope == "stage:keyframes"
    assert state.keyframes is not None
    assert calls(world.ledger) == calls(unbounded)
