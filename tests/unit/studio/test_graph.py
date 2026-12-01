"""The pipeline graph (``studio/graph.py``) on the in-memory checkpointer: interview →
research → plot → script → approval; pauses and answers, a rebuilt pipeline (a new
process) at a question and at the approval, stopped steps, the incomplete-interview
route, the lease, accounting (ledger + one trace per run) and the run's retrieval index.

Models: the interview's calls are scripted per test (``extract`` / ``ask`` steps); the
later stages' calls are answered by the offline test model's rules
(:func:`serve.offline.offline_responder`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import ValidationError

from kit.llm.ledger import Ledger
from kit.runtime import AGENT_LEDGER_LABELS, ThreadBusyError, render_trace, tracer_provider
from kit.runtime.tracing import trace_id_for
from kit.testing import ScriptedModel, ScriptedReply, json_reply
from serve.offline import offline_responder
from studio.graph import (
    DEFAULT_RESEARCH_MODE,
    INTERVIEW,
    PLOT,
    RESEARCH,
    Pipeline,
    PipelineStateError,
    RunIndex,
    hold_run,
    pending_pause,
    run_config,
)
from studio.rag import Hit, SearchFilter
from studio.stages.interview import EXTRACT_PROMPT, QUESTION_INTERRUPT_TYPE, InterviewError
from studio.stages.script import (
    APPROVAL_INTERRUPT_TYPE,
    REVIEW_NODE,
    WRITE_NODE,
    WRITE_PROMPT,
    ScriptError,
)
from studio.stages.storyboard import APPROVAL_INTERRUPT_TYPE as STORYBOARD_APPROVAL
from studio.stages.storyboard import (
    BIBLE_NODE,
    BIBLE_PROMPT,
    MERGE_NODE,
    SHOTS_NODE,
    SHOTS_PROMPT,
)
from studio.stages.storyboard import REVIEW_NODE as STORYBOARD_REVIEW
from tests.unit.studio.stage_fakes import HITS, retriever

FULL: dict[str, Any] = {
    "audience": "kids aged 6-9",
    "tone": "playful",
    "style_references": ["Studio Ghibli"],
    "duration_s": 30,
    "aspect_ratio": "16:9",
    "characters": [{"name": "Pip", "description": "a small red fox with a blue scarf"}],
    "must_have": ["a snowy forest"],
    "must_avoid": ["scary scenes"],
}
REQUEST = (
    "A 30-second, 16:9, playful short in the style of Studio Ghibli, for kids aged 6-9, about "
    "Pip, a small red fox with a blue scarf, in a snowy forest; no scary scenes."
)
"""States every field of FULL (the interview keeps only fields the request backs)."""
APPROVE = {"decision": "approve"}


def extract(**fields: Any) -> ScriptedReply:
    return json_reply(fields)


def ask(question: str) -> ScriptedReply:
    return json_reply({"question": question})


def model(*interview: Any) -> ScriptedModel:
    """The scripted interview steps, then the offline rules for every later call."""
    return ScriptedModel([*interview, *[offline_responder()] * 60])


ONE_QUESTION = (extract(**{**FULL, "tone": None}), ask("What mood?"), extract(tone="cosy"))


async def approve_storyboard(run: Any, state: Any) -> Any:
    """Answer the storyboard approval the run waits at with approve."""
    assert state.pause is not None
    assert state.pause.type == STORYBOARD_APPROVAL
    return await run.answer(state.pause, APPROVE)


class World:
    """What survives a process: the checkpointer (and, here, one ledger and one span
    exporter, standing in for the ledger file and the trace file)."""

    def __init__(self) -> None:
        self.saver = InMemorySaver()
        self.ledger = Ledger(index_labels=AGENT_LEDGER_LABELS)
        self.spans = InMemorySpanExporter()
        self.tracer = tracer_provider(exporter=self.spans)

    def pipeline(self, m: ScriptedModel, **kw: Any) -> Pipeline:
        """A pipeline built from scratch, as a new process does."""
        return Pipeline(
            m,
            ledger=self.ledger,
            tracer=self.tracer,
            checkpointer=self.saver,
            retriever=retriever(),
            **kw,
        )


async def test_a_run_goes_from_the_interview_to_an_approved_script() -> None:
    world = World()
    m = model(*ONE_QUESTION)
    updates: list[str] = []
    async with hold_run(world.saver, "run-1") as lease:
        run = world.pipeline(m).run(lease, on_update=lambda node, _: updates.append(node))
        state = await run.start(
            REQUEST,
            model="scripted/scripted-model",
            files="/tmp/x",
            reference_source_ids=["user:run-1/a.md"],
        )
        assert state.values["reference_source_ids"] == ["user:run-1/a.md"]
        assert state.pause is not None
        assert state.pause.type == QUESTION_INTERRUPT_TYPE
        assert state.pause.value["field"] == "tone"
        state = await run.answer(state.pause, "cosy")
        assert not state.finished
        assert state.pause is not None
        assert state.pause.type == APPROVAL_INTERRUPT_TYPE
        shown = state.pause.value
        assert shown["version"] == 1
        assert shown["decisions"] == ["approve", "revise"]
        state = await run.answer(state.pause, APPROVE)
        assert not state.finished
        assert state.pause is not None
        assert state.pause.type == STORYBOARD_APPROVAL
        board = state.pause.value
        assert board["version"] == 1
        assert board["continuity_passed"] is True
        state = await run.answer(state.pause, APPROVE)
    assert state.finished
    assert updates == [
        INTERVIEW,
        RESEARCH,
        PLOT,
        WRITE_NODE,
        REVIEW_NODE,
        BIBLE_NODE,
        SHOTS_NODE,
        SHOTS_NODE,
        SHOTS_NODE,
        MERGE_NODE,
        STORYBOARD_REVIEW,
    ]
    assert state.values["run_id"] == "run-1"
    assert (state.request, state.model, state.files) == (
        REQUEST,
        "scripted/scripted-model",
        "/tmp/x",
    )
    assert state.interview is not None
    assert state.interview.brief is not None
    assert state.interview.brief.tone == "cosy"
    assert state.research is not None
    assert state.research.passages
    assert state.plot is not None
    script = state.script
    assert script is not None
    assert script.version == 1
    assert script.script.model_dump(mode="json") == shown["script"]  # approved = shown
    assert script.run_id == "run-1"
    storyboard = state.storyboard
    assert storyboard is not None
    assert storyboard.storyboard.model_dump(mode="json") == board["storyboard"]
    assert {s.scene for s in storyboard.storyboard.shots} == {1, 2, 3}


async def test_every_model_call_is_in_the_ledger_and_in_one_trace_of_the_run() -> None:
    world = World()
    m = model(*ONE_QUESTION)
    async with hold_run(world.saver, "run-1") as lease:
        run = world.pipeline(m).run(lease)
        state = await run.start(REQUEST, research_mode="fixed")  # counts below
        assert state.pause is not None
        state = await run.answer(state.pause, "cosy")
        assert state.pause is not None
        state = await run.answer(state.pause, APPROVE)
        await approve_storyboard(run, state)
    totals = world.ledger.totals(run_id="run-1")
    # interview, plot, writer + critic, bible + three shot writers
    assert totals.calls == len(m.requests) == 3 + 1 + 2 + 1 + 3
    stages = {e.stage for e in world.ledger.entries}
    assert stages == {"interview", "plot", "script", "storyboard"}
    prompts = [r.metadata["prompt"] for r in m.requests]
    assert prompts.count(BIBLE_PROMPT) == 1
    assert prompts.count(SHOTS_PROMPT) == 3
    spans = world.spans.get_finished_spans()
    assert all(s.context for s in spans)
    assert {s.context.trace_id for s in spans if s.context} == {trace_id_for("run-1")}
    assert len([s for s in spans if s.name.startswith("chat ")]) == totals.calls
    text = render_trace(spans, run_id="run-1")
    assert sum(line.startswith("trace ") for line in text.splitlines()) == 1
    for n in (1, 2, 3):  # each shot writer is its own agent span
        assert f"invoke_agent storyboard-scene-{n}" in text


async def test_an_incomplete_interview_ends_the_run_without_research() -> None:
    world = World()
    m = model(extract(**{**FULL, "tone": None}))
    async with hold_run(world.saver, "r") as lease:
        state = await world.pipeline(m, max_questions=0).run(lease).start(REQUEST)
    assert state.finished
    assert state.interview is not None
    assert state.interview.outcome == "incomplete"
    assert state.research is None
    assert state.script is None
    assert len(m.requests) == 1


async def test_a_rebuilt_pipeline_shows_the_same_question_and_keeps_earlier_answers() -> None:
    """The process dies while question 2 is pending; a new pipeline on the same
    checkpointer shows question 2 without a model call and runs on."""
    world = World()
    base = {**FULL, "tone": None, "duration_s": None}
    first = model(extract(**base), ask("What mood?"), extract(tone="cosy"), ask("How long?"))
    async with hold_run(world.saver, "r") as lease:
        run = world.pipeline(first).run(lease)
        state = await run.start(REQUEST)
        assert state.pause is not None
        state = await run.answer(state.pause, "cosy")
        assert state.pause is not None
        before = state.pause
    del run, first

    second = model(extract(duration_s=40))
    pipeline = world.pipeline(second)
    state = await pipeline.state("r")
    assert state.pause == before
    assert state.pause is not None
    assert (state.pause.value["number"], state.pause.value["field"]) == (2, "duration_s")
    assert second.requests == []
    async with hold_run(world.saver, "r") as lease:
        state = await pipeline.run(lease).answer(state.pause, "40 seconds")
    assert state.pause is not None
    assert state.pause.type == APPROVAL_INTERRUPT_TYPE
    result = state.interview
    assert result is not None
    assert [(qa.number, qa.answer) for qa in result.transcript] == [(1, "cosy"), (2, "40 seconds")]
    assert result.model_calls == 5


async def test_a_stopped_interview_step_is_continued_and_the_answer_is_not_reused() -> None:
    """The step after an answer stops (a model error here; a killed process leaves the
    same checkpoint): the run is ``stopped``, ``proceed`` on a rebuilt pipeline re-runs
    the step, and the next question is asked, not answered with the previous answer."""
    world = World()
    base = {**FULL, "tone": None, "duration_s": None}
    first = ScriptedModel([extract(**base), ask("What mood?"), RuntimeError("provider down")])
    async with hold_run(world.saver, "r") as lease:
        run = world.pipeline(first).run(lease)
        state = await run.start(REQUEST)
        assert state.pause is not None
        with pytest.raises(InterviewError, match="provider down"):
            await run.answer(state.pause, "cosy")
        state = await run.state()
        assert state.stopped

    second = model(extract(tone="cosy"), ask("How long?"), extract(duration_s=40))
    async with hold_run(world.saver, "r") as lease:
        run = world.pipeline(second).run(lease)
        state = await run.proceed()
        assert state.pause is not None
        assert (state.pause.value["number"], state.pause.value["field"]) == (2, "duration_s")
        assert "Client's answer: cosy" in second.requests[0].messages[-1].text
        assert second.requests[0].metadata["prompt"] == EXTRACT_PROMPT
        state = await run.answer(state.pause, "40 seconds")
    assert state.interview is not None
    assert [qa.answer for qa in state.interview.transcript] == ["cosy", "40 seconds"]


async def test_the_approval_survives_a_rebuild_and_a_revision_writes_a_new_version() -> None:
    world = World()
    async with hold_run(world.saver, "r") as lease:
        state = await world.pipeline(model(extract(**FULL))).run(lease).start(REQUEST)
    assert state.pause is not None
    first = state.pause
    assert first.type == APPROVAL_INTERRUPT_TYPE

    later = model()  # a new process: the pause is read back without a model call
    pipeline = world.pipeline(later)
    state = await pipeline.state("r")
    assert state.pause == first
    assert state.pause is not None
    assert state.pause.value == first.value
    assert later.requests == []
    async with hold_run(world.saver, "r") as lease:
        run = pipeline.run(lease)
        notes = {"decision": "revise", "notes": "make the ending happier"}
        state = await run.answer(state.pause, notes)
        assert state.pause is not None
        assert state.pause.value["version"] == 2
        assert state.pause.value["revisions_left"] == 1
        assert "make the ending happier" in str(state.pause.value["script"])
        assert next(r.metadata["prompt"] for r in later.requests) == WRITE_PROMPT
        state = await run.answer(state.pause, APPROVE)
        state = await approve_storyboard(run, state)
    assert state.finished
    script = state.script
    assert script is not None
    assert script.version == 2
    assert [(r.version, r.decision) for r in script.reviews] == [(1, "revise"), (2, "approve")]


async def test_an_invalid_approval_answer_is_refused_and_the_pause_stays() -> None:
    world = World()
    async with hold_run(world.saver, "r") as lease:
        run = world.pipeline(model(extract(**FULL))).run(lease)
        state = await run.start(REQUEST)
        assert state.pause is not None
        with pytest.raises(ValidationError):
            await run.answer(state.pause, {"decision": "revise"})  # no notes
        again = await run.state()
        assert again.pause == state.pause
        assert again.pause is not None
        state = await run.answer(again.pause, APPROVE)
        state = await approve_storyboard(run, state)
    assert state.finished


async def test_a_failed_script_step_is_continued_on_a_rebuilt_pipeline() -> None:
    """The writer's call fails (a killed process inside ``script_write`` leaves the same
    checkpoint: the plot is kept, the node is re-run)."""
    world = World()
    failing = ScriptedModel(
        [extract(**FULL), offline_responder(), RuntimeError("killed inside the writer")]
    )
    async with hold_run(world.saver, "r") as lease:
        run = world.pipeline(failing).run(lease)
        with pytest.raises(ScriptError):  # the script assumes fixed research (no calls)
            await run.start(REQUEST, research_mode="fixed")
        state = await run.state()
        assert state.stopped
        assert state.plot is not None
        assert state.values.get("script_drafts") is None

    second = model()
    async with hold_run(world.saver, "r") as lease:
        state = await world.pipeline(second).run(lease).proceed()
    assert state.pause is not None
    assert state.pause.type == APPROVAL_INTERRUPT_TYPE
    assert next(r.metadata["prompt"] for r in second.requests) == WRITE_PROMPT  # no plot


async def test_a_finished_run_stays_finished() -> None:
    world = World()
    m = model(extract(**FULL))
    async with hold_run(world.saver, "r") as lease:
        run = world.pipeline(m).run(lease)
        state = await run.start(REQUEST)
        assert state.pause is not None
        state = await run.answer(state.pause, APPROVE)
        state = await approve_storyboard(run, state)
        calls = len(m.requests)
        again = await run.proceed()
    assert again.finished
    assert again.script == state.script
    assert again.storyboard == state.storyboard
    assert len(m.requests) == calls


async def test_misuse_is_refused() -> None:
    world = World()
    pipeline = world.pipeline(model(*ONE_QUESTION))
    async with hold_run(world.saver, "missing") as lease:
        with pytest.raises(PipelineStateError, match="no run"):
            await pipeline.run(lease).proceed()
    async with hold_run(world.saver, "r") as lease:
        run = pipeline.run(lease)
        with pytest.raises(ValueError, match="empty"):
            await run.start("  ")
        state = await run.start(REQUEST)
        assert state.pause is not None
        with pytest.raises(PipelineStateError, match="already exists"):
            await run.start(REQUEST)
        with pytest.raises(PipelineStateError, match="waits for an answer"):
            await run.proceed()
    with pytest.raises(PipelineStateError, match="released"):
        await run.answer(state.pause, "cosy")  # the lease ended with the block
    with pytest.raises(ValueError, match="another checkpointer"):
        async with hold_run(InMemorySaver(), "r") as other:
            pipeline.run(other)


async def test_one_runner_per_run_in_a_process() -> None:
    saver = InMemorySaver()
    async with hold_run(saver, "r"):
        with pytest.raises(ThreadBusyError):
            async with hold_run(saver, "r"):
                pass
        async with hold_run(saver, "other"):  # another run is independent
            pass
    async with hold_run(saver, "r"):  # released
        pass


async def test_pending_pause_reads_the_approval_from_the_flat_node() -> None:
    world = World()
    pipeline = world.pipeline(model(extract(**FULL)))
    async with hold_run(world.saver, "r") as lease:
        state = await pipeline.run(lease).start(REQUEST)
    pause = await pending_pause(pipeline.graph, run_config("r"))
    assert pause == state.pause
    assert pause is not None
    assert pause.resume(APPROVE).resume == {pause.interrupt_id: APPROVE}


# --------------------------------------------------------------------------- RunIndex


@dataclass
class FilteringIndex:
    """An index that honours both filters by brute force (score: shared words)."""

    hits: list[Hit]

    def _search(self, query: str, limit: int, filters: SearchFilter | None) -> list[Hit]:
        words = set(query.lower().split())
        found = []
        for h in self.hits:
            wanted = filters.user_supplied if filters is not None else None
            ids = filters.source_ids if filters is not None else None
            if wanted is not None and h.citation.user_supplied != wanted:
                continue
            if ids is not None and h.citation.source_id not in ids:
                continue
            score = float(len(words & set(h.text.lower().split())))
            found.append(Hit(h.chunk_id, h.text, h.citation, score))
        return sorted(found, key=lambda h: -h.score)[:limit]

    async def dense_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        return self._search(query, limit, filters)

    async def lexical_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        return self._search(query, limit, filters)


def _user_hit(source: str, text: str) -> Hit:
    template = next(h for h in HITS if h.citation.user_supplied)
    citation = template.citation.__class__(**{**vars(template.citation), "source_id": source})
    return Hit(f"{source}#0", text, citation, 0.0)


async def test_the_run_index_keeps_other_runs_uploads_and_stray_user_docs_out() -> None:
    library = [h for h in HITS if not h.citation.user_supplied]
    stray = _user_hit("user:stray.md", "fox snow lighthouse")  # in the corpus store
    mine = _user_hit("user:run-1/notes.md", "fox snow notes of run one")
    theirs = _user_hit("user:run-2/notes.md", "fox snow notes of run two")
    index = RunIndex(
        corpus=FilteringIndex([*library, stray]),
        user=FilteringIndex([mine, theirs]),
        references=("user:run-1/notes.md",),
    )
    query = "fox snow lighthouse notes"
    every = {h.chunk_id for h in await index.dense_search(query, 50)}
    assert mine.chunk_id in every
    assert theirs.chunk_id not in every
    assert stray.chunk_id not in every
    assert {h.chunk_id for h in library} <= every
    user_only = await index.lexical_search(query, 50, SearchFilter(user_supplied=True))
    assert [h.chunk_id for h in user_only] == [mine.chunk_id]
    library_only = await index.dense_search(query, 50, SearchFilter(user_supplied=False))
    assert {h.chunk_id for h in library_only} == {h.chunk_id for h in library}
    nobody = RunIndex(FilteringIndex(library), FilteringIndex([mine]), references=())
    assert await nobody.dense_search(query, 50, SearchFilter(user_supplied=True)) == []
    lexical = await index.lexical_search(query, 3)
    assert len(lexical) == 3


async def test_a_run_in_research_agent_mode_records_the_mode_and_the_agents_work() -> None:
    world = World()
    m = model(*ONE_QUESTION)
    async with hold_run(world.saver, "run-a") as lease:
        run = world.pipeline(m).run(lease)
        state = await run.start(REQUEST, research_mode="agent")
        assert state.values["research_mode"] == "agent"
        assert state.research_mode == "agent"
        assert state.pause is not None
        state = await run.answer(state.pause, "cosy")
        assert state.pause is not None
        assert state.pause.type == APPROVAL_INTERRUPT_TYPE
    research = state.research
    assert research is not None
    assert research.mode == "agent"
    agent = research.agent
    assert agent is not None
    assert agent.stop_reason == "completed"
    assert len(agent.searches) == 1
    assert [k.number for k in agent.kept] == [1, 2]
    assert len(research.passages) == 2
    # the agent's calls: search, keep x2, done: three calls of the research stage
    research_calls = [e for e in world.ledger.entries if e.stage == "research"]
    assert len(research_calls) == 3
    assert {e.labels.get("prompt") for e in research_calls} == {"research/agent"}
    assert {e.labels.get("agent") for e in research_calls} == {"research-agent"}


async def test_a_run_defaults_to_the_research_agent() -> None:
    world = World()
    m = model(*ONE_QUESTION)
    async with hold_run(world.saver, "run-d") as lease:
        state = await world.pipeline(m).run(lease).start(REQUEST)
        assert state.values["research_mode"] == DEFAULT_RESEARCH_MODE == "agent"
        state = await world.pipeline(m).run(lease).answer(state.pause, "cosy")  # type: ignore[arg-type]
    assert state.research is not None
    assert state.research.mode == "agent"
    assert state.research.agent is not None
    assert [e for e in world.ledger.entries if e.stage == "research"]


async def test_fixed_research_on_request_and_an_unknown_mode_refused() -> None:
    world = World()
    m = model(*ONE_QUESTION)
    async with hold_run(world.saver, "run-f") as lease:
        run = world.pipeline(m).run(lease)
        with pytest.raises(ValueError, match="unknown research mode"):
            await run.start(REQUEST, research_mode="magic")  # type: ignore[arg-type]
        state = await run.start(REQUEST, research_mode="fixed")
        assert state.values["research_mode"] == "fixed"
        state = await run.answer(state.pause, "cosy")  # type: ignore[arg-type]
    assert state.research is not None
    assert state.research.mode == "fixed"
    assert state.research.agent is None
    assert not [e for e in world.ledger.entries if e.stage == "research"]


async def test_a_run_without_a_recorded_mode_resumes_in_fixed_mode() -> None:
    """A run started before the option existed has no research_mode in its state."""
    world = World()
    m = model(*ONE_QUESTION)
    async with hold_run(world.saver, "run-o") as lease:
        run = world.pipeline(m).run(lease)
        old = {"run_id": "run-o", "request": REQUEST, "interview_request": REQUEST}
        state = await run._invoke(old)  # what an older start wrote
        assert "research_mode" not in state.values
        assert state.research_mode == "fixed"
        assert state.pause is not None
        state = await world.pipeline(m).run(lease).answer(state.pause, "cosy")
    assert state.research is not None
    assert state.research.mode == "fixed"
