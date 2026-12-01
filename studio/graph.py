"""The studio pipeline: one LangGraph ``StateGraph`` whose nodes are the stages.

Interview → research → plot → script (writer/critic loop, human approval) → storyboard
(character bible, per-scene shot writers in parallel, single-writer merge with a
continuity check, human approval) → keyframes (character references, candidates per
shot, scores, gate, prompt revisions; :mod:`studio.stages.keyframes`) → audio → clips →
assemble (the finished short)::

    START → interview ─┬─ brief complete → research → plot → script_write → script_review ─┐
                       └─ incomplete (question cap) → END        ↑ revise (notes)         │
                                                                 └────────────────────────┤
                                                                                 approve  ↓
    ┌──────────────────────────── revise (notes) ───────────────────────────┐   storyboard_bible
    ↓                                                                       │
    storyboard_bible ─Send × scenes→ storyboard_shots → storyboard_merge → storyboard_review
                                          ↑ Send × faulty scenes ┘              │ approve
                                                                                ↓
    keyframes_start → keyframes_step ⟲ (one phase per step: references, generate, score,
                                        revise, generate, score, ...) → audio → clips
    → assemble → END

The media tail (``media=``, :class:`MediaSetup`): **audio** (narration lines, the shots'
final timing, a music bed; :mod:`studio.stages.audio`) runs before **clips** (one clip per
shot, a paid image-to-video model only for shots that passed the keyframe gate, Ken-Burns
for the rest; :mod:`studio.stages.clips`) because a clip's length depends on how long its
scene's narration takes; **assemble** (:mod:`studio.stages.assemble`) renders the finished
mp4 and its manifest. Each is one node: a killed process re-runs the node, and the media
jobs it had finished come back from the job table at $0.

Agent vs workflow: the path through the stages is known, so the pipeline is a workflow of
plain nodes; agents run inside the stages (the interview's question loop, the script's
writer/critic, the storyboard's shot writers). The research stage can run as a tool-using
agent (``research_mode="agent"``, the default: :data:`DEFAULT_RESEARCH_MODE`): the model
chooses its own searches over the library and the run's own reference files, which
passages to keep and when to stop, within caps fixed in code
(:mod:`studio.stages.research_agent`); ``research_mode="fixed"`` is the fixed searches,
and a run that recorded no mode resumes with them. The storyboard is the one place work
is split across parallel agents, one per scene with a small isolated context, while one
merge node alone writes the storyboard (:mod:`studio.stages.storyboard`).

The graph runs on the kit's checkpointer (Postgres in the CLI, ``InMemorySaver`` in unit
tests) with ``durability="sync"``; the thread id is the run id, so a run outlives its
process and any later process continues it. The interview is embedded as a subgraph
(:meth:`~studio.stages.interview.InterviewStage.as_node`); research and plot are one
plain node each; the script stage adds two plain nodes (``script_write``,
``script_review``; :meth:`~studio.stages.script.ScriptStage.add_to`), the storyboard
stage four (:meth:`~studio.stages.storyboard.StoryboardStage.add_to`), one of them run
once per scene in parallel (``Send``). A process killed inside a node re-runs that node
on resume (the interview: only its current step; the storyboard fan-out: only the
workers that had not finished; keyframes: the phase it was in, whose images already made
come back from the job table at $0). Without ``keyframes=`` (tests of the earlier
stages) the pipeline ends at the storyboard approval.

State
-----
:class:`PipelineState`: ``run_id``, the user's ``request``, ``model`` (the
``provider/model`` the run was started with, so a later process resumes on the same
model), ``files`` (the absolute directory of the run's local files, e.g. the CLI's
ledger and trace file, so a resume from another working directory finds them),
``reference_source_ids`` (the source ids of this run's own reference documents: the
research stage restricts its user-material search to them, and :class:`RunIndex` does
too), ``research_mode`` (``"fixed"`` or ``"agent"``, recorded at the start so a resume
uses the same mode; missing means ``"fixed"``), ``max_dollars`` (the run's dollar ceiling
as recorded at the start; see "Budgets") and one ``<stage>_result`` channel per stage, declared by
the stages' channel types (LangGraph drops writes to undeclared keys). A stage embedded as a
subgraph shares the parent channels it names; its working channels stay in its own
(subgraph) checkpoint.

Adding a stage
--------------
Give :class:`PipelineState` the stage's channels, build the stage in
:meth:`Pipeline.__init__` on ``model`` with ``sinks=self.sinks`` (so its calls are costed
and traced), and in :meth:`Pipeline.builder` add its node(s) and route the previous
stage to it instead of to ``END``.

Pauses
------
A paused run waits for a human. :func:`pending_pause` returns a :class:`Pause`
(``type``: the interrupt payload's ``"type"``; ``value``: the payload; ``resume(answer)``:
the command answering exactly that interrupt). A UI dispatches on ``type``. Two sources:

* ``interview_question``: read with :func:`~studio.stages.interview.pending_question`
  (the interview's own subgraph checkpoint);
* every other type: the pipeline's own ``snapshot.interrupts``. That view is current only
  for an interrupt raised by a **flat node of the pipeline graph** (as the script
  stage's ``script_review`` raises ``script_approval`` and ``storyboard_review`` raises
  ``storyboard_approval``). For a stage embedded as a
  subgraph the parent's ``snapshot.interrupts`` can still list a pause already answered
  (see :mod:`studio.stages.interview`), so such a stage needs its own pending-pause
  helper, read here before the generic branch, as the interview has.

Running
-------
One runner per run: :func:`hold_run` takes the kit's cross-process lease on the run's
thread (:func:`kit.runtime.thread_lease`, a Postgres advisory lock, refused with
:class:`~kit.runtime.ThreadBusyError`; a no-op on ``InMemorySaver``) plus a guard within
the process, and yields a :class:`RunLease`. :meth:`Pipeline.run` turns the lease into a
:class:`PipelineRun`, which only works while the lease is held. The lease comes first so
that a caller can take it before opening per-run resources (the CLI's ledger file)::

    async with hold_run(checkpointer, run_id) as lease:
        run = Pipeline(model, ledger=..., tracer=..., checkpointer=checkpointer,
                       retriever=...).run(lease)
        state = await run.start(request)          # or run.state()
        while not state.finished:
            if state.pause is not None:
                state = await run.answer(state.pause, ask_the_user(state.pause))
            else:                                 # a step stopped (killed process, error)
                state = await run.proceed()

``on_update`` (:meth:`Pipeline.run`) is called with each node's name and update as the
node finishes, for progress output.

Budgets
-------
:class:`~studio.budgets.RunBudgets` (``Pipeline.budgets``) holds the run's ceilings and
each stage's (defaults: :data:`~studio.budgets.STAGE_BUDGETS`, one place). Every stage step
runs its model calls inside a scope for its stage under one for the run, both read from
the run's ledger; a step stopped by a ceiling raises
:class:`~studio.budgets.BudgetStopped` and writes nothing, so the run stays at its last
checkpoint and a resume with a higher ceiling (``Pipeline(max_dollars=...)``, which
overrides the state's ``max_dollars`` for this process) continues it. The ``run_budget``
node between the storyboard approval and the keyframes stage checks the run's and the
keyframes stage's ceilings before any image and writes the effective dollar ceiling into
``max_dollars``; inside the stage the same ceilings are checked before every image and
every subject or revision call, and a trip there is a resumable ``BudgetStopped`` too
(images already made come back from the job table at $0; see
:mod:`studio.stages.keyframes`). The audio, clips and assemble nodes open the same two
scopes for their stage when they start (a reached ceiling stops them before anything
runs) and the job runner checks them before every media job (:mod:`studio.stages.media`).

Retrieval for a run
-------------------
:class:`RunIndex` is the research stage's index for one run: the bundled corpus from one
store (only its library documents) and the user's reference material from another store,
restricted to the source ids of this run's own files (``reference_source_ids``), so one run never
retrieves another run's uploads and user files never enter the corpus index.

Accounting
----------
Every model call of every stage goes through ``ledger`` (attached to ``model`` here;
attaching a ledger that :func:`kit.llm.factory.build_model` already attached shares its
hook, so nothing is counted twice) and through one :class:`~kit.runtime.TracingSink` on
``tracer``, whose trace id derives from the run id: every process of a run adds spans to
the same trace. ``event_sinks`` (e.g. a :class:`~kit.runtime.JsonlEventSink`, the CLI's
run event log) receive every stage's events too, and the keyframes stage's own (media
jobs, scores, acceptances, the storyboard approval), so trajectory evals can read them.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from opentelemetry.sdk.trace import TracerProvider

from kit.llm.adapters.base import ChatModel
from kit.llm.ledger import Ledger
from kit.llm.types import Effort
from kit.prompts import FilePromptSource, PromptSource
from kit.runtime import Budget, EventSink, ThreadBusyError, TracingSink, thread_lease
from studio.budgets import STAGE_BUDGETS, RunBudgets
from studio.media.assembly import AssemblyProvider
from studio.media.jobs import JobRunner
from studio.rag import ChunkIndex, Hit, Retriever, SearchFilter
from studio.scoring import GateConfig, KeyframeScorer
from studio.stages.assemble import AssembleChannels, AssembleResult, AssembleStage
from studio.stages.audio import AudioChannels, AudioResult, AudioStage, MusicModel, SpeechModel
from studio.stages.clips import ClipsChannels, ClipsResult, ClipsStage, VideoConfig, VideoModel
from studio.stages.interview import (
    DEFAULT_MAX_QUESTIONS,
    PROMPT_DIR,
    QUESTION_INTERRUPT_TYPE,
    InterviewResult,
    InterviewStage,
    pending_question,
)
from studio.stages.keyframes import STAGE as KEYFRAMES_STAGE
from studio.stages.keyframes import (
    ImageModel,
    KeyframesChannels,
    KeyframesConfig,
    KeyframesStage,
    KeyframesWork,
)
from studio.stages.plot import PlotChannels, PlotResult, PlotStage
from studio.stages.research import (
    ResearchChannels,
    ResearchMode,
    ResearchResult,
    ResearchStage,
    research_mode,
)
from studio.stages.script import ScriptChannels, ScriptResult, ScriptStage
from studio.stages.storyboard import StoryboardChannels, StoryboardResult, StoryboardStage

__all__ = [
    "ASSEMBLE",
    "AUDIO",
    "CLIPS",
    "DEFAULT_RESEARCH_MODE",
    "INTERVIEW",
    "PLOT",
    "RESEARCH",
    "RUN_BUDGET",
    "KeyframesSetup",
    "MediaSetup",
    "Pause",
    "Pipeline",
    "PipelineRun",
    "PipelineState",
    "PipelineStateError",
    "RunIndex",
    "RunLease",
    "RunState",
    "hold_run",
    "pending_pause",
    "run_config",
    "run_retriever",
]

DEFAULT_RESEARCH_MODE: ResearchMode = "agent"
"""The research mode of a new run (``PipelineRun.start``, the CLI's ``--research``, the
web API's run start): the research agent, chosen on a rule stated before measuring it
(``docs/research-agent.md``)."""

INTERVIEW = "interview"
RESEARCH = "research"
PLOT = "plot"
RUN_BUDGET = "run_budget"
AUDIO = "audio"
CLIPS = "clips"
ASSEMBLE = "assemble"
"""Node names (the script stage's are ``script_write`` and ``script_review``; the
storyboard stage's ``storyboard_bible``, ``storyboard_shots``, ``storyboard_merge`` and
``storyboard_review``; ``run_budget`` precedes the keyframes stage's nodes; ``audio``,
``clips`` and ``assemble`` follow them, one node per stage)."""


class PipelineState(
    ResearchChannels,
    PlotChannels,
    ScriptChannels,
    StoryboardChannels,
    KeyframesChannels,
    AudioChannels,
    ClipsChannels,
    AssembleChannels,
    total=False,
):
    """The pipeline's checkpointed channels (JSON values only)."""

    run_id: str
    request: str
    """The user's request, verbatim."""
    model: str
    """``provider/model`` the run was started with (empty when not given)."""
    files: str
    """Absolute directory of the run's local files (empty when not given)."""
    max_dollars: str
    """The run's dollar ceiling as a decimal string (empty: none)."""
    interview_request: str
    """The interview's input (the request)."""
    interview_result: dict[str, Any] | None
    """:class:`~studio.stages.interview.InterviewResult` as JSON."""


RECURSION_LIMIT = 10_000
"""Graph steps one call of :class:`PipelineRun` may run (LangGraph's default, 25, is less
than the keyframes loop takes for a long storyboard: one step per phase and revision)."""


class PipelineStateError(RuntimeError):
    """A call does not fit the run's state: starting a run id that exists, continuing
    one that does not, answering while not paused, or using a released lease."""


def run_config(run_id: str) -> Any:
    """The LangGraph config of a run (its thread is the run id)."""
    return {"configurable": {"thread_id": run_id}}


# =========================================================================== pauses


@dataclass(frozen=True)
class Pause:
    """What a paused run waits for. ``type`` is the interrupt payload's ``"type"``."""

    type: str
    interrupt_id: str
    value: Mapping[str, Any]
    _command: Callable[[Any], Command[Any]] | None = field(default=None, repr=False, compare=False)

    def resume(self, answer: Any) -> Command[Any]:
        """The command answering exactly this interrupt (addressed by its id)."""
        if self._command is not None:
            return self._command(answer)
        return Command(resume={self.interrupt_id: answer})


async def pending_pause(graph: Any, config: Any) -> Pause | None:
    """The pause the pipeline run in ``config`` waits at, or ``None`` (see "Pauses")."""
    question = await pending_question(graph, config)
    if question is not None:
        return Pause(
            type=QUESTION_INTERRUPT_TYPE,
            interrupt_id=question.interrupt_id,
            value=question.question.model_dump(mode="json"),
            _command=question.resume,
        )
    snapshot = await graph.aget_state(config)
    for pending in snapshot.interrupts:
        value = pending.value
        if not isinstance(value, dict) or value.get("type") == QUESTION_INTERRUPT_TYPE:
            continue  # interview questions: only pending_question() is authoritative
        # Current only for a flat node of this graph (see the module docstring).
        return Pause(type=str(value.get("type", "")), interrupt_id=pending.id, value=value)
    return None


# =========================================================================== state


@dataclass(frozen=True)
class RunState:
    """Where a run stands, read from the checkpoint."""

    run_id: str
    values: Mapping[str, Any]
    pause: Pause | None
    finished: bool
    """The graph reached ``END``."""

    @property
    def exists(self) -> bool:
        return bool(self.values)

    @property
    def stopped(self) -> bool:
        """Started, not finished, not paused: a step stopped (killed process, model
        error); :meth:`PipelineRun.proceed` continues it."""
        return self.exists and not self.finished and self.pause is None

    @property
    def request(self) -> str:
        return str(self.values.get("request") or "")

    @property
    def model(self) -> str:
        return str(self.values.get("model") or "")

    @property
    def files(self) -> str:
        return str(self.values.get("files") or "")

    @property
    def interview(self) -> InterviewResult | None:
        raw = self.values.get("interview_result")
        return InterviewResult.model_validate(raw) if raw else None

    @property
    def research(self) -> ResearchResult | None:
        raw = self.values.get("research_result")
        return ResearchResult.model_validate(raw) if raw else None

    @property
    def plot(self) -> PlotResult | None:
        raw = self.values.get("plot_result")
        return PlotResult.model_validate(raw) if raw else None

    @property
    def script(self) -> ScriptResult | None:
        """The approved script (set once the human approves)."""
        raw = self.values.get("script_result")
        return ScriptResult.model_validate(raw) if raw else None

    @property
    def storyboard(self) -> StoryboardResult | None:
        """The approved storyboard (set once the human approves)."""
        raw = self.values.get("storyboard_result")
        return StoryboardResult.model_validate(raw) if raw else None

    @property
    def keyframes(self) -> KeyframesWork | None:
        """The keyframes stage's result (set once it is done)."""
        raw = self.values.get("keyframes_result")
        return KeyframesWork.model_validate(raw) if raw else None

    @property
    def audio(self) -> AudioResult | None:
        """The audio stage's result (narration, timing, music)."""
        raw = self.values.get("audio_result")
        return AudioResult.model_validate(raw) if raw else None

    @property
    def clips(self) -> ClipsResult | None:
        raw = self.values.get("clips_result")
        return ClipsResult.model_validate(raw) if raw else None

    @property
    def assembly(self) -> AssembleResult | None:
        """The finished short (path, manifest, measured duration), once assembled."""
        raw = self.values.get("assemble_result")
        return AssembleResult.model_validate(raw) if raw else None

    @property
    def max_dollars(self) -> str:
        return str(self.values.get("max_dollars") or "")

    @property
    def research_mode(self) -> ResearchMode:
        """The run's research mode (``"fixed"`` for a run that recorded none)."""
        return research_mode(self.values)


# =========================================================================== the lease


class RunLease:
    """Proof that this runner holds a run (from :func:`hold_run`); ``held`` turns False
    when the ``async with`` block ends."""

    def __init__(self, checkpointer: Any, run_id: str) -> None:
        self.checkpointer = checkpointer
        self.run_id = run_id
        self.held = True


_HELD: set[tuple[int, str]] = set()
"""Runs held in this process, by (checkpointer, run id)."""


@asynccontextmanager
async def hold_run(checkpointer: Any, run_id: str) -> AsyncIterator[RunLease]:
    """Hold ``run_id`` for one runner for the block: raises ``ThreadBusyError`` while
    another process (the checkpointer's lease) or another block in this process has it."""
    key = (id(checkpointer), run_id)
    if key in _HELD:
        raise ThreadBusyError(f"run {run_id!r} is already held in this process")
    _HELD.add(key)
    lease = RunLease(checkpointer, run_id)
    try:
        async with thread_lease(checkpointer, run_id):
            yield lease
    finally:
        lease.held = False
        _HELD.discard(key)


# =========================================================================== retrieval


@dataclass(frozen=True)
class RunIndex:
    """A :class:`~studio.rag.ChunkIndex` for one run (see "Retrieval for a run"): the
    library documents of ``corpus`` plus, from ``user``, only the documents in
    ``references``.

    A search without a ``user_supplied`` filter returns both: dense hits merged by cosine
    similarity (the same embedding model, so comparable), lexical hits interleaved by
    rank (BM25 scores from two collections are not comparable)."""

    corpus: ChunkIndex
    user: ChunkIndex
    references: tuple[str, ...] = ()

    def _filters(self, filters: SearchFilter | None) -> tuple[SearchFilter | None, ...]:
        """(corpus filter, user filter); ``None`` in a slot: do not search that store."""
        wanted = filters.user_supplied if filters is not None else None
        ids = filters.source_ids if filters is not None else None
        corpus = None if wanted is True else replace(filters or SearchFilter(), user_supplied=False)
        allowed = tuple(s for s in self.references if ids is None or s in ids)
        user = (
            None
            if wanted is False or not allowed
            else SearchFilter(user_supplied=True, source_ids=allowed)
        )
        return corpus, user

    async def _both(
        self, method: str, query: str, limit: int, filters: SearchFilter | None
    ) -> tuple[list[Hit], list[Hit]]:
        corpus_filter, user_filter = self._filters(filters)
        corpus = (
            await getattr(self.corpus, method)(query, limit, corpus_filter)
            if corpus_filter is not None
            else []
        )
        user = (
            await getattr(self.user, method)(query, limit, user_filter)
            if user_filter is not None
            else []
        )
        return corpus, user

    async def dense_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        corpus, user = await self._both("dense_search", query, limit, filters)
        return sorted([*corpus, *user], key=lambda h: -h.score)[:limit]

    async def lexical_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        corpus, user = await self._both("lexical_search", query, limit, filters)
        merged: list[Hit] = []
        for i in range(max(len(corpus), len(user))):
            merged += [lst[i] for lst in (corpus, user) if i < len(lst)]
        return merged[:limit]


def run_retriever(
    corpus: ChunkIndex, user: ChunkIndex, references: Sequence[str], reranker: Any
) -> Retriever:
    """The research stage's retriever for one run (``reranker``: a
    :class:`~studio.rag.Reranker`, or None)."""
    return Retriever(RunIndex(corpus, user, tuple(references)), reranker)


# =========================================================================== pipeline


Update = Callable[[str, Mapping[str, Any]], None]
"""Progress callback: (node name, the node's state update)."""


@dataclass(frozen=True)
class KeyframesSetup:
    """What the keyframes stage runs on besides the LLM (see
    :class:`~studio.stages.keyframes.KeyframesStage`)."""

    images: ImageModel
    scorer: KeyframeScorer
    runner: JobRunner
    gate: GateConfig | None = None
    config: KeyframesConfig | None = None
    release_llm: Callable[[], Any] | None = None
    """Frees the LLM's GPU memory (an async callable), e.g. Ollama ``keep_alive: 0``."""
    progress: Callable[[str], None] | None = None


@dataclass(frozen=True)
class MediaSetup:
    """What the media tail (audio, clips, assemble) runs on; see
    :mod:`studio.stages.audio`, :mod:`studio.stages.clips`, :mod:`studio.stages.assemble`."""

    speech: SpeechModel
    music: MusicModel | None
    """None: narration only (no music model)."""
    ken_burns: VideoModel
    assembler: AssemblyProvider
    runner: JobRunner
    paid_video: VideoModel | None = None
    """A paid image-to-video model, used only for shots whose keyframe passed the gate."""
    video: VideoConfig | None = None
    release_llm: Callable[[], Any] | None = None
    progress: Callable[[str], None] | None = None


class Pipeline:
    """The studio pipeline on ``model``: every stage's calls are recorded by ``ledger``
    and traced through ``tracer``; research searches with ``retriever`` (see the module
    docstring)."""

    def __init__(
        self,
        model: ChatModel,
        *,
        ledger: Ledger,
        tracer: TracerProvider,
        checkpointer: Any,
        retriever: Retriever,
        prompts: PromptSource | None = None,
        effort: Effort | None = None,
        max_questions: int = DEFAULT_MAX_QUESTIONS,
        keyframes: KeyframesSetup | None = None,
        media: MediaSetup | None = None,
        event_sinks: Sequence[EventSink] = (),
        max_dollars: Decimal | None = None,
        stage_budgets: Mapping[str, Budget] | None = None,
    ) -> None:
        """``effort``: reasoning effort of the stages' calls (``"none"`` keeps a thinking
        local model from spending its output budget on reasoning). ``keyframes``: the
        image model, scorers and job runner of the keyframes stage (None: the pipeline
        ends at the storyboard approval). ``media``: the media tail's models (None: the
        pipeline ends after the keyframes; needs ``keyframes``). ``event_sinks``: see
        "Accounting".
        ``max_dollars``: the run's dollar ceiling for this process (None: the one the run
        recorded); ``stage_budgets``: per-stage ceilings (None:
        :data:`~studio.budgets.STAGE_BUDGETS`); see "Budgets"."""
        self.model = model
        self.ledger = ledger
        ledger.attach(model)
        self.budgets = RunBudgets(
            ledger,
            stages=dict(stage_budgets if stage_budgets is not None else STAGE_BUDGETS),
            max_dollars=max_dollars,
        )
        self.tracing = TracingSink(tracer, ledger=ledger)
        self.event_sinks = tuple(event_sinks)
        self.sinks = (self.tracing, *self.event_sinks)
        self.checkpointer = checkpointer
        source = prompts if prompts is not None else FilePromptSource(PROMPT_DIR)
        common: dict[str, Any] = {
            "prompts": source,
            "effort": effort,
            "sinks": self.sinks,
            "budgets": self.budgets,
        }
        self.interview = InterviewStage(model, max_questions=max_questions, **common)
        self.research = ResearchStage(retriever, model, **common)
        self.plot = PlotStage(model, **common)
        self.script = ScriptStage(model, event_sinks=self.event_sinks, **common)
        self.storyboard = StoryboardStage(model, event_sinks=self.event_sinks, **common)
        self.keyframes = (
            KeyframesStage(
                model,
                images=keyframes.images,
                scorer=keyframes.scorer,
                runner=keyframes.runner,
                gate=keyframes.gate,
                config=keyframes.config,
                prompts=source,
                effort=effort,
                sinks=self.sinks,
                event_sinks=self.event_sinks,
                release_llm=keyframes.release_llm,
                progress=keyframes.progress,
                budgets=self.budgets,
            )
            if keyframes is not None
            else None
        )
        self.audio: AudioStage | None = None
        self.clips: ClipsStage | None = None
        self.assemble: AssembleStage | None = None
        if media is not None and keyframes is not None:
            tail: dict[str, Any] = {
                "runner": media.runner,
                "budgets": self.budgets,
                "event_sinks": self.event_sinks,
                "progress": media.progress,
            }
            self.audio = AudioStage(
                speech=media.speech, music=media.music, release_llm=media.release_llm, **tail
            )
            self.clips = ClipsStage(
                ken_burns=media.ken_burns, paid=media.paid_video, config=media.video, **tail
            )
            self.assemble = AssembleStage(assembler=media.assembler, **tail)
        self.graph = self.builder().compile(checkpointer=checkpointer)

    def builder(self) -> StateGraph[Any, Any, Any, Any]:
        g: StateGraph[Any, Any, Any, Any] = StateGraph(PipelineState)
        g.add_node(INTERVIEW, self.interview.as_node())
        g.add_node(RESEARCH, self.research.as_node())
        g.add_node(PLOT, self.plot.as_node())
        after = END
        if self.keyframes is not None:
            then = END
            if self.audio is not None and self.clips is not None and self.assemble is not None:
                g.add_node(AUDIO, self.audio.node)
                g.add_node(CLIPS, self.clips.node)
                g.add_node(ASSEMBLE, self.assemble.node)
                g.add_edge(AUDIO, CLIPS)
                g.add_edge(CLIPS, ASSEMBLE)
                g.add_edge(ASSEMBLE, END)
                then = AUDIO
            g.add_node(RUN_BUDGET, self._run_budget)
            g.add_edge(RUN_BUDGET, self.keyframes.add_to(g, then=then))
            after = RUN_BUDGET
        storyboard_entry = self.storyboard.add_to(g, then=after)
        script_entry = self.script.add_to(g, then=storyboard_entry)
        g.add_edge(START, INTERVIEW)
        g.add_conditional_edges(INTERVIEW, _after_interview, [RESEARCH, END])
        g.add_edge(RESEARCH, PLOT)
        g.add_edge(PLOT, script_entry)
        return g

    async def _run_budget(self, state: PipelineState) -> dict[str, Any]:
        """Before the keyframes stage: stop (typed, resumable) if the run's or the stage's
        ceiling is reached; record the effective dollar ceiling for the stage to read."""
        self.budgets.scope(state, KEYFRAMES_STAGE)  # raises BudgetStopped
        ceiling = self.budgets.ceiling(state)
        return {"max_dollars": str(ceiling) if ceiling is not None else ""}

    async def state(self, run_id: str) -> RunState:
        """The run's state, read from the checkpoint (needs no lease)."""
        config = run_config(run_id)
        snapshot = await self.graph.aget_state(config)
        values = dict(snapshot.values or {})
        pause = await pending_pause(self.graph, config) if values else None
        finished = bool(values) and not snapshot.next and pause is None
        return RunState(run_id=run_id, values=values, pause=pause, finished=finished)

    def run(self, lease: RunLease, *, on_update: Update | None = None) -> PipelineRun:
        """The run ``lease`` holds (taken with :func:`hold_run` on this checkpointer)."""
        if lease.checkpointer is not self.checkpointer:
            raise ValueError("the lease was taken on another checkpointer")
        return PipelineRun(self, lease, on_update=on_update)


def _after_interview(state: Mapping[str, Any]) -> str:
    raw = state.get("interview_result")
    complete = bool(raw) and InterviewResult.model_validate(raw).brief is not None
    return RESEARCH if complete else END


class PipelineRun:
    """A held run; each call runs the graph until the next pause, the end, or an error
    (the run then keeps its last checkpoint)."""

    def __init__(
        self, pipeline: Pipeline, lease: RunLease, *, on_update: Update | None = None
    ) -> None:
        self.pipeline = pipeline
        self.lease = lease
        self.run_id = lease.run_id
        # each keyframes phase (and each prompt revision) is one step of the graph
        self.config: Any = {**run_config(lease.run_id), "recursion_limit": RECURSION_LIMIT}
        self.on_update = on_update

    async def state(self) -> RunState:
        return await self.pipeline.state(self.run_id)

    async def start(
        self,
        request: str,
        *,
        model: str = "",
        files: str = "",
        reference_source_ids: Sequence[str] = (),
        max_dollars: str = "",
        research_mode: ResearchMode = DEFAULT_RESEARCH_MODE,
    ) -> RunState:
        """Start the run on ``request`` (``model``, ``files``, ``reference_source_ids``,
        ``max_dollars``, ``research_mode``: recorded in the state, see the module
        docstring)."""
        if research_mode not in ("fixed", "agent"):
            raise ValueError(f"unknown research mode {research_mode!r}: use 'fixed' or 'agent'")
        if not request.strip():
            raise ValueError("the request is empty")
        if (await self.state()).exists:
            raise PipelineStateError(f"run {self.run_id!r} already exists; resume it")
        payload: PipelineState = {
            "run_id": self.run_id,
            "request": request,
            "model": model,
            "files": files,
            "reference_source_ids": list(reference_source_ids),
            "max_dollars": max_dollars,
            "research_mode": research_mode,
            "interview_request": request,
        }
        return await self._invoke(payload)

    async def answer(self, pause: Pause, answer: Any) -> RunState:
        """Answer ``pause`` (the current one, from :meth:`state`) and run on."""
        current = await self.state()
        if current.pause is None or current.pause.interrupt_id != pause.interrupt_id:
            raise PipelineStateError(f"run {self.run_id!r} is not waiting at that pause")
        return await self._invoke(pause.resume(answer))

    async def proceed(self) -> RunState:
        """Continue a stopped step (no pause pending) from the last checkpoint; a
        finished run is returned as it is."""
        current = await self.state()
        if not current.exists:
            raise PipelineStateError(f"no run {self.run_id!r} in the checkpointer")
        if current.pause is not None:
            raise PipelineStateError(
                f"run {self.run_id!r} waits for an answer ({current.pause.type})"
            )
        if current.finished:
            return current
        return await self._invoke(None)

    async def _invoke(self, payload: Any) -> RunState:
        if not self.lease.held:
            raise PipelineStateError(f"the lease on run {self.run_id!r} was released")
        async for chunk in self.pipeline.graph.astream(
            payload, self.config, durability="sync", stream_mode="updates"
        ):
            if self.on_update is None:
                continue
            for node, update in chunk.items():
                if node != "__interrupt__" and isinstance(update, Mapping):
                    self.on_update(node, update)
        return await self.state()
