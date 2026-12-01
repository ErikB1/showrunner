"""Research stage: retrieve reference passages for a validated brief, numbered once for the run.

The plan's step 2: retrieval from the bundled library of public-domain screenwriting,
genre and cinematography notes plus the user's own reference material
(:mod:`studio.rag`: hybrid dense + BM25 search, reciprocal-rank fusion, cross-encoder
rerank), with citations carried into the script stage. Two modes, the same retrieval and
the same :class:`ResearchResult`, so the plot and script stages do not depend on the mode:

``fixed``
    No model call: the queries are built from the brief by code (:func:`research_queries`).
    The default of :meth:`ResearchStage.research` and of a run state without a mode.
``agent``
    A tool-using agent writes its own searches, reads the passages and keeps the ones that
    fit (:mod:`studio.stages.research_agent`); code then applies the guarantee and the
    top-up below. The pipeline's default for a new run
    (:data:`studio.graph.DEFAULT_RESEARCH_MODE`).

Fixed mode
----------
One search each with the existing :class:`~studio.rag.Retriever`:

==============  =======================================================  ==============
query           text                                                     searches
==============  =======================================================  ==============
``request``     the user's request, verbatim                             the library
``references``  the same (only when ``reference_source_ids`` is set)     this run's
                                                                         reference files
``style``       tone and style references + "visual style, lighting,     the library
                camera"
``structure``   "structure of a short film of N seconds: ..."            the library
==============  =======================================================  ==============

The index is shared by every run, so user material is reached only through
``references``, restricted to this run's files: the library searches exclude user
material (``SearchFilter(user_supplied=False)``), and with no reference files for the
run, ``references`` is not run. What comes back is filtered again in code (no user passage
from a library search, only this run's files from ``references``), so this holds even
for a retriever that ignores filters.

Each query contributes its best passage that an earlier query did not already take (so a
passage found twice takes one slot), at most :data:`MAX_PASSAGES` in all (fewer when the
run has no reference files or nothing matches). Each passage's text is trimmed to
:data:`MAX_PASSAGE_CHARS` at a word boundary, so the passages fit a 4,096-token model
together with the brief, the outline and a script.

Agent mode
----------
The agent (prompt ``research/agent``) keeps at most 4 passages, at most 2 from the user's
files (caps and tools: :mod:`studio.stages.research_agent`). Whatever it kept, and
however it stopped, code then completes the result:

1. **The guarantee.** If the run has reference files and the agent kept none of them, the
   best passage of the fixed ``references`` query (this run's files only) is added.
2. **The top-up.** If the agent kept fewer than 2 library passages, the fixed library
   queries (``request``, ``style``, ``structure``, in that order) each add their best
   fresh passage until there are :data:`MAX_PASSAGES` in all.
3. **Order.** Kept passages first (in keep order), then the top-up passages, then the
   guarantee's passage; trimmed, numbered and rendered once, as in fixed mode.

So an agent that keeps nothing gives today's fixed result (with reference files: the same
set, the user passage last). :attr:`ResearchResult.agent` records the run
(:class:`AgentResearch`: searches, kept passages with their reasons, how it stopped, what
code added); the reasons and the agent's final answer never reach a later prompt.

When the stage's or the run's ceiling is already reached as the node starts, the agent is
skipped (``stop_reason="skipped: budget"``) and the fixed result is returned; a ceiling
reached during the loop stops it with a typed reason. The stage never raises
:class:`~studio.budgets.BudgetStopped`: its fallback costs nothing.

Numbering
---------
``studio.rag.render_passages`` numbers passages from 1 on every call, so the stage
collects every query's passages first and renders them **once**:
:attr:`ResearchResult.rendered` is the one ``<reference_material>`` block every later
prompt of the run uses, and :attr:`SourcePassage.number` is each passage's ``[n]`` in it.
The script cites those numbers, and code checks them against this list
(:func:`studio.schemas.citation_problems`).

In a pipeline
-------------
``parent.add_node("research", stage.as_node())``. State in: ``run_id``,
``interview_result`` (a complete interview, see :mod:`studio.stages.common`),
optionally ``reference_source_ids`` (the source ids of the user's reference files for
this run, as ingested: ``load_reference_file(...).source_id``, ``"user:<name>"``; the
user-material search is restricted to these ids, and when the key is absent or empty it
is skipped, so another run's files are never searched) and ``research_mode``
(``"fixed"`` or ``"agent"``; missing: ``"fixed"``, so a run started before the option
existed resumes unchanged).
State out: ``research_result`` (:class:`ResearchResult` as JSON). The node has no pause.
Re-running it after a crash costs one round of searches in fixed mode; in agent mode it
runs the agent again (up to 8 model calls), and once the stage's turn ceiling is reached
a re-run returns the fixed result.

Accounting (agent mode)
-----------------------
The node opens ``budgets.scope(state, "research", check=False)`` and runs the agent with
``RunContext(run_id=..., stage="research", labels=prompt.labels(), budget_parent=scope)``,
so its requests carry the run id, ``stage: research`` and the prompt's name and version,
and the ledger prices them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict

from kit.llm.adapters.base import ChatModel
from kit.llm.types import Effort, Usage
from kit.prompts import FilePromptSource, PromptSource
from kit.runtime import BudgetScope, EventSink, new_id
from studio.budgets import RunBudgets
from studio.rag import Passage, Retriever, SearchFilter, render_passages
from studio.schemas import CreativeBrief, SourcePassage
from studio.stages.common import brief_from_state
from studio.stages.research_agent import (
    MAX_KEPT,
    MAX_REFERENCE_SEARCHES,
    MAX_SEARCHES,
    AgentPick,
    allowed,
    brief_view,
    run_research_agent,
)

__all__ = [
    "AGENT_PROMPT",
    "MAX_PASSAGES",
    "MAX_PASSAGE_CHARS",
    "MIN_LIBRARY_PASSAGES",
    "PROMPT_DIR",
    "STAGE",
    "AgentKept",
    "AgentResearch",
    "AgentSearch",
    "ResearchChannels",
    "ResearchMode",
    "ResearchQuery",
    "ResearchResult",
    "ResearchStage",
    "ResearchState",
    "research_mode",
    "research_queries",
]

STAGE = "research"
PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
AGENT_PROMPT = "research/agent"
MAX_PASSAGES = 4
MAX_PASSAGE_CHARS = 1000
"""About 250 tokens of English prose per passage: four passages take about 1,000."""
MIN_LIBRARY_PASSAGES = 2
"""Agent mode: fewer kept library passages than this start the top-up."""
_CANDIDATES_PER_QUERY = MAX_PASSAGES
"""Results fetched per query, so a query whose best hits were already taken still
contributes one."""

ResearchMode = Literal["fixed", "agent"]


class ResearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Literal["request", "references", "style", "structure", "agent"]
    """``agent``: a search the research agent wrote."""
    text: str
    user_references_only: bool = False
    source_ids: list[str] = []
    """For ``references`` (and an agent search of the references): the run's reference
    files searched."""


class AgentSearch(BaseModel):
    """One search of the research agent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str
    scope: Literal["library", "references"]
    turn: int = 0
    """The model turn (1-based) that issued it."""


class AgentKept(BaseModel):
    """One passage the research agent kept."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    number: int
    """Its ``[n]`` in :attr:`ResearchResult.rendered`."""
    reason: str
    """The agent's reason (trace only, never in a later prompt)."""
    first_search: int
    """Index in :attr:`AgentResearch.searches` of the search that first showed it."""
    scope: Literal["library", "references"]


class AgentResearch(BaseModel):
    """How the research agent ran (agent mode only)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stop_reason: str
    """The loop's stop reason (``completed``, ``max_turns``, ``loop_detected``, ...), or
    ``skipped: budget``."""
    turns: int
    searches: list[AgentSearch]
    kept: list[AgentKept]
    topped_up: int
    """Passages the top-up added."""
    reference_added_by_code: bool
    """The guarantee added the run's best reference passage."""
    final_text: str
    """The agent's final answer, cut to 300 characters (trace only)."""
    usage: Usage
    model_calls: int
    """Model calls of the agent run (one per turn; the context policy makes no summary
    call)."""


class ResearchResult(BaseModel):
    """The passages retrieved for the run and their one rendering for prompts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    stage: Literal["research"] = STAGE
    queries: list[ResearchQuery]
    passages: list[SourcePassage]
    """Numbered 1..n in :attr:`rendered`'s order."""
    rendered: str
    """``render_passages`` of the passages: untrusted reference material, ``[n]`` numbers."""
    mode: ResearchMode = "fixed"
    agent: AgentResearch | None = None
    """Agent mode: the agent's run (None in fixed mode)."""


class ResearchChannels(TypedDict, total=False):
    """The pipeline channels of the research node: the one it writes, and the run's
    reference files and research mode it reads (optional)."""

    research_result: dict[str, Any] | None
    reference_source_ids: list[str]
    research_mode: str


class ResearchState(ResearchChannels, total=False):
    """Everything the research node reads and writes."""

    run_id: str
    interview_result: dict[str, Any] | None


def research_queries(
    brief: CreativeBrief, reference_source_ids: Sequence[str] = ()
) -> list[ResearchQuery]:
    """The searches for ``brief``, in priority order (see the module docstring); the
    ``references`` search only when the run has reference files."""
    style = ", ".join(brief.style_references)
    references = (
        [
            ResearchQuery(
                name="references",
                text=brief.request,
                user_references_only=True,
                source_ids=list(reference_source_ids),
            )
        ]
        if reference_source_ids
        else []
    )
    return [
        ResearchQuery(name="request", text=brief.request),
        *references,
        ResearchQuery(name="style", text=f"{brief.tone}; {style}: visual style, lighting, camera"),
        ResearchQuery(
            name="structure",
            text=(
                f"structure of a short film of {brief.duration_s} seconds: opening, "
                "development and ending"
            ),
        ),
    ]


@dataclass(frozen=True)
class _Pick:
    """A passage taken for the result, and the query text that found it."""

    passage: Passage
    query: str


def research_mode(state: Mapping[str, Any]) -> ResearchMode:
    """The run's research mode (missing: ``"fixed"``)."""
    mode = state.get("research_mode") or "fixed"
    if mode not in ("fixed", "agent"):
        raise ValueError(f"unknown research mode {mode!r}: use 'fixed' or 'agent'")
    return mode


class ResearchStage:
    """Retrieval for a brief with ``retriever`` (see the module docstring); agent mode
    runs on ``model``."""

    def __init__(
        self,
        retriever: Retriever,
        model: ChatModel | None = None,
        *,
        prompts: PromptSource | None = None,
        effort: Effort | None = None,
        sinks: Sequence[EventSink] = (),
        budgets: RunBudgets | None = None,
    ) -> None:
        """``model``: the agent's model (None: fixed mode only). ``effort``, ``sinks``,
        ``budgets``: as for the other stages (:class:`~studio.stages.plot.PlotStage`)."""
        self.retriever = retriever
        self.model = model
        self.effort: Effort | None = effort
        self.sinks = tuple(sinks)
        self.budgets = budgets
        source = prompts if prompts is not None else FilePromptSource(PROMPT_DIR)
        self.agent_prompt = source.get(AGENT_PROMPT) if model is not None else None

    async def research(
        self,
        brief: CreativeBrief,
        *,
        run_id: str | None = None,
        reference_source_ids: Sequence[str] = (),
        mode: ResearchMode = "fixed",
        budget: BudgetScope | None = None,
    ) -> ResearchResult:
        """``reference_source_ids``: the run's reference files; ``mode``: ``"fixed"`` or
        ``"agent"``; ``budget``: the stage's scope in agent mode (see the module
        docstring)."""
        run = run_id or new_id("run-")
        queries = research_queries(brief, reference_source_ids)
        if mode == "fixed":
            picks: dict[str, _Pick] = {}
            await self._collect(queries, picks, limit=MAX_PASSAGES)
            return _result(run, list(picks.values()), queries)
        if mode != "agent":
            raise ValueError(f"unknown research mode {mode!r}: use 'fixed' or 'agent'")
        return await self._agent(brief, run, tuple(reference_source_ids), queries, budget)

    async def _collect(
        self, queries: Sequence[ResearchQuery], picks: dict[str, _Pick], *, limit: int
    ) -> list[ResearchQuery]:
        """The fixed loop: each query adds its best passage not already in ``picks`` while
        ``picks`` holds fewer than ``limit``; returns the queries run."""
        ran: list[ResearchQuery] = []
        for query in queries:
            if len(picks) >= limit:
                break
            ran.append(query)
            if query.user_references_only:
                filters = SearchFilter(user_supplied=True, source_ids=tuple(query.source_ids))
                scope: Literal["library", "references"] = "references"
            else:
                filters = SearchFilter(user_supplied=False)
                scope = "library"
            found = await self.retriever.search(
                query.text, k=_CANDIDATES_PER_QUERY, filters=filters
            )
            fresh = next(
                (p for p in allowed(found, scope, query.source_ids) if p.chunk_id not in picks),
                None,
            )
            if fresh is not None:
                picks[fresh.chunk_id] = _Pick(fresh, query.text)
        return ran

    async def _agent(
        self,
        brief: CreativeBrief,
        run: str,
        references: tuple[str, ...],
        fixed: list[ResearchQuery],
        budget: BudgetScope | None,
    ) -> ResearchResult:
        if self.model is None or self.agent_prompt is None:
            raise ValueError("research agent mode needs a model: ResearchStage(retriever, model)")
        if budget is not None and budget.check() is not None:
            pick = AgentPick.skipped("skipped: budget")
        else:
            prompt = self.agent_prompt.render(
                brief=brief_view(brief),
                references=bool(references),
                max_kept=MAX_KEPT,
                max_searches=MAX_SEARCHES,
                max_reference_searches=MAX_REFERENCE_SEARCHES,
            )
            pick = await run_research_agent(
                self.model,
                self.retriever,
                prompt,
                run_id=run,
                reference_ids=references,
                effort=self.effort,
                sinks=self.sinks,
                budget=budget,
            )
        return await self.complete(run, pick, fixed, references)

    async def complete(
        self,
        run: str,
        pick: AgentPick,
        fixed: Sequence[ResearchQuery],
        references: Sequence[str] = (),
    ) -> ResearchResult:
        """The agent mode's result from the agent's ``pick``: the guarantee, the top-up on
        the ``fixed`` queries, the order (see the module docstring)."""
        kept = {k.passage.chunk_id: _Pick(k.passage, k.query) for k in pick.kept}
        queries = [
            ResearchQuery(
                name="agent",
                text=s.query,
                user_references_only=s.scope == "references",
                source_ids=list(references) if s.scope == "references" else [],
            )
            for s in pick.searches
        ]
        guarantee: dict[str, _Pick] = {}
        if references and not any(k.scope == "references" for k in pick.kept):
            reference_queries = [q for q in fixed if q.user_references_only]
            queries += await self._collect(reference_queries, guarantee, limit=1)
        topped: dict[str, _Pick] = {}
        if sum(1 for k in pick.kept if k.scope == "library") < MIN_LIBRARY_PASSAGES:
            library = [q for q in fixed if not q.user_references_only]
            room = MAX_PASSAGES - len(guarantee)
            taken = dict(kept)
            queries += await self._collect(library, taken, limit=room)
            topped = {c: p for c, p in taken.items() if c not in kept}
        ordered = [*kept.values(), *topped.values(), *guarantee.values()]
        numbers = {p.passage.chunk_id: n for n, p in enumerate(ordered, start=1)}
        agent = AgentResearch(
            stop_reason=pick.stop_reason,
            turns=pick.turns,
            searches=[
                AgentSearch(query=s.query, scope=s.scope, turn=t)
                for s, t in zip(pick.searches, pick.search_turns, strict=True)
            ],
            kept=[
                AgentKept(
                    number=numbers[k.passage.chunk_id],
                    reason=k.reason,
                    first_search=k.first_search,
                    scope=k.scope,
                )
                for k in pick.kept
            ],
            topped_up=len(topped),
            reference_added_by_code=bool(guarantee),
            final_text=pick.final_text,
            usage=pick.usage,
            model_calls=pick.turns,
        )
        return _result(run, ordered, queries, mode="agent", agent=agent)

    def as_node(self) -> Any:
        """The stage as a node function for a pipeline graph (see the module docstring)."""

        async def research(state: ResearchState) -> dict[str, Any]:
            brief = brief_from_state(state)
            mode = research_mode(state)
            scope = (
                self.budgets.scope(state, STAGE, check=False)
                if self.budgets is not None and mode == "agent"
                else None
            )
            result = await self.research(
                brief,
                run_id=state.get("run_id"),
                reference_source_ids=state.get("reference_source_ids") or (),
                mode=mode,
                budget=scope,
            )
            return {"research_result": result.model_dump(mode="json")}

        return research


def _result(
    run: str,
    picks: Sequence[_Pick],
    queries: Sequence[ResearchQuery],
    *,
    mode: ResearchMode = "fixed",
    agent: AgentResearch | None = None,
) -> ResearchResult:
    """Trim, number and render ``picks`` once."""
    shown = [
        replace(p.passage, rank=number, text=_trim(p.passage.text))
        for number, p in enumerate(picks, start=1)
    ]
    sources = [
        _source(number, passage, pick.query)
        for number, (passage, pick) in enumerate(zip(shown, picks, strict=True), start=1)
    ]
    return ResearchResult(
        run_id=run,
        queries=list(queries),
        passages=sources,
        rendered=render_passages(shown),
        mode=mode,
        agent=agent,
    )


def _trim(text: str) -> str:
    text = text.strip()
    if len(text) <= MAX_PASSAGE_CHARS:
        return text
    cut = text[: MAX_PASSAGE_CHARS - 1]
    space = cut.rfind(" ")
    if space > MAX_PASSAGE_CHARS // 2:
        cut = cut[:space]
    return cut.rstrip() + "…"


def _source(number: int, passage: Passage, query: str) -> SourcePassage:
    c = passage.citation
    return SourcePassage(
        number=number,
        chunk_id=passage.chunk_id,
        source_id=c.source_id,
        title=c.title,
        author=c.author,
        url=c.url,
        user_supplied=c.user_supplied,
        location=c.location,
        char_start=c.char_start,
        char_end=c.char_end,
        text=passage.text,
        query=query,
        rerank_score=passage.rerank_score,
    )
