"""Research stage: retrieve reference passages for a validated brief, numbered once for the run.

The plan's step 2: retrieval from the bundled library of public-domain screenwriting,
genre and cinematography notes plus the user's own reference material
(:mod:`studio.rag`: hybrid dense + BM25 search, reciprocal-rank fusion, cross-encoder
rerank), with citations carried into the script stage.

What it does
------------
No model call: the queries are built from the brief by code (:func:`research_queries`),
one search each with the existing :class:`~studio.rag.Retriever`:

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
run, ``references`` is not run.

Each query contributes its best passage that an earlier query did not already take (so a
passage found twice takes one slot), at most :data:`MAX_PASSAGES` in all (fewer when the
run has no reference files or nothing matches). Each passage's text is trimmed to
:data:`MAX_PASSAGE_CHARS` at a word boundary, so the passages fit a 4,096-token model
together with the brief, the outline and a script.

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
``interview_result`` (a complete interview, see :mod:`studio.stages.common`) and,
optionally, ``reference_source_ids``: the source ids of the user's reference files for
this run, as ingested (``load_reference_file(...).source_id``, ``"user:<name>"``). The
user-material search is restricted to these ids; when the key is absent or empty, that
search is skipped (another run's files are never searched).
State out: ``research_result`` (:class:`ResearchResult` as JSON). The node has no pause and no model
call, so re-running it after a crash costs one round of searches.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict

from kit.runtime import new_id
from studio.rag import Passage, Retriever, SearchFilter, render_passages
from studio.schemas import CreativeBrief, SourcePassage
from studio.stages.common import brief_from_state

__all__ = [
    "MAX_PASSAGES",
    "MAX_PASSAGE_CHARS",
    "STAGE",
    "ResearchChannels",
    "ResearchQuery",
    "ResearchResult",
    "ResearchStage",
    "ResearchState",
    "research_queries",
]

STAGE = "research"
MAX_PASSAGES = 4
MAX_PASSAGE_CHARS = 1000
"""About 250 tokens of English prose per passage: four passages take about 1,000."""
_CANDIDATES_PER_QUERY = MAX_PASSAGES
"""Results fetched per query, so a query whose best hits were already taken still
contributes one."""


class ResearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Literal["request", "references", "style", "structure"]
    text: str
    user_references_only: bool = False
    source_ids: list[str] = []
    """For ``references``: the run's reference files searched."""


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


class ResearchChannels(TypedDict, total=False):
    """The pipeline channels of the research node: the one it writes, and the run's
    reference files it reads (optional)."""

    research_result: dict[str, Any] | None
    reference_source_ids: list[str]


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


class ResearchStage:
    """Retrieval for a brief with ``retriever`` (see the module docstring)."""

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever

    async def research(
        self,
        brief: CreativeBrief,
        *,
        run_id: str | None = None,
        reference_source_ids: Sequence[str] = (),
    ) -> ResearchResult:
        """``reference_source_ids``: the run's reference files (see the module docstring)."""
        queries = research_queries(brief, reference_source_ids)
        taken: dict[str, tuple[Passage, ResearchQuery]] = {}
        for query in queries:
            if len(taken) >= MAX_PASSAGES:
                break
            filters = (
                SearchFilter(user_supplied=True, source_ids=tuple(query.source_ids))
                if query.user_references_only
                else SearchFilter(user_supplied=False)
            )
            found = await self.retriever.search(
                query.text, k=_CANDIDATES_PER_QUERY, filters=filters
            )
            fresh = next((p for p in found if p.chunk_id not in taken), None)
            if fresh is not None:
                taken[fresh.chunk_id] = (fresh, query)
        shown = [
            replace(passage, rank=number, text=_trim(passage.text))
            for number, (passage, _) in enumerate(taken.values(), start=1)
        ]
        sources = [
            _source(number, passage, query.text)
            for number, (passage, (_, query)) in enumerate(
                zip(shown, taken.values(), strict=True), start=1
            )
        ]
        return ResearchResult(
            run_id=run_id or new_id("run-"),
            queries=queries,
            passages=sources,
            rendered=render_passages(shown),
        )

    def as_node(self) -> Any:
        """The stage as a node function for a pipeline graph (see the module docstring)."""

        async def research(state: ResearchState) -> dict[str, Any]:
            brief = brief_from_state(state)
            result = await self.research(
                brief,
                run_id=state.get("run_id"),
                reference_source_ids=state.get("reference_source_ids") or (),
            )
            return {"research_result": result.model_dump(mode="json")}

        return research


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
