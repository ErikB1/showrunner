"""The research stage on the RAG fakes: queries from the brief, passages collected across
queries and numbered once, the rendered block, trimming, the pipeline node."""

from __future__ import annotations

import re
from typing import Any

import pytest

from studio.rag import FakeReranker, Hit, Retriever, SearchFilter, render_passages
from studio.stages.common import BriefMissingError
from studio.stages.research import (
    MAX_PASSAGE_CHARS,
    MAX_PASSAGES,
    ResearchResult,
    ResearchStage,
    research_queries,
)
from tests.unit.studio.stage_fakes import (
    BRIEF,
    HITS,
    REFERENCES,
    MemoryIndex,
    interview_result,
    retriever,
)


def test_queries_come_from_the_brief() -> None:
    queries = research_queries(BRIEF, REFERENCES)
    assert [q.name for q in queries] == ["request", "references", "style", "structure"]
    assert queries[0].text == BRIEF.request
    assert queries[1].user_references_only
    assert queries[1].source_ids == REFERENCES
    assert "film noir" in queries[2].text
    assert "moody and wry" in queries[2].text
    assert "30 seconds" in queries[3].text
    # Without reference files for the run there is no user-material search.
    assert [q.name for q in research_queries(BRIEF)] == ["request", "style", "structure"]


class RecordingIndex(MemoryIndex):
    def __init__(self) -> None:
        super().__init__(HITS)
        self.filters: list[SearchFilter | None] = []

    async def dense_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        self.filters.append(filters)
        return await super().dense_search(query, limit, filters)


@pytest.mark.parametrize("ids", [None, []])
async def test_without_reference_files_no_user_material_is_searched(ids: Any) -> None:
    index = RecordingIndex()
    state: dict[str, Any] = {"run_id": "r", "interview_result": interview_result()}
    if ids is not None:
        state["reference_source_ids"] = ids
    out = await ResearchStage(Retriever(index, FakeReranker())).as_node()(state)
    result = ResearchResult.model_validate(out["research_result"])
    assert not any(p.user_supplied for p in result.passages)
    assert index.filters == [SearchFilter(user_supplied=False)] * 3
    assert "references" not in [q.name for q in result.queries]


async def test_reference_files_restrict_the_user_search_to_this_run() -> None:
    index = RecordingIndex()
    state = {
        "run_id": "r",
        "interview_result": interview_result(),
        "reference_source_ids": REFERENCES,
    }
    out = await ResearchStage(Retriever(index, FakeReranker())).as_node()(state)
    result = ResearchResult.model_validate(out["research_result"])
    users = [p.source_id for p in result.passages if p.user_supplied]
    assert users == ["user:moodboard.md"]  # never the other run's file
    assert SearchFilter(user_supplied=True, source_ids=("user:moodboard.md",)) in index.filters


async def test_passages_are_collected_across_queries_and_numbered_once() -> None:
    stage = ResearchStage(retriever())
    result = await stage.research(BRIEF, run_id="run-1", reference_source_ids=REFERENCES)
    assert result.run_id == "run-1"
    assert result.stage == "research"
    numbers = [p.number for p in result.passages]
    assert numbers == list(range(1, len(numbers) + 1))
    assert 1 <= len(numbers) <= MAX_PASSAGES
    chunk_ids = [p.chunk_id for p in result.passages]
    assert len(set(chunk_ids)) == len(chunk_ids)  # a passage found twice takes one slot
    # The user's reference material and the library both reach the writer.
    assert any(p.user_supplied for p in result.passages)
    assert any(not p.user_supplied for p in result.passages)
    # One rendering for the whole stage: [n] in the block is passages[n - 1].
    rendered = dict(re.findall(r'<passage n="(\d+)" source="([^"]+)"', result.rendered))
    assert rendered == {str(p.number): p.source_id for p in result.passages}
    assert result.rendered.count("<reference_material>") == 1
    for passage in result.passages:
        assert passage.text in result.rendered
        assert passage.query in {q.text for q in result.queries}


async def test_the_structure_query_contributes_a_passage() -> None:
    result = await ResearchStage(retriever()).research(BRIEF)
    assert "notes-short-form-structure" in [p.source_id for p in result.passages]
    structure = next(q for q in research_queries(BRIEF) if q.name == "structure")
    assert structure.text in [p.query for p in result.passages]
    assert result.run_id.startswith("run-")


async def test_long_passages_are_trimmed_and_the_citation_kept() -> None:
    long_hit = next(h for h in HITS if h.chunk_id == "aristotle-poetics#3")
    assert len(long_hit.text) > MAX_PASSAGE_CHARS
    result = await ResearchStage(retriever([long_hit])).research(BRIEF)
    [passage] = result.passages
    assert len(passage.text) <= MAX_PASSAGE_CHARS
    assert passage.text.endswith("…")
    assert long_hit.text.startswith(passage.text[:-1])
    assert (passage.char_start, passage.char_end) == (0, len(long_hit.text))
    assert passage.location == long_hit.citation.location


async def test_an_empty_index_gives_no_passages() -> None:
    result = await ResearchStage(retriever([])).research(BRIEF)
    assert result.passages == []
    assert result.rendered == render_passages([])


async def test_the_node_reads_the_interview_and_writes_research_result() -> None:
    node = ResearchStage(retriever()).as_node()
    out = await node({"run_id": "run-9", "interview_result": interview_result()})
    result = ResearchResult.model_validate(out["research_result"])
    assert result.run_id == "run-9"
    assert result.passages


@pytest.mark.parametrize("state", [{}, {"interview_result": None}])
async def test_the_node_needs_a_complete_interview(state: dict[str, Any]) -> None:
    with pytest.raises(BriefMissingError):
        await ResearchStage(retriever()).as_node()(state)


async def test_an_incomplete_interview_is_refused() -> None:
    raw = interview_result()
    incomplete = {
        **raw,
        "outcome": "incomplete",
        "brief": None,
        "missing": [{"field": "tone", "kind": "missing", "message": "tone: not given"}],
    }
    with pytest.raises(BriefMissingError, match="tone: not given"):
        await ResearchStage(retriever()).as_node()({"interview_result": incomplete})
