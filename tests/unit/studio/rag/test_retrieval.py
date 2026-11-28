"""The retriever (fusion + rerank stages) and the ``retrieve`` tool, on an in-memory index."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from kit.llm.types import TextBlock
from kit.tools import SideEffect, ToolArgumentError
from kit.tools.tool import to_json_data
from studio.rag import (
    Citation,
    FakeEmbedder,
    FakeReranker,
    Hit,
    Retriever,
    SearchFilter,
    render_passages,
    retrieve_tool,
)


def hit(chunk_id: str, text: str, score: float = 1.0, *, user: bool = False) -> Hit:
    source, ordinal = chunk_id.split("#")
    citation = Citation(
        source_id=source,
        title=source.title(),
        author="A. Writer",
        url=None,
        user_supplied=user,
        section="Notes",
        para_start=int(ordinal),
        para_end=int(ordinal),
        char_start=0,
        char_end=len(text),
    )
    return Hit(chunk_id=chunk_id, text=text, citation=citation, score=score)


@dataclass
class ListIndex:
    """In-memory stand-in for the Postgres index: returns fixed ranked lists."""

    dense: list[Hit]
    lexical: list[Hit]
    calls: list[tuple[str, str, int, SearchFilter | None]] = field(default_factory=list)

    async def dense_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        self.calls.append(("dense", query, limit, filters))
        return self.dense[:limit]

    async def lexical_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        self.calls.append(("lexical", query, limit, filters))
        return self.lexical[:limit]


class ScoreTable:
    """Reranker that scores passages by a lookup on their text."""

    name = "table"

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [self.scores[p] for p in passages]


A, B, C, D, E = (hit(f"doc{x}#{i}", f"text {x}") for i, x in enumerate("abcde"))
INDEX = ListIndex(dense=[A, B, C], lexical=[C, D, A])


async def test_fused_order_and_per_stage_ranks_without_reranker() -> None:
    passages = await Retriever(INDEX, reranker=None).search("q", k=4)
    # a = 1/61 + 1/63 = c (tie: same best rank, a seen first); b = 1/62 = d (b seen first)
    assert [p.chunk_id for p in passages] == [A.chunk_id, C.chunk_id, B.chunk_id, D.chunk_id]
    a, c, b, d = passages
    assert (a.rank, a.dense_rank, a.lexical_rank, a.fused_rank) == (1, 1, 3, 1)
    assert (c.dense_rank, c.lexical_rank) == (3, 1)
    assert (b.dense_rank, b.lexical_rank, d.dense_rank, d.lexical_rank) == (2, None, None, 2)
    assert a.fused_score == pytest.approx(1 / 61 + 1 / 63)
    assert b.fused_score == pytest.approx(1 / 62)
    assert all(p.rerank_score is None for p in passages)
    assert a.citation == A.citation
    assert a.text == A.text


async def test_reranker_reorders_the_fused_candidates() -> None:
    reranker = ScoreTable({A.text: 0.1, B.text: 0.9, C.text: 0.5, D.text: 0.7})
    passages = await Retriever(INDEX, reranker).search("q", k=3)
    assert [p.chunk_id for p in passages] == [B.chunk_id, D.chunk_id, C.chunk_id]
    assert [p.rank for p in passages] == [1, 2, 3]
    assert [p.fused_rank for p in passages] == [3, 4, 2]  # stages stay visible
    assert [p.rerank_score for p in passages] == [0.9, 0.7, 0.5]


async def test_rerank_ties_keep_the_fused_order() -> None:
    reranker = ScoreTable(dict.fromkeys([A.text, B.text, C.text, D.text], 0.0))
    passages = await Retriever(INDEX, reranker).search("q", k=4)
    assert [p.fused_rank for p in passages] == [1, 2, 3, 4]


async def test_only_the_fused_top_n_is_reranked() -> None:
    index = ListIndex(dense=[A, B, C, D, E], lexical=[])
    reranker = ScoreTable({A.text: 0.0, B.text: 0.0, C.text: 0.0, D.text: 0.0, E.text: 9.0})
    passages = await Retriever(index, reranker, rerank_top_n=3).search("q", k=3)
    assert E.chunk_id not in [p.chunk_id for p in passages]  # E was fused rank 5


async def test_candidates_and_filters_reach_both_lists() -> None:
    index = ListIndex(dense=[A], lexical=[])
    only_user = SearchFilter(user_supplied=True)
    await Retriever(index, None, candidates=7).search("lighting", k=1, filters=only_user)
    assert sorted(index.calls, key=lambda c: c[0]) == [
        ("dense", "lighting", 7, only_user),
        ("lexical", "lighting", 7, only_user),
    ]


async def test_nothing_found_gives_no_passages() -> None:
    reranker = FakeReranker()
    assert await Retriever(ListIndex([], []), reranker).search("q") == []


async def test_retrieve_tool_returns_rendered_text_and_structured_passages() -> None:
    reranker = ScoreTable({A.text: 0.1, B.text: 0.9, C.text: 0.5, D.text: 0.7})
    retriever = Retriever(INDEX, reranker)
    tool = retrieve_tool(retriever)
    assert tool.name == "retrieve"
    assert tool.policy.side_effect is SideEffect.READ
    assert tool.policy.is_idempotent
    assert not tool.policy.requires_approval
    assert set(tool.spec.parameters["properties"]) == {"query", "k", "user_references_only"}

    output = await tool.invoke({"query": "noir lighting", "k": 2})
    passages = await retriever.search("noir lighting", k=2)
    [block] = output.blocks
    assert isinstance(block, TextBlock)
    assert block.text == render_passages(passages)
    assert list(output.items) == passages

    items = to_json_data(list(output.items))  # what the executor stores for trace / eval
    assert items[0]["rank"] == 1
    assert items[0]["chunk_id"] == B.chunk_id
    assert {"dense_rank", "lexical_rank", "fused_rank", "fused_score", "rerank_score"} <= set(
        items[0]
    )
    assert items[0]["citation"]["source_id"] == "docb"


async def test_retrieve_tool_maps_user_references_only_to_the_filter() -> None:
    index = ListIndex(dense=[A], lexical=[])
    tool = retrieve_tool(Retriever(index, None))
    await tool.invoke({"query": "my notes", "user_references_only": True})
    assert {c[3] for c in index.calls} == {SearchFilter(user_supplied=True)}
    index.calls.clear()
    await tool.invoke({"query": "library"})
    assert {c[3] for c in index.calls} == {None}


@pytest.mark.parametrize(
    "arguments", [{"query": ""}, {"query": "x", "k": 0}, {"query": "x", "k": 11}, {"k": 3}]
)
async def test_retrieve_tool_rejects_bad_arguments(arguments: dict[str, object]) -> None:
    tool = retrieve_tool(Retriever(ListIndex([], []), None))
    with pytest.raises(ToolArgumentError):
        await tool.invoke(arguments)


def test_fake_embedder_is_deterministic_unit_length_and_word_based() -> None:
    embedder = FakeEmbedder(dimension=64)
    a, b = embedder.embed_documents(["key light and fill light", "key light and fill light"])
    assert a == b == embedder.embed_query("key light and fill light")
    assert sum(x * x for x in a) == pytest.approx(1.0)
    assert len(a) == embedder.dimension == 64
    empty = embedder.embed_query("")
    assert sum(x * x for x in empty) == pytest.approx(1.0)


def test_fake_embedder_aliases_act_as_synonyms_and_change_its_name() -> None:
    plain = FakeEmbedder()
    aliased = FakeEmbedder(aliases={"movie": "film"})
    assert aliased.embed_query("movie") == aliased.embed_query("film")
    assert plain.embed_query("movie") != plain.embed_query("film")
    assert plain.name != aliased.name


def test_fake_reranker_scores_query_word_overlap() -> None:
    scores = FakeReranker().score("the noir lighting", ["noir lighting here", "noir only", "x"])
    assert scores == [1.0, 0.5, 0.0]
    assert FakeReranker().score("the of", ["anything"]) == [0.0]
