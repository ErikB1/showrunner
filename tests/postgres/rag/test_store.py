"""The retrieval index in Postgres, with the fake embedder: ingest, dense, BM25, hybrid.

Each test gets its own throwaway Postgres schema (dropped afterwards). The documents are
one-paragraph texts (one chunk each, ``<source_id>#0``) chosen so the right answer is
unambiguous. The fake embedder is a hashed bag of exact words with a few aliases standing
in for the synonyms a real model knows (``cutting`` ≈ ``montage``, ``tempo`` ≈ ``pacing``,
``movie`` ≈ ``film``, ``soundtrack`` ≈ ``score``); the lexical side knows stems
(``candles`` ≈ ``candle``) but no synonyms. So:

* lexical wins on inflections the fake embedder cannot match,
* dense wins on synonyms the lexical search cannot match,
* fusion wins when each list's top hit is missing from the other list and the right
  chunk is second in both.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from typing import Any

import pytest
from psycopg import AsyncConnection, sql

from studio.rag import (
    ChunkingConfig,
    Document,
    FakeEmbedder,
    FakeReranker,
    Hit,
    IndexMismatchError,
    Passage,
    RagStore,
    Retriever,
    SearchFilter,
    open_store,
)
from studio.rag.store import BM25_B, BM25_K1
from tests.postgres.support import DATABASE_URL, requires_postgres

pytestmark = requires_postgres

ALIASES = {"cutting": "montage", "tempo": "pacing", "movie": "film", "soundtrack": "score"}

TEXTS = {
    "candle": "The actress carried a candle down the hallway; the candle flickered and was "
    "the only light.",
    "flicker": "Flickering light from a projector.",
    "music": "The film score: composers wrote a score for every film reel.",
    "ticket": "A movie theatre sold tickets at the door.",
    "cutting": "Cutting and tempo: quick cutting raises the tempo.",
    "montages": "Montages, paced well, keep the pace; montages pace a story.",
    "target": "Montage and pacing: a montage sets the pacing of a sequence of shots and of "
    "the story.",
    "pacing": "Pacing notes for the editor, on pacing and on rhythm in general terms.",
}


class CountingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__(aliases=ALIASES)
        self.embedded: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return super().embed_documents(texts)


def docs(texts: dict[str, str], *, user_supplied: bool = False) -> list[Document]:
    return [
        Document(source_id=k, title=k.title(), text=v, user_supplied=user_supplied)
        for k, v in texts.items()
    ]


@pytest.fixture
async def schema() -> AsyncIterator[str]:
    name = f"rag_test_{uuid.uuid4().hex[:12]}"
    yield name
    async with await AsyncConnection.connect(DATABASE_URL, autocommit=True) as conn:
        await conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(name)))


@pytest.fixture
def embedder() -> CountingEmbedder:
    return CountingEmbedder()


@pytest.fixture
async def store(schema: str, embedder: CountingEmbedder) -> AsyncIterator[RagStore]:
    async with open_store(embedder, url=DATABASE_URL, schema=schema) as opened:
        yield opened


async def chunk_rows(store: RagStore, source_id: str) -> list[tuple[Any, ...]]:
    async with await AsyncConnection.connect(DATABASE_URL) as conn:
        cur = await conn.execute(
            sql.SQL(
                "SELECT ordinal, text, char_start, char_end FROM {}.chunks "
                "WHERE source_id = %s ORDER BY ordinal"
            ).format(sql.Identifier(store.schema)),
            (source_id,),
        )
        return await cur.fetchall()


def ids(items: Sequence[Hit | Passage]) -> list[str]:
    return [item.chunk_id for item in items]


# ---------------------------------------------------------------------- ingest


async def test_ingest_is_idempotent(store: RagStore, embedder: CountingEmbedder) -> None:
    first = await store.ingest(docs(TEXTS))
    assert first.added == list(TEXTS)
    assert first.chunks_written == len(TEXTS)
    embedded = len(embedder.embedded)

    again = await store.ingest(docs(TEXTS))
    assert again.unchanged == list(TEXTS)
    assert again.added == again.replaced == []
    assert again.chunks_written == 0
    assert len(embedder.embedded) == embedded  # nothing re-embedded
    assert len(await chunk_rows(store, "target")) == 1


async def test_changed_document_replaces_its_chunks(
    store: RagStore, embedder: CountingEmbedder
) -> None:
    long_text = "\n\n".join(f"Paragraph {i} about the noir alley at night." for i in range(30))
    await store.ingest([Document(source_id="alley", title="Alley", text=long_text), *docs(TEXTS)])
    before = await chunk_rows(store, "alley")
    assert len(before) > 1

    embedder.embedded.clear()
    edited = Document(source_id="alley", title="Alley", text="A single short paragraph now.")
    report = await store.ingest([edited, *docs(TEXTS)])
    assert report.replaced == ["alley"]
    assert report.unchanged == list(TEXTS)
    assert embedder.embedded == ["A single short paragraph now."]
    assert await chunk_rows(store, "alley") == [(0, "A single short paragraph now.", 0, 29)]
    assert ids(await store.lexical_search("noir alley", 10)) == []  # old chunks are gone


async def test_metadata_or_chunking_change_also_replaces(store: RagStore) -> None:
    await store.ingest(docs(TEXTS))
    retitled = [replace(d, title="New title") if d.source_id == "music" else d for d in docs(TEXTS)]
    assert (await store.ingest(retitled)).replaced == ["music"]
    hit = (await store.lexical_search("composers", 1))[0]
    assert hit.citation.title == "New title"

    smaller = ChunkingConfig(target_chars=50, max_chars=80, overlap_chars=0)
    assert sorted((await store.ingest(retitled, smaller)).replaced) == sorted(TEXTS)
    assert len(await chunk_rows(store, "target")) == 2


async def test_chunks_keep_their_position_in_the_document(store: RagStore) -> None:
    text = "# Lighting\n\nKey light from the window.\n\n## Noir\n\nVenetian blinds stripe the face."
    await store.ingest([Document(source_id="notes", title="Notes", text=text, author="Me")])
    [hit] = await store.lexical_search("venetian blinds", 5)
    c = hit.citation
    assert hit.chunk_id == "notes#1"
    assert (c.section, c.para_start, c.para_end) == ("Lighting > Noir", 2, 3)
    assert (
        text[c.char_start : c.char_end] == hit.text == "## Noir\n\nVenetian blinds stripe the face."
    )
    assert (c.source_id, c.title, c.author, c.user_supplied) == ("notes", "Notes", "Me", False)


async def test_another_embedder_is_refused_on_the_same_schema(store: RagStore) -> None:
    with pytest.raises(IndexMismatchError, match="built with"):
        async with open_store(FakeEmbedder(dimension=64), url=DATABASE_URL, schema=store.schema):
            pass
    with pytest.raises(IndexMismatchError):
        async with open_store(FakeEmbedder(), url=DATABASE_URL, schema=store.schema):
            pass  # same dimension, different name (no aliases)
    async with open_store(CountingEmbedder(), url=DATABASE_URL, schema=store.schema):
        pass  # the same model reopens fine


# ---------------------------------------------------------------------- search


async def test_lexical_wins_on_inflections(store: RagStore) -> None:
    await store.ingest(docs(TEXTS))
    query = "candles flickering"  # the candle text says "candle", "flickered"
    lexical = await store.lexical_search(query, 5)
    dense = await store.dense_search(query, len(TEXTS))  # all: ties at 0 come in any order
    assert ids(lexical)[0] == "candle#0"
    assert ids(dense)[0] == "flicker#0"  # the only exact word match
    assert next(h for h in dense if h.chunk_id == "candle#0").score == pytest.approx(0, abs=0.2)


async def test_dense_wins_on_synonyms(store: RagStore) -> None:
    await store.ingest(docs(TEXTS))
    query = "movie soundtrack"  # the music text says "film score"
    assert ids(await store.dense_search(query, 5))[0] == "music#0"
    assert "music#0" not in ids(await store.lexical_search(query, 5))


async def test_fusion_beats_both_lists(store: RagStore) -> None:
    await store.ingest(docs(TEXTS))
    query = "montage pacing"
    dense = ids(await store.dense_search(query, 10))
    lexical = ids(await store.lexical_search(query, 10))
    assert dense[:2] == ["cutting#0", "target#0"]  # synonyms only: no lexical match
    assert lexical[:2] == ["montages#0", "target#0"]  # inflections only: no dense match
    assert "cutting#0" not in lexical
    assert dense.index("montages#0") >= 3

    passages = await Retriever(store, reranker=None).search(query, k=3)
    top = passages[0]
    assert (top.chunk_id, top.dense_rank, top.lexical_rank, top.fused_rank) == (
        "target#0",
        2,
        2,
        1,
    )
    assert top.fused_score == pytest.approx(2 / 62)


async def test_rerank_reorders_the_fused_list(store: RagStore) -> None:
    await store.ingest(
        docs(
            {
                "mixed": "Cutting and tempo, montages paced.",  # synonyms + inflections
                "exact": "Montage and pacing, explained for the editor with film examples.",
            }
        )
    )
    retriever = Retriever(store, FakeReranker())
    fused = await Retriever(store, reranker=None).search("montage pacing", k=2)
    reranked = await retriever.search("montage pacing", k=2)
    assert ids(fused) == ["mixed#0", "exact#0"]
    assert ids(reranked) == ["exact#0", "mixed#0"]
    assert [p.rerank_score for p in reranked] == [1.0, 0.0]
    assert [p.fused_rank for p in reranked] == [2, 1]


async def test_bm25_score_matches_the_formula(store: RagStore) -> None:
    await store.ingest(docs({"a": "light light shadow", "b": "shadow", "c": "zebra"}))
    [hit] = await store.lexical_search("lights", 5)  # stems to "light"
    n, avgdl, df, tf, length = 3, (3 + 1 + 1) / 3, 1, 2, 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * length / avgdl))
    assert hit.chunk_id == "a#0"
    assert hit.score == pytest.approx(expected)


async def test_lexical_matches_any_word_and_ignores_stop_words(store: RagStore) -> None:
    await store.ingest(docs(TEXTS))
    assert "ticket#0" in ids(await store.lexical_search("tickets for zebras", 10))
    assert await store.lexical_search("the and of", 10) == []
    assert await store.lexical_search("!!! ...", 10) == []


async def test_filters_apply_to_both_lists(store: RagStore) -> None:
    await store.ingest(docs(TEXTS))
    user_text = {"user:board.md": "Montage and pacing ideas from my mood board."}
    await store.ingest(docs(user_text, user_supplied=True))

    only_user = SearchFilter(user_supplied=True)
    for search in (store.dense_search, store.lexical_search):
        assert ids(await search("montage pacing", 10, only_user)) == ["user:board.md#0"]
        library = ids(await search("montage pacing", 10, SearchFilter(user_supplied=False)))
        assert library
        assert "user:board.md#0" not in library
        sources = SearchFilter(source_ids=("target", "pacing"))
        assert set(ids(await search("montage pacing", 10, sources))) == {"target#0", "pacing#0"}

    [hit] = await store.dense_search("montage pacing", 1, only_user)
    assert hit.citation.user_supplied
    passages = await Retriever(store, FakeReranker()).search("montage", filters=only_user)
    assert [p.chunk_id for p in passages] == ["user:board.md#0"]


async def test_dense_scores_are_cosine_similarities(store: RagStore) -> None:
    await store.ingest(docs({"same": "key light fill light", "other": "zebra"}))
    hits = await store.dense_search("key light fill light", 2)
    assert ids(hits)[0] == "same#0"
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert hits[1].score < 0.5
