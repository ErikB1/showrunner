"""The retrieval index in Postgres: ingest, dense search (pgvector), lexical search (BM25).

Open it with :func:`open_store`::

    async with open_store(SentenceTransformerEmbedder()) as store:   # url: env if None
        report = await store.ingest(load_corpus())
        hits = await store.lexical_search("close-up", limit=10)

Tables (``schema.sql``, in their own Postgres schema, default ``rag``): ``index_info``
(the embedding model and dimension the index was built with), ``documents`` (metadata
and a fingerprint) and ``chunks`` (text, position in the document, ``tsvector``, BM25
length, embedding). Indexes: HNSW on the embedding (cosine), GIN on the ``tsvector``.

One schema holds one index built with one embedding model: :func:`open_store` refuses an
embedder whose name (model id and revision) or dimension differs from the one recorded,
since vectors from different models are not comparable. Use another ``schema`` to keep
several indexes side by side (the tests use a throwaway schema each).

Ingest
------
:meth:`RagStore.ingest` is idempotent per document. The **fingerprint** is a sha256 of
the document's text, its metadata and the chunking settings: an unchanged document is
skipped without embedding anything; a new or changed one is chunked and embedded, then
its document row is upserted and its chunks replaced in one transaction, so readers see
either the old chunks or the new ones. (Documents are never deleted by ingest.)

Dense search
------------
Cosine distance (``<=>``) on unit-length embeddings through the HNSW index, which is
approximate. Filters are applied while scanning the index, so each connection enables
pgvector's iterative index scan (``hnsw.iterative_scan = strict_order``): with a
selective filter the scan keeps going until ``limit`` rows pass it (bounded by
``hnsw.max_scan_tuples``), instead of returning only the matches among the first
``hnsw.ef_search`` neighbours. The score is cosine similarity (``1 - distance``).

Lexical search: BM25
--------------------
Postgres' built-in ``ts_rank`` / ``ts_rank_cd`` are not BM25: they weight how often and
how close together the query words occur in one document, with no inverse document
frequency and only optional length normalisation, so a common word counts as much as a
rare one. :meth:`RagStore.lexical_search` computes **Okapi BM25** in SQL instead, over
Postgres' full-text lexemes (``to_tsvector('english', ...)``: stemmed, stop words
removed):

    score(D, Q) = Σ_{t ∈ Q} IDF(t) · tf(t, D) · (k1 + 1)
                            / (tf(t, D) + k1 · (1 − b + b · |D| / avgdl))
    IDF(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))

with ``k1 = 1.2``, ``b = 0.75`` and the non-negative IDF of Lucene. ``tf`` is the number
of positions of the lexeme in the chunk's ``tsvector``, ``|D|`` the chunk's lexeme
occurrences (``n_terms``, stored at ingest), and ``N``, ``avgdl`` and ``df`` are computed
per query over the chunks that pass the filters (BM25 over the filtered collection).
Each distinct query lexeme counts once. Candidates come from the GIN index: chunks that
match *any* query word (an OR ``tsquery``), so a chunk does not need every word. The
collection statistics are a scan of ``chunks``, fine for this corpus size (thousands of
chunks); a large index would keep them in a table updated at ingest. Postgres stores at
most 256 positions per lexeme in a ``tsvector``, far above what a 1,600-character chunk
can hold.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, LiteralString, Protocol, cast

from pgvector import Vector
from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection, sql
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from kit.runtime import DATABASE_URL_ENV
from studio.rag.chunking import Chunk, ChunkingConfig, chunk_text
from studio.rag.documents import Document
from studio.rag.models import Embedder
from studio.rag.passages import Citation

__all__ = [
    "BM25_B",
    "BM25_K1",
    "ChunkIndex",
    "Hit",
    "IndexMismatchError",
    "IngestReport",
    "RagStore",
    "SearchFilter",
    "fingerprint",
    "open_store",
]

TEXT_SEARCH_CONFIG = "english"
BM25_K1 = 1.2
BM25_B = 0.75
SCHEMA_SQL = Path(__file__).with_name("schema.sql")

_SETUP_LOCK_KEY = 0x5352_0002
"""Advisory lock serialising schema creation across processes (``0x5352_0001`` is the
checkpointer's)."""

_QUERY_WORD = re.compile(r"[^\W_]+")

_CHUNK_COLUMNS = sql.SQL(
    "c.source_id, c.ordinal, c.text, c.section, c.para_start, c.para_end, c.char_start, "
    "c.char_end, d.title, d.author, d.url, d.user_supplied"
)


class IndexMismatchError(RuntimeError):
    """The schema's index was built with another embedding model or dimension."""


@dataclass(frozen=True)
class SearchFilter:
    """Metadata filters; ``None`` fields do not filter."""

    user_supplied: bool | None = None
    """True: only the user's reference material; False: only the bundled corpus."""
    source_ids: tuple[str, ...] | None = None
    """Only these documents."""


@dataclass(frozen=True)
class Hit:
    """A chunk returned by one retrieval list, with that list's score."""

    chunk_id: str
    text: str
    citation: Citation
    score: float
    """Cosine similarity (dense) or BM25 score (lexical)."""


class ChunkIndex(Protocol):
    """What :class:`~studio.rag.search.Retriever` needs from an index: two ranked lists."""

    async def dense_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]: ...

    async def lexical_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]: ...


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    chunks_written: int = 0


def fingerprint(document: Document, chunking: ChunkingConfig) -> str:
    """sha256 over the document (text and metadata) and the chunking settings."""
    payload = json.dumps(
        {"document": asdict(document), "chunking": asdict(chunking)},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RagStore:
    """The index in one Postgres schema; build with :func:`open_store`."""

    def __init__(
        self,
        pool: AsyncConnectionPool[AsyncConnection[DictRow]],
        *,
        schema: str,
        embedder: Embedder,
    ) -> None:
        self._pool = pool
        self.schema = schema
        self.embedder = embedder

    def _sql(self, query: LiteralString, **parts: sql.Composable) -> sql.Composed:
        return sql.SQL(query).format(
            schema=sql.Identifier(self.schema),
            config=sql.Literal(TEXT_SEARCH_CONFIG),
            **parts,
        )

    # ------------------------------------------------------------------ ingest

    async def ingest(
        self, documents: Sequence[Document], chunking: ChunkingConfig | None = None
    ) -> IngestReport:
        """Add new documents, replace changed ones, skip unchanged ones (module docstring)."""
        chunking = chunking or ChunkingConfig()
        report = IngestReport()
        for document in documents:
            digest = fingerprint(document, chunking)
            async with self._pool.connection() as conn:
                cur = await conn.execute(
                    self._sql("SELECT fingerprint FROM {schema}.documents WHERE source_id = %s"),
                    (document.source_id,),
                )
                row = await cur.fetchone()
            if row is not None and row["fingerprint"] == digest:
                report.unchanged.append(document.source_id)
                continue
            chunks = chunk_text(document.text, chunking)
            embeddings = await asyncio.to_thread(
                self.embedder.embed_documents, [c.text for c in chunks]
            )
            await self._replace(document, digest, chunks, embeddings)
            (report.added if row is None else report.replaced).append(document.source_id)
            report.chunks_written += len(chunks)
        return report

    async def _replace(
        self,
        document: Document,
        digest: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(
                self._sql(
                    "INSERT INTO {schema}.documents (source_id, title, author, year, url, "
                    "user_supplied, fingerprint) VALUES (%s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (source_id) DO UPDATE SET title = EXCLUDED.title, "
                    "author = EXCLUDED.author, year = EXCLUDED.year, url = EXCLUDED.url, "
                    "user_supplied = EXCLUDED.user_supplied, "
                    "fingerprint = EXCLUDED.fingerprint, ingested_at = now()"
                ),
                (
                    document.source_id,
                    document.title,
                    document.author,
                    document.year,
                    document.url,
                    document.user_supplied,
                    digest,
                ),
            )
            await conn.execute(
                self._sql("DELETE FROM {schema}.chunks WHERE source_id = %s"),
                (document.source_id,),
            )
            async with conn.cursor() as cur:
                await cur.executemany(
                    self._sql(
                        "INSERT INTO {schema}.chunks (source_id, ordinal, section, para_start, "
                        "para_end, char_start, char_end, text, tsv, n_terms, embedding) "
                        "SELECT %s, %s, %s, %s, %s, %s, %s, %s, v.tsv, "
                        "(SELECT coalesce(sum(cardinality(t.positions)), 0) "
                        "FROM unnest(v.tsv) AS t), %s "
                        "FROM (SELECT to_tsvector({config}, %s) AS tsv) AS v"
                    ),
                    [
                        (
                            document.source_id,
                            c.ordinal,
                            c.section,
                            c.para_start,
                            c.para_end,
                            c.char_start,
                            c.char_end,
                            c.text,
                            Vector(list(e)),
                            c.text,
                        )
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )

    # ------------------------------------------------------------------ search

    def _where(self, filters: SearchFilter | None) -> tuple[sql.Composable, dict[str, Any]]:
        conditions: list[sql.Composable] = [sql.SQL("true")]
        params: dict[str, Any] = {}
        if filters and filters.user_supplied is not None:
            conditions.append(sql.SQL("d.user_supplied = %(user_supplied)s"))
            params["user_supplied"] = filters.user_supplied
        if filters and filters.source_ids is not None:
            conditions.append(sql.SQL("c.source_id = ANY(%(source_ids)s)"))
            params["source_ids"] = list(filters.source_ids)
        return sql.SQL(" AND ").join(conditions), params

    async def dense_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        """The ``limit`` chunks nearest to the query embedding (cosine)."""
        vector = await asyncio.to_thread(self.embedder.embed_query, query)
        where, params = self._where(filters)
        statement = self._sql(
            "SELECT * FROM (SELECT {columns}, c.embedding <=> %(vector)s AS distance "
            "FROM {schema}.chunks c JOIN {schema}.documents d USING (source_id) "
            "WHERE {where} ORDER BY c.embedding <=> %(vector)s LIMIT %(limit)s) AS nearest "
            "ORDER BY distance, source_id, ordinal",
            columns=_CHUNK_COLUMNS,
            where=where,
        )
        rows = await self._fetch(statement, {**params, "vector": Vector(vector), "limit": limit})
        return [_hit(r, 1.0 - float(r["distance"])) for r in rows]

    async def lexical_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        """The ``limit`` chunks with the highest BM25 score (module docstring)."""
        words = _QUERY_WORD.findall(query)
        if not words:
            return []
        where, params = self._where(filters)
        statement = self._sql(
            """
            WITH query AS (SELECT to_tsquery({config}, %(or_query)s) AS q),
            terms AS (SELECT DISTINCT lexeme FROM unnest(to_tsvector({config}, %(words)s))),
            collection AS (
                SELECT count(*)::float8 AS n, avg(c.n_terms)::float8 AS avgdl
                FROM {schema}.chunks c JOIN {schema}.documents d USING (source_id)
                WHERE {where}
            ),
            matches AS (
                SELECT c.source_id, c.ordinal, c.n_terms, t.lexeme,
                       cardinality(t.positions)::float8 AS tf
                FROM {schema}.chunks c JOIN {schema}.documents d USING (source_id)
                CROSS JOIN query CROSS JOIN LATERAL unnest(c.tsv) AS t
                WHERE c.tsv @@ query.q AND {where}
                  AND t.lexeme IN (SELECT lexeme FROM terms)
            ),
            df AS (SELECT lexeme, count(*)::float8 AS df FROM matches GROUP BY lexeme),
            scored AS (
                SELECT m.source_id, m.ordinal,
                       sum(ln(1 + (col.n - df.df + 0.5) / (df.df + 0.5))
                           * m.tf * (%(k1)s + 1)
                           / (m.tf + %(k1)s * (1 - %(b)s + %(b)s * m.n_terms / col.avgdl)))
                           AS score
                FROM matches m JOIN df USING (lexeme) CROSS JOIN collection col
                GROUP BY m.source_id, m.ordinal
            )
            SELECT {columns}, s.score
            FROM scored s
            JOIN {schema}.chunks c USING (source_id, ordinal)
            JOIN {schema}.documents d USING (source_id)
            ORDER BY s.score DESC, c.source_id, c.ordinal
            LIMIT %(limit)s
            """,
            columns=_CHUNK_COLUMNS,
            where=where,
        )
        rows = await self._fetch(
            statement,
            {
                **params,
                # Words are letters/digits only, so they are safe tsquery operands.
                "or_query": " | ".join(words),
                "words": " ".join(words),
                "k1": BM25_K1,
                "b": BM25_B,
                "limit": limit,
            },
        )
        return [_hit(r, float(r["score"])) for r in rows]

    async def _fetch(self, statement: sql.Composed, params: dict[str, Any]) -> list[DictRow]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(statement, params)
            return await cur.fetchall()


def _hit(row: DictRow, score: float) -> Hit:
    return Hit(
        chunk_id=f"{row['source_id']}#{row['ordinal']}",
        text=row["text"],
        citation=Citation(
            source_id=row["source_id"],
            title=row["title"],
            author=row["author"],
            url=row["url"],
            user_supplied=row["user_supplied"],
            section=row["section"],
            para_start=row["para_start"],
            para_end=row["para_end"],
            char_start=row["char_start"],
            char_end=row["char_end"],
        ),
        score=score,
    )


async def _configure(conn: AsyncConnection[DictRow]) -> None:
    await register_vector_async(conn)
    await conn.execute("SET hnsw.iterative_scan = strict_order")


@asynccontextmanager
async def open_store(
    embedder: Embedder, *, url: str | None = None, schema: str = "rag"
) -> AsyncIterator[RagStore]:
    """Create the schema if needed, check it was built with ``embedder``, and yield the
    store on a connection pool (``url``, or ``SHOWRUNNER_DATABASE_URL``) closed on exit.

    Raises :class:`IndexMismatchError` if the schema holds an index built with another
    embedding model or dimension.
    """
    url = url or os.environ.get(DATABASE_URL_ENV)
    if not url:
        raise ValueError(f"no database URL: pass url= or set {DATABASE_URL_ENV}")
    async with await AsyncConnection.connect(url) as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SETUP_LOCK_KEY,))
        await conn.execute(
            sql.SQL(cast(LiteralString, SCHEMA_SQL.read_text(encoding="utf-8"))).format(
                schema=sql.Identifier(schema), dimension=sql.Literal(embedder.dimension)
            )
        )
        await conn.execute(
            sql.SQL(
                "INSERT INTO {}.index_info (embedding_model, dimension) VALUES (%s, %s) "
                "ON CONFLICT (singleton) DO NOTHING"
            ).format(sql.Identifier(schema)),
            (embedder.name, embedder.dimension),
        )
        cur = await conn.execute(
            sql.SQL("SELECT embedding_model, dimension FROM {}.index_info").format(
                sql.Identifier(schema)
            )
        )
        recorded = await cur.fetchone()
    if recorded != (embedder.name, embedder.dimension):
        raise IndexMismatchError(
            f"schema {schema!r} holds an index built with {recorded}; this embedder is "
            f"{(embedder.name, embedder.dimension)} (use another schema, or drop it)"
        )
    pool = AsyncConnectionPool(
        url,
        connection_class=AsyncConnection[DictRow],
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        configure=_configure,
        open=False,
    )
    async with pool:
        yield RagStore(pool, schema=schema, embedder=embedder)
