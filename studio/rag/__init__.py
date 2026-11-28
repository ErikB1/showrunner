"""Retrieval (RAG) for the research stage: ingest, chunking, hybrid search, rerank, citations.

::

    from studio.rag import (
        CrossEncoderReranker, Retriever, SentenceTransformerEmbedder,
        load_corpus, load_reference_file, open_store, render_passages, retrieve_tool,
    )

    async with open_store(SentenceTransformerEmbedder()) as store:  # SHOWRUNNER_DATABASE_URL
        await store.ingest([*load_corpus(), load_reference_file(Path("my-notes.md"))])
        retriever = Retriever(store, CrossEncoderReranker())
        passages = await retriever.search("how to light a noir scene", k=5)
        prompt_block = render_passages(passages)       # untrusted, numbered [1]..[5]
        tool = retrieve_tool(retriever)                # the same, as an agent tool

Modules: :mod:`~studio.rag.chunking` (paragraph-aware chunks),
:mod:`~studio.rag.documents` (bundled corpus and user files),
:mod:`~studio.rag.models` (embedder / reranker protocols, local models, fakes),
:mod:`~studio.rag.store` (Postgres: ingest, pgvector dense search, BM25 lexical search),
:mod:`~studio.rag.search` (reciprocal-rank fusion and rerank),
:mod:`~studio.rag.passages` (citations, prompt rendering), :mod:`~studio.rag.tool`.
"""

from studio.rag.chunking import Chunk, ChunkingConfig, chunk_text
from studio.rag.documents import CORPUS_DIR, Document, load_corpus, load_reference_file
from studio.rag.models import (
    CrossEncoderReranker,
    Embedder,
    FakeEmbedder,
    FakeReranker,
    Reranker,
    SentenceTransformerEmbedder,
)
from studio.rag.passages import Citation, Passage, cited_numbers, render_passages
from studio.rag.search import RRF_K, Retriever, reciprocal_rank_fusion
from studio.rag.store import (
    ChunkIndex,
    Hit,
    IndexMismatchError,
    IngestReport,
    RagStore,
    SearchFilter,
    open_store,
)
from studio.rag.tool import retrieve_tool

__all__ = [
    "CORPUS_DIR",
    "RRF_K",
    "Chunk",
    "ChunkIndex",
    "ChunkingConfig",
    "Citation",
    "CrossEncoderReranker",
    "Document",
    "Embedder",
    "FakeEmbedder",
    "FakeReranker",
    "Hit",
    "IndexMismatchError",
    "IngestReport",
    "Passage",
    "RagStore",
    "Reranker",
    "Retriever",
    "SearchFilter",
    "SentenceTransformerEmbedder",
    "chunk_text",
    "cited_numbers",
    "load_corpus",
    "load_reference_file",
    "open_store",
    "reciprocal_rank_fusion",
    "render_passages",
    "retrieve_tool",
]
