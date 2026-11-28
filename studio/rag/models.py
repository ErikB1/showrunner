"""Embedders and rerankers behind two small protocols, with local and fake implementations.

=======================  ==========================================  ============================
role                     local model (``ml`` extra, GPU if present)  deterministic fake (tests)
=======================  ==========================================  ============================
:class:`Embedder`        :class:`SentenceTransformerEmbedder`:       :class:`FakeEmbedder`:
                         ``BAAI/bge-small-en-v1.5`` (33 M params,    hashed bag of words
                         384-d, 512-token input, MIT)
:class:`Reranker`        :class:`CrossEncoderReranker`:              :class:`FakeReranker`:
                         ``cross-encoder/ms-marco-MiniLM-L6-v2``     share of query words found
                         (22 M params, 512-token input, Apache-2.0)  in the passage
=======================  ==========================================  ============================

Both local models are small and well known; together they take well under 1 GB of VRAM,
leaving the GPU for image models. Revisions are pinned (Hugging Face commit hashes), and an
embedder's :attr:`~Embedder.name` includes the revision, because an index is only valid
for the exact model that built it (:mod:`studio.rag.store` refuses a different one).

The ``sentence-transformers`` package (and torch) are imported only when a local model is
constructed, so the default install, CI and the offline tests never need them. Install
with ``uv sync --extra ml``.

The methods are synchronous (GPU work blocks); async callers run them in a worker thread
(``asyncio.to_thread``), as :mod:`studio.rag.store` and :mod:`studio.rag.search` do.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_EMBEDDING_REVISION",
    "DEFAULT_RERANKER_MODEL",
    "DEFAULT_RERANKER_REVISION",
    "CrossEncoderReranker",
    "Embedder",
    "FakeEmbedder",
    "FakeReranker",
    "Reranker",
    "SentenceTransformerEmbedder",
]

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
"""The query instruction bge-*-v1.5 models were trained with for short-query retrieval
(passages are embedded without it)."""

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "how", "i",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was",
        "what", "when", "where", "which", "who", "why", "with", "you", "your",
    }
)  # fmt: skip


class Embedder(Protocol):
    """Turns text into fixed-size vectors; query and passage sides may differ."""

    @property
    def name(self) -> str:
        """Model id and revision; stored with the index."""
        ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Unit-length vectors for passages."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Unit-length vector for a search query."""
        ...


class Reranker(Protocol):
    """Scores (query, passage) pairs jointly; higher is more relevant."""

    @property
    def name(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


def _device(device: str | None) -> str:
    if device is not None:
        return device
    torch = importlib.import_module("torch")
    return "cuda" if torch.cuda.is_available() else "cpu"


class SentenceTransformerEmbedder:
    """A local sentence-transformers bi-encoder (default: bge-small-en-v1.5, 384-d)."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        *,
        revision: str = DEFAULT_EMBEDDING_REVISION,
        query_prefix: str = BGE_QUERY_PREFIX,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        st = importlib.import_module("sentence_transformers")
        self.device = _device(device)
        self._model: Any = st.SentenceTransformer(model, revision=revision, device=self.device)
        self.name = f"{model}@{revision}"
        self.dimension: int = int(self._model.get_embedding_dimension())
        self._query_prefix = query_prefix
        self._batch_size = batch_size

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in v] for v in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self._query_prefix + text])[0]


class CrossEncoderReranker:
    """A local sentence-transformers cross-encoder (default: ms-marco-MiniLM-L6-v2).

    Scores are the model's raw relevance logits (comparable within one query only).
    """

    def __init__(
        self,
        model: str = DEFAULT_RERANKER_MODEL,
        *,
        revision: str = DEFAULT_RERANKER_REVISION,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        st = importlib.import_module("sentence_transformers")
        self.device = _device(device)
        self._model: Any = st.CrossEncoder(model, revision=revision, device=self.device)
        self.name = f"{model}@{revision}"
        self._batch_size = batch_size

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        scores = self._model.predict(
            [(query, p) for p in passages], batch_size=self._batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]


class FakeEmbedder:
    """Deterministic stand-in for tests: a hashed bag of words, L2-normalised.

    Each lower-cased word (``[a-z0-9]+``, no stemming, no stop words) adds ±1 to one of
    ``dimension`` coordinates chosen by a hash, so texts sharing words have a positive
    cosine similarity. ``aliases`` maps a word to another before hashing; tests use it to
    give the fake a little "semantic" knowledge that the lexical search lacks (e.g.
    ``{"film": "movie"}``), as a real model has. A text with no words maps to a fixed unit
    vector (a zero vector has no cosine distance).
    """

    def __init__(self, dimension: int = 256, aliases: Mapping[str, str] | None = None) -> None:
        self.dimension = dimension
        self._aliases: dict[str, str] = dict(aliases or {})
        self.name = f"fake-hashed-bow-{dimension}"
        if self._aliases:
            key = ",".join(f"{k}={v}" for k, v in sorted(self._aliases.items()))
            self.name += f"+aliases:{hashlib.sha256(key.encode()).hexdigest()[:8]}"

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for found in _WORD.findall(text.lower()):
            word = self._aliases.get(found) or found
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            vector[index] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0.0:
            return [1.0] + [0.0] * (self.dimension - 1)
        return [x / norm for x in vector]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeReranker:
    """Deterministic stand-in for tests: the share of the query's distinct words (minus a
    few stop words) that occur in the passage, in ``[0, 1]``."""

    name = "fake-word-overlap"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        words = set(_WORD.findall(query.lower())) - _STOPWORDS
        if not words:
            return [0.0] * len(passages)
        return [len(words & set(_WORD.findall(p.lower()))) / len(words) for p in passages]
