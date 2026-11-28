"""Hybrid retrieval: dense + lexical candidates, reciprocal-rank fusion, cross-encoder rerank.

:meth:`Retriever.search` runs four stages::

    query ─┬─ dense_search   (top `candidates` by cosine)  ─┐
           └─ lexical_search (top `candidates` by BM25)    ─┴─ RRF ─ top `rerank_top_n`
                                                                     ─ rerank ─ top k

Fusion uses ranks, not scores: cosine similarities and BM25 scores live on unrelated
scales, and RRF needs no calibration between them. A chunk found by both lists gets both
contributions, so agreement between the two retrievers is rewarded. The cross-encoder
then reads the query and each fused candidate together, which is more accurate than
either first-stage retriever but too slow to run on the whole index; it only reorders the
fused top-N (``rerank_top_n``), so it cannot recover a chunk both retrievers missed.

Every returned :class:`~studio.rag.passages.Passage` keeps its rank in each list, its
fused score and rank, and its rerank score, for traces and retrieval evals.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from studio.rag.models import Reranker
from studio.rag.passages import Passage
from studio.rag.store import ChunkIndex, Hit, SearchFilter

__all__ = ["RRF_K", "Retriever", "reciprocal_rank_fusion"]

RRF_K = 60
"""The RRF constant ``k`` of Cormack, Clarke and Büttcher (SIGIR 2009), the usual default.
It damps the head of each list: with k = 60, rank 1 scores 1/61 and rank 10 scores 1/70,
so one list's top hit cannot outweigh consistent agreement further down."""


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Fuse ranked id lists: ``score(d) = Σ_lists 1 / (k + rank(d))``, ranks from 1.

    Returns ``(id, score)`` sorted by score, highest first; ties go to the id with the
    better (smaller) best rank, then to the id first seen in list order. An id repeated
    within one list counts at its first position only.
    """
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best_rank[item] = min(best_rank.get(item, rank), rank)
    order = {item: index for index, item in enumerate(scores)}
    return sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], order[kv[0]]))


@dataclass
class Retriever:
    """Hybrid search over a :class:`~studio.rag.store.ChunkIndex` (see the module docstring).

    ``reranker=None`` skips the rerank stage (results in fused order), e.g. to measure
    what the reranker adds.
    """

    index: ChunkIndex
    reranker: Reranker | None
    candidates: int = 50
    """Length of each first-stage list."""
    rerank_top_n: int = 20
    """How many fused candidates the reranker reorders."""
    rrf_k: int = RRF_K

    async def search(
        self, query: str, *, k: int = 5, filters: SearchFilter | None = None
    ) -> list[Passage]:
        """The ``k`` best passages for ``query``."""
        dense, lexical = await asyncio.gather(
            self.index.dense_search(query, self.candidates, filters),
            self.index.lexical_search(query, self.candidates, filters),
        )
        hits: dict[str, Hit] = {h.chunk_id: h for h in [*lexical, *dense]}
        dense_rank = {h.chunk_id: r for r, h in enumerate(dense, start=1)}
        lexical_rank = {h.chunk_id: r for r, h in enumerate(lexical, start=1)}
        fused = reciprocal_rank_fusion(
            [[h.chunk_id for h in dense], [h.chunk_id for h in lexical]], k=self.rrf_k
        )[: max(self.rerank_top_n, k)]

        rerank_scores: list[float | None] = [None] * len(fused)
        order = list(range(len(fused)))
        if self.reranker is not None and fused:
            texts = [hits[chunk_id].text for chunk_id, _ in fused]
            scores = await asyncio.to_thread(self.reranker.score, query, texts)
            rerank_scores = list(scores)
            order.sort(key=lambda i: -scores[i])  # stable: ties keep the fused order

        passages: list[Passage] = []
        for final_rank, i in enumerate(order[:k], start=1):
            chunk_id, fused_score = fused[i]
            hit = hits[chunk_id]
            passages.append(
                Passage(
                    rank=final_rank,
                    chunk_id=chunk_id,
                    text=hit.text,
                    citation=hit.citation,
                    dense_rank=dense_rank.get(chunk_id),
                    lexical_rank=lexical_rank.get(chunk_id),
                    fused_rank=i + 1,
                    fused_score=fused_score,
                    rerank_score=rerank_scores[i],
                )
            )
        return passages
