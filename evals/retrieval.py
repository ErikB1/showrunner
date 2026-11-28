"""Retrieval eval: recall@k and MRR of each retrieval stage on labelled queries.

The labels (:mod:`evals.datasets`, ``retrieval.yaml``) are evidence spans: source id plus
an exact quote, resolved to character offsets in the current corpus text (the corpus
hashes must match, or the eval refuses to run). A retrieved passage **hits** a span when
its source matches and its character range overlaps the span.

Four ranked lists are scored per query, so each stage's contribution is visible:

=========  =========================================================================
``full``   the production pipeline: dense + lexical, reciprocal-rank fusion, rerank
           (:class:`~studio.rag.Retriever` with the reranker)
``fused``  the same without the rerank stage (``Retriever(..., reranker=None)``)
``dense``  the dense (embedding) candidate list alone, in its own order
``lexical``the lexical (BM25) candidate list alone, in its own order
=========  =========================================================================

``dense`` and ``lexical`` are the exact candidate lists the ``full`` run fused (recorded
from the index calls), cut to the top ``k``.

Metrics, averaged over queries: **recall@k** (k = 1, 3, 5) is the share of a query's
evidence spans hit by the top ``k`` passages; **MRR@5** is the mean of 1 / rank of the
first passage that hits any span (0 when none of the top 5 does); **hit@5** counts queries
with at least one hit in the top 5. Per query, the report also gives the rank of the first
hit in each full candidate list (default 50), which tells "neither retriever found it"
apart from "fusion or the reranker pushed it down".

Before scoring, every retrieved passage is checked against the corpus text at its
offsets; a mismatch (an index built from another version of the corpus), or an index
that returns nothing at all, raises :class:`StaleIndexError` instead of producing wrong
numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from evals.datasets import ResolvedQuery, RetrievalDataset, resolve_evidence
from evals.metrics import mean, recall_at_k, reciprocal_rank
from evals.report import EvalReport, Table, source_hash
from studio.rag import ChunkIndex, Citation, Document, Hit, Reranker, Retriever, SearchFilter

STAGE_CODE = ("studio/rag/*.py",)
"""The code the retrieval eval exercises."""

__all__ = ["K_VALUES", "STAGE_CODE", "VARIANTS", "StaleIndexError", "run_retrieval_eval"]

K_VALUES = (1, 3, 5)
VARIANTS = ("full", "fused", "dense", "lexical")
_VARIANT_LABELS = {
    "full": "hybrid + rerank (full pipeline)",
    "fused": "hybrid, fused, no rerank",
    "dense": "dense only",
    "lexical": "lexical (BM25) only",
}


class StaleIndexError(RuntimeError):
    """The index does not hold the labelled corpus: a retrieved passage's text is not the
    corpus text at its offsets, or nothing is retrieved at all."""


@dataclass
class _Recorder:
    """A :class:`~studio.rag.ChunkIndex` that keeps the last candidate lists it returned."""

    index: ChunkIndex
    dense: list[Hit] = field(default_factory=list)
    lexical: list[Hit] = field(default_factory=list)

    async def dense_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        self.dense = await self.index.dense_search(query, limit, filters)
        return self.dense

    async def lexical_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        self.lexical = await self.index.lexical_search(query, limit, filters)
        return self.lexical


def _hits_by_rank(
    items: Sequence[tuple[str, str, Citation]], query: ResolvedQuery, texts: dict[str, str]
) -> list[set[int]]:
    """For each ranked ``(chunk_id, text, citation)``: the indexes of the spans it hits."""
    ranked: list[set[int]] = []
    for chunk_id, text, c in items:
        corpus = texts.get(c.source_id)
        if corpus is None or corpus[c.char_start : c.char_end] != text:
            raise StaleIndexError(
                f"passage {chunk_id} does not match the corpus text at its offsets "
                f"[{c.char_start}:{c.char_end}]: re-ingest the corpus into the index"
            )
        ranked.append(
            {
                i
                for i, span in enumerate(query.spans)
                if span.overlaps(c.source_id, c.char_start, c.char_end)
            }
        )
    return ranked


def _first_hit(ranked: Sequence[set[int]]) -> int | None:
    return next((rank for rank, hits in enumerate(ranked, start=1) if hits), None)


def _score(ranked: list[set[int]], n_spans: int, k_max: int) -> dict[str, Any]:
    top = ranked[:k_max]
    return {
        **{f"recall@{k}": recall_at_k(top, n_spans, k) for k in K_VALUES},
        "rr": reciprocal_rank(top),
        "first_hit": _first_hit(top),
    }


async def run_retrieval_eval(
    index: ChunkIndex,
    reranker: Reranker,
    *,
    dataset: RetrievalDataset,
    documents: Sequence[Document],
    embedder_name: str,
    index_label: str,
) -> EvalReport:
    """Score the four ranked lists (module docstring) for every query of ``dataset``, with
    the retriever's default configuration (the one the research stage uses).

    ``documents`` is the corpus the labels refer to (``studio.rag.load_corpus()``);
    ``embedder_name`` and ``index_label`` are for the report's stamp."""
    started = datetime.now(UTC)
    queries = resolve_evidence(dataset, documents)
    texts = {d.source_id: d.text for d in documents}
    config = Retriever(index, reranker)
    k_max = max(K_VALUES)

    cases: list[dict[str, Any]] = []
    for q in queries:
        recorder = _Recorder(index)
        full = await Retriever(recorder, reranker).search(q.query, k=k_max)
        fused = await Retriever(index, None).search(q.query, k=k_max)
        lists = {
            "full": [(p.chunk_id, p.text, p.citation) for p in full],
            "fused": [(p.chunk_id, p.text, p.citation) for p in fused],
            "dense": [(h.chunk_id, h.text, h.citation) for h in recorder.dense],
            "lexical": [(h.chunk_id, h.text, h.citation) for h in recorder.lexical],
        }
        ranked = {name: _hits_by_rank(items, q, texts) for name, items in lists.items()}
        cases.append(
            {
                "id": q.id,
                "query": q.query,
                "difficulty": q.difficulty,
                "spans": [s.__dict__ for s in q.spans],
                **{name: _score(ranked[name], len(q.spans), k_max) for name in VARIANTS},
                "dense_candidate_first_hit": _first_hit(ranked["dense"]),
                "lexical_candidate_first_hit": _first_hit(ranked["lexical"]),
                "top": {
                    name: [chunk_id for chunk_id, _, _ in lists[name][:k_max]] for name in VARIANTS
                },
                "full_stage_ranks": [
                    {
                        "chunk_id": p.chunk_id,
                        "dense_rank": p.dense_rank,
                        "lexical_rank": p.lexical_rank,
                        "fused_rank": p.fused_rank,
                        "rerank_score": p.rerank_score,
                    }
                    for p in full
                ],
            }
        )
    if not any(c["top"]["dense"] or c["top"]["lexical"] for c in cases):
        raise StaleIndexError("the index returned nothing for every query: is the corpus ingested?")
    return _report(cases, dataset, queries, config, reranker, embedder_name, index_label, started)


def _aggregate(cases: Sequence[dict[str, Any]], variant: str) -> dict[str, Any]:
    return {
        **{f"recall@{k}": mean(c[variant][f"recall@{k}"] for c in cases) for k in K_VALUES},
        "mrr@5": mean(c[variant]["rr"] for c in cases),
        "hit@5": sum(c[variant]["first_hit"] is not None for c in cases),
        "queries": len(cases),
    }


def _report(
    cases: list[dict[str, Any]],
    dataset: RetrievalDataset,
    queries: Sequence[ResolvedQuery],
    config: Retriever,
    reranker: Reranker,
    embedder_name: str,
    index_label: str,
    started: datetime,
) -> EvalReport:
    n = len(cases)
    n_spans = sum(len(q.spans) for q in queries)
    by_difficulty = {
        level: [c for c in cases if c["difficulty"] == level] for level in ("easy", "hard")
    }
    summary = {
        "queries": n,
        "evidence_spans": n_spans,
        "variants": {v: _aggregate(cases, v) for v in VARIANTS},
        "by_difficulty": {
            level: {v: _aggregate(group, v) for v in VARIANTS}
            for level, group in by_difficulty.items()
            if group
        },
    }
    main = Table(
        title="Summary",
        note=(
            f"Means over {n} queries ({n_spans} evidence spans). recall@k: share of a "
            "query's spans hit in the top k. MRR@5: 1/rank of the first hit, 0 if none in "
            f"the top 5. hit@5: queries with any hit in the top 5, out of {n}."
        ),
        columns=["ranking", "recall@1", "recall@3", "recall@5", "MRR@5", "hit@5"],
        rows=[
            [
                _VARIANT_LABELS[v],
                *(f"{summary['variants'][v][f'recall@{k}']:.3f}" for k in K_VALUES),
                f"{summary['variants'][v]['mrr@5']:.3f}",
                f"{summary['variants'][v]['hit@5']}/{n}",
            ]
            for v in VARIANTS
        ],
    )
    split = Table(
        title="By difficulty",
        note=(
            "hard: paraphrased queries sharing few words with the evidence. "
            + ", ".join(f"{level}: {len(g)} queries" for level, g in by_difficulty.items())
            + "."
        ),
        columns=["ranking", "difficulty", "recall@5", "MRR@5", "hit@5"],
        rows=[
            [
                _VARIANT_LABELS[v],
                level,
                f"{agg[v]['recall@5']:.3f}",
                f"{agg[v]['mrr@5']:.3f}",
                f"{agg[v]['hit@5']}/{agg[v]['queries']}",
            ]
            for v in VARIANTS
            for level, agg in summary["by_difficulty"].items()
        ],
    )

    def rank(value: int | None) -> str:
        return "-" if value is None else str(value)

    per_query = Table(
        title="Per query",
        note=(
            "Rank of the first hit in each top 5 ('-': none). The last two columns: rank of "
            f"the first hit in the full dense / lexical candidate lists "
            f"(of {config.candidates})."
        ),
        columns=[
            "query",
            "difficulty",
            "spans",
            "full",
            "fused",
            "dense",
            "lexical",
            "dense cand.",
            "lexical cand.",
        ],
        rows=[
            [
                c["id"],
                c["difficulty"],
                str(len(c["spans"])),
                *(rank(c[v]["first_hit"]) for v in VARIANTS),
                rank(c["dense_candidate_first_hit"]),
                rank(c["lexical_candidate_first_hit"]),
            ]
            for c in cases
        ],
    )
    tables = [main, split, per_query]
    for revision in dataset.revisions:
        metrics = ("recall@1", "recall@3", "recall@5", "mrr@5")
        tables.insert(
            1,
            Table(
                title="Label revision",
                note=f"{revision.note} Before: {revision.before}. Now: the labels above.",
                columns=["ranking", *(f"{m} before / now" for m in metrics)],
                rows=[
                    [
                        _VARIANT_LABELS[v],
                        *(
                            f"{revision.metrics[v][m]:.3f} / {summary['variants'][v][m]:.3f}"
                            if m in revision.metrics.get(v, {})
                            else f"- / {summary['variants'][v][m]:.3f}"
                            for m in metrics
                        ),
                    ]
                    for v in VARIANTS
                ],
            ),
        )
    reranker_name = getattr(reranker, "name", type(reranker).__name__)
    return EvalReport(
        eval="retrieval",
        title=f"Retrieval eval: {embedder_name.split('@')[0]} + {reranker_name.split('@')[0]}",
        subject=embedder_name.split("@")[0],
        stamp={
            "date": started.strftime("%Y-%m-%d %H:%M UTC"),
            "dataset": f"{dataset.label} ({n} queries, {n_spans} evidence spans)",
            "corpus": f"{len(dataset.corpus)} documents, sha256 verified against the labels",
            "index": index_label,
            "embedding model": embedder_name,
            "reranker": reranker_name,
            "code": source_hash(STAGE_CODE),
            "retriever": (
                f"candidates={config.candidates}, rerank_top_n={config.rerank_top_n}, "
                f"rrf_k={config.rrf_k}"
            ),
        },
        tables=tables,
        summary=summary,
        cases=cases,
    )
