"""Shared fixtures for the research, plot and script stage tests: an in-memory index on the
RAG fakes, a validated brief, and the pipeline state an earlier stage leaves behind."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from kit.llm.types import Usage
from studio.rag import Citation, FakeEmbedder, FakeReranker, Hit, Retriever, SearchFilter
from studio.schemas import BriefDraft, Character, CreativeBrief
from studio.stages.interview import InterviewResult

BRIEF = CreativeBrief(
    request="A rainy noir short about a detective cat searching the docks for a lost key.",
    audience="adults who like crime films",
    tone="moody and wry",
    style_references=["film noir", "German expressionism"],
    duration_s=30,
    aspect_ratio="16:9",
    characters=[Character(name="Inspector Whiskers", description="a grey tabby in a trench coat")],
    must_have=["the lighthouse beam"],
    must_avoid=["gunfire"],
)

_DOCS: list[tuple[str, str, bool, str]] = [
    (
        "notes-genre-looks#0",
        "Genre looks",
        False,
        "Film noir lighting: hard low-key light, deep shadows, venetian-blind patterns on "
        "the walls, wet streets that mirror the street lamps. Expressionism bends the "
        "sets into slanted angles so the city itself looks anxious.",
    ),
    (
        "notes-short-form-structure#0",
        "Short-form structure",
        False,
        "Structure of a short film: open on an image that sets the question, develop "
        "with one complication, and end on a turn that answers the opening image. In 30 "
        "seconds there is room for three beats.",
    ),
    (
        "notes-shots-and-camera#0",
        "Shots and camera",
        False,
        "A slow push-in on a face reads as realisation; a high angle makes a figure "
        "small and lost. Cut on action to keep a chase moving.",
    ),
    (
        "user:moodboard.md#0",
        "My moodboard",
        True,
        "My detective cat should feel like an old noir: rain on the docks, the "
        "lighthouse beam sweeping the fog, a lost key glinting in a puddle.",
    ),
    (
        "user:someone-elses-notes.md#0",
        "Someone else's notes",
        True,
        "A rainy noir short about a detective cat on the docks: my private notes for "
        "another project, with a lost key and a lighthouse beam.",
    ),
    (
        "aristotle-poetics#3",
        "Poetics",
        False,
        "A plot has a beginning, a middle and an end; a reversal turns the action to its "
        "opposite. " + "The well-made plot is whole and of a size the eye takes in. " * 30,
    ),
]


def _hit(chunk_id: str, title: str, user: bool, text: str) -> Hit:
    source, ordinal = chunk_id.split("#")
    citation = Citation(
        source_id=source,
        title=title,
        author=None if user else "Studio notes",
        url=None,
        user_supplied=user,
        section=title,
        para_start=int(ordinal),
        para_end=int(ordinal) + 1,
        char_start=0,
        char_end=len(text),
    )
    return Hit(chunk_id=chunk_id, text=text, citation=citation, score=0.0)


HITS = [_hit(*d) for d in _DOCS]
REFERENCES = ["user:moodboard.md"]
"""This run's reference files (the other user file belongs to another run)."""


@dataclass
class MemoryIndex:
    """A :class:`studio.rag.ChunkIndex` in memory: dense = :class:`FakeEmbedder` cosine,
    lexical = shared-word count (both honour ``user_supplied`` and ``source_ids``)."""

    hits: list[Hit]

    def _allowed(self, filters: SearchFilter | None) -> list[Hit]:
        hits = list(self.hits)
        if filters is not None and filters.user_supplied is not None:
            hits = [h for h in hits if h.citation.user_supplied == filters.user_supplied]
        if filters is not None and filters.source_ids is not None:
            hits = [h for h in hits if h.citation.source_id in filters.source_ids]
        return hits

    async def dense_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        embedder = FakeEmbedder()
        q = embedder.embed_query(query)

        def cosine(h: Hit) -> float:
            d = embedder.embed_documents([h.text])[0]
            return sum(a * b for a, b in zip(q, d, strict=True))

        return sorted(self._allowed(filters), key=lambda h: -cosine(h))[:limit]

    async def lexical_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        words = set(query.lower().split())

        def overlap(h: Hit) -> float:
            return len(words & set(h.text.lower().split())) + 1 / (1 + math.log1p(len(h.text)))

        found = [h for h in self._allowed(filters) if words & set(h.text.lower().split())]
        return sorted(found, key=lambda h: -overlap(h))[:limit]


def retriever(hits: list[Hit] | None = None) -> Retriever:
    return Retriever(MemoryIndex(HITS if hits is None else hits), FakeReranker())


def interview_result(brief: CreativeBrief = BRIEF, run_id: str = "run-1") -> dict[str, Any]:
    """A complete interview's result as the pipeline state holds it."""
    result = InterviewResult(
        outcome="complete",
        brief=brief,
        draft=BriefDraft.model_validate(brief.model_dump()),
        missing=[],
        transcript=[],
        defaulted=[],
        run_id=run_id,
        usage=Usage(),
        model_calls=0,
        prompts=[],
    )
    return result.model_dump(mode="json")
