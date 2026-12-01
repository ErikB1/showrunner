"""The eval runner end to end, offline: the interview eval on ``ScriptedModel`` and the
retrieval eval on an in-memory index with the RAG fakes, over tiny datasets; both write
their Markdown and JSON reports."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from evals.datasets import ASKABLE_FIELDS, corpus_hashes
from evals.retrieval import StaleIndexError
from evals.run import EVALS, Resources, run_evals
from kit.llm.factory import build_model
from kit.testing import ScriptedModel, json_reply, refusal
from studio.rag import (
    Citation,
    Document,
    FakeEmbedder,
    FakeReranker,
    Hit,
    SearchFilter,
    chunk_text,
    load_corpus,
)

FULL: dict[str, Any] = {
    "audience": "kids aged 6-9",
    "tone": "playful",
    "style_references": ["Studio Ghibli"],
    "duration_s": 30,
    "aspect_ratio": "16:9",
    "characters": [{"name": "Pip", "description": "a small red fox"}],
    "must_have": ["a snowy forest"],
    "must_avoid": ["scary scenes"],
}

NO_LENGTH = (
    "A 16:9, playful Studio Ghibli short for kids aged 6-9 about Pip, a small red fox, in a "
    "snowy forest; no scary scenes."
)
COMPLETE = "A 30-second " + NO_LENGTH[2:]

CORPUS = {
    "camera": "# Camera\n\nA close-up fills the frame with a face.\n\n"
    "A low angle makes a subject look powerful.\n",
    "light": "# Light\n\nLow-key lighting leaves most of the frame in shadow.\n\n"
    "High-key lighting is bright and even.\n",
}


# --------------------------------------------------------------------------- fixtures


def write_briefs(path: Path) -> Path:
    answers: dict[str, Any] = {f: "x" for f in ASKABLE_FIELDS}
    answers["duration_s"] = [{"text": "Ten minutes.", "invalid": True}, "30 seconds."]
    base = {"note": "n", "truth": FULL}
    data = {
        "dataset": "interview-briefs",
        "version": 7,
        "cases": [
            {
                **base,
                "id": "complete",
                "request": COMPLETE,
                "stated": list(ASKABLE_FIELDS),
                "answers": {},
            },
            {
                **base,
                "id": "duration-open",
                "request": NO_LENGTH,
                "stated": [f for f in ASKABLE_FIELDS if f != "duration_s"],
                "answers": answers,
            },
            {**base, "id": "fails", "request": "Refused.", "stated": [], "answers": answers},
        ],
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def write_corpus(directory: Path) -> list[Document]:
    directory.mkdir()
    docs = []
    for source, text in CORPUS.items():
        (directory / f"{source}.md").write_text(text, encoding="utf-8")
        docs.append({"source_id": source, "file": f"{source}.md", "title": source.title()})
    manifest = {"documents": docs}
    (directory / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return load_corpus(directory)


def write_queries(path: Path, documents: Sequence[Document]) -> Path:
    data = {
        "dataset": "retrieval-queries",
        "version": 3,
        "corpus": corpus_hashes(documents),
        "queries": [
            {
                "id": "q1",
                "query": "close-up face",
                "difficulty": "easy",
                "evidence": [{"source": "camera", "quote": "A close-up fills the frame"}],
            },
            {
                "id": "q2",
                "query": "shadow lighting",
                "difficulty": "hard",
                "evidence": [
                    {"source": "light", "quote": "leaves most of the frame in shadow"},
                    {"source": "light", "quote": "High-key lighting is bright"},
                ],
            },
        ],
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


class MemoryIndex:
    """In-memory :class:`~studio.rag.ChunkIndex`: cosine over the fake embedder for dense
    search, shared-word count for lexical search."""

    def __init__(self, documents: Sequence[Document], *, corrupt: bool = False) -> None:
        self.embedder = FakeEmbedder()
        self.hits: list[tuple[Hit, list[float]]] = []
        for doc in documents:
            for chunk in chunk_text(doc.text, None):
                citation = Citation(
                    source_id=doc.source_id,
                    title=doc.title,
                    author=None,
                    url=None,
                    user_supplied=False,
                    section=chunk.section,
                    para_start=chunk.para_start,
                    para_end=chunk.para_end,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                )
                text = chunk.text.upper() if corrupt else chunk.text
                hit = Hit(f"{doc.source_id}#{chunk.ordinal}", text, citation, 0.0)
                self.hits.append((hit, self.embedder.embed_query(chunk.text)))

    async def dense_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        q = self.embedder.embed_query(query)

        def cosine(item: tuple[Hit, list[float]]) -> float:
            return math.fsum(a * b for a, b in zip(q, item[1], strict=True))

        scored = sorted(self.hits, key=lambda item: -cosine(item))
        return [h for h, _ in scored[:limit]]

    async def lexical_search(
        self, query: str, limit: int, filters: SearchFilter | None = None
    ) -> list[Hit]:
        words = set(query.lower().split())
        scored = [(len(words & set(h.text.lower().split())), h) for h, _ in self.hits]
        return [h for s, h in sorted(scored, key=lambda sh: -sh[0]) if s > 0][:limit]


def extract(**fields: Any) -> Any:
    return json_reply(fields)


def ask(text: str) -> Any:
    return json_reply({"question": text})


# --------------------------------------------------------------------------- the test


async def test_both_evals_run_and_write_stamped_reports(tmp_path: Path) -> None:
    documents = write_corpus(tmp_path / "corpus")
    model = ScriptedModel(
        [
            extract(**FULL),  # complete: no question
            extract(**{**FULL, "duration_s": None}),  # duration-open
            ask("How long should it be?"),
            extract(duration_s=600),
            ask("That is too long; how many seconds?"),
            extract(duration_s=30),
            refusal(),  # fails: the first extraction is refused
        ],
        provider="ollama",
        model="qwen3:8b",
    )
    async with build_model(model) as setup:
        resources = Resources(
            model=setup.model,
            ledger=setup.ledger,
            model_label="ollama/qwen3:8b (scripted)",
            effort="none",
            index=MemoryIndex(documents),
            reranker=FakeReranker(),
            embedder_name="fake-embedder@test",
            index_label="in-memory",
            documents=documents,
            briefs_path=write_briefs(tmp_path / "briefs.yaml"),
            retrieval_path=write_queries(tmp_path / "queries.yaml", documents),
        )
        written = await run_evals(["interview", "retrieval"], resources, out_dir=tmp_path / "out")
    model.assert_exhausted()

    (interview, i_md, i_json), (retrieval, r_md, r_json) = written
    assert i_md.name.startswith("interview-ollama-qwen3-8b-scripted-")
    assert r_md.name.startswith("retrieval-fake-embedder-")
    assert {p.suffix for p in (i_md, i_json, r_md, r_json)} == {".md", ".json"}

    # ---- interview: per-case results and the stamp
    cases = {c["id"]: c for c in json.loads(i_json.read_text())["cases"]}
    complete, open_, fails = cases["complete"], cases["duration-open"], cases["fails"]
    assert complete["valid_brief"]
    assert complete["fields_matched"] == 8
    assert (complete["questions"], complete["ideal_questions"], complete["ledger_calls"]) == (
        0,
        0,
        1,
    )
    assert open_["valid_brief"]
    assert open_["fields_matched"] == 8
    assert (open_["questions"], open_["ideal_questions"], open_["open_fields"]) == (2, 2, 1)
    assert (open_["reasks"], open_["reasks_after_invalid"], open_["unnecessary_questions"]) == (
        1,
        1,
        0,
    )
    assert open_["stage_model_calls"] == open_["ledger_calls"] == 5
    assert open_["input_tokens"] > 0
    assert open_["dollars"] == "0"
    assert [t["answer"] for t in open_["transcript"]] == ["Ten minutes.", "30 seconds."]
    assert fails["outcome"] == "error"
    assert not fails["valid_brief"]
    assert "refusal" in fails["error"]
    assert fails["fields_matched"] == 0  # the checkpointed draft holds only the request

    summary = interview.summary
    assert (summary["cases"], summary["valid_brief"], summary["errors"]) == (3, 2, 1)
    assert (summary["fields_matched"], summary["fields_total"]) == (16, 24)
    assert summary["questions"] == 2
    assert summary["ideal_questions"] == 2 + 9
    md = i_md.read_text()
    for needle in (
        "interview-briefs@v7 (3 of 3 cases)",
        "ollama/qwen3:8b (scripted)",
        "interview/extract@",
        "interview/question@",
        "| valid brief reached | 2/3 (67%) |",
        "16/24 (67%)",
        "Denominators: 3 cases; 24 brief fields",
        "interview/default@",
        "matched when the stage recorded a default",
        "word overlap",
        "Known limits of the matching rule",
        "- **code**: sha256:",
    ):
        assert needle in md, needle

    # ---- retrieval: both queries answered, stage lists visible
    data = json.loads(r_json.read_text())
    q1, q2 = data["cases"]
    assert q1["full"]["first_hit"] == 1
    assert q1["full"]["recall@1"] == 1.0
    assert q2["full"]["recall@5"] == 1.0  # both spans found (one chunk covers both)
    for variant in ("full", "fused", "dense", "lexical"):
        assert variant in q1
        assert len(q1["top"][variant]) >= 1
    assert retrieval.summary["queries"] == 2
    assert retrieval.summary["evidence_spans"] == 3
    assert retrieval.summary["variants"]["full"]["mrr@5"] == 1.0
    rmd = r_md.read_text()
    for needle in (
        "retrieval-queries@v3 (2 queries, 3 evidence spans)",
        "fake-embedder@test",
        "fake-word-overlap",
        "- **code**: sha256:",
        "hybrid + rerank (full pipeline)",
        "hit@5",
    ):
        assert needle in rmd, needle


async def test_a_stale_or_empty_index_fails_instead_of_scoring(tmp_path: Path) -> None:
    documents = write_corpus(tmp_path / "corpus")
    queries = write_queries(tmp_path / "queries.yaml", documents)

    def resources(index: Any) -> Resources:
        return Resources(
            index=index, reranker=FakeReranker(), documents=documents, retrieval_path=queries
        )

    with pytest.raises(StaleIndexError, match="does not match the corpus"):
        await run_evals(
            ["retrieval"], resources(MemoryIndex(documents, corrupt=True)), out_dir=tmp_path
        )
    with pytest.raises(StaleIndexError, match="returned nothing"):
        await run_evals(["retrieval"], resources(MemoryIndex([])), out_dir=tmp_path)


async def test_unknown_evals_and_missing_resources_are_refused(tmp_path: Path) -> None:
    assert set(EVALS) == {
        "interview",
        "retrieval",
        "script",
        "faithfulness",
        "storyboard",
        "keyframes",
        "scoring",
        "judges",
        "research",
        "security",
        "matrix",
        "latency",
        "vlm-judge",
        "pairwise",
    }
    with pytest.raises(ValueError, match="unknown evals"):
        await run_evals(["nope"], Resources(), out_dir=tmp_path)
    with pytest.raises(ValueError, match="needs a model"):
        await run_evals(["interview"], Resources(), out_dir=tmp_path)
    with pytest.raises(ValueError, match="needs an index"):
        await run_evals(["retrieval"], Resources(), out_dir=tmp_path)
    with pytest.raises(ValueError, match="script evals need"):
        await run_evals(["faithfulness"], Resources(), out_dir=tmp_path)
    with pytest.raises(ValueError, match="storyboard eval needs a model"):
        await run_evals(["storyboard"], Resources(), out_dir=tmp_path)
    with pytest.raises(ValueError, match="keyframes eval needs a model"):
        await run_evals(["keyframes"], Resources(), out_dir=tmp_path)
    with pytest.raises(ValueError, match="research eval needs a model"):
        await run_evals(["research"], Resources(), out_dir=tmp_path)
