"""Dataset loaders: the bundled files validate, bad cases are rejected with a reason, and
retrieval evidence resolves to exact character offsets against a hashed corpus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from evals.datasets import (
    ASKABLE_FIELDS,
    DELEGATED_DEFAULTS,
    BriefCase,
    CorpusChangedError,
    DatasetError,
    EvidenceSpan,
    case_brief,
    corpus_hashes,
    ideal_question_count,
    load_briefs,
    load_retrieval_queries,
    render_value,
    resolve_evidence,
)
from studio.rag import Document, load_corpus
from studio.schemas import MAX_DURATION_S

TRUTH: dict[str, Any] = {
    "audience": "kids",
    "tone": "playful",
    "style_references": ["Studio Ghibli"],
    "duration_s": 30,
    "aspect_ratio": "16:9",
    "characters": [{"name": "Pip", "description": "a fox"}],
    "must_have": ["snow"],
    "must_avoid": [],
}


def case(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "c1",
        "note": "test case",
        "request": "A fox video.",
        "stated": [],
        "truth": dict(TRUTH),
        "answers": {f: f"answer for {f}" for f in ASKABLE_FIELDS},
    }
    data.update(overrides)
    return data


def write(tmp_path: Path, data: Any, name: str = "data.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def briefs(tmp_path: Path, *cases: dict[str, Any]) -> Path:
    return write(tmp_path, {"dataset": "interview-briefs", "version": 1, "cases": list(cases)})


# --------------------------------------------------------------------------- briefs


def test_the_bundled_brief_dataset_validates() -> None:
    dataset = load_briefs()
    assert dataset.label == "interview-briefs@v2"
    assert len(dataset.cases) == 21
    # v2: no video above the product's cap (a scope decision)
    assert all(case_brief(c).duration_s <= MAX_DURATION_S for c in dataset.cases)
    # it spans vague to complete requests and exercises the awkward answers
    assert any(len(c.open_fields) == 8 for c in dataset.cases)
    assert any(len(c.open_fields) == 0 for c in dataset.cases)
    entries = [e for c in dataset.cases for es in c.answers.values() for e in es]
    assert any(e.invalid for e in entries)
    assert any(e.also for e in entries)
    assert any(c.delegated for c in dataset.cases)


def test_answers_accept_strings_mappings_and_lists(tmp_path: Path) -> None:
    answers: dict[str, Any] = {f: f"answer for {f}" for f in ASKABLE_FIELDS}
    answers["duration_s"] = [{"text": "ten minutes", "invalid": True}, "30 seconds"]
    answers["audience"] = {"text": "kids, square please", "also": ["aspect_ratio"]}
    c = load_briefs(briefs(tmp_path, case(answers=answers))).cases[0]
    assert [e.text for e in c.answers_for("duration_s")] == ["ten minutes", "30 seconds"]
    assert c.answers_for("duration_s")[0].invalid
    assert c.answers_for("audience")[0].also == ("aspect_ratio",)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"answers": {f: "x" for f in ASKABLE_FIELDS if f != "tone"}}, "open field 'tone'"),
        (
            {
                "answers": {
                    **{f: "x" for f in ASKABLE_FIELDS},
                    "duration_s": [{"text": "600 s", "invalid": True}],
                }
            },
            "re-asks never end",
        ),
        (
            {
                "answers": {
                    **{f: "x" for f in ASKABLE_FIELDS},
                    "tone": {"text": "x", "also": ["tone"]},
                }
            },
            "lists itself",
        ),
        (
            {
                "answers": {
                    **{f: "x" for f in ASKABLE_FIELDS},
                    "tone": {"text": "x", "invalid": True, "also": ["aspect_ratio"]},
                }
            },
            "cannot give other fields",
        ),
        ({"truth": {**TRUTH, "duration_s": 600}}, "truth: duration"),
        ({"truth": {k: v for k, v in TRUTH.items() if k != "tone"}}, "missing \\['tone'\\]"),
        ({"delegated": ["tone"]}, "unexpected \\['tone'\\]"),
        ({"stated": ["tone"], "delegated": ["tone"]}, "both stated and delegated"),
        ({"answers": {**{f: "x" for f in ASKABLE_FIELDS}, "tone": 969}}, "AnswerEntry"),
        ({"answers": {**{f: "x" for f in ASKABLE_FIELDS}, "tone": []}}, "are empty"),
    ],
)
def test_invalid_cases_are_rejected_with_a_reason(
    tmp_path: Path, overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(DatasetError, match=message):
        load_briefs(briefs(tmp_path, case(**overrides)))


def test_yaml_sexagesimal_ratios_are_caught(tmp_path: Path) -> None:
    # YAML 1.1 reads an unquoted 16:9 as the number 969: a non-string answer is rejected.
    path = tmp_path / "data.yaml"
    path.write_text(
        "dataset: interview-briefs\nversion: 1\ncases:\n"
        "  - id: c1\n    note: n\n    request: r\n"
        f"    stated: {list(ASKABLE_FIELDS)}\n"
        f"    truth: {yaml.safe_dump(TRUTH, default_flow_style=True).strip()}\n"
        "    answers: {aspect_ratio: 16:9}\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="AnswerEntry"):
        load_briefs(path)


def test_duplicate_ids_and_unreadable_files_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="duplicate case ids"):
        load_briefs(briefs(tmp_path, case(), case()))
    with pytest.raises(DatasetError, match=r"missing\.yaml"):
        load_briefs(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("cases: [", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_briefs(bad)


def test_a_stated_field_without_answers_restates_the_truth() -> None:
    c = BriefCase.model_validate(
        case(
            stated=["duration_s", "characters"],
            answers={f: "x" for f in ASKABLE_FIELDS if f not in ("duration_s", "characters")},
        )
    )
    assert c.open_fields == tuple(f for f in ASKABLE_FIELDS if f not in c.stated)
    assert [e.text for e in c.answers_for("duration_s")] == ["30 seconds"]
    assert [e.text for e in c.answers_for("characters")] == ["Pip: a fox"]
    assert [e.text for e in c.answers_for("request")] == ["A fox video."]


def test_render_value() -> None:
    assert render_value("duration_s", 45) == "45 seconds"
    assert render_value("characters", []) == "There are no characters."
    assert render_value("characters", [{"name": "Ann"}]) == "Ann"
    assert render_value("must_have", []) == "Nothing in particular."
    assert render_value("must_have", ["rain", "neon"]) == "rain, neon"
    assert render_value("tone", "calm") == "calm"


def test_ideal_question_count() -> None:
    answers: dict[str, Any] = {f: "x" for f in ASKABLE_FIELDS}
    assert ideal_question_count(BriefCase.model_validate(case(answers=answers))) == 8
    # an invalid answer costs a re-ask; an answer giving a later field saves its question
    answers["duration_s"] = [{"text": "600 s", "invalid": True}, "30 s"]
    answers["audience"] = {"text": "kids, square", "also": ["aspect_ratio"]}
    c = BriefCase.model_validate(case(answers=answers, stated=["tone"]))
    assert ideal_question_count(c) == 8 - 1 + 1 - 1
    complete = BriefCase.model_validate(case(stated=list(ASKABLE_FIELDS), answers={}))
    assert ideal_question_count(complete) == 0


# --------------------------------------------------------------------------- retrieval

DOCS = [
    Document(source_id="a", title="A", text="# A\n\nThe close-up shows attention.\n\nMore text."),
    Document(source_id="b", title="B", text="Low-key light. Low-key light again."),
]


def queries(tmp_path: Path, evidence: list[dict[str, str]], docs: list[Document] = DOCS) -> Path:
    return write(
        tmp_path,
        {
            "dataset": "retrieval-queries",
            "version": 1,
            "corpus": corpus_hashes(docs),
            "queries": [
                {
                    "id": "q1",
                    "query": "what is a close-up",
                    "difficulty": "easy",
                    "evidence": evidence,
                }
            ],
        },
    )


def test_the_bundled_queries_resolve_against_the_bundled_corpus() -> None:
    dataset = load_retrieval_queries()
    corpus = load_corpus()
    resolved = resolve_evidence(dataset, corpus)
    assert 25 <= len(resolved) <= 40
    assert {q.difficulty for q in resolved} == {"easy", "hard"}
    texts = {d.source_id: d.text for d in corpus}
    for labelled, q in zip(dataset.queries, resolved, strict=True):
        for evidence, span in zip(labelled.evidence, q.spans, strict=True):
            text = texts[span.source][span.start : span.end]
            assert text.startswith(evidence.quote)
            assert text.endswith(evidence.through or evidence.quote)


def test_evidence_resolves_to_character_offsets(tmp_path: Path) -> None:
    path = queries(tmp_path, [{"source": "a", "quote": "close-up shows attention"}])
    [q] = resolve_evidence(load_retrieval_queries(path), DOCS)
    start = DOCS[0].text.index("close-up")
    assert q.spans == (EvidenceSpan("a", start, start + len("close-up shows attention")),)


def test_through_extends_the_span_to_an_end_quote(tmp_path: Path) -> None:
    path = queries(tmp_path, [{"source": "a", "quote": "The close-up", "through": "More text."}])
    [q] = resolve_evidence(load_retrieval_queries(path), DOCS)
    text = DOCS[0].text
    assert text[q.spans[0].start : q.spans[0].end] == "The close-up shows attention.\n\nMore text."
    before = queries(tmp_path, [{"source": "a", "quote": "More text.", "through": "The close-up"}])
    with pytest.raises(DatasetError, match="'through' not found after the quote"):
        resolve_evidence(load_retrieval_queries(before), DOCS)


def test_a_missing_or_ambiguous_quote_fails(tmp_path: Path) -> None:
    missing = queries(tmp_path, [{"source": "a", "quote": "not in the document"}])
    with pytest.raises(DatasetError, match="quote not found"):
        resolve_evidence(load_retrieval_queries(missing), DOCS)
    twice = queries(tmp_path, [{"source": "b", "quote": "Low-key light"}])
    with pytest.raises(DatasetError, match="more than once"):
        resolve_evidence(load_retrieval_queries(twice), DOCS)


def test_evidence_must_cite_a_hashed_source(tmp_path: Path) -> None:
    path = queries(tmp_path, [{"source": "zzz", "quote": "close-up shows"}])
    with pytest.raises(DatasetError, match="no corpus hash"):
        load_retrieval_queries(path)


@pytest.mark.parametrize(
    "corpus",
    [
        [DOCS[0], Document(source_id="b", title="B", text="Changed text.")],  # changed
        [DOCS[0]],  # removed
        [*DOCS, Document(source_id="c", title="C", text="New document.")],  # added
    ],
)
def test_a_changed_corpus_fails_loudly(tmp_path: Path, corpus: list[Document]) -> None:
    path = queries(tmp_path, [{"source": "a", "quote": "close-up shows attention"}])
    with pytest.raises(CorpusChangedError, match="differs"):
        resolve_evidence(load_retrieval_queries(path), corpus)


def test_span_overlap() -> None:
    span = EvidenceSpan("a", 10, 20)
    assert span.overlaps("a", 0, 11)
    assert span.overlaps("a", 19, 40)
    assert span.overlaps("a", 12, 15)
    assert not span.overlaps("a", 0, 10)  # touching is not overlapping
    assert not span.overlaps("a", 20, 30)
    assert not span.overlaps("b", 12, 15)


def test_case_brief_is_the_truth_with_fixed_values_for_delegated_fields() -> None:
    truth = {k: v for k, v in TRUTH.items() if k != "tone"}
    c = BriefCase.model_validate(case(truth=truth, delegated=["tone"]))
    brief = case_brief(c)
    assert brief.request == "A fox video."
    assert brief.tone == DELEGATED_DEFAULTS["tone"]
    assert brief.duration_s == 30
    assert brief.characters[0].name == "Pip"
    assert all(case_brief(x) for x in load_briefs().cases)  # every bundled case


def test_label_revisions_are_part_of_the_bundled_queries() -> None:
    [revision] = load_retrieval_queries().revisions
    assert set(revision.metrics) == {"full", "fused", "dense", "lexical"}
    assert revision.metrics["full"]["recall@5"] == 0.859
