"""Versioned eval datasets and their validating loaders.

Two plain YAML files live next to this module:

``briefs.yaml`` (:func:`load_briefs`)
    Cases for the interview eval. Each case is the user's opening request, the
    ground-truth brief the simulated user holds, which fields the request already states,
    and the answer text the simulated user gives for each field when asked::

        dataset: interview-briefs
        version: 1
        cases:
          - id: b01-vague-fox
            note: what the case exercises
            request: Make a short video about a fox.
            stated: []                 # askable fields the request already gives validly
            delegated: []              # fields the user leaves to us ("you decide")
            truth:                     # every askable field except the delegated ones
              audience: kids aged six to nine
              duration_s: 30
              ...
            answers:                   # field -> one answer, or a list for repeated asks
              duration_s:
                - {text: Ten minutes would be great., invalid: true}
                - OK, then 30 seconds.
              audience: {text: Teenagers on TikTok, so vertical., also: [aspect_ratio]}

    An answer entry is a string or ``{text, invalid, also}``: ``invalid`` marks an answer
    the brief cannot accept (out of range, unsupported ratio), so a re-ask is expected;
    ``also`` lists the other fields that answer gives. Every field the request leaves
    open needs an answer; a stated field may omit one (asked anyway, the simulated user
    restates the ground truth, :meth:`BriefCase.answers_for`).

``retrieval.yaml`` (:func:`load_retrieval_queries`)
    Labelled queries over the bundled corpus. Each label is evidence: a source id and an
    exact quote from that document (optionally ``through`` an end quote, for a span
    covering a whole paragraph or section), resolved to character offsets at eval time
    (:func:`resolve_evidence`), never chunk ids (they change with chunking). The file also
    records the sha256 of every corpus document's text (:func:`corpus_hashes`), so a
    changed, added or removed document fails loudly (:class:`CorpusChangedError`) instead
    of silently mislabelling.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from studio.rag import Document
from studio.schemas import BriefDraft, BriefField, CharacterDraft, CreativeBrief, brief_problems

__all__ = [
    "ASKABLE_FIELDS",
    "BRIEFS_PATH",
    "DATASET_DIR",
    "DELEGATED_DEFAULTS",
    "RETRIEVAL_PATH",
    "AnswerEntry",
    "BriefCase",
    "BriefDataset",
    "CorpusChangedError",
    "DatasetError",
    "Evidence",
    "EvidenceSpan",
    "LabelRevision",
    "LabelledQuery",
    "ResolvedQuery",
    "RetrievalDataset",
    "case_brief",
    "corpus_hashes",
    "ideal_question_count",
    "load_briefs",
    "load_retrieval_queries",
    "render_value",
    "resolve_evidence",
]

DATASET_DIR = Path(__file__).resolve().parent
BRIEFS_PATH = DATASET_DIR / "briefs.yaml"
RETRIEVAL_PATH = DATASET_DIR / "retrieval.yaml"

AskableField = Literal[
    "audience",
    "tone",
    "style_references",
    "duration_s",
    "aspect_ratio",
    "characters",
    "must_have",
    "must_avoid",
]
ASKABLE_FIELDS: tuple[AskableField, ...] = (
    "audience",
    "tone",
    "style_references",
    "duration_s",
    "aspect_ratio",
    "characters",
    "must_have",
    "must_avoid",
)
"""The brief fields an interview can ask about, in the order it asks (``FIELD_ORDER``
without ``request``)."""

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DatasetError(ValueError):
    """A dataset file does not validate (the message names the case and the problem)."""


class CorpusChangedError(RuntimeError):
    """The corpus differs from the one the retrieval labels were written against."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# =========================================================================== briefs


class AnswerEntry(_Strict):
    """One answer the simulated user gives when asked about a field."""

    text: Text
    invalid: bool = False
    """The brief cannot accept this answer (e.g. 600 seconds); a re-ask is expected."""
    also: tuple[AskableField, ...] = ()
    """Other fields this answer gives as well."""

    @model_validator(mode="before")
    @classmethod
    def _from_string(cls, data: Any) -> Any:
        return {"text": data} if isinstance(data, str) else data


class BriefCase(_Strict):
    id: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]*$")]
    note: Text
    request: Text
    stated: tuple[AskableField, ...] = ()
    delegated: tuple[AskableField, ...] = ()
    truth: dict[AskableField, Any]
    answers: dict[AskableField, tuple[AnswerEntry, ...]]

    @model_validator(mode="before")
    @classmethod
    def _answer_lists(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("answers"), dict):
            answers = {
                field: value if isinstance(value, list) else [value]
                for field, value in data["answers"].items()
            }
            data = {**data, "answers": answers}
        return data

    @model_validator(mode="after")
    def _consistent(self) -> BriefCase:
        problems: list[str] = []
        stated, delegated = set(self.stated), set(self.delegated)
        if len(stated) != len(self.stated) or len(delegated) != len(self.delegated):
            problems.append("stated / delegated list a field twice")
        if stated & delegated:
            problems.append(f"fields both stated and delegated: {sorted(stated & delegated)}")
        expected_truth = set(ASKABLE_FIELDS) - delegated
        if set(self.truth) != expected_truth:
            missing = sorted(expected_truth - set(self.truth))
            extra = sorted(set(self.truth) - expected_truth)
            problems.append(
                f"truth must give every non-delegated field (missing {missing}, unexpected {extra})"
            )
        for field in ASKABLE_FIELDS:
            if field not in stated and field not in self.answers:
                problems.append(f"open field {field!r} has no answer")
        for field, entries in self.answers.items():
            if not entries:
                problems.append(f"answers for {field!r} are empty")
                continue
            if entries[-1].invalid:
                problems.append(f"the last answer for {field!r} is invalid (re-asks never end)")
            for entry in entries:
                if entry.invalid and entry.also:
                    problems.append(f"an invalid answer for {field!r} cannot give other fields")
                if field in entry.also:
                    problems.append(f"an answer for {field!r} lists itself in 'also'")
                if delegated & set(entry.also):
                    problems.append(f"an answer for {field!r} gives a delegated field")
        if not problems:
            # The ground truth must itself be a valid brief (delegated fields aside).
            draft = BriefDraft(request=self.request, **self.truth)
            bad = [p for p in brief_problems(draft) if p.field not in delegated]
            problems += [f"truth: {p.message}" for p in bad]
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @property
    def open_fields(self) -> tuple[AskableField, ...]:
        """Askable fields the request does not state (what an interview needs to ask)."""
        return tuple(f for f in ASKABLE_FIELDS if f not in self.stated)

    def answers_for(self, field: BriefField) -> tuple[AnswerEntry, ...]:
        """What the simulated user answers when asked about ``field``, in order (the last
        entry repeats). A stated field without written answers restates the ground truth;
        ``request`` (never asked by the stage) repeats the request."""
        if field == "request":
            return (AnswerEntry(text=self.request),)
        if field in self.answers:
            return self.answers[field]
        return (AnswerEntry(text=render_value(field, self.truth[field])),)


class BriefDataset(_Strict):
    dataset: Literal["interview-briefs"]
    version: int = Field(ge=1)
    cases: tuple[BriefCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> BriefDataset:
        ids = [c.id for c in self.cases]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate case ids: {dupes}")
        return self

    @property
    def label(self) -> str:
        return f"{self.dataset}@v{self.version}"


DELEGATED_DEFAULTS: dict[str, Any] = {
    "audience": "a general audience",
    "tone": "warm and engaging",
    "style_references": ["clean modern animation"],
    "duration_s": 30,
    "aspect_ratio": "16:9",
    "characters": [],
    "must_have": [],
    "must_avoid": [],
}
"""Fixed values for a case's delegated fields when a complete brief is needed (the
script evals start from the ground-truth brief, not from an interview)."""


def case_brief(case: BriefCase) -> CreativeBrief:
    """The case's ground-truth brief, delegated fields filled from
    :data:`DELEGATED_DEFAULTS`."""
    values = {**{f: DELEGATED_DEFAULTS[f] for f in case.delegated}, **case.truth}
    return BriefDraft(request=case.request, **values).to_brief()


def render_value(field: str, value: Any) -> str:
    """A ground-truth value as the plain text a user would say."""
    if field == "duration_s":
        return f"{value} seconds"
    if field == "characters":
        if not value:
            return "There are no characters."
        chars = [CharacterDraft.model_validate(c) for c in value]
        return "; ".join(f"{c.name}: {c.description}" if c.description else c.name for c in chars)
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) if value else "Nothing in particular."
    return str(value)


def ideal_question_count(case: BriefCase) -> int:
    """Questions a perfect interviewer needs: it asks the open fields in the stage's order,
    asks again after each answer marked ``invalid``, and skips a field an earlier answer
    already gave (``also``)."""
    known: set[str] = set(case.stated)
    asks = 0
    for field in ASKABLE_FIELDS:
        if field in known:
            continue
        for entry in case.answers_for(field):
            asks += 1
            if not entry.invalid:
                known |= {field, *entry.also}
                break
    return asks


def load_briefs(path: Path = BRIEFS_PATH) -> BriefDataset:
    """The interview dataset at ``path``, validated (raises :class:`DatasetError`)."""
    return _load(path, BriefDataset)


# =========================================================================== retrieval


class Evidence(_Strict):
    """A span that answers a query: a source id and an exact quote from its text. With
    ``through``, the span runs from the start of ``quote`` to the end of the first
    occurrence of ``through`` after it (a whole paragraph or section, without copying
    it)."""

    source: Text
    quote: Annotated[str, StringConstraints(min_length=10)]
    through: Annotated[str, StringConstraints(min_length=10)] | None = None


class LabelledQuery(_Strict):
    id: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]*$")]
    query: Text
    difficulty: Literal["easy", "hard"]
    """``hard``: the query is a paraphrase sharing few words with its evidence."""
    evidence: tuple[Evidence, ...] = Field(min_length=1)


class LabelRevision(_Strict):
    """A change to the labels after results were seen, with the numbers measured on the
    labels before it, so a report can show both."""

    note: Text
    before: Text
    """What the earlier numbers were measured on (labels, date, models)."""
    metrics: dict[str, dict[str, float]]
    """Ranking (``full``, ``fused``, ``dense``, ``lexical``) → metric → value."""


class RetrievalDataset(_Strict):
    dataset: Literal["retrieval-queries"]
    version: int = Field(ge=1)
    corpus: dict[str, Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]]
    """sha256 of the text of every corpus document, by source id."""
    queries: tuple[LabelledQuery, ...] = Field(min_length=1)
    revisions: tuple[LabelRevision, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> RetrievalDataset:
        ids = [q.id for q in self.queries]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate query ids: {dupes}")
        unknown = sorted({e.source for q in self.queries for e in q.evidence} - set(self.corpus))
        if unknown:
            raise ValueError(f"evidence cites sources with no corpus hash: {unknown}")
        return self

    @property
    def label(self) -> str:
        return f"{self.dataset}@v{self.version}"


@dataclass(frozen=True)
class EvidenceSpan:
    """An evidence quote resolved to character offsets in its document's text."""

    source: str
    start: int
    end: int

    def overlaps(self, source: str, start: int, end: int) -> bool:
        return source == self.source and start < self.end and self.start < end


@dataclass(frozen=True)
class ResolvedQuery:
    id: str
    query: str
    difficulty: str
    spans: tuple[EvidenceSpan, ...]


def corpus_hashes(documents: Iterable[Document]) -> dict[str, str]:
    """sha256 (hex) of each document's text, by source id."""
    return {d.source_id: hashlib.sha256(d.text.encode("utf-8")).hexdigest() for d in documents}


def resolve_evidence(
    dataset: RetrievalDataset, documents: Sequence[Document]
) -> list[ResolvedQuery]:
    """Every query's evidence as character spans in ``documents``.

    Raises :class:`CorpusChangedError` if the documents' hashes differ from the dataset's
    (a document changed, was added or was removed), and :class:`DatasetError` if a quote
    is not found exactly once in its document, or its ``through`` not after it."""
    current = corpus_hashes(documents)
    if current != dataset.corpus:
        changed = sorted(
            s for s in set(current) | set(dataset.corpus) if current.get(s) != dataset.corpus.get(s)
        )
        raise CorpusChangedError(
            f"the corpus differs from the one {dataset.label} was labelled against "
            f"(changed, added or removed: {changed}); re-check the labels, then update the "
            "hashes (evals.datasets.corpus_hashes) and the dataset version"
        )
    texts = {d.source_id: d.text for d in documents}
    resolved: list[ResolvedQuery] = []
    problems: list[str] = []
    for q in dataset.queries:
        spans: list[EvidenceSpan] = []
        for e in q.evidence:
            text = texts[e.source]
            start = text.find(e.quote)
            if start < 0:
                problems.append(f"{q.id}: quote not found in {e.source}: {e.quote[:60]!r}")
                continue
            if text.find(e.quote, start + 1) >= 0:
                problems.append(f"{q.id}: quote occurs more than once in {e.source}")
                continue
            end = start + len(e.quote)
            if e.through is not None:
                last = text.find(e.through, end)
                if last < 0:
                    problems.append(f"{q.id}: 'through' not found after the quote in {e.source}")
                    continue
                end = last + len(e.through)
            spans.append(EvidenceSpan(e.source, start, end))
        resolved.append(ResolvedQuery(q.id, q.query, q.difficulty, tuple(spans)))
    if problems:
        raise DatasetError("; ".join(problems))
    return resolved


def load_retrieval_queries(path: Path = RETRIEVAL_PATH) -> RetrievalDataset:
    """The retrieval dataset at ``path``, validated (raises :class:`DatasetError`)."""
    return _load(path, RetrievalDataset)


# =========================================================================== loading


def _load[M: BaseModel](path: Path, model: type[M]) -> M:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return model.model_validate(data)
    except (OSError, yaml.YAMLError) as exc:
        raise DatasetError(f"{path}: {exc}") from exc
    except ValueError as exc:  # pydantic.ValidationError is a ValueError
        raise DatasetError(f"{path}: {exc}") from exc
