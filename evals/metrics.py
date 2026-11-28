"""Metric functions shared by the evals (pure; no I/O).

Brief field matching (:func:`field_matches`)
--------------------------------------------
One simple rule per field type, comparing what the interview produced with the ground
truth the simulated user holds:

* **number** (``duration_s``) and **enum** (``aspect_ratio``): exact equality.
* **text** (``audience``, ``tone``): at least half of the truth's *content words* occur in
  the produced value. Content words: lower-cased ``[a-z0-9]+`` tokens, minus a small stop
  word list and single letters, with a trailing plural ``s`` dropped from words longer
  than three letters (so "kids aged 6-9" has ``kid, aged, 6, 9`` and "children aged 6 to
  9" matches it).
* **list of text** (``style_references``, ``must_have``, ``must_avoid``): an empty truth
  matches only an empty list. Otherwise every truth item must match the produced items
  joined together (the text rule, so splitting "pastel and symmetrical" into one or two
  items does not matter), and every produced item must share at least one content word
  with the truth (no invented items).
* **characters**: the same number of characters, and each truth character's name matches
  (text rule) a different produced character's name. Descriptions are free text and are
  not compared.
* a **delegated** field ("you decide") matches when the stage recorded it as defaulted;
  its value is the stage's proposal.

Script and faithfulness
-----------------------
:func:`citation_stats` (citation validity and coverage of one script against the
passages retrieved for its run) and :func:`criterion_stats` (per rubric criterion: rounds
judged, passed, mean score).

Retrieval
---------
:func:`recall_at_k` (share of a query's evidence spans hit in the top ``k``) and
:func:`reciprocal_rank` (1 / rank of the first hit, 0 if none) over per-rank hit sets.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any

__all__ = [
    "STOPWORDS",
    "CitationStats",
    "CriterionStats",
    "citation_stats",
    "content_words",
    "criterion_stats",
    "field_matches",
    "list_matches",
    "mean",
    "recall_at_k",
    "reciprocal_rank",
    "text_matches",
]

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "being", "but", "by", "for", "from",
        "in", "into", "is", "it", "its", "just", "like", "my", "no", "of", "on", "or",
        "our", "so", "some", "that", "the", "their", "them", "this", "to", "very", "with",
    }
)  # fmt: skip

_WORD = re.compile(r"[a-z0-9]+")


def content_words(text: str) -> set[str]:
    """The text's content words (see the module docstring)."""
    words = set()
    for word in _WORD.findall(text.lower()):
        if word in STOPWORDS or (len(word) == 1 and not word.isdigit()):
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.add(word)
    return words


def text_matches(truth: str, value: str | None) -> bool:
    """At least half of ``truth``'s content words occur in ``value``."""
    if value is None or not value.strip():
        return False
    wanted = content_words(truth)
    if not wanted:
        return True
    found = len(wanted & content_words(value))
    return 2 * found >= len(wanted)


def list_matches(truth: Sequence[str], value: Sequence[str] | None) -> bool:
    """List-of-text rule (module docstring)."""
    if value is None:
        return False
    if not truth:
        return len(value) == 0
    if not value:
        return False
    joined = " ".join(value)
    truth_words = content_words(" ".join(truth))
    return all(text_matches(t, joined) for t in truth) and all(
        content_words(v) & truth_words for v in value
    )


def _characters_match(truth: Sequence[Mapping[str, Any]], value: Sequence[Any] | None) -> bool:
    if value is None or len(value) != len(truth):
        return False
    names = [str(v.get("name", "")) if isinstance(v, Mapping) else str(v.name) for v in value]
    unused = list(range(len(names)))
    for character in truth:
        hit = next((i for i in unused if text_matches(str(character["name"]), names[i])), None)
        if hit is None:
            return False
        unused.remove(hit)
    return True


def field_matches(field: str, truth: Any, value: Any) -> bool:
    """Whether the produced ``value`` of ``field`` matches the ground ``truth`` (rules in
    the module docstring; delegated fields are decided by the caller)."""
    if field in ("duration_s", "aspect_ratio"):
        return value == truth
    if field in ("audience", "tone"):
        return text_matches(str(truth), value)
    if field in ("style_references", "must_have", "must_avoid"):
        return list_matches(list(truth), value)
    if field == "characters":
        return _characters_match(list(truth), value)
    raise ValueError(f"no matching rule for field {field!r}")


def recall_at_k(hits_by_rank: Sequence[Iterable[int]], n_spans: int, k: int) -> float:
    """Share of the ``n_spans`` evidence spans hit by the first ``k`` results.
    ``hits_by_rank[i]`` is the set of span indexes the result at rank ``i + 1`` hits."""
    if n_spans <= 0:
        raise ValueError("a query needs at least one evidence span")
    found: set[int] = set()
    for hits in hits_by_rank[:k]:
        found.update(hits)
    return len(found) / n_spans


def reciprocal_rank(hits_by_rank: Sequence[Iterable[int]]) -> float:
    """1 / the rank of the first result that hits any span; 0 when none does."""
    for rank, hits in enumerate(hits_by_rank, start=1):
        if any(True for _ in hits):
            return 1.0 / rank
    return 0.0


@dataclass(frozen=True)
class CitationStats:
    """How a script's citations relate to the passages retrieved for its run."""

    scenes: int
    scenes_cited: int
    """Scenes with at least one citation."""
    citations: int
    """Citation entries over all scenes (a number cited by two scenes counts twice)."""
    citations_valid: int
    """Of those, the ones naming a passage retrieved for the run."""
    retrieved: int
    retrieved_cited: int
    """Retrieved passages cited by at least one scene."""


def citation_stats(
    scene_citations: Sequence[Sequence[int]], retrieved: Iterable[int]
) -> CitationStats:
    """Citation validity and coverage for one script: ``scene_citations`` is each scene's
    list of cited passage numbers, ``retrieved`` the numbers of the run's passages."""
    known = set(retrieved)
    every = [n for cited in scene_citations for n in cited]
    return CitationStats(
        scenes=len(scene_citations),
        scenes_cited=sum(1 for cited in scene_citations if cited),
        citations=len(every),
        citations_valid=sum(1 for n in every if n in known),
        retrieved=len(known),
        retrieved_cited=len(known & set(every)),
    )


@dataclass(frozen=True)
class CriterionStats:
    judged: int
    """Rounds in which the criterion was judged (has a score)."""
    passed: int
    mean_score: float | None
    """Mean 1-5 score over the judged rounds (None if never judged)."""


def criterion_stats(
    rounds: Iterable[Sequence[Mapping[str, Any]]], names: Sequence[str]
) -> dict[str, CriterionStats]:
    """Per criterion over ``rounds`` (each a list of ``{criterion, score, passed}``): how
    often it was judged, passed, and its mean score. A round without a score for a
    criterion (e.g. a model criterion when code rejected the draft) does not count as
    judged."""
    seen: dict[str, list[Mapping[str, Any]]] = {name: [] for name in names}
    for scores in rounds:
        for score in scores:
            if score["criterion"] in seen:
                seen[score["criterion"]].append(score)
    return {
        name: CriterionStats(
            judged=len(found),
            passed=sum(1 for s in found if s["passed"]),
            mean_score=mean(float(s["score"]) for s in found) if found else None,
        )
        for name, found in seen.items()
    }


def mean(values: Iterable[float]) -> float:
    """Arithmetic mean; 0.0 for no values."""
    items = list(values)
    return fmean(items) if items else 0.0
