"""Score keyframe candidates, write the scores to their manifests, emit ``ScoreRecorded``.

::

    siglip = SiglipAlignment()                    # alignment, and identity on crops
    scorer = KeyframeScorer(store, alignment=siglip, identity=siglip,
                            aesthetic=LaionAesthetic(), detector=OwlDetector(),
                            style=CsdStyleEmbedder())
    mira = await scorer.character_refs("Mira", ref_digests, query=short_query(mira_look))
    look = await scorer.style_refs(style_digests)
    scores = [await scorer.score(d, prompt=shot.image_prompt, characters=[mira], style=look,
                                 events=emitter, parent_span_id=span) for d in candidates]
    decision = gate(scores)                       # studio.scoring.gate

Consistency is relative to the reference set
-------------------------------------------
A :class:`ReferenceSet` holds the embeddings of a character's (or the piece's style)
reference images and how similar they are **to each other** (mean pairwise cosine over
the ``n (n - 1) / 2`` pairs; at least two references). A candidate's similarity is its
mean cosine to the references, and its **ratio** is that similarity divided by the
references' mean pairwise similarity: 1.0 means "as close to the references as they are
to one another", whatever the embedding's absolute scale for this character, style or
art direction. The gate thresholds the ratio, not a fixed cosine. The ratio is only as
meaningful as the references are coherent: a set whose mean pairwise similarity is low
(unrelated images; in the validation, different characters reach about 0.5 with DINOv2)
inflates every ratio. Only a mean <= 0 is refused; :attr:`ReferenceSet.mean_pairwise` is
in the manifest for the reader to judge.

Identity features
-----------------
The identity embedder is SigLIP 2's image embedding of the crop
(:meth:`studio.scoring.local.SiglipAlignment.embed`), not DINOv2 (the plan's first
choice, :class:`~studio.scoring.local.DinoEmbedder`, used until 2026-11-27 and kept for
comparison). DINOv2's CLS feature follows silhouette, pose and background more than the
character: a keeper in a navy coat and hat scored 0.10-0.70x against her own studio
portraits in her scenes while a girl in a yellow raincoat, standing full-body, scored
0.84x. Side by side on the same crops, with the denominators and the caveats, in
``evals/reports/scoring-local-scorers-<date>.md`` (validation set and human characters)
and ``evals/reports/keyframes-*.md`` (the keyframes eval's own images). SigLIP 2
ratios sit on a different scale (other characters around 0.6x, not 0.1x), so the gate's
threshold moved with the features (:class:`~studio.scoring.gate.GateConfig`).

Character crops
---------------
Identity is scored on a crop of the character when a detector is given and the
character has a ``query`` (a short noun phrase, :func:`~studio.scoring.models.short_query`):
the detector proposes up to ``max_boxes`` boxes and the crop closest to the references
is used (so in a two-character shot each character is matched to its own box). When
nothing is detected the whole image is scored and the result says so
(``detected: false``); references are cropped the same way (their best box). A box
smaller than ``min_box_fraction`` of the image (default 2%: an eye, a button) is not taken
for the character (PNG images; the size of other formats is not read).

Style is scored on the whole image (style is global).

What is written
---------------
``annotate(digest, "scores", {...})`` with keys ``alignment``, ``aesthetic``,
``characters`` (per name: similarity, ratio, the references' statistics, detected, box),
``style`` and ``models`` (metric -> scoring model id@revision), then one
:class:`kit.runtime.events.ScoreRecorded` with the flat values.
"""

from __future__ import annotations

import asyncio
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import JsonValue

from kit.artifacts import ArtifactStore, check_digest
from kit.runtime.events import EventEmitter, ScoreRecorded
from studio.scoring.models import (
    AestheticModel,
    AlignmentModel,
    Box,
    ImageEmbedder,
    SubjectDetector,
    cosine,
)

__all__ = [
    "SCORES_NAMESPACE",
    "CandidateScores",
    "CharacterRefs",
    "CharacterScore",
    "KeyframeScorer",
    "ReferenceSet",
    "StyleScore",
]

SCORES_NAMESPACE = "scores"


@dataclass(frozen=True)
class ReferenceSet:
    """Reference embeddings and their mutual similarity (see the module docstring)."""

    model: str
    """The embedder (id@revision) that produced the embeddings."""
    digests: tuple[str, ...]
    embeddings: tuple[tuple[float, ...], ...]
    cropped: tuple[bool, ...]
    """Whether each reference was embedded on a detected crop."""
    mean_pairwise: float
    std_pairwise: float
    min_pairwise: float

    @classmethod
    def of(
        cls,
        model: str,
        digests: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        cropped: Sequence[bool] | None = None,
    ) -> ReferenceSet:
        if len(digests) != len(embeddings):
            raise ValueError("one embedding per reference digest")
        if len(digests) < 2 or len(set(digests)) != len(digests):
            raise ValueError("a reference set needs at least two distinct images, no repeats")
        sims = [
            cosine(embeddings[i], embeddings[j])
            for i in range(len(embeddings))
            for j in range(i + 1, len(embeddings))
        ]
        mean = statistics.fmean(sims)
        if not mean > 0.0:
            raise ValueError(
                f"the references are not similar to each other (mean pairwise cosine "
                f"{mean:.3f}): they cannot define the character or style"
            )
        return cls(
            model=model,
            digests=tuple(digests),
            embeddings=tuple(tuple(e) for e in embeddings),
            cropped=tuple(cropped) if cropped is not None else (False,) * len(digests),
            mean_pairwise=mean,
            std_pairwise=statistics.pstdev(sims),
            min_pairwise=min(sims),
        )

    @property
    def n(self) -> int:
        return len(self.digests)

    def similarity(self, vector: Sequence[float]) -> float:
        """Mean cosine of ``vector`` to the references."""
        return statistics.fmean(cosine(vector, e) for e in self.embeddings)

    def ratio(self, similarity: float) -> float:
        """``similarity`` relative to the references' own mean pairwise similarity."""
        return similarity / self.mean_pairwise

    def stats_json(self) -> dict[str, JsonValue]:
        return {
            "model": self.model,
            "n": self.n,
            "mean_pairwise": _r(self.mean_pairwise),
            "std_pairwise": _r(self.std_pairwise),
            "min_pairwise": _r(self.min_pairwise),
            "references": list(self.digests),
            "cropped": list(self.cropped),
        }


@dataclass(frozen=True)
class CharacterRefs:
    """A character's references for identity scoring."""

    name: str
    query: str | None
    """Detector query for crops; None scores whole images."""
    references: ReferenceSet


@dataclass(frozen=True)
class CharacterScore:
    name: str
    similarity: float
    """Mean cosine of the candidate (crop) to the character's references."""
    ratio: float
    """``similarity`` / the references' mean pairwise similarity."""
    reference_mean: float
    detected: bool
    """A crop was detected and scored (False: the whole image was scored)."""
    query: str | None
    box: Box | None


@dataclass(frozen=True)
class StyleScore:
    similarity: float
    ratio: float
    reference_mean: float


@dataclass(frozen=True)
class CandidateScores:
    """All scores of one candidate image."""

    artifact: str
    prompt: str
    alignment: float
    aesthetic: float
    characters: tuple[CharacterScore, ...] = ()
    style: StyleScore | None = None

    def character(self, name: str) -> CharacterScore | None:
        return next((c for c in self.characters if c.name == name), None)

    def flat(self) -> dict[str, float]:
        """Metric name -> value (the :class:`ScoreRecorded` payload)."""
        out = {"alignment": self.alignment, "aesthetic": self.aesthetic}
        for c in self.characters:
            out[f"consistency:{c.name}"] = c.similarity
            out[f"consistency_ratio:{c.name}"] = c.ratio
        if self.style is not None:
            out["style"] = self.style.similarity
            out["style_ratio"] = self.style.ratio
        return out


def _png_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a PNG's header; None for another format."""
    if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) < 24:
        return None
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def _r(x: float) -> float:
    return round(x, 6)


class KeyframeScorer:
    """Scores candidates with the given models (see the module docstring).

    ``detector`` and ``style`` are optional: without a detector identity is scored on
    whole images; without a style embedder no style score is produced.
    """

    def __init__(
        self,
        store: ArtifactStore,
        *,
        alignment: AlignmentModel,
        identity: ImageEmbedder,
        aesthetic: AestheticModel,
        detector: SubjectDetector | None = None,
        style: ImageEmbedder | None = None,
        max_boxes: int = 3,
        min_box_fraction: float = 0.02,
        namespace: str = SCORES_NAMESPACE,
    ) -> None:
        self.store = store
        self.alignment = alignment
        self.identity = identity
        self.aesthetic = aesthetic
        self.detector = detector
        self.style = style
        self.max_boxes = max_boxes
        self.min_box_fraction = min_box_fraction
        self.namespace = namespace

    async def _images(self, digests: Sequence[str]) -> list[bytes]:
        return [await self.store.get(check_digest(d)) for d in digests]

    def _boxes(self, image: bytes, query: str | None) -> list[Box]:
        if query is None or self.detector is None:
            return []
        boxes = self.detector.detect(image, query)
        size = _png_size(image)
        if size is not None:
            floor = self.min_box_fraction * size[0] * size[1]
            boxes = [b for b in boxes if (b.x1 - b.x0) * (b.y1 - b.y0) >= floor]
        return boxes[: self.max_boxes]

    async def character_refs(
        self, name: str, digests: Sequence[str], *, query: str | None = None
    ) -> CharacterRefs:
        """Embed a character's reference images (on their best crop if detected)."""
        images = await self._images(digests)

        def run() -> tuple[list[list[float]], list[bool]]:
            boxes = [next(iter(self._boxes(img, query)), None) for img in images]
            return self.identity.embed(images, boxes), [b is not None for b in boxes]

        embeddings, cropped = await asyncio.to_thread(run)
        refs = ReferenceSet.of(self.identity.name, digests, embeddings, cropped)
        return CharacterRefs(name=name, query=query, references=refs)

    async def style_refs(self, digests: Sequence[str]) -> ReferenceSet:
        """Embed the style reference images (whole images)."""
        if self.style is None:
            raise ValueError("this scorer has no style embedder")
        style = self.style
        images = await self._images(digests)
        embeddings = await asyncio.to_thread(style.embed, images)
        return ReferenceSet.of(style.name, digests, embeddings)

    async def score(
        self,
        digest: str,
        *,
        prompt: str,
        characters: Sequence[CharacterRefs] = (),
        style: ReferenceSet | None = None,
        events: EventEmitter | None = None,
        parent_span_id: str | None = None,
    ) -> CandidateScores:
        """Score one stored candidate, annotate its manifest, emit :class:`ScoreRecorded`."""
        (image,) = await self._images([digest])
        if style is not None and self.style is None:
            raise ValueError("style references given, but this scorer has no style embedder")
        scores = await asyncio.to_thread(self._score_sync, digest, image, prompt, characters, style)
        await self.store.annotate(
            digest, self.namespace, self._annotation(scores, characters, style)
        )
        if events is not None:
            events.emit(
                ScoreRecorded,
                span_id=f"score/{digest[:16]}",
                parent_span_id=parent_span_id,
                artifact=digest,
                namespace=self.namespace,
                scores=scores.flat(),
                models=self._models(scores),
            )
        return scores

    def _score_sync(
        self,
        digest: str,
        image: bytes,
        prompt: str,
        characters: Sequence[CharacterRefs],
        style: ReferenceSet | None,
    ) -> CandidateScores:
        (alignment,) = self.alignment.score(prompt, [image])
        (aesthetic,) = self.aesthetic.score([image])
        char_scores = [self.identity_score(image, ch) for ch in characters]
        style_score = None
        if style is not None:
            assert self.style is not None
            (vector,) = self.style.embed([image])
            sim = style.similarity(vector)
            style_score = StyleScore(sim, style.ratio(sim), style.mean_pairwise)
        values = [alignment, aesthetic, *(c.similarity for c in char_scores)]
        if style_score is not None:
            values.append(style_score.similarity)
        for value in values:
            if not math.isfinite(value):
                raise ValueError(f"a scorer returned {value} for {digest}")
        return CandidateScores(
            artifact=digest,
            prompt=prompt,
            alignment=alignment,
            aesthetic=aesthetic,
            characters=tuple(char_scores),
            style=style_score,
        )

    def identity_score(self, image: bytes, character: CharacterRefs) -> CharacterScore:
        """Identity of one character in an image (blocking; no annotation, no event): the
        detected crop closest to the references, else the whole image."""
        refs = character.references
        boxes = self._boxes(image, character.query)
        if boxes:
            vectors = self.identity.embed([image] * len(boxes), boxes)
            sims = [refs.similarity(v) for v in vectors]
            best = max(range(len(boxes)), key=lambda i: sims[i])
            sim, box = sims[best], boxes[best]
        else:
            (whole,) = self.identity.embed([image])
            sim, box = refs.similarity(whole), None
        return CharacterScore(
            name=character.name,
            similarity=sim,
            ratio=refs.ratio(sim),
            reference_mean=refs.mean_pairwise,
            detected=box is not None,
            query=character.query,
            box=box,
        )

    def _models(self, scores: CandidateScores) -> dict[str, str]:
        models = {"alignment": self.alignment.name, "aesthetic": self.aesthetic.name}
        for c in scores.characters:
            models[f"consistency:{c.name}"] = self.identity.name
            models[f"consistency_ratio:{c.name}"] = self.identity.name
        if scores.style is not None and self.style is not None:
            models["style"] = models["style_ratio"] = self.style.name
        if self.detector is not None and scores.characters:
            models["detector"] = self.detector.name
        return models

    def _annotation(
        self,
        scores: CandidateScores,
        characters: Sequence[CharacterRefs],
        style: ReferenceSet | None,
    ) -> dict[str, JsonValue]:
        refs = {ch.name: ch.references for ch in characters}
        chars: dict[str, Any] = {
            c.name: {
                "similarity": _r(c.similarity),
                "ratio": _r(c.ratio),
                "detected": c.detected,
                "query": c.query,
                "box": c.box.as_json() if c.box else None,
                "references": refs[c.name].stats_json(),
            }
            for c in scores.characters
        }
        out: dict[str, JsonValue] = {
            "prompt": scores.prompt,
            "alignment": _r(scores.alignment),
            "aesthetic": _r(scores.aesthetic),
            "characters": chars,
            "style": None,
            "models": dict(self._models(scores)),
        }
        if scores.style is not None and style is not None:
            out["style"] = {
                "similarity": _r(scores.style.similarity),
                "ratio": _r(scores.style.ratio),
                "references": style.stats_json(),
            }
        return out
