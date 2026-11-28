"""The image scoring models behind four small protocols, with deterministic fakes.

==========================  ===============================  ===============================
role                        local model (``media`` extra)    fake (offline tests)
==========================  ===============================  ===============================
:class:`AlignmentModel`     SigLIP 2 base/16 @384:           :class:`FakeAlignment`
(prompt-image match)        ``sigmoid(logit)``, in [0, 1]
:class:`ImageEmbedder`      DINOv2 base (identity, on        :class:`FakeEmbedder`
(unit vectors)              crops); CSD ViT-L (style)
:class:`AestheticModel`     LAION aesthetic head v2 on       :class:`FakeAesthetic`
(ranking only)              CLIP ViT-L/14, about 1..10
:class:`SubjectDetector`    OWLv2 base/16 ensemble           :class:`FakeDetector`
(character crops)           (zero-shot boxes for a text)
==========================  ===============================  ===============================

The local models live in :mod:`studio.scoring.local` (torch, transformers and pillow
are imported only there, when a model is constructed). Images cross every interface as
**encoded bytes** (PNG / JPEG, as stored in the artifact store), so this module and the
fakes need no imaging library. The methods are synchronous (GPU work blocks); async
callers run them in a worker thread, as :mod:`studio.scoring.scorer` does.

The fakes are pure functions of the bytes (sha256) and the text, so tests are
reproducible; each takes an override table (artifact digest -> value) so a test can
arrange "this candidate is off-prompt" or "this one looks like the references".
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from kit.artifacts import digest_of

__all__ = [
    "AestheticModel",
    "AlignmentModel",
    "Box",
    "FakeAesthetic",
    "FakeAlignment",
    "FakeDetector",
    "FakeEmbedder",
    "ImageEmbedder",
    "SubjectDetector",
    "cosine",
    "short_query",
]


@dataclass(frozen=True)
class Box:
    """A detected region in pixel coordinates of the image (``x1``/``y1`` exclusive)."""

    x0: int
    y0: int
    x1: int
    y1: int
    score: float
    """The detector's confidence."""

    def __post_init__(self) -> None:
        if not (0 <= self.x0 < self.x1 and 0 <= self.y0 < self.y1):
            raise ValueError(f"not a box: {self}")

    def as_json(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1, round(self.score, 4)]


class AlignmentModel(Protocol):
    """How well each image matches a text prompt (higher is better)."""

    @property
    def name(self) -> str:
        """Model id and revision."""
        ...

    def score(self, prompt: str, images: Sequence[bytes]) -> list[float]: ...


class ImageEmbedder(Protocol):
    """Unit-length feature vectors of images, or of a region of each (``boxes``)."""

    @property
    def name(self) -> str: ...

    def embed(
        self, images: Sequence[bytes], boxes: Sequence[Box | None] | None = None
    ) -> list[list[float]]:
        """One unit vector per image; ``boxes[i]`` (if given and not None) crops image i
        first."""
        ...


class AestheticModel(Protocol):
    """A scalar "how good does it look" score for ranking candidates."""

    @property
    def name(self) -> str: ...

    def score(self, images: Sequence[bytes]) -> list[float]: ...


class SubjectDetector(Protocol):
    """Zero-shot boxes for a short text query (``"a red fox"``), best first."""

    @property
    def name(self) -> str: ...

    def detect(self, image: bytes, query: str) -> list[Box]: ...


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity (the embedders return unit vectors, so this is the dot product
    up to rounding)."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        raise ValueError("cosine of a zero vector")
    return dot / (na * nb)


_CLAUSE = re.compile(r"[,;:.()]")


def short_query(description: str, max_words: int = 6) -> str:
    """A detector query from a character description: its first clause, at most
    ``max_words`` words (OWLv2 reads at most 16 tokens). ``"a small red fox, green scarf"``
    -> ``"a small red fox"``."""
    words = _CLAUSE.split(description.strip(), maxsplit=1)[0].split()
    if not words:
        raise ValueError("empty description")
    return " ".join(words[:max_words])


# --------------------------------------------------------------------------- fakes


def _unit(material: str) -> float:
    """A deterministic number in [0, 1) from ``material``."""
    h = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


class FakeAlignment:
    """``scores[digest]`` if given, else a hash of (prompt, image) in [0, 0.5)."""

    name = "fake-alignment"

    def __init__(self, scores: Mapping[str, float] | None = None) -> None:
        self.scores = dict(scores or {})
        self.calls = 0

    def score(self, prompt: str, images: Sequence[bytes]) -> list[float]:
        self.calls += 1
        out = []
        for image in images:
            digest = digest_of(image)
            value = self.scores.get(digest)
            out.append(value if value is not None else 0.5 * _unit(f"{prompt}\0{digest}"))
        return out


class FakeAesthetic:
    """``scores[digest]`` if given, else a hash of the image in [4, 6)."""

    name = "fake-aesthetic"

    def __init__(self, scores: Mapping[str, float] | None = None) -> None:
        self.scores = dict(scores or {})
        self.calls = 0

    def score(self, images: Sequence[bytes]) -> list[float]:
        self.calls += 1
        out = []
        for image in images:
            digest = digest_of(image)
            value = self.scores.get(digest)
            out.append(value if value is not None else 4.0 + 2.0 * _unit(digest))
        return out


class FakeEmbedder:
    """Unit vectors: ``vectors[digest]`` (normalised) if given, else hashed from the image
    bytes (and the box, so a crop differs from the whole image) with all components
    positive, so default vectors are mutually similar (cosine > 0)."""

    def __init__(
        self,
        vectors: Mapping[str, Sequence[float]] | None = None,
        *,
        dimension: int = 8,
        name: str = "fake-embedder",
    ) -> None:
        self.vectors = {k: list(v) for k, v in (vectors or {}).items()}
        self.dimension = dimension
        self.name = name
        self.calls = 0

    def embed(
        self, images: Sequence[bytes], boxes: Sequence[Box | None] | None = None
    ) -> list[list[float]]:
        self.calls += 1
        if boxes is not None and len(boxes) != len(images):
            raise ValueError("one box (or None) per image")
        out = []
        for i, image in enumerate(images):
            digest = digest_of(image)
            box = boxes[i] if boxes is not None else None
            vector = self.vectors.get(digest)
            if vector is None:
                material = f"{digest}\0{box.as_json() if box else ''}"
                # Components in [0.5, 1.5): any two default vectors have a positive cosine
                # (as real embeddings of one character's images do), so a reference set of
                # default vectors is always valid. Use ``vectors`` for "unlike" images.
                vector = [0.5 + _unit(f"{material}\0{d}") for d in range(self.dimension)]
            norm = math.sqrt(sum(x * x for x in vector))
            out.append([x / norm for x in vector])
        return out


class FakeDetector:
    """``boxes[digest]`` if given (``[]`` = nothing found), else one box over the central
    half of a ``size`` x ``size`` image."""

    name = "fake-detector"

    def __init__(self, boxes: Mapping[str, Sequence[Box]] | None = None, *, size: int = 64):
        self.boxes = {k: list(v) for k, v in (boxes or {}).items()}
        self.size = size
        self.queries: list[str] = []

    def detect(self, image: bytes, query: str) -> list[Box]:
        self.queries.append(query)
        found = self.boxes.get(digest_of(image))
        if found is not None:
            return sorted(found, key=lambda b: -b.score)
        q = self.size // 4
        return [Box(q, q, self.size - q, self.size - q, 0.9)]
