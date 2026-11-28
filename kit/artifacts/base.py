"""The artifact store interface: content-addressed bytes, each with a JSON manifest.

An **artifact** is an immutable blob (an image, a clip, an audio file) addressed by the
sha256 of its bytes (64 lowercase hex characters, :attr:`ArtifactRef.digest`). Storing
the same bytes twice stores them once. Next to each blob the store keeps a
:class:`Manifest`: size, media type, creation time, the **provenance** the first writer
gave (for generated media: kind, provider, model, model version, seed, prompt, cost, job
key, the canonical request) and **annotations** that later stages add without touching
the blob (scores, gate decisions)::

    ref = await store.put(png, media_type="image/png", provenance={"model": "m", "seed": 7})
    await store.annotate(ref.digest, "scores", {"alignment": 0.31})
    data = await store.get(ref.digest)          # verified against the digest
    manifest = await store.manifest(ref.digest)  # provenance + annotations

Contract of every implementation
--------------------------------
* ``put`` is idempotent and safe with concurrent writers (tasks or processes) of the
  same bytes: readers never see a partial blob or manifest, and the blob is stored
  before its manifest, so a manifest implies its blob. The **first** manifest written for
  a digest wins: a later ``put`` of the same bytes with other provenance keeps the
  existing manifest (the job table, not the manifest, maps every request to its output).
* ``get`` returns bytes whose sha256 is the digest (else :class:`ArtifactCorruptError`).
* ``annotate(digest, namespace, data)`` merges ``data`` into
  ``manifest.annotations[namespace]`` (shallow: keys in ``data`` replace those keys) as one
  atomic read-modify-write: concurrent annotators never lose each other's keys.
* Provenance and annotation values are JSON (no ``Decimal``: write money as a string).
* Unknown digest: :class:`ArtifactNotFoundError`; a malformed digest: ``ValueError``.

The default implementation is :class:`kit.artifacts.FilesystemArtifactStore`. An
S3-compatible store (planned for the deployment) implements the same protocol: blobs
and manifests as objects keyed by digest, ``put`` with a conditional write
(``If-None-Match: *``) and ``annotate`` with a compare-and-swap on the manifest's ETag.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

__all__ = [
    "ArtifactCorruptError",
    "ArtifactError",
    "ArtifactNotFoundError",
    "ArtifactRef",
    "ArtifactStore",
    "Manifest",
    "check_digest",
    "digest_of",
]

_DIGEST = re.compile(r"^[0-9a-f]{64}$")


class ArtifactError(Exception):
    """Base class of artifact store errors."""


class ArtifactNotFoundError(ArtifactError, LookupError):
    """No artifact (or no manifest) with this digest."""


class ArtifactCorruptError(ArtifactError):
    """The stored bytes do not hash to their digest, or the manifest is unreadable."""


def digest_of(data: bytes) -> str:
    """The artifact digest of ``data``: sha256, lowercase hex."""
    return hashlib.sha256(data).hexdigest()


def check_digest(digest: str) -> str:
    """``digest`` if it is 64 lowercase hex characters, else ``ValueError`` (so a digest
    can never name a path outside the store)."""
    if not isinstance(digest, str) or not _DIGEST.match(digest):
        raise ValueError(f"not an artifact digest (sha256, 64 lowercase hex): {digest!r}")
    return digest


@dataclass(frozen=True)
class ArtifactRef:
    """A stored artifact."""

    digest: str
    """sha256 of the bytes (lowercase hex)."""
    size: int
    media_type: str


class Manifest(BaseModel):
    """The JSON document stored next to each blob (see the module docstring)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    v: Literal[1] = 1
    digest: str
    size: int
    media_type: str
    created_at: AwareDatetime
    provenance: dict[str, JsonValue] = Field(default_factory=dict)
    annotations: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)

    @property
    def ref(self) -> ArtifactRef:
        return ArtifactRef(digest=self.digest, size=self.size, media_type=self.media_type)


@runtime_checkable
class ArtifactStore(Protocol):
    """Content-addressed blobs with manifests (contract: the module docstring)."""

    async def put(
        self,
        data: bytes,
        *,
        media_type: str,
        provenance: Mapping[str, JsonValue] | None = None,
    ) -> ArtifactRef:
        """Store ``data`` (if new) and its manifest (if none exists yet)."""
        ...

    async def get(self, digest: str) -> bytes:
        """The bytes, verified against the digest."""
        ...

    async def exists(self, digest: str) -> bool:
        """Whether the blob and its manifest are stored."""
        ...

    async def manifest(self, digest: str) -> Manifest: ...

    async def annotate(
        self, digest: str, namespace: str, data: Mapping[str, JsonValue]
    ) -> Manifest:
        """Merge ``data`` into ``annotations[namespace]`` atomically; returns the result."""
        ...
