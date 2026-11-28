"""Content-addressed artifact store with per-artifact JSON manifests.

* :mod:`kit.artifacts.base`: the :class:`ArtifactStore` protocol, :class:`ArtifactRef`,
  :class:`Manifest` (provenance + annotations) and errors; the contract every store meets.
* :mod:`kit.artifacts.filesystem`: :class:`FilesystemArtifactStore`, the default.
"""

from kit.artifacts.base import (
    ArtifactCorruptError,
    ArtifactError,
    ArtifactNotFoundError,
    ArtifactRef,
    ArtifactStore,
    Manifest,
    check_digest,
    digest_of,
)
from kit.artifacts.filesystem import FilesystemArtifactStore

__all__ = [
    "ArtifactCorruptError",
    "ArtifactError",
    "ArtifactNotFoundError",
    "ArtifactRef",
    "ArtifactStore",
    "FilesystemArtifactStore",
    "Manifest",
    "check_digest",
    "digest_of",
]
