"""The default artifact store: a directory on the local filesystem.

Layout under ``root``::

    sha256/<first two hex>/<digest>        the blob
    sha256/<first two hex>/<digest>.json   its manifest
    sha256/<first two hex>/<digest>.lock   lock file for annotate (empty)

How the contract of :mod:`kit.artifacts.base` is met:

* **Atomic writes.** Every file is written to a temporary file in the same directory,
  flushed and ``fsync``\\ ed, then moved into place, and the directory is ``fsync``\\ ed:
  readers see the whole file or nothing, and a file that is visible survives a crash.
  A crash can leave a ``.tmp-*`` file behind; it is never read (safe to delete).
* **Concurrent writers.** A blob is moved into place with ``os.replace``: two writers of
  the same bytes both install a complete, identical file. A manifest is installed with
  ``os.link``, which fails if the name exists, so exactly one manifest (the first) wins.
* **Annotate** holds an exclusive ``flock`` on the artifact's lock file (across threads
  and processes on this machine) around read-modify-replace of the manifest. ``flock``
  is not reliable on network filesystems (NFS): use a local disk, or the S3 store later.
* The blocking file I/O runs in a worker thread (``asyncio.to_thread``).
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from pydantic import JsonValue, ValidationError

from kit.artifacts.base import (
    ArtifactCorruptError,
    ArtifactNotFoundError,
    ArtifactRef,
    Manifest,
    check_digest,
    digest_of,
)

__all__ = ["FilesystemArtifactStore"]


class FilesystemArtifactStore:
    """:class:`~kit.artifacts.base.ArtifactStore` in a local directory (see the module
    docstring). Several stores (and processes) may share one ``root``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def __repr__(self) -> str:
        return f"FilesystemArtifactStore({str(self.root)!r})"

    # ------------------------------------------------------------------ paths

    def path(self, digest: str) -> Path:
        """Local path of the blob (for tools that need a file, such as ffmpeg). Read it,
        never write it."""
        check_digest(digest)
        return self.root / "sha256" / digest[:2] / digest

    def _manifest_path(self, digest: str) -> Path:
        return self.path(digest).with_name(digest + ".json")

    def _lock_path(self, digest: str) -> Path:
        return self.path(digest).with_name(digest + ".lock")

    # ------------------------------------------------------------------ protocol

    async def put(
        self,
        data: bytes,
        *,
        media_type: str,
        provenance: Mapping[str, JsonValue] | None = None,
    ) -> ArtifactRef:
        return await asyncio.to_thread(self._put, bytes(data), media_type, dict(provenance or {}))

    async def get(self, digest: str) -> bytes:
        return await asyncio.to_thread(self._get, digest)

    async def exists(self, digest: str) -> bool:
        return await asyncio.to_thread(self._exists, digest)

    async def manifest(self, digest: str) -> Manifest:
        return await asyncio.to_thread(self._read_manifest, digest)

    async def annotate(
        self, digest: str, namespace: str, data: Mapping[str, JsonValue]
    ) -> Manifest:
        return await asyncio.to_thread(self._annotate, digest, namespace, dict(data))

    # ------------------------------------------------------------------ sync parts

    def _put(self, data: bytes, media_type: str, provenance: dict[str, JsonValue]) -> ArtifactRef:
        if not media_type:
            raise ValueError("media_type is required")
        digest = digest_of(data)
        blob = self.path(digest)
        blob.parent.mkdir(parents=True, exist_ok=True)
        if not blob.exists():
            _install(blob, data, exclusive=False)
        manifest = Manifest(
            digest=digest,
            size=len(data),
            media_type=media_type,
            created_at=datetime.now(UTC),
            provenance=provenance,
        )
        target = self._manifest_path(digest)
        if not target.exists():
            _install(target, _manifest_bytes(manifest), exclusive=True)
        return self._read_manifest(digest).ref

    def _get(self, digest: str) -> bytes:
        try:
            data = self.path(digest).read_bytes()
        except FileNotFoundError:
            raise ArtifactNotFoundError(f"no artifact {digest} in {self.root}") from None
        if digest_of(data) != digest:
            raise ArtifactCorruptError(
                f"artifact {digest} in {self.root} is corrupt: its bytes hash to {digest_of(data)}"
            )
        return data

    def _exists(self, digest: str) -> bool:
        return self.path(digest).is_file() and self._manifest_path(digest).is_file()

    def _read_manifest(self, digest: str) -> Manifest:
        path = self._manifest_path(digest)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            raise ArtifactNotFoundError(f"no artifact {digest} in {self.root}") from None
        try:
            manifest = Manifest.model_validate_json(raw)
        except ValidationError as exc:
            raise ArtifactCorruptError(f"manifest {path} is unreadable: {exc}") from None
        if manifest.digest != digest:
            raise ArtifactCorruptError(f"manifest {path} names another digest")
        return manifest

    def _annotate(self, digest: str, namespace: str, data: dict[str, JsonValue]) -> Manifest:
        if not namespace:
            raise ValueError("namespace is required")
        self._read_manifest(digest)  # not found / corrupt before taking the lock
        with self._lock_path(digest).open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                current = self._read_manifest(digest)
                annotations = dict(current.annotations)
                annotations[namespace] = {**annotations.get(namespace, {}), **data}
                # validated as a whole: non-JSON values are refused before anything is written
                updated = Manifest.model_validate(
                    {**current.model_dump(), "annotations": annotations}
                )
                _install(self._manifest_path(digest), _manifest_bytes(updated), exclusive=False)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        return updated


def _manifest_bytes(manifest: Manifest) -> bytes:
    data = manifest.model_dump(mode="json")
    return json.dumps(data, sort_keys=True, indent=1, allow_nan=False).encode()


def _install(target: Path, data: bytes, *, exclusive: bool) -> None:
    """Write ``data`` to a temporary file next to ``target``, fsync it, move it into
    place (``os.link``: only if ``target`` does not exist; else ``os.replace``), fsync
    the directory."""
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if exclusive:
            with contextlib.suppress(FileExistsError):  # another writer was first: theirs
                os.link(tmp, target)
        else:
            os.replace(tmp, target)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
    dir_fd = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
