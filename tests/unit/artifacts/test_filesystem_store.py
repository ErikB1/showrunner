"""The filesystem artifact store: content addressing, atomic writes, manifests, annotate."""

from __future__ import annotations

import asyncio
import hashlib
import json
import multiprocessing
from pathlib import Path

import pytest

from kit.artifacts import (
    ArtifactCorruptError,
    ArtifactNotFoundError,
    ArtifactStore,
    FilesystemArtifactStore,
    digest_of,
)


@pytest.fixture
def store(tmp_path: Path) -> FilesystemArtifactStore:
    return FilesystemArtifactStore(tmp_path / "artifacts")


def test_implements_the_protocol(store: FilesystemArtifactStore) -> None:
    assert isinstance(store, ArtifactStore)


async def test_put_get_roundtrip_is_content_addressed(store: FilesystemArtifactStore) -> None:
    ref = await store.put(b"hello", media_type="text/plain", provenance={"model": "m"})
    assert ref.digest == hashlib.sha256(b"hello").hexdigest() == digest_of(b"hello")
    assert (ref.size, ref.media_type) == (5, "text/plain")
    assert await store.get(ref.digest) == b"hello"
    assert await store.exists(ref.digest)
    assert store.path(ref.digest).read_bytes() == b"hello"
    manifest = await store.manifest(ref.digest)
    assert manifest.provenance == {"model": "m"}
    assert manifest.annotations == {}
    assert manifest.ref == ref


async def test_same_bytes_are_stored_once_and_the_first_manifest_wins(
    store: FilesystemArtifactStore,
) -> None:
    a = await store.put(b"x", media_type="image/png", provenance={"prompt": "first"})
    b = await store.put(b"x", media_type="image/png", provenance={"prompt": "second"})
    assert a == b
    assert (await store.manifest(a.digest)).provenance == {"prompt": "first"}
    files = sorted(p.name for p in store.path(a.digest).parent.iterdir())
    assert files == [a.digest, a.digest + ".json"]  # no temp files left behind


async def test_unknown_and_malformed_digests(store: FilesystemArtifactStore) -> None:
    missing = digest_of(b"never stored")
    with pytest.raises(ArtifactNotFoundError):
        await store.get(missing)
    with pytest.raises(ArtifactNotFoundError):
        await store.manifest(missing)
    with pytest.raises(ArtifactNotFoundError):
        await store.annotate(missing, "scores", {"a": 1})
    assert not await store.exists(missing)
    for bad in ("../../etc/passwd", "ABC", missing.upper(), missing[:-1]):
        with pytest.raises(ValueError, match="digest"):
            await store.get(bad)


async def test_corrupt_blob_is_detected(store: FilesystemArtifactStore) -> None:
    ref = await store.put(b"original", media_type="text/plain")
    store.path(ref.digest).write_bytes(b"tampered")
    with pytest.raises(ArtifactCorruptError):
        await store.get(ref.digest)


async def test_missing_blob_is_reinstalled_by_put(store: FilesystemArtifactStore) -> None:
    ref = await store.put(b"data", media_type="text/plain")
    store.path(ref.digest).unlink()
    assert not await store.exists(ref.digest)
    await store.put(b"data", media_type="text/plain")
    assert await store.get(ref.digest) == b"data"


async def test_annotate_merges_per_namespace_and_persists(
    store: FilesystemArtifactStore, tmp_path: Path
) -> None:
    ref = await store.put(b"img", media_type="image/png", provenance={"seed": 1})
    await store.annotate(ref.digest, "scores", {"alignment": 0.3, "aesthetic": 5})
    await store.annotate(ref.digest, "scores", {"alignment": 0.4})
    after = await store.annotate(ref.digest, "gate", {"passed": True})
    assert after.annotations == {
        "scores": {"alignment": 0.4, "aesthetic": 5},
        "gate": {"passed": True},
    }
    reopened = FilesystemArtifactStore(tmp_path / "artifacts")
    assert (await reopened.manifest(ref.digest)).annotations == after.annotations
    assert (await reopened.manifest(ref.digest)).provenance == {"seed": 1}
    on_disk = json.loads(store.path(ref.digest).with_name(ref.digest + ".json").read_text())
    assert on_disk["annotations"]["gate"] == {"passed": True}


async def test_concurrent_writers_of_the_same_bytes(store: FilesystemArtifactStore) -> None:
    data = bytes(range(256)) * 4000
    refs = await asyncio.gather(
        *(
            store.put(data, media_type="application/octet-stream", provenance={"n": i})
            for i in range(16)
        )
    )
    assert len({r.digest for r in refs}) == 1
    assert await store.get(refs[0].digest) == data
    assert (await store.manifest(refs[0].digest)).provenance["n"] in range(16)


async def test_concurrent_annotators_lose_no_keys(store: FilesystemArtifactStore) -> None:
    ref = await store.put(b"img", media_type="image/png")
    await asyncio.gather(*(store.annotate(ref.digest, "scores", {f"s{i}": i}) for i in range(24)))
    scores = (await store.manifest(ref.digest)).annotations["scores"]
    assert scores == {f"s{i}": i for i in range(24)}


def _annotate_in_process(root: str, digest: str, worker: int) -> None:
    async def main() -> None:
        store = FilesystemArtifactStore(root)
        for i in range(10):
            await store.annotate(digest, "scores", {f"w{worker}-{i}": i})

    asyncio.run(main())


async def test_annotators_in_several_processes_lose_no_keys(
    store: FilesystemArtifactStore,
) -> None:
    ref = await store.put(b"shared", media_type="image/png")
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_annotate_in_process, args=(str(store.root), ref.digest, w))
        for w in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    scores = (await store.manifest(ref.digest)).annotations["scores"]
    assert len(scores) == 40


async def test_annotation_values_must_be_json(store: FilesystemArtifactStore) -> None:
    ref = await store.put(b"img", media_type="image/png")
    with pytest.raises(ValueError, match="validation error"):
        await store.annotate(ref.digest, "scores", {"bad": object()})  # type: ignore[dict-item]
    assert (await store.manifest(ref.digest)).annotations == {}


async def test_nan_is_not_json(store: FilesystemArtifactStore) -> None:
    ref = await store.put(b"img", media_type="image/png")
    with pytest.raises(ValueError, match="JSON compliant"):
        await store.annotate(ref.digest, "scores", {"bad": float("nan")})
    with pytest.raises(ValueError, match="JSON compliant"):
        await store.put(b"other", media_type="image/png", provenance={"x": float("inf")})
