"""Opt-in live checks of the local image model and the scorers on the GPU.

Skipped unless ``SHOWRUNNER_LIVE_GPU=1``; needs the ``media`` extra and the weights in
the Hugging Face cache (``studio.media.flux2.download_flux2()``,
``studio.scoring.local.download_scoring_models()``). Nothing is fetched: the models load
from the cache only, and the test-wide network guard stays on. Wants the whole GPU (about
7 GB for the image model): do not run it while another process holds the GPU.

    SHOWRUNNER_LIVE_GPU=1 uv run --extra media pytest tests/live/test_media_gpu_live.py -v -s
"""

from __future__ import annotations

import importlib
import io
import os
from collections.abc import Iterator
from typing import Any

import pytest

from kit.artifacts import FilesystemArtifactStore
from kit.llm.ledger import Ledger
from kit.llm.pricing import default_price_table
from kit.runtime.events import EventEmitter, MemoryEventSink, ScoreRecorded
from studio.media import JobRunner, MemoryJobStore
from studio.media.flux2 import MODEL_VERSION, Flux2KleinProvider
from studio.scoring import KeyframeScorer, gate, short_query

LIVE = os.environ.get("SHOWRUNNER_LIVE_GPU") == "1"
pytestmark = pytest.mark.skipif(not LIVE, reason="set SHOWRUNNER_LIVE_GPU=1 to run")

FOX = "a small red fox with a green knitted scarf and amber eyes"
STYLE = "storybook watercolour illustration, soft pastel colours"


def torch() -> Any:
    return importlib.import_module("torch")


def size_of(png: bytes) -> tuple[int, int]:
    image = importlib.import_module("PIL.Image").open(io.BytesIO(png))
    return image.size


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> FilesystemArtifactStore:
    return FilesystemArtifactStore(tmp_path_factory.mktemp("artifacts"))


@pytest.fixture(scope="module")
def provider(store: FilesystemArtifactStore) -> Iterator[Flux2KleinProvider]:
    p = Flux2KleinProvider(artifacts=store)
    yield p
    p.unload()


async def test_generates_deterministic_pngs_and_frees_the_gpu(
    provider: Flux2KleinProvider,
) -> None:
    request = provider.request(f"{FOX}, in a snowy forest. {STYLE}", seed=11, width=512, height=512)
    first = await provider.generate(request, idempotency_key=request.key)
    again = await provider.generate(request, idempotency_key=request.key)
    other = await provider.generate(
        request.model_copy(update={"seed": 12}), idempotency_key="other"
    )
    print("\nmetadata:", dict(first.metadata))
    assert first.data[:8] == b"\x89PNG\r\n\x1a\n"
    assert size_of(first.data) == (512, 512)
    assert first.cost == 0
    assert first.data == again.data  # same request, same bytes
    assert other.data != first.data
    meta = first.metadata
    assert (meta["seed"], meta["steps"], meta["model_version"]) == (11, 4, MODEL_VERSION)
    assert provider.loaded
    provider.unload()
    assert not provider.loaded
    assert torch().cuda.memory_allocated() < 64 * 2**20  # all but scraps given back
    reloaded = await provider.generate(request, idempotency_key=request.key)
    assert reloaded.data == first.data  # also after a reload


async def test_job_runner_second_run_is_a_cache_hit_at_zero_cost(
    provider: Flux2KleinProvider, store: FilesystemArtifactStore
) -> None:
    ledger = Ledger(table=default_price_table())
    runner = JobRunner(MemoryJobStore(), store, ledger)
    request = provider.request(f"{FOX}, on a beach. {STYLE}", seed=5, width=512, height=512)
    first = await runner.run(request, provider, labels={"run_id": "r1", "stage": "keyframes"})
    second = await runner.run(request, provider, labels={"run_id": "r2", "stage": "keyframes"})
    assert not first.cache_hit
    assert second.cache_hit
    assert second.artifact == first.artifact
    assert ledger.totals(run_id="r2").cost_total == 0
    manifest = await store.manifest(first.artifact.digest)
    meta: Any = manifest.provenance["provider_metadata"]
    assert meta["model_version"] == MODEL_VERSION
    assert manifest.provenance["seed"] == 5


async def test_reference_image_request(
    provider: Flux2KleinProvider, store: FilesystemArtifactStore
) -> None:
    p = provider
    portrait = await p.generate(
        p.request(f"{FOX}, full-body portrait, plain background. {STYLE}", seed=1, width=512),
        idempotency_key="portrait",
    )
    ref = await store.put(portrait.data, media_type="image/png")
    scene = await p.generate(
        p.request(
            f"{FOX}, reading in a library. {STYLE}",
            seed=2,
            width=512,
            height=512,
            references=(ref.digest,),
        ),
        idempotency_key="scene",
    )
    print("\nwith reference:", dict(scene.metadata))
    assert size_of(scene.data) == (512, 512)
    assert scene.metadata["references"] == [ref.digest]


async def test_scorers_annotate_and_prefer_the_right_prompt(
    provider: Flux2KleinProvider, store: FilesystemArtifactStore
) -> None:
    local = importlib.import_module("studio.scoring.local")
    digests = []
    for seed, prompt in [
        (21, f"{FOX}, full-body portrait, plain background. {STYLE}"),
        (22, f"{FOX}, full-body portrait, plain background. {STYLE}"),
        (23, f"{FOX}, in a snowy forest. {STYLE}"),
        (24, f"a boxy grey robot with round orange eyes, in a snowy forest. {STYLE}"),
    ]:
        out = await provider.generate(
            provider.request(prompt, seed=seed, width=512, height=512), idempotency_key=str(seed)
        )
        digests.append((await store.put(out.data, media_type="image/png")).digest)
    provider.unload()
    sink = MemoryEventSink()
    emitter = EventEmitter(
        envelope={
            "run_id": "r",
            "invocation_id": "i",
            "root_invocation_id": "i",
            "agent": "keyframes",
            "stage": "keyframes",
        },
        seq=0,
        sinks=[sink],
    )
    siglip = local.SiglipAlignment()  # alignment, and identity on crops (as the CLI)
    models = [siglip, local.LaionAesthetic(), local.OwlDetector(), local.CsdStyleEmbedder()]
    alignment = identity = siglip
    _, aesthetic, detector, style = models
    scorer = KeyframeScorer(
        store,
        alignment=alignment,
        identity=identity,
        aesthetic=aesthetic,
        detector=detector,
        style=style,
    )
    try:
        fox = await scorer.character_refs("Mira", digests[:2], query=short_query(FOX))
        look = await scorer.style_refs(digests[:2])
        prompt = f"{FOX}, in a snowy forest. {STYLE}"
        right = await scorer.score(
            digests[2], prompt=prompt, characters=[fox], style=look, events=emitter
        )
        wrong = await scorer.score(
            digests[3], prompt=prompt, characters=[fox], style=look, events=emitter
        )
    finally:
        for m in models:
            m.unload()
    print("\nright:", right.flat(), "\nwrong:", wrong.flat())
    assert right.alignment > wrong.alignment
    r, w = right.character("Mira"), wrong.character("Mira")
    assert r is not None
    assert w is not None
    assert r.ratio > w.ratio
    assert [e.artifact for e in sink.events if isinstance(e, ScoreRecorded)] == digests[2:]
    scores: Any = (await store.manifest(digests[2])).annotations["scores"]
    assert scores["models"]["alignment"].startswith("google/siglip2-base-patch16-384@")
    decision = gate([right, wrong])
    print("gate:", decision.as_json())
    assert decision.best == right.artifact
