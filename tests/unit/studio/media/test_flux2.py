"""The FLUX.2 klein provider's offline behaviour: requests, refusals, price (no torch)."""

from __future__ import annotations

import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from kit.artifacts import FilesystemArtifactStore, digest_of
from kit.llm.pricing import PriceNotFoundError, PriceTable, default_price_table, media_cost
from studio.media import MediaProvider, MediaRequest, UnsupportedMediaRequest
from studio.media.flux2 import (
    DEFAULT_SIZE,
    DEFAULT_STEPS,
    MODEL,
    MODEL_VERSION,
    PROVIDER,
    Flux2KleinProvider,
)

ROOT = Path(__file__).resolve().parents[4]


class NoGpu(Flux2KleinProvider):
    """Stops before the model: records what would be generated."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.calls: list[tuple[Any, ...]] = []

    def _generate(
        self,
        prompt: str,
        seed: int,
        width: int,
        height: int,
        steps: int,
        references: list[bytes],
    ) -> tuple[bytes, dict[str, Any]]:
        self.calls.append((prompt, seed, width, height, steps, references))
        return b"\x89PNG fake", {"seed": seed}


def test_is_a_media_provider() -> None:
    assert isinstance(Flux2KleinProvider(), MediaProvider)
    assert Flux2KleinProvider().name == PROVIDER == "diffusers"


def test_request_fills_defaults() -> None:
    r = Flux2KleinProvider().request("a fox", seed=3)
    assert (r.kind, r.provider, r.model, r.model_version) == (
        "image",
        PROVIDER,
        MODEL,
        MODEL_VERSION,
    )
    assert (r.width, r.height, r.steps) == (*DEFAULT_SIZE, DEFAULT_STEPS)
    assert r.key == Flux2KleinProvider().request("a fox", seed=3).key
    assert r.key != Flux2KleinProvider().request("a fox", seed=4).key


def test_the_price_table_has_an_explicit_zero_entry() -> None:
    table = default_price_table()
    assert media_cost(table, provider=PROVIDER, model=MODEL, unit="image", quantity=1) == 0
    quote = table.lookup(PROVIDER, MODEL)
    assert not quote.free  # an explicit entry, not a free provider
    assert quote.entry is not None
    assert quote.entry.units == {"image": Decimal(0)}


def base(**overrides: Any) -> MediaRequest:
    fields: dict[str, Any] = {
        "kind": "image",
        "provider": PROVIDER,
        "model": MODEL,
        "model_version": MODEL_VERSION,
        "prompt": "a fox",
        "seed": 1,
    }
    fields.update(overrides)
    return MediaRequest(**fields)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"kind": "video"}, "makes images"),
        ({"provider": "other"}, "request is for"),
        ({"model": "flux.2-klein-9b"}, "request is for"),
        ({"model_version": "older"}, "this build is"),
        ({"negative_prompt": "blurry"}, "distilled"),
        ({"guidance": "3.5"}, "distilled"),
        ({"params": {"sampler": "euler"}}, "distilled"),
        ({"width": 770}, "multiples of 16"),
        ({"height": 128}, "multiples of 16"),
        ({"width": 1040}, "multiples of 16"),
        ({"width": 1024, "height": 1024}, "at most 589824 pixels"),
        ({"steps": 51}, "at most 50"),
        ({"seed": 2**63}, "below 2"),
        ({"references": tuple(digest_of(bytes([i])) for i in range(5))}, "at most 4"),
        ({"references": (digest_of(b"x"),)}, "artifact store"),
    ],
)
async def test_refuses_what_it_cannot_serve(overrides: dict[str, Any], message: str) -> None:
    provider = NoGpu()
    with pytest.raises(UnsupportedMediaRequest, match=message):
        await provider.generate(base(**overrides), idempotency_key="k")
    assert provider.calls == []


async def test_unpriced_model_fails_before_generating() -> None:
    provider = NoGpu(table=PriceTable())
    with pytest.raises(PriceNotFoundError):
        await provider.generate(base(), idempotency_key="k")
    assert provider.calls == []


async def test_generate_passes_the_request_and_reads_references(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path)
    ref = await store.put(b"reference bytes", media_type="image/png")
    provider = NoGpu(artifacts=store)
    out = await provider.generate(
        provider.request("a fox", seed=None, width=512, height=768, references=(ref.digest,)),
        idempotency_key="k",
    )
    ((prompt, seed, width, height, steps, refs),) = provider.calls
    assert (prompt, width, height, steps, refs) == ("a fox", 512, 768, 4, [b"reference bytes"])
    # seed None: picked from the request key, so the same request gets the same seed
    assert isinstance(seed, int)
    again = NoGpu(artifacts=store)
    await again.generate(
        again.request("a fox", seed=None, width=512, height=768, references=(ref.digest,)),
        idempotency_key="k",
    )
    assert again.calls[0][1] == seed
    assert out.cost == Decimal(0)
    assert out.media_type == "image/png"
    assert out.metadata["references"] == [ref.digest]


def test_unload_without_a_model_is_a_no_op() -> None:
    provider = Flux2KleinProvider()
    assert not provider.loaded
    provider.unload()
    assert not provider.loaded


def test_importing_media_and_scoring_does_not_import_torch() -> None:
    code = (
        "import sys; import studio.media.flux2, studio.scoring, studio.scoring.local; "
        "heavy = [m for m in ('torch', 'diffusers', 'transformers', 'PIL') if m in sys.modules]; "
        "print(heavy); sys.exit(1 if heavy else 0)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
