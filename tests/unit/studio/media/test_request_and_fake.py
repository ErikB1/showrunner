"""The canonical media request (the job key) and the fake image provider."""

from __future__ import annotations

import hashlib
import struct
import zlib
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from kit.artifacts import digest_of
from kit.llm.pricing import PriceNotFoundError
from studio.media import (
    FakeImageProvider,
    GeneratedMedia,
    MediaProvider,
    MediaRequest,
    UnsupportedMediaRequest,
    encode_png,
)


def request(**overrides: Any) -> MediaRequest:
    fields: dict[str, Any] = {
        "kind": "image",
        "provider": "fake",
        "model": "fake-image",
        "model_version": "v1",
        "prompt": "a red fox in snow",
        "seed": 7,
        "width": 64,
        "height": 48,
        "steps": 20,
        "guidance": "7.5",
        "params": {"sampler": "euler"},
    }
    fields.update(overrides)
    return MediaRequest(**fields)


def decode_png(data: bytes) -> tuple[int, int, bytes]:
    """A strict minimal decoder for what encode_png writes (8-bit RGB, filter 0):
    checks the signature and every chunk CRC; returns width, height, RGB bytes."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, {}
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])
        assert zlib.crc32(kind + payload) & 0xFFFFFFFF == crc
        chunks[kind] = payload
        pos += 12 + length
    assert pos == len(data)
    assert b"IEND" in chunks
    width, height, depth, color, *_ = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert (depth, color) == (8, 2)
    raw = zlib.decompress(chunks[b"IDAT"])
    stride = width * 3
    assert len(raw) == height * (stride + 1)
    rows = [raw[y * (stride + 1) : (y + 1) * (stride + 1)] for y in range(height)]
    assert all(r[0] == 0 for r in rows)
    return width, height, b"".join(r[1:] for r in rows)


# ---------------------------------------------------------------------- the request


def test_key_is_sha256_of_the_pinned_canonical_form() -> None:
    r = request()
    assert r.canonical_json() == (
        '{"guidance":"7.5","height":48,"kind":"image","model":"fake-image",'
        '"model_version":"v1","negative_prompt":"","params":{"sampler":"euler"},'
        '"prompt":"a red fox in snow","provider":"fake","references":[],"seed":7,'
        '"steps":20,"v":1,"width":64}'
    )
    assert r.key == hashlib.sha256(r.canonical_json().encode()).hexdigest()
    # pinned: changing the canonical form changes every job key (bump the format version)
    assert r.key == "e1eeff534d4897c4c15073505ea2ba7362a103dca5a593e16730d34a6c6cba39"


def test_equal_requests_have_equal_keys() -> None:
    assert request().key == request().key
    assert request(guidance="7.50").key == request(guidance=Decimal("7.5")).key
    assert request(guidance=7.5).key == request().key
    assert (
        request(params={"a": 1, "b": {"y": 2, "x": 1}}).key
        == request(params={"b": {"x": 1, "y": 2}, "a": 1}).key
    )


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "video"},
        {"provider": "other"},
        {"model": "other-model"},
        {"model_version": "v2"},
        {"prompt": "a red fox in rain"},
        {"negative_prompt": "blurry"},
        {"seed": 8},
        {"seed": None},
        {"width": 65},
        {"height": 49},
        {"steps": 21},
        {"guidance": "7.6"},
        {"guidance": None},
        {"references": ("a" * 64,)},
        {"params": {"sampler": "ddim"}},
        {"params": {}},
    ],
)
def test_every_field_changes_the_key(change: dict[str, Any]) -> None:
    assert request(**change).key != request().key


def test_reference_order_matters() -> None:
    a, b = "a" * 64, "b" * 64
    assert request(references=(a, b)).key != request(references=(b, a)).key


def test_request_is_frozen_and_validated() -> None:
    r = request()
    with pytest.raises(ValidationError):
        r.prompt = "changed"
    for bad in (
        {"kind": "hologram"},
        {"model_version": ""},
        {"provider": " fake"},
        {"seed": -1},
        {"width": 0},
        {"guidance": "nan"},
        {"references": ("not-a-digest",)},
        {"params": {"x": float("nan")}},
        {"extra_field": 1},
    ):
        with pytest.raises((ValidationError, ValueError)):
            request(**bad)


def test_generated_media_validates_cost_and_metadata() -> None:
    ok = GeneratedMedia(data=b"x", media_type="image/png", cost=Decimal("0.01"))
    assert ok.metadata == {}
    with pytest.raises(TypeError):
        GeneratedMedia(data=b"x", media_type="image/png", cost=0.01)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        GeneratedMedia(data=b"x", media_type="image/png", cost=Decimal(-1))
    with pytest.raises(ValueError, match="non-empty"):
        GeneratedMedia(data=b"", media_type="image/png", cost=Decimal(0))
    with pytest.raises(TypeError):
        GeneratedMedia(
            data=b"x",
            media_type="image/png",
            cost=Decimal(0),
            metadata={"x": object()},  # type: ignore[dict-item]
        )


# ---------------------------------------------------------------------- the fake


def test_fake_is_a_media_provider() -> None:
    assert isinstance(FakeImageProvider(), MediaProvider)


async def test_fake_returns_decodable_pngs_of_the_requested_size() -> None:
    fake = FakeImageProvider()
    out = await fake.generate(request(), idempotency_key="k1")
    assert out.media_type == "image/png"
    width, height, rgb = decode_png(out.data)
    assert (width, height) == (64, 48)
    assert len(set(rgb)) > 16  # not a flat image
    default = await fake.generate(request(width=None, height=None), idempotency_key="k2")
    assert decode_png(default.data)[:2] == (64, 64)


async def test_fake_is_deterministic_and_differs_by_prompt_and_seed() -> None:
    fake = FakeImageProvider()
    base = (await fake.generate(request(), idempotency_key="k")).data
    again = (await FakeImageProvider().generate(request(), idempotency_key="k")).data
    other_prompt = (await fake.generate(request(prompt="a fox"), idempotency_key="k")).data
    other_seed = (await fake.generate(request(seed=8), idempotency_key="k")).data
    assert base == again
    assert len({digest_of(x) for x in (base, other_prompt, other_seed)}) == 3
    assert decode_png(base)[2] != decode_png(other_seed)[2]


async def test_fake_prices_counts_and_receives_the_idempotency_key() -> None:
    fake = FakeImageProvider(price_per_image=Decimal("0.0125"))
    out = await fake.generate(request(), idempotency_key="the-key")
    assert out.cost == Decimal("0.0125")
    assert (fake.calls, fake.idempotency_keys, fake.requests) == (1, ["the-key"], [request()])
    free = FakeImageProvider(price_per_image=Decimal(0))
    assert (await free.generate(request(), idempotency_key="k")).cost == Decimal(0)


async def test_fake_refuses_unpriced_models_and_other_kinds_before_counting() -> None:
    fake = FakeImageProvider()
    with pytest.raises(PriceNotFoundError):
        await fake.generate(request(model="unpriced"), idempotency_key="k")
    with pytest.raises(UnsupportedMediaRequest):
        await fake.generate(request(kind="video"), idempotency_key="k")
    with pytest.raises(UnsupportedMediaRequest):
        await fake.generate(request(width=4096), idempotency_key="k")
    assert fake.calls == 0


async def test_fake_on_call_hook_runs_inside_the_call() -> None:
    seen: list[str] = []

    async def hook(r: MediaRequest) -> None:
        seen.append(r.prompt)
        raise RuntimeError("provider down")

    fake = FakeImageProvider(on_call=hook)
    with pytest.raises(RuntimeError, match="provider down"):
        await fake.generate(request(), idempotency_key="k")
    assert (seen, fake.calls) == (["a red fox in snow"], 1)


def test_encode_png_checks_its_input() -> None:
    assert decode_png(encode_png(2, 1, b"\x01\x02\x03\x04\x05\x06")) == (2, 1, bytes(range(1, 7)))
    with pytest.raises(ValueError, match="width"):
        encode_png(2, 2, b"\x00" * 3)


def test_params_are_frozen_deeply_so_the_key_cannot_change() -> None:
    r = request(params={"a": [1, {"b": 2}]})
    key = r.key
    params: Any = r.params
    with pytest.raises(TypeError):
        params["a"] = 1
    with pytest.raises(TypeError):
        params["a"][1]["b"] = 3
    assert r.key == key
    assert r.model_dump()["params"] == {"a": [1, {"b": 2}]}
    assert MediaRequest.model_validate_json(r.model_dump_json()).key == key
    assert MediaRequest.model_validate(r.model_dump()).key == key
