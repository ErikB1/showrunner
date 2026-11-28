"""Deterministic fake media providers for tests (offline, no GPU, no money).

Images, below; speech, music and video at the end of the module
(:class:`FakeSpeechProvider`, :class:`FakeMusicProvider`, :class:`FakeVideoProvider`).

:class:`FakeImageProvider` returns real, decodable PNGs (8-bit RGB, written with
``zlib`` here, no imaging library) whose pixels are a pure function of the request's
model, version, prompt, negative prompt, seed and size: the same request gives the same
bytes, a different prompt or seed gives different bytes. It prices each image with
:func:`kit.llm.pricing.media_cost` from its own price table (a fictional
``price_per_image``, or a table you pass), so an unpriced model fails as a real
provider's would, and it counts its calls (:attr:`~FakeImageProvider.calls`,
:attr:`~FakeImageProvider.requests`, :attr:`~FakeImageProvider.idempotency_keys`).

``on_call`` is a test hook awaited inside every call, after pricing and counting and
before the image is returned: block on an event, sleep, raise to simulate a failure.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import struct
import zlib
from collections.abc import Awaitable, Callable, Sequence
from decimal import Decimal

from kit.llm.pricing import PriceTable, media_cost, parse_price_data
from studio.media.types import GeneratedMedia, MediaRequest, UnsupportedMediaRequest
from studio.media.wav import pcm16_wav

__all__ = [
    "FakeImageProvider",
    "FakeMusicProvider",
    "FakeSpeechProvider",
    "FakeVideoProvider",
    "encode_png",
    "fake_price_table",
]

DEFAULT_SIZE = 64
MAX_SIDE = 1024
"""Larger requests are refused (pure-Python pixels are slow)."""

OnCall = Callable[[MediaRequest], Awaitable[None] | None]


def fake_price_table(
    *,
    provider: str = "fake",
    models: Sequence[str] = ("fake-image",),
    price: Decimal,
    unit: str = "image",
) -> PriceTable:
    """A price table with a price per ``unit`` (default: per image) for each of
    ``models``."""
    data = {
        "schema_version": 1,
        "models": [
            {
                "provider": provider,
                "model": model,
                "prices": [
                    {
                        "effective_from": "2020-01-01",
                        "source": "https://example.com/fictional-test-price",
                        "checked": "2026-11-27",
                        "verified": False,
                        "note": "Fictional price of the fake test provider.",
                        "units": {unit: str(price)},
                    }
                ],
            }
            for model in models
        ],
    }
    return PriceTable.from_files([parse_price_data(data, origin="fake_price_table")])


class FakeImageProvider:
    """See the module docstring."""

    def __init__(
        self,
        *,
        name: str = "fake",
        models: Sequence[str] = ("fake-image",),
        price_per_image: Decimal = Decimal("0.004"),
        table: PriceTable | None = None,
        on_call: OnCall | None = None,
    ) -> None:
        self._name = name
        self.table = table or fake_price_table(provider=name, models=models, price=price_per_image)
        self.on_call = on_call
        self.calls = 0
        self.requests: list[MediaRequest] = []
        self.idempotency_keys: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    async def generate(self, request: MediaRequest, *, idempotency_key: str) -> GeneratedMedia:
        if request.kind != "image":
            raise UnsupportedMediaRequest(f"{self.name} makes images, not {request.kind}")
        if request.provider != self.name:
            raise UnsupportedMediaRequest(f"request is for {request.provider}, not {self.name}")
        width, height = request.width or DEFAULT_SIZE, request.height or DEFAULT_SIZE
        if max(width, height) > MAX_SIDE:
            raise UnsupportedMediaRequest(f"fake images are at most {MAX_SIDE}px a side")
        cost = media_cost(
            self.table, provider=self.name, model=request.model, unit="image", quantity=1
        )
        self.calls += 1
        self.requests.append(request)
        self.idempotency_keys.append(idempotency_key)
        if self.on_call is not None:
            pending = self.on_call(request)
            if inspect.isawaitable(pending):
                await pending
        seed_material = "\0".join(
            [
                request.model,
                request.model_version,
                request.prompt,
                request.negative_prompt,
                str(request.seed),
            ]
        )
        png = encode_png(width, height, _pixels(seed_material, width, height))
        return GeneratedMedia(
            data=png,
            media_type="image/png",
            cost=cost,
            metadata={"fake": True, "width": width, "height": height, "seed": request.seed},
        )


def _pixels(material: str, width: int, height: int) -> bytes:
    """RGB rows: a gradient between two colours from the hash, crossed by hashed bands."""
    h = hashlib.sha256(material.encode("utf-8")).digest()
    a, b = h[0:3], h[3:6]
    band = 1 + h[6] % 7
    out = bytearray()
    for y in range(height):
        ty = y * 255 // max(1, height - 1)
        row = bytearray()
        for x in range(width):
            tx = x * 255 // max(1, width - 1)
            t = (tx + ty) // 2
            stripe = h[8 + (x // band + y // band) % 24]
            row += bytes(
                ((a[c] * (255 - t) + b[c] * t) // 255 + stripe // 4) % 256 for c in range(3)
            )
        out += row
    return bytes(out)


def encode_png(width: int, height: int, rgb: bytes) -> bytes:
    """An 8-bit RGB PNG from ``rgb`` (``height`` rows of ``width * 3`` bytes)."""
    if len(rgb) != width * height * 3:
        raise ValueError("rgb must hold width * height * 3 bytes")
    stride = width * 3
    raw = b"".join(b"\x00" + rgb[y * stride : (y + 1) * stride] for y in range(height))

    def chunk(kind: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


# =========================================================================== audio, video


class _Fake:
    """Shared plumbing of the audio / video fakes: pricing, counting, the call hook."""

    KIND = ""
    UNIT = ""

    def __init__(
        self, *, name: str, model: str, price: Decimal, on_call: OnCall | None = None
    ) -> None:
        self._name = name
        self.model = model
        self.table = fake_price_table(provider=name, models=(model,), price=price, unit=self.UNIT)
        self.on_call = on_call
        self.calls = 0
        self.requests: list[MediaRequest] = []
        self.unloads = 0

    @property
    def name(self) -> str:
        return self._name

    def unload(self) -> None:
        self.unloads += 1

    async def _start(self, request: MediaRequest, quantity: Decimal | int) -> Decimal:
        if request.kind != self.KIND or request.provider != self.name:
            raise UnsupportedMediaRequest(f"{self.name} makes {self.KIND}, not {request.kind}")
        cost = media_cost(
            self.table, provider=self.name, model=request.model, unit=self.UNIT, quantity=quantity
        )
        self.calls += 1
        self.requests.append(request)
        if self.on_call is not None:
            pending = self.on_call(request)
            if inspect.isawaitable(pending):
                await pending
        return cost


SPEECH_RATE = 16_000
SECONDS_PER_WORD = 0.4
"""The fake voice's pace: 2.5 words a second (the script stage's pace)."""


class FakeSpeechProvider(_Fake):
    """``tts``: a WAV (16 kHz mono) with one short tone per word of the text,
    :data:`SECONDS_PER_WORD` each, pitch from a hash of the word; priced per character."""

    KIND = "tts"
    UNIT = "character"

    def __init__(
        self,
        *,
        name: str = "fake-tts",
        price_per_character: Decimal = Decimal("0.00001"),
        on_call: OnCall | None = None,
    ) -> None:
        super().__init__(name=name, model="fake-speech", price=price_per_character, on_call=on_call)

    def request(self, text: str) -> MediaRequest:
        return MediaRequest(
            kind="tts", provider=self.name, model=self.model, model_version="fake-v1", prompt=text
        )

    async def generate(self, request: MediaRequest, *, idempotency_key: str) -> GeneratedMedia:
        cost = await self._start(request, len(request.prompt))
        samples: list[int] = []
        tone = int(SPEECH_RATE * SECONDS_PER_WORD * 0.8)
        gap = int(SPEECH_RATE * SECONDS_PER_WORD) - tone
        for word in request.prompt.split():
            pitch = 180 + hashlib.sha256(word.encode()).digest()[0]
            step = 2 * math.pi * pitch / SPEECH_RATE
            samples += [int(9000 * math.sin(step * i)) for i in range(tone)]
            samples += [0] * gap
        samples += [0] * (SPEECH_RATE // 5)
        return GeneratedMedia(
            data=pcm16_wav(samples, rate=SPEECH_RATE),
            media_type="audio/wav",
            cost=cost,
            metadata={"fake": True, "words": len(request.prompt.split())},
        )


MUSIC_RATE = 8_000


class FakeMusicProvider(_Fake):
    """``music``: a quiet three-note chord (8 kHz stereo WAV) of ``params.duration_s``
    seconds, pitched from the seed; priced per second."""

    KIND = "music"
    UNIT = "second"

    def __init__(
        self,
        *,
        name: str = "fake-music",
        price_per_second: Decimal = Decimal("0.0001"),
        on_call: OnCall | None = None,
    ) -> None:
        super().__init__(name=name, model="fake-music", price=price_per_second, on_call=on_call)

    def request(self, caption: str, *, duration_s: int, seed: int) -> MediaRequest:
        return MediaRequest(
            kind="music",
            provider=self.name,
            model=self.model,
            model_version="fake-v1",
            prompt=caption,
            seed=seed,
            params={"duration_s": duration_s},
        )

    async def generate(self, request: MediaRequest, *, idempotency_key: str) -> GeneratedMedia:
        duration = int(dict(request.params).get("duration_s") or 10)
        cost = await self._start(request, duration)
        root = 110 + (request.seed or 0) % 110
        steps = [2 * math.pi * root * r / MUSIC_RATE for r in (1.0, 1.25, 1.5)]
        samples: list[int] = []
        for i in range(duration * MUSIC_RATE):
            v = int(2500 * sum(math.sin(s * i) for s in steps))
            samples += [v, v]
        return GeneratedMedia(
            data=pcm16_wav(samples, rate=MUSIC_RATE, channels=2),
            media_type="audio/wav",
            cost=cost,
            metadata={"fake": True, "duration_s": duration},
        )


class FakeVideoProvider(_Fake):
    """``video``: a stand-in for a paid image-to-video model (not a playable file: bytes
    derived from the request), priced per second of ``params.duration_s``. Its
    :meth:`request` has the clips stage's video-model signature."""

    KIND = "video"
    UNIT = "second"

    def __init__(
        self,
        *,
        name: str = "fake-video",
        price_per_second: Decimal = Decimal("0.02"),
        on_call: OnCall | None = None,
    ) -> None:
        super().__init__(name=name, model="fake-i2v", price=price_per_second, on_call=on_call)

    def request(
        self,
        keyframe: str,
        *,
        width: int,
        height: int,
        duration_s: float,
        fps: int,
        motion: str,
    ) -> MediaRequest:
        return MediaRequest(
            kind="video",
            provider=self.name,
            model=self.model,
            model_version="fake-v1",
            prompt="",
            width=width,
            height=height,
            references=(keyframe,),
            params={"duration_s": round(duration_s, 3), "fps": fps},
        )

    async def generate(self, request: MediaRequest, *, idempotency_key: str) -> GeneratedMedia:
        duration = Decimal(str(dict(request.params).get("duration_s") or 0))
        cost = await self._start(request, duration)
        return GeneratedMedia(
            data=b"FAKE-VIDEO\0" + request.key.encode(),
            media_type="video/mp4",
            cost=cost,
            metadata={"fake": True},
        )
