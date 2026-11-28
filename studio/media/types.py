"""One interface for media providers: the canonical request, the result, the protocol.

Every media kind (``image``, ``video``, ``tts``, ``music``) goes through the same three
types:

* :class:`MediaRequest`: a frozen, validated description of *what to generate*. Its
  :attr:`~MediaRequest.key` is the sha256 of its canonical JSON
  (:meth:`~MediaRequest.canonical_json`) and is the media job key: equal requests have
  equal keys, in any process, on any day. Only fields that change the output belong in a
  request (never run ids or labels). Kind-specific settings without a field of their own
  (a video's ``duration_s``, a TTS ``voice``, a sampler name) go in ``params``.
* :class:`GeneratedMedia`: what a provider returns: the output bytes and their media type,
  the **dollars** the call cost (``Decimal``) and provider metadata (JSON).
* :class:`MediaProvider`: ``name`` plus ``async generate(request, *, idempotency_key)``.

Canonical form (format ``v: 1``)
-------------------------------
All fields always present (unset ones as ``null`` / ``""`` / ``[]`` / ``{}``), keys sorted,
no whitespace, UTF-8, ``guidance`` as a normalised decimal string (``7.5`` and ``7.50``
are the same request), ``references`` in the given order (order can matter to a model),
``params`` with sorted keys. Floats in ``params`` are written with Python's shortest
round-trip repr (``1`` and ``1.0`` are different requests: a cache miss, never a wrong
hit). Changing this format changes every key, so it is versioned and pinned by a test.

Prices
------
A provider prices its calls with :func:`kit.llm.pricing.media_cost` from the price table
(``units`` entries such as ``image: 0.004``), *before* it spends, and puts the result in
:attr:`GeneratedMedia.cost`. As for chat models, a configured media model without a price
is an error (``PriceNotFoundError``; boot check: ``require_prices(models,
kind="media")``), and a local model costs $0 only through an explicit zero entry
(``units: {image: 0}``) or a declared free provider.

Idempotency key
---------------
``generate`` receives the job key. A provider whose API accepts an idempotency key (an
``Idempotency-Key`` header, a client request id) must send it: it closes the one window
where a call can be paid twice (see ``studio.media.jobs``). Providers without one ignore
it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    field_serializer,
    field_validator,
)

from kit.artifacts import check_digest

__all__ = [
    "REQUEST_FORMAT_VERSION",
    "GeneratedMedia",
    "MediaKind",
    "MediaProvider",
    "MediaRequest",
    "UnsupportedMediaRequest",
]

REQUEST_FORMAT_VERSION = 1

MediaKind = Literal["image", "video", "tts", "music"]


class UnsupportedMediaRequest(ValueError):
    """A provider cannot serve this request (wrong kind, unknown model, size limit)."""


def _non_blank(v: str) -> str:
    if not v.strip() or v != v.strip():
        raise ValueError("must be non-empty without surrounding whitespace")
    return v


Ident = Annotated[str, AfterValidator(_non_blank)]


_PARAMS: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_thaw(v) for v in value]
    return value


def _check_json_floats(value: Any, where: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where}: NaN / infinity cannot be part of a request")
    if isinstance(value, dict):
        for k, v in value.items():
            _check_json_floats(v, f"{where}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _check_json_floats(v, f"{where}[{i}]")


class MediaRequest(BaseModel):
    """What to generate (see the module docstring). Frozen; ``key`` is its hash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: MediaKind
    provider: Ident
    """The provider name (:attr:`MediaProvider.name`) that serves the request."""
    model: Ident
    """The configured model id (what the price table keys on)."""
    model_version: Ident
    """The exact weights / API version (a checkpoint hash, a dated snapshot). Required:
    a cached result is only reused for the same version."""
    prompt: str
    negative_prompt: str = ""
    seed: int | None = Field(default=None, ge=0)
    """None = the provider picks one (the result is still cached under this request)."""
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    steps: int | None = Field(default=None, gt=0)
    guidance: Decimal | None = None
    """Guidance / CFG scale, exact (pass a string or Decimal; a float goes through its
    repr, so ``7.5`` is ``Decimal("7.5")``)."""
    references: tuple[str, ...] = ()
    """Input artifacts by sha256 digest (keyframe for image-to-video, character refs)."""
    params: Mapping[str, Any] = Field(default_factory=lambda: MappingProxyType({}))
    """Other provider / kind settings (JSON). Validated as JSON, then frozen deeply
    (read-only mappings, tuples for lists), so the key cannot change after construction."""

    @field_validator("guidance", mode="before")
    @classmethod
    def _exact_guidance(cls, v: Any) -> Any:
        if isinstance(v, float):
            return Decimal(repr(v))
        return v

    @field_validator("guidance")
    @classmethod
    def _finite_guidance(cls, v: Decimal | None) -> Decimal | None:
        if v is not None and not v.is_finite():
            raise ValueError("guidance must be finite")
        return v

    @field_validator("references")
    @classmethod
    def _digests(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for digest in v:
            check_digest(digest)
        return v

    @field_validator("params", mode="before")
    @classmethod
    def _json_params(cls, v: Any) -> Any:
        v = _PARAMS.validate_python(_thaw(v))
        _check_json_floats(v, "params")
        return v

    @field_validator("params")
    @classmethod
    def _frozen_params(cls, v: Mapping[str, Any]) -> Mapping[str, Any]:
        return _freeze(v)

    @field_serializer("params")
    def _plain_params(self, v: Mapping[str, Any]) -> dict[str, Any]:
        return _thaw(v)

    def canonical(self) -> dict[str, Any]:
        """The canonical JSON value (format version :data:`REQUEST_FORMAT_VERSION`)."""
        guidance = None
        if self.guidance is not None:
            g = self.guidance.normalize()
            guidance = format(g if g else Decimal(0), "f")
        return {
            "v": REQUEST_FORMAT_VERSION,
            "kind": self.kind,
            "provider": self.provider,
            "model": self.model,
            "model_version": self.model_version,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "seed": self.seed,
            "width": self.width,
            "height": self.height,
            "steps": self.steps,
            "guidance": guidance,
            "references": list(self.references),
            "params": _thaw(self.params),
        }

    def canonical_json(self) -> str:
        return json.dumps(
            self.canonical(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    @property
    def key(self) -> str:
        """The job key: sha256 (hex) of :meth:`canonical_json`."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class GeneratedMedia:
    """A provider's output for one request."""

    data: bytes
    media_type: str
    """``image/png``, ``video/mp4``, ``audio/wav``, ..."""
    cost: Decimal
    """Dollars this call cost (from the price table; ``Decimal(0)`` for a local model)."""
    metadata: Mapping[str, JsonValue] = field(default_factory=lambda: MappingProxyType({}))
    """Provider metadata (request id, the seed actually used, timings), JSON."""

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes) or not self.data:
            raise ValueError("GeneratedMedia.data must be non-empty bytes")
        if not self.media_type:
            raise ValueError("GeneratedMedia.media_type is required")
        if not isinstance(self.cost, Decimal):
            raise TypeError("GeneratedMedia.cost must be a Decimal (dollars), not a float")
        if not self.cost.is_finite() or self.cost < 0:
            raise ValueError(f"GeneratedMedia.cost must be finite and >= 0, got {self.cost}")
        json.dumps(dict(self.metadata), allow_nan=False)  # must be JSON
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@runtime_checkable
class MediaProvider(Protocol):
    """A media backend (see the module docstring)."""

    @property
    def name(self) -> str:
        """Matches :attr:`MediaRequest.provider` of the requests it serves."""
        ...

    async def generate(self, request: MediaRequest, *, idempotency_key: str) -> GeneratedMedia:
        """Generate the output of ``request``. Raise (any exception) on failure; raise
        :class:`UnsupportedMediaRequest` for a request it cannot serve and a pricing
        error for a model without a price, both before spending anything."""
        ...
