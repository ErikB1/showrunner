"""Dated price table for LLM calls, and the cost of a :class:`~kit.llm.types.Usage`.

The table
---------
Prices live in data files (the built-in one is ``kit/llm/prices.yaml``; its header
documents the format). Per ``(provider, model)`` there are one or more **dated entries**;
a call is priced with the entry whose ``effective_from`` is the latest one on or before
the call's UTC date. Every entry records its ``source`` URL, the date it was ``checked``
and whether it was ``verified`` on an official page.

Effective dates are **UTC calendar days**: a new entry takes over at 00:00 UTC on its
``effective_from``. Providers announce changes in their own time zone (OpenAI uses
Pacific time), so calls in the hours between UTC midnight and the provider's midnight are
priced with the neighbouring entry. Pick ``effective_from`` accordingly when that matters.

Each entry gives USD per million tokens for uncached input, cache reads, short- and
long-TTL cache writes and output (reasoning is billed as output unless the entry has a
separate ``reasoning`` price), optional whole-request **long-context tiers** (selected by
the request's total input, cache included), optional **service tiers** (``batch``,
``flex``, ``priority``: a multiplier or explicit prices) and optional per-unit prices for
media models.

No silent mispricing
--------------------
* Model ids resolve **exactly** or through an entry's declared ``aliases``. There is no
  prefix or fuzzy matching (``claude-sonnet-5`` never prices as ``claude-sonnet-5-5``).
* Unknown models raise :class:`PriceNotFoundError`. Nothing defaults to zero: local
  models are free only because their provider is declared in ``free_providers`` (or a
  model has an explicit zero entry).
* Usage on a component the entry does not price (e.g. cache-write tokens for a provider
  without a cache-write price) and calls on a service tier the entry does not list raise
  :class:`UnpriceableUsageError` instead of being billed at a guessed rate.
* Every long-context tier and every explicitly priced service tier must price exactly
  the components its base price does (the schema checks this), so a tier can never
  silently drop a component that the base prices.
* :func:`require_prices` is the boot check: given the configured models (and optionally
  the service tiers that will be used) it raises :class:`MissingPricesError` naming
  **every** model that cannot price a chat call: unknown, not yet effective, priced per
  unit only (a media entry), or missing a requested service tier.

Money is :class:`decimal.Decimal` throughout, and every operation on money (products,
quotients, sums, totals, normalisation, display rounding) goes through
:data:`MONEY_CONTEXT`, so results do not depend on the caller's thread decimal context.
The YAML loader turns numbers like ``0.10`` into ``Decimal("0.10")`` directly, never
through ``float``; the schema rejects floats, and YAML 1.1 integer oddities (``010``
octal, ``0x10``, ``1:30`` sexagesimal) are rejected instead of being reinterpreted.

Overrides
---------
Prices move monthly. :func:`load_price_table` merges the built-in file with extra files
(arguments, then the ``SHOWRUNNER_PRICE_FILES`` environment variable, ``os.pathsep``
separated). Later files win: a dated entry with the same ``effective_from`` as an existing
one replaces it, other entries are added, aliases are united, and new models / free
providers are added. The merged table is validated as a whole. Merging happens only
*across* files: a ``(provider, model)`` or free provider listed twice in one file is an
error.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Context, Decimal, InvalidOperation
from functools import cache, reduce
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, Self

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from kit.llm.types import Usage

__all__ = [
    "MONEY_CONTEXT",
    "PRICE_FILES_ENV",
    "ComponentCosts",
    "ContextTier",
    "CostBreakdown",
    "FreeProvider",
    "MissingPrice",
    "MissingPricesError",
    "ModelKind",
    "ModelPrices",
    "PriceEntry",
    "PriceFile",
    "PriceNotFoundError",
    "PriceQuote",
    "PriceTable",
    "PriceTableError",
    "PricingError",
    "ServiceTierPrice",
    "TokenPrices",
    "UnpriceableUsageError",
    "builtin_price_file",
    "cost_of_usage",
    "default_price_table",
    "load_price_file",
    "load_price_table",
    "media_cost",
    "money_sum",
    "parse_price_data",
    "require_prices",
]

PRICE_FILES_ENV = "SHOWRUNNER_PRICE_FILES"
"""Environment variable: extra price files (``os.pathsep`` separated) merged over the
built-in table by :func:`load_price_table` / :func:`default_price_table`."""

PER_MILLION = Decimal(1_000_000)
ZERO = Decimal(0)
_CTX = Context(prec=60)
MONEY_CONTEXT = _CTX
"""The decimal context all money arithmetic uses: 60 significant digits (exact for any
realistic token count x price) and independent of the thread's default decimal context.
Code that adds or rounds money (the ledger) uses it too."""


def money_sum(values: Iterable[Decimal]) -> Decimal:
    """Exact sum of money values in :data:`MONEY_CONTEXT`."""
    return reduce(_CTX.add, values, ZERO)


ServiceTierName = Literal["batch", "flex", "priority"]
"""Non-standard service tiers a price entry may list (``standard`` is the base price)."""


# =========================================================================== errors


class PricingError(Exception):
    """Base class of pricing errors."""


class PriceTableError(PricingError, ValueError):
    """A price file or the merged table is malformed (schema, duplicates, conflicts)."""


class PriceNotFoundError(PricingError, LookupError):
    """No price for this (provider, model) on this date."""


class UnpriceableUsageError(PricingError):
    """The usage needs a price the entry does not have (component or service tier)."""


@dataclass(frozen=True)
class MissingPrice:
    provider: str
    model: str
    reason: str

    def __str__(self) -> str:
        return f"{self.provider}/{self.model} ({self.reason})"


class MissingPricesError(PricingError):
    """Boot check failed: configured models without a price. ``missing`` lists them all."""

    def __init__(self, missing: Sequence[MissingPrice]) -> None:
        self.missing = list(missing)
        lines = "\n".join(f"  - {m}" for m in self.missing)
        super().__init__(
            f"no price for {len(self.missing)} configured model(s):\n{lines}\n"
            "Add a dated entry to a price file (format: kit/llm/prices.yaml) and load it "
            f"with load_price_table(...) or the {PRICE_FILES_ENV} environment variable."
        )


# =========================================================================== schema


def _no_float(v: Any) -> Any:
    if isinstance(v, bool | float):
        raise ValueError(
            f"prices must be exact decimals (Decimal, int or a numeric string), got {v!r}"
        )
    return v


def _finite_non_negative(v: Decimal) -> Decimal:
    if not v.is_finite() or v < 0:
        raise ValueError(f"must be a finite, non-negative number, got {v}")
    return v


Money = Annotated[Decimal, BeforeValidator(_no_float), AfterValidator(_finite_non_negative)]


def _non_blank(v: str) -> str:
    if not v.strip() or v != v.strip():
        raise ValueError("must be non-empty without surrounding whitespace")
    return v


Ident = Annotated[str, AfterValidator(_non_blank)]


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


_TOKEN_COMPONENTS = ("input", "cache_read", "cache_write", "cache_write_long", "output")
_PRICE_COMPONENTS = (*_TOKEN_COMPONENTS, "reasoning")


class TokenPrices(_Schema):
    """USD (or the entry's currency) per 1,000,000 tokens. ``None`` = not offered."""

    input: Money
    output: Money
    cache_read: Money | None = None
    cache_write: Money | None = None
    """Cache write with the short / default TTL (Anthropic 5 min, OpenAI 30 min)."""
    cache_write_long: Money | None = None
    """Cache write with the long TTL (Anthropic 1 h, OpenAI 12 h)."""
    reasoning: Money | None = None
    """Separate reasoning price; ``None`` = reasoning is billed as output."""

    def scaled(self, factor: Decimal) -> TokenPrices:
        update = {
            name: _CTX.multiply(value, factor)
            for name in _PRICE_COMPONENTS
            if (value := getattr(self, name)) is not None
        }
        return self.model_copy(update=update)

    @property
    def priced_components(self) -> frozenset[str]:
        """Names of the components this price offers (not ``None``)."""
        return frozenset(n for n in _PRICE_COMPONENTS if getattr(self, n) is not None)


def _same_components(base: TokenPrices, other: TokenPrices, where: str) -> None:
    want, got = base.priced_components, other.priced_components
    if want != got:
        missing = sorted(want - got)
        extra = sorted(got - want)
        detail = "; ".join(
            part
            for part in (
                f"missing {', '.join(missing)}" if missing else "",
                f"extra {', '.join(extra)}" if extra else "",
            )
            if part
        )
        raise ValueError(
            f"{where} must price the same components as the base price "
            f"({', '.join(sorted(want))}): {detail}"
        )


class ContextTier(_Schema):
    """Prices for the whole request when its total input is above ``above_input_tokens``."""

    above_input_tokens: int = Field(gt=0, strict=True)
    tokens: TokenPrices


def _check_tiers(tiers: Sequence[ContextTier], where: str) -> None:
    thresholds = [t.above_input_tokens for t in tiers]
    if thresholds != sorted(set(thresholds)):
        raise ValueError(f"{where}: long_context thresholds must be strictly increasing")


class ServiceTierPrice(_Schema):
    """Price of a non-standard service tier: a ``multiplier`` on every base and
    long-context price, or explicit ``tokens`` (+ ``long_context``)."""

    multiplier: Money | None = None
    tokens: TokenPrices | None = None
    long_context: tuple[ContextTier, ...] = ()

    @model_validator(mode="after")
    def _one_form(self) -> Self:
        if (self.multiplier is None) == (self.tokens is None):
            raise ValueError("give exactly one of 'multiplier' or 'tokens'")
        if self.multiplier is not None and self.long_context:
            raise ValueError("'long_context' goes with explicit 'tokens', not 'multiplier'")
        _check_tiers(self.long_context, "service tier")
        return self


class PriceEntry(_Schema):
    """One dated price for one model."""

    effective_from: date
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    source: str = Field(pattern=r"^https?://\S+$")
    checked: date
    """When the price was last checked against ``source``."""
    verified: bool = True
    """False = not confirmed on an official page (then ``note`` must say why)."""
    note: str = ""
    tokens: TokenPrices | None = None
    """``None`` only for models priced purely per unit (media)."""
    long_context: tuple[ContextTier, ...] = ()
    service_tiers: dict[ServiceTierName, ServiceTierPrice] = Field(default_factory=dict)
    units: dict[Ident, Money] = Field(default_factory=dict)
    """Per-unit prices (e.g. ``image``, ``second``) for media models."""

    @field_validator("effective_from", "checked", mode="before")
    @classmethod
    def _plain_date(cls, v: Any) -> Any:
        if isinstance(v, datetime):
            raise ValueError("must be a date (YYYY-MM-DD), not a datetime")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.verified and not self.note.strip():
            raise ValueError("an entry with verified: false needs a note saying why")
        if self.tokens is None and not self.units:
            raise ValueError("an entry needs 'tokens' or 'units'")
        if self.tokens is None and (self.long_context or self.service_tiers):
            raise ValueError("'long_context' / 'service_tiers' need 'tokens'")
        _check_tiers(self.long_context, "entry")
        if self.tokens is None:
            return self
        for t in self.long_context:
            _same_components(self.tokens, t.tokens, f"long_context tier >{t.above_input_tokens}")
        base = [t.above_input_tokens for t in self.long_context]
        for name, tier in self.service_tiers.items():
            if tier.tokens is None:
                continue
            own = [t.above_input_tokens for t in tier.long_context]
            if own != base:
                raise ValueError(
                    f"service tier {name!r} with explicit tokens must list the same "
                    f"long_context thresholds as the base price ({base}), got {own}"
                )
            _same_components(self.tokens, tier.tokens, f"service tier {name!r}")
            for t in tier.long_context:
                _same_components(
                    self.tokens,
                    t.tokens,
                    f"service tier {name!r} long_context tier >{t.above_input_tokens}",
                )
        return self

    def token_prices(
        self, service_tier: str = "standard", total_input_tokens: int = 0
    ) -> tuple[TokenPrices, int | None]:
        """Token prices for a call, and the long-context threshold applied (or None)."""
        if self.tokens is None:
            raise UnpriceableUsageError("this entry has no token prices (per-unit only)")
        if service_tier == "standard":
            base, tiers = self.tokens, self.long_context
        else:
            tier = self.service_tiers.get(service_tier)  # type: ignore[call-overload]
            if tier is None:
                listed = ", ".join(["standard", *self.service_tiers]) or "standard"
                raise UnpriceableUsageError(
                    f"no price for service tier {service_tier!r} (priced tiers: {listed})"
                )
            if tier.multiplier is not None:
                m = tier.multiplier
                base = self.tokens.scaled(m)
                tiers = tuple(
                    ContextTier(above_input_tokens=t.above_input_tokens, tokens=t.tokens.scaled(m))
                    for t in self.long_context
                )
            else:
                assert tier.tokens is not None
                base, tiers = tier.tokens, tier.long_context
        chosen, threshold = base, None
        for t in tiers:
            if total_input_tokens > t.above_input_tokens:
                chosen, threshold = t.tokens, t.above_input_tokens
        return chosen, threshold

    def unit_cost(self, unit: str, quantity: Decimal | int) -> Decimal:
        """Cost of ``quantity`` units (images, seconds, ...) at this entry's unit price."""
        if isinstance(quantity, float):
            raise TypeError("quantity must be int or Decimal")
        price = self.units.get(unit)
        if price is None:
            raise UnpriceableUsageError(f"no per-unit price for {unit!r}")
        return _CTX.multiply(Decimal(quantity), price)


class ModelPrices(_Schema):
    """All dated prices of one (provider, model)."""

    provider: Ident
    model: Ident
    aliases: tuple[Ident, ...] = ()
    prices: tuple[PriceEntry, ...] = Field(min_length=1)

    @field_validator("prices", mode="after")
    @classmethod
    def _sorted_unique_dates(cls, v: tuple[PriceEntry, ...]) -> tuple[PriceEntry, ...]:
        dates = [p.effective_from for p in v]
        if len(set(dates)) != len(dates):
            raise ValueError("duplicate effective_from dates")
        return tuple(sorted(v, key=lambda p: p.effective_from))

    @model_validator(mode="after")
    def _aliases(self) -> Self:
        if self.model in self.aliases or len(set(self.aliases)) != len(self.aliases):
            raise ValueError(f"{self.provider}/{self.model}: duplicate alias or alias = model id")
        return self

    @property
    def ids(self) -> tuple[str, ...]:
        return (self.model, *self.aliases)

    def entry_on(self, day: date) -> PriceEntry | None:
        found = None
        for p in self.prices:
            if p.effective_from <= day:
                found = p
        return found


class FreeProvider(_Schema):
    """An explicit declaration that every model of ``provider`` costs nothing."""

    provider: Ident
    note: Ident


class PriceFile(_Schema):
    """One parsed price file."""

    schema_version: Literal[1]
    free_providers: tuple[FreeProvider, ...] = ()
    models: tuple[ModelPrices, ...] = ()

    @model_validator(mode="after")
    def _no_duplicates(self) -> Self:
        seen: set[tuple[str, str]] = set()
        for mp in self.models:
            key = (mp.provider, mp.model)
            if key in seen:
                raise ValueError(
                    f"{mp.provider}/{mp.model} is listed twice in this file; put all its "
                    "dated entries under one item (merging only happens across files)"
                )
            seen.add(key)
        providers = [fp.provider for fp in self.free_providers]
        dupes = sorted({p for p in providers if providers.count(p) > 1})
        if dupes:
            raise ValueError(f"free provider(s) declared twice in this file: {dupes}")
        return self


# =========================================================================== costs


_COST_FIELDS = (
    "input",
    "cache_read",
    "cache_write",
    "cache_write_long",
    "output",
    "reasoning",
    "media",
)


@dataclass(frozen=True)
class ComponentCosts:
    """Money by component. ``output`` excludes reasoning; ``reasoning`` is the reasoning
    part of the output (at the reasoning price, or the output price if none). ``media`` is
    the charge of a media provider call (images, video, speech, music; see
    :func:`media_cost`), zero for LLM calls."""

    input: Decimal = ZERO
    cache_read: Decimal = ZERO
    cache_write: Decimal = ZERO
    cache_write_long: Decimal = ZERO
    output: Decimal = ZERO
    reasoning: Decimal = ZERO
    media: Decimal = ZERO

    @property
    def total(self) -> Decimal:
        return money_sum(getattr(self, f) for f in _COST_FIELDS)

    def __add__(self, other: ComponentCosts) -> ComponentCosts:
        return ComponentCosts(
            **{f: _CTX.add(getattr(self, f), getattr(other, f)) for f in _COST_FIELDS}
        )

    def as_dict(self) -> dict[str, str]:
        """Exact decimal strings (no exponent notation), plus ``total``."""
        out = {f: _dec_str(getattr(self, f)) for f in _COST_FIELDS}
        out["total"] = _dec_str(self.total)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ComponentCosts:
        # ``media`` was added after the first ledger files were written: absent = zero.
        return cls(
            **{f: Decimal(str(data[f] if f != "media" else data.get(f, 0))) for f in _COST_FIELDS}
        )


def _dec_str(d: Decimal) -> str:
    return format(d.normalize(_CTX) if d else ZERO, "f")


@dataclass(frozen=True)
class CostBreakdown:
    """The cost of one call, with what was used to price it."""

    components: ComponentCosts
    currency: str
    provider: str
    model: str
    """Canonical model id of the price entry (an alias resolves to it)."""
    service_tier: str
    effective_from: date | None
    """Date of the entry used (None for a free provider)."""
    context_tier_above: int | None = None
    """Long-context threshold applied, if any."""
    free: bool = False

    @property
    def total(self) -> Decimal:
        return self.components.total

    def as_dict(self) -> dict[str, Any]:
        return {
            "components": self.components.as_dict(),
            "currency": self.currency,
            "provider": self.provider,
            "model": self.model,
            "service_tier": self.service_tier,
            "effective_from": self.effective_from.isoformat() if self.effective_from else None,
            "context_tier_above": self.context_tier_above,
            "free": self.free,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CostBreakdown:
        eff = data.get("effective_from")
        return cls(
            components=ComponentCosts.from_dict(data["components"]),
            currency=data["currency"],
            provider=data["provider"],
            model=data["model"],
            service_tier=data["service_tier"],
            effective_from=date.fromisoformat(eff) if eff else None,
            context_tier_above=data.get("context_tier_above"),
            free=bool(data.get("free", False)),
        )


@dataclass(frozen=True)
class PriceQuote:
    """Result of a lookup: the entry in effect, or a free-provider declaration."""

    provider: str
    model: str
    """Canonical model id (the configured id itself for a free provider)."""
    entry: PriceEntry | None
    free: bool = False


def _tokens_cost(tokens: int, price: Decimal) -> Decimal:
    return _CTX.divide(_CTX.multiply(Decimal(tokens), price), PER_MILLION)


def cost_of_usage(
    usage: Usage, quote: PriceQuote, *, service_tier: str = "standard", currency: str = "USD"
) -> CostBreakdown:
    """Price ``usage`` with ``quote``. Raises :class:`UnpriceableUsageError` when the usage
    needs a price the entry lacks, or when the usage is inconsistent."""
    if usage.reasoning_tokens > usage.output_tokens:
        raise UnpriceableUsageError(
            f"inconsistent usage: reasoning_tokens ({usage.reasoning_tokens}) > "
            f"output_tokens ({usage.output_tokens}); output must include reasoning"
        )
    if quote.free or quote.entry is None:
        return CostBreakdown(
            components=ComponentCosts(),
            currency=currency,
            provider=quote.provider,
            model=quote.model,
            service_tier=service_tier,
            effective_from=None,
            free=True,
        )
    entry = quote.entry
    where = f"{quote.provider}/{quote.model} (entry effective {entry.effective_from})"
    try:
        prices, threshold = entry.token_prices(service_tier, usage.total_input_tokens)
    except UnpriceableUsageError as exc:
        raise UnpriceableUsageError(f"{where}: {exc}") from None
    counts = {
        "input": usage.input_tokens,
        "cache_read": usage.cache_read_tokens,
        "cache_write": usage.cache_write_tokens,
        "cache_write_long": usage.cache_write_long_tokens,
        "output": usage.output_tokens - usage.reasoning_tokens,
    }
    missing = [
        f"{name} ({n} tokens)" for name, n in counts.items() if n and getattr(prices, name) is None
    ]
    if missing:
        raise UnpriceableUsageError(
            f"{where}: usage has tokens on components without a price: {', '.join(missing)}"
        )
    parts = {
        name: _tokens_cost(n, getattr(prices, name)) if n else ZERO for name, n in counts.items()
    }
    reasoning_price = prices.reasoning if prices.reasoning is not None else prices.output
    parts["reasoning"] = (
        _tokens_cost(usage.reasoning_tokens, reasoning_price) if usage.reasoning_tokens else ZERO
    )
    return CostBreakdown(
        components=ComponentCosts(**parts),
        currency=entry.currency,
        provider=quote.provider,
        model=quote.model,
        service_tier=service_tier,
        effective_from=entry.effective_from,
        context_tier_above=threshold,
    )


# =========================================================================== the table


class _HasIdentity(Protocol):
    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...


ModelRef = tuple[str, str] | _HasIdentity
"""A configured model: ``(provider, model)`` or anything with ``.provider`` / ``.model``
(an adapter or other ``ChatModel``)."""


def _utc_day(at: date | datetime | None) -> date:
    if at is None:
        return datetime.now(UTC).date()
    if isinstance(at, datetime):
        if at.tzinfo is None:  # naive datetimes are taken to be UTC
            return at.date()
        return at.astimezone(UTC).date()
    return at


class PriceTable:
    """Validated, merged price table with exact/alias lookup by effective date."""

    def __init__(
        self,
        models: Iterable[ModelPrices] = (),
        free_providers: Iterable[FreeProvider] = (),
    ) -> None:
        self._models: tuple[ModelPrices, ...] = tuple(models)
        self._free: dict[str, FreeProvider] = {}
        for fp in free_providers:
            if fp.provider in self._free:
                raise PriceTableError(f"free provider {fp.provider!r} declared twice")
            self._free[fp.provider] = fp
        self._index: dict[tuple[str, str], ModelPrices] = {}
        currencies: set[str] = set()
        for mp in self._models:
            if mp.provider in self._free:
                raise PriceTableError(
                    f"provider {mp.provider!r} is declared free but also has priced models "
                    f"({mp.model}); remove one of the two"
                )
            for ident in mp.ids:
                key = (mp.provider, ident)
                other = self._index.get(key)
                if other is not None:
                    raise PriceTableError(
                        f"model id {mp.provider}/{ident} is claimed by both "
                        f"{other.provider}/{other.model} and {mp.provider}/{mp.model}"
                    )
                self._index[key] = mp
            currencies.update(p.currency for p in mp.prices)
        if len(currencies) > 1:
            raise PriceTableError(
                f"the table mixes currencies {sorted(currencies)}; totals need one currency"
            )
        self.currency: str = currencies.pop() if currencies else "USD"

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_files(cls, files: Iterable[PriceFile]) -> PriceTable:
        """Merge parsed files in order (later wins; see the module docstring)."""
        models: dict[tuple[str, str], ModelPrices] = {}
        free: dict[str, FreeProvider] = {}
        for f in files:
            for fp in f.free_providers:
                free[fp.provider] = fp
            for mp in f.models:
                key = (mp.provider, mp.model)
                old = models.get(key)
                if old is None:
                    models[key] = mp
                    continue
                by_date = {p.effective_from: p for p in old.prices}
                by_date.update({p.effective_from: p for p in mp.prices})
                aliases = tuple(dict.fromkeys((*old.aliases, *mp.aliases)))
                try:
                    models[key] = ModelPrices(
                        provider=mp.provider,
                        model=mp.model,
                        aliases=aliases,
                        prices=tuple(by_date.values()),
                    )
                except ValidationError as exc:
                    raise PriceTableError(f"merging {key}: {exc}") from None
        return cls(models.values(), free.values())

    # ------------------------------------------------------------------ introspection

    @property
    def models(self) -> tuple[ModelPrices, ...]:
        return self._models

    @property
    def free_providers(self) -> tuple[FreeProvider, ...]:
        return tuple(self._free.values())

    def __iter__(self) -> Iterator[ModelPrices]:
        return iter(self._models)

    def known_models(self, provider: str) -> list[str]:
        return sorted(ident for (p, ident) in self._index if p == provider)

    # ------------------------------------------------------------------ lookup

    def lookup(self, provider: str, model: str, at: date | datetime | None = None) -> PriceQuote:
        """The price in effect for ``provider/model`` on ``at``'s UTC date (default: today).

        Raises :class:`PriceNotFoundError` for an unknown model or a date before its first
        entry. Never guesses.
        """
        if provider in self._free:
            return PriceQuote(provider=provider, model=model, entry=None, free=True)
        mp = self._index.get((provider, model))
        if mp is None:
            known = self.known_models(provider)
            hint = (
                f"known {provider} models: {', '.join(known)}"
                if known
                else (f"no models priced for provider {provider!r}")
            )
            raise PriceNotFoundError(f"unknown model {provider}/{model} ({hint})")
        day = _utc_day(at)
        entry = mp.entry_on(day)
        if entry is None:
            raise PriceNotFoundError(
                f"no price for {provider}/{model} effective on {day} "
                f"(first entry is effective from {mp.prices[0].effective_from})"
            )
        return PriceQuote(provider=provider, model=mp.model, entry=entry)

    def has_price(self, provider: str, model: str, at: date | datetime | None = None) -> bool:
        try:
            self.lookup(provider, model, at)
        except PriceNotFoundError:
            return False
        return True

    def cost(
        self,
        usage: Usage,
        *,
        provider: str,
        model: str,
        at: date | datetime | None = None,
        service_tier: str = "standard",
    ) -> CostBreakdown:
        """Cost of ``usage`` for a call to ``provider/model`` made at ``at``."""
        quote = self.lookup(provider, model, at)
        return cost_of_usage(usage, quote, service_tier=service_tier, currency=self.currency)

    def missing(
        self,
        models: Iterable[ModelRef],
        at: date | datetime | None = None,
        *,
        kind: ModelKind = "chat",
        service_tiers: Iterable[str] = ("standard",),
    ) -> list[MissingPrice]:
        """Every configured model that cannot be priced on ``at`` (deduplicated, in order).

        ``kind="chat"`` needs token prices (an entry with per-unit prices only does not
        count) and a price for each of ``service_tiers``; ``kind="media"`` needs per-unit
        prices. A declared free provider satisfies both.
        """
        tiers = list(dict.fromkeys(service_tiers))
        out: list[MissingPrice] = []
        seen: set[tuple[str, str]] = set()
        for ref in models:
            provider, model = ref if isinstance(ref, tuple) else (ref.provider, ref.model)
            if (provider, model) in seen:
                continue
            seen.add((provider, model))
            try:
                quote = self.lookup(provider, model, at)
            except PriceNotFoundError as exc:
                out.append(MissingPrice(provider, model, str(exc)))
                continue
            reason = _unusable_reason(quote, kind, tiers)
            if reason is not None:
                out.append(MissingPrice(provider, model, reason))
        return out


def media_cost(
    table: PriceTable,
    *,
    provider: str,
    model: str,
    unit: str,
    quantity: Decimal | int,
    at: date | datetime | None = None,
) -> Decimal:
    """Cost of ``quantity`` units (``image``, ``second``, ``megapixel``, ...) of a media
    model on ``at``'s UTC date (default: today), from the entry's per-unit ``units`` prices.

    The same rules as for chat models: an unknown model raises
    :class:`PriceNotFoundError` and a unit the entry does not price raises
    :class:`UnpriceableUsageError`; nothing defaults to zero. A local model is free only
    through an explicit zero (``units: {image: 0}``) or a declared free provider. A media
    provider calls this *before* it spends (the price per unit is known up front), so a
    missing price fails the call instead of leaving a paid call unpriced; the boot check is
    ``require_prices(models, kind="media")``.
    """
    quote = table.lookup(provider, model, at)
    if quote.free or quote.entry is None:
        return ZERO
    try:
        return quote.entry.unit_cost(unit, quantity)
    except UnpriceableUsageError as exc:
        raise UnpriceableUsageError(
            f"{provider}/{quote.model} (entry effective {quote.entry.effective_from}): {exc}"
        ) from None


ModelKind = Literal["chat", "media"]
"""What a configured model will be billed for: tokens (``chat``) or units (``media``)."""


def _unusable_reason(quote: PriceQuote, kind: ModelKind, tiers: Sequence[str]) -> str | None:
    entry = quote.entry
    if quote.free or entry is None:
        return None
    where = f"entry effective {entry.effective_from}"
    if kind == "media":
        return None if entry.units else f"{where} has no per-unit prices"
    if entry.tokens is None:
        return f"{where} has per-unit prices only, no token prices for chat calls"
    unpriced = [t for t in tiers if t != "standard" and t not in entry.service_tiers]
    if unpriced:
        listed = ", ".join(["standard", *entry.service_tiers])
        return f"{where} has no price for service tier(s) {unpriced} (priced: {listed})"
    return None


def require_prices(
    models: Iterable[ModelRef],
    *,
    table: PriceTable | None = None,
    at: date | datetime | None = None,
    kind: ModelKind = "chat",
    service_tiers: Iterable[str] = ("standard",),
) -> PriceTable:
    """Boot check: raise :class:`MissingPricesError` naming every configured model that
    cannot be priced on ``at`` (default: today, UTC). Chat models (the default ``kind``)
    need token prices, so a media entry priced per unit does not satisfy the check; pass
    the ``service_tiers`` the run will use (e.g. ``("standard", "batch")``) to require
    those too. Returns the table that was checked."""
    table = table if table is not None else default_price_table()
    missing = table.missing(models, at, kind=kind, service_tiers=service_tiers)
    if missing:
        raise MissingPricesError(missing)
    return table


# =========================================================================== loading


class _DecimalLoader(yaml.SafeLoader):
    """SafeLoader that builds Decimals for YAML floats and rejects duplicate keys."""


def _construct_decimal(loader: yaml.SafeLoader, node: yaml.Node) -> Decimal:
    text = str(loader.construct_scalar(node)).replace("_", "")  # type: ignore[arg-type]
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise yaml.constructor.ConstructorError(
            None, None, f"not a finite decimal number: {text!r}", node.start_mark
        ) from None
    if not value.is_finite():
        raise yaml.constructor.ConstructorError(
            None, None, f"not a finite decimal number: {text!r}", node.start_mark
        )
    return value


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.Node) -> dict[Any, Any]:
    assert isinstance(node, yaml.MappingNode)
    loader.flatten_mapping(node)
    out: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in out:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark
            )
        out[key] = loader.construct_object(value_node, deep=True)
    return out


_PLAIN_INT = re.compile(r"^[-+]?(?:0|[1-9][0-9_]*)$")


def _construct_int(loader: yaml.SafeLoader, node: yaml.Node) -> int:
    """Plain decimal integers only: YAML 1.1 reads ``010`` as octal 8 and ``1:30`` as
    sexagesimal 90, which would silently misprice."""
    text = str(loader.construct_scalar(node))  # type: ignore[arg-type]
    if not _PLAIN_INT.match(text):
        raise yaml.constructor.ConstructorError(
            None,
            None,
            f"ambiguous integer {text!r}: write plain decimal digits (or quote it)",
            node.start_mark,
        )
    return int(text.replace("_", ""))


_DecimalLoader.add_constructor("tag:yaml.org,2002:float", _construct_decimal)
_DecimalLoader.add_constructor("tag:yaml.org,2002:int", _construct_int)
_DecimalLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def parse_price_data(data: Any, *, origin: str = "<data>") -> PriceFile:
    """Validate already-loaded data (a mapping) as a price file."""
    if not isinstance(data, Mapping):
        raise PriceTableError(f"{origin}: a price file must be a mapping at the top level")
    try:
        return PriceFile.model_validate(data)
    except ValidationError as exc:
        raise PriceTableError(f"{origin}: invalid price file:\n{exc}") from None


def load_price_file(path: str | Path) -> PriceFile:
    """Read and validate one YAML (or JSON) price file."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise PriceTableError(f"cannot read price file {p}: {exc}") from None
    return _parse_text(text, origin=str(p))


def _parse_text(text: str, *, origin: str) -> PriceFile:
    try:
        data = yaml.load(text, Loader=_DecimalLoader)  # SafeLoader subclass
    except yaml.YAMLError as exc:
        raise PriceTableError(f"{origin}: not valid YAML: {exc}") from None
    return parse_price_data(data, origin=origin)


def builtin_price_file() -> PriceFile:
    """The price file shipped with the package (``kit/llm/prices.yaml``)."""
    ref = resources.files("kit.llm").joinpath("prices.yaml")
    return _parse_text(ref.read_text(encoding="utf-8"), origin="kit/llm/prices.yaml")


def _env_files() -> list[Path]:
    raw = os.environ.get(PRICE_FILES_ENV, "")
    return [Path(p) for p in raw.split(os.pathsep) if p.strip()]


def load_price_table(
    *extra_files: str | Path, include_builtin: bool = True, use_env: bool = True
) -> PriceTable:
    """Built-in table, then ``extra_files``, then ``$SHOWRUNNER_PRICE_FILES``, merged in
    that order (later wins). A listed file that is missing is an error, not skipped."""
    files: list[PriceFile] = [builtin_price_file()] if include_builtin else []
    paths = [Path(p) for p in extra_files] + (_env_files() if use_env else [])
    files.extend(load_price_file(p) for p in paths)
    try:
        return PriceTable.from_files(files)
    except PriceTableError as exc:
        sources = ["kit/llm/prices.yaml"] if include_builtin else []
        sources += [str(p) for p in paths]
        raise PriceTableError(f"{exc} (merging {', '.join(sources)})") from None


@cache
def default_price_table() -> PriceTable:
    """The process-wide table (built-in + ``$SHOWRUNNER_PRICE_FILES``), loaded once.
    Call ``default_price_table.cache_clear()`` after changing the environment."""
    return load_price_table()
