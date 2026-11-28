"""One obvious way to get a ready-to-use model: provider table → adapter → reliability
stack → price check → ledger.

>>> setup = build_model("anthropic")                    # cheap tier, ANTHROPIC_API_KEY
>>> setup = build_model("ollama/qwen3:8b", "anthropic")  # primary → fallback
>>> setup = build_tiers({"cheap": ["gemini"], "writing": ["anthropic/claude-sonnet-5-5"]})
>>> response = await setup.model.complete(request)       # or setup.tiers["writing"]
>>> print(setup.ledger.render_summary())
>>> await setup.close()                                  # or: async with build_model(...)

What :func:`build_tiers` (and :func:`build_model`, a single-route shortcut) does, in order:

1. **Resolve** each chain entry: ``"provider"`` (the provider's default model for the
   route's tier), ``"provider/model"`` (split at the first ``/``, so ``qwen3:8b`` and
   OpenRouter's ``vendor/model`` ids survive), a :class:`ModelRef`, or an already built
   ``ChatModel`` (used as is, and never closed here: tests pass a ``ScriptedModel``).
2. **Build the adapter** from the :data:`PROVIDERS` table: the API key from ``api_keys``
   or the provider's conventional environment variable(s) (a missing key raises
   :class:`MissingAPIKeyError` naming them, before anything else happens), an optional
   base URL (``base_urls``, else the provider's ``SHOWRUNNER_<P>_URL`` variable, else its
   default), and an optional injected ``http_client`` (an ``httpx2.AsyncClient``, e.g.
   over a cassette transport) that every SDK client uses. A model the adapters do not
   catalogue raises :class:`UnknownModelError` (capabilities are never guessed).
3. **Boot price check** (:func:`kit.llm.pricing.require_prices`) for every configured
   model against the ledger's price table: :class:`~kit.llm.pricing.MissingPricesError`
   names every model without a price. Nothing is ever priced at a guessed $0; local
   providers are free only because the price table declares them free.
4. **Reliability stack** through one :class:`~kit.llm.router.StackBuilder` (rate limit →
   circuit breaker → retry per model, a primary → fallback route per tier; breakers are
   shared per ``(provider, model)`` across tiers). Rate limits default to the provider
   table's client-side ceilings, which are **the author's conservative guesses**, not any
   provider's published limits (``rate_limits=`` overrides them). Each call builds its own
   limiter registry: two setups in one process do not share a limiter.
5. **Ledger**: a ledger created here indexes :data:`LEDGER_INDEX_LABELS` (the labels
   agents read their per-run budgets from, ``kit.runtime.AGENT_LEDGER_LABELS``; agents
   refuse a ledger without them). ``ledger.attach(...)`` on the tier registry hooks each
   distinct adapter exactly once, so every billed call (retries, fallbacks, repair calls
   and interrupted streams included) is recorded once.

:meth:`ModelSetup.close` (``await``; or ``async with``) detaches the ledger, closes a
ledger created here, closes every SDK client the factory created and awaits each built
adapter's ``aclose()`` where it has one. An injected ``http_client`` belongs to the caller
and is not closed.

Everything is explicit: no module-level mutable state (the provider table is read-only),
and the environment is read only through the ``env`` argument (default ``os.environ``).
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType, TracebackType
from typing import Any, Self

import anthropic
import httpx2
import openai

from kit.llm.adapters.anthropic import ANTHROPIC_MODELS, AnthropicAdapter
from kit.llm.adapters.base import ChatModel
from kit.llm.adapters.gemini import GEMINI_MODELS, GeminiAdapter, make_gemini_client
from kit.llm.adapters.openai_compat import CAPABILITY_CATALOG, OpenAICompatAdapter
from kit.llm.capabilities import ModelCapabilities
from kit.llm.clock import Clock
from kit.llm.ledger import Ledger
from kit.llm.pricing import PriceTable, require_prices
from kit.llm.ratelimit import RateLimiterRegistry, RateLimits
from kit.llm.retry import RetryPolicy
from kit.llm.router import BreakerPolicy, StackBuilder, TierRegistry

__all__ = [
    "CHEAP",
    "LEDGER_INDEX_LABELS",
    "PROVIDERS",
    "WRITING",
    "ConfigurationError",
    "MissingAPIKeyError",
    "ModelRef",
    "ModelSetup",
    "ProviderSpec",
    "UnknownModelError",
    "build_model",
    "build_tiers",
    "catalogued_models",
    "create_adapter",
    "provider_spec",
]

CHEAP = "cheap"
WRITING = "writing"

LEDGER_INDEX_LABELS: tuple[str, ...] = ("invocation_id", "root_invocation_id")
"""Labels a ledger created here indexes: the ones agents read their per-run budgets from
(``kit.runtime.AGENT_LEDGER_LABELS``; ``kit.llm`` must not import the runtime, which
builds on it, so the tuple is repeated here and a test pins the two equal). Build your own
ledgers the same way (``Ledger(..., index_labels=...)``, also on ``Ledger.restore``)."""


class ConfigurationError(Exception):
    """The requested model cannot be configured (unknown provider or model, no default for
    a tier, missing API key, unsupported option). Raised before any network call."""


class MissingAPIKeyError(ConfigurationError):
    """The provider's API key is not set. ``env_vars`` lists the accepted variables (the
    first is the conventional one, also ``env_var``)."""

    def __init__(self, provider: str, env_vars: Sequence[str]) -> None:
        self.provider = provider
        self.env_vars = tuple(env_vars)
        self.env_var = self.env_vars[0]
        others = "".join(f" (or {v})" for v in self.env_vars[1:])
        super().__init__(
            f"{provider}: no API key; set the {self.env_var}{others} environment variable"
        )


class UnknownModelError(ConfigurationError):
    """No capability profile for ``provider/model`` (capabilities are never guessed).
    ``catalogued`` lists the models that have one; ``detail`` is the adapter's message."""

    def __init__(self, provider: str, model: str, detail: str) -> None:
        self.provider = provider
        self.model = model
        self.catalogued = catalogued_models(provider)
        self.detail = detail
        super().__init__(f"{provider}/{model}: {detail}")


# =========================================================================== the table


Closer = Callable[[], Awaitable[None]]


@dataclass(frozen=True)
class Built:
    """An adapter plus the closers of the SDK clients built for it (empty when the caller
    injected the HTTP client, which then owns the connections)."""

    adapter: ChatModel
    closers: tuple[Closer, ...] = ()


AdapterBuilder = Callable[..., Built]
"""``(model, *, api_key, base_url, http_client, capabilities) -> Built``."""


@dataclass(frozen=True)
class ProviderSpec:
    """How to build one provider's adapter. Data, not behaviour (except ``build``)."""

    name: str
    build: AdapterBuilder
    defaults: Mapping[str, str] = field(default_factory=dict)
    """Default model per tier name (``cheap``, ``writing``); a tier not listed has none."""
    api_key_env: tuple[str, ...] = ()
    """Environment variables holding the API key, first set wins; empty = no key needed."""
    base_url_env: str | None = None
    """Environment variable overriding the base URL (local hosts)."""
    default_base_url: str | None = None
    base_url_supported: bool = True
    rate_limits: RateLimits | None = None
    """Client-side ceiling: the author's conservative guess, not a provider's published
    limit for any account tier; None = no limiter. Override with ``rate_limits=``."""
    local: bool = False
    """Runs on our own hardware (no key, no network egress)."""

    def default_model(self, tier: str) -> str:
        try:
            return self.defaults[tier]
        except KeyError:
            known = ", ".join(f"{t}={m}" for t, m in self.defaults.items()) or "none"
            raise ConfigurationError(
                f"{self.name} has no default model for tier {tier!r} (defaults: {known}); "
                "name the model explicitly, e.g. "
                f"'{self.name}/<model id>'"
            ) from None

    def api_key(self, env: Mapping[str, str]) -> str | None:
        return next((env[v] for v in self.api_key_env if env.get(v)), None)


def catalogued_models(provider: str) -> list[str]:
    """Model ids the adapters carry a capability profile for (sorted)."""
    if provider == "anthropic":
        return sorted(ANTHROPIC_MODELS)
    if provider == "gemini":
        return sorted(GEMINI_MODELS)
    return sorted(m for p, m in CAPABILITY_CATALOG if p == provider)


def _owned(client: Any, http_client: httpx2.AsyncClient | None) -> tuple[Closer, ...]:
    """The SDK client's ``close`` unless its connections belong to an injected client."""
    return () if http_client is not None else (client.close,)


def _anthropic(
    model: str,
    *,
    api_key: str | None,
    base_url: str | None,
    http_client: httpx2.AsyncClient | None,
    capabilities: ModelCapabilities | None,
) -> Built:
    client = anthropic.AsyncAnthropic(
        api_key=api_key, base_url=base_url, http_client=http_client, max_retries=0
    )
    adapter = AnthropicAdapter(model, client=client, capabilities=capabilities)
    return Built(adapter, _owned(client, http_client))


def _gemini(
    model: str,
    *,
    api_key: str | None,
    base_url: str | None,
    http_client: httpx2.AsyncClient | None,
    capabilities: ModelCapabilities | None,
) -> Built:
    del base_url  # refused earlier (base_url_supported=False)
    if http_client is None:  # the adapter owns its HTTP client; ModelSetup awaits aclose()
        return Built(GeminiAdapter(model=model, api_key=api_key, capabilities=capabilities))
    client = make_gemini_client(api_key=api_key, http_client=http_client)
    return Built(GeminiAdapter(model=model, client=client, capabilities=capabilities))


_PLACEHOLDER_KEYS = {"ollama": "ollama", "vllm": "EMPTY"}
"""Local hosts take no key, but the SDK needs a non-empty one."""


def _openai_compat(host: str) -> AdapterBuilder:
    def build(
        model: str,
        *,
        api_key: str | None,
        base_url: str | None,
        http_client: httpx2.AsyncClient | None,
        capabilities: ModelCapabilities | None,
    ) -> Built:
        key = None if host == "ollama" else api_key  # Ollama ignores keys
        client = openai.AsyncOpenAI(
            api_key=key or _PLACEHOLDER_KEYS.get(host),
            base_url=base_url,
            http_client=http_client,
            max_retries=0,
        )
        adapter = OpenAICompatAdapter(
            client=client, model=model, provider=host, capabilities=capabilities
        )
        return Built(adapter, _owned(client, http_client))

    return build


#: Built-in providers. Default models follow the plan's "Models and budget" table and the
#: price table (``kit/llm/prices.yaml``): cheap tier = Claude Haiku 5.5 / Gemini Flash-Lite
#: / GPT-6 Luna / local qwen3:8b; writing tier = Claude Sonnet 5.5 / GPT-6 Sol (the GPT
#: tier with function calling on Chat Completions; gpt-6.2-sol has none). Gemini has no
#: writing-tier model in the plan. OpenRouter and vLLM serve arbitrary models: name one and
#: pass ``capabilities=`` and a price file. ``rate_limits`` are guesses (see ProviderSpec).
PROVIDERS: Mapping[str, ProviderSpec] = MappingProxyType(
    {
        "anthropic": ProviderSpec(
            name="anthropic",
            build=_anthropic,
            defaults=MappingProxyType({CHEAP: "claude-haiku-5-5", WRITING: "claude-sonnet-5-5"}),
            api_key_env=("ANTHROPIC_API_KEY",),
            base_url_env="SHOWRUNNER_ANTHROPIC_URL",
            rate_limits=RateLimits(requests_per_minute=50),
        ),
        "gemini": ProviderSpec(
            name="gemini",
            build=_gemini,
            defaults=MappingProxyType({CHEAP: "gemini-3.5-flash-lite"}),
            api_key_env=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            base_url_supported=False,
            rate_limits=RateLimits(requests_per_minute=60),
        ),
        "openai": ProviderSpec(
            name="openai",
            build=_openai_compat("openai"),
            defaults=MappingProxyType({CHEAP: "gpt-6-luna", WRITING: "gpt-6-sol"}),
            api_key_env=("OPENAI_API_KEY",),
            base_url_env="SHOWRUNNER_OPENAI_URL",
            rate_limits=RateLimits(requests_per_minute=60),
        ),
        "ollama": ProviderSpec(
            name="ollama",
            build=_openai_compat("ollama"),
            defaults=MappingProxyType({CHEAP: "qwen3:8b", WRITING: "qwen3:8b"}),
            base_url_env="SHOWRUNNER_OLLAMA_URL",
            default_base_url="http://127.0.0.1:11434/v1",
            local=True,
        ),
        "openrouter": ProviderSpec(
            name="openrouter",
            build=_openai_compat("openrouter"),
            api_key_env=("OPENROUTER_API_KEY",),
            base_url_env="SHOWRUNNER_OPENROUTER_URL",
            default_base_url="https://openrouter.ai/api/v1",
            rate_limits=RateLimits(requests_per_minute=60),
        ),
        "vllm": ProviderSpec(
            name="vllm",
            build=_openai_compat("vllm"),
            api_key_env=("VLLM_API_KEY",),
            base_url_env="SHOWRUNNER_VLLM_URL",
            default_base_url="http://127.0.0.1:8000/v1",
            local=True,
        ),
    }
)


def provider_spec(name: str) -> ProviderSpec:
    try:
        return PROVIDERS[name]
    except KeyError:
        raise ConfigurationError(
            f"unknown provider {name!r} (known: {', '.join(PROVIDERS)})"
        ) from None


# =========================================================================== references


@dataclass(frozen=True)
class ModelRef:
    """A configured model: provider plus model id (None = the provider's tier default)."""

    provider: str
    model: str | None = None

    @classmethod
    def parse(cls, text: str) -> ModelRef:
        """``"anthropic"`` or ``"anthropic/claude-haiku-5-5"`` (split at the first ``/``)."""
        provider, sep, model = text.strip().partition("/")
        if not provider or (sep and not model):
            raise ConfigurationError(f"bad model reference {text!r}; use 'provider[/model]'")
        return cls(provider, model or None)

    def resolve(self, tier: str) -> ModelRef:
        if self.model is not None:
            return self
        return ModelRef(self.provider, provider_spec(self.provider).default_model(tier))

    def __str__(self) -> str:
        return f"{self.provider}/{self.model}" if self.model else self.provider


ChainEntry = ModelRef | str | ChatModel


def _build_adapter(
    ref: ModelRef | str,
    *,
    tier: str,
    api_key: str | None,
    base_url: str | None,
    http_client: httpx2.AsyncClient | None,
    capabilities: ModelCapabilities | None,
    env: Mapping[str, str] | None,
) -> Built:
    env = os.environ if env is None else env
    resolved = (ModelRef.parse(ref) if isinstance(ref, str) else ref).resolve(tier)
    spec = provider_spec(resolved.provider)
    assert resolved.model is not None
    key = api_key or spec.api_key(env)
    if spec.api_key_env and not spec.local and key is None:
        raise MissingAPIKeyError(spec.name, spec.api_key_env)
    url = base_url or (env.get(spec.base_url_env) if spec.base_url_env else None)
    if url and not spec.base_url_supported:
        raise ConfigurationError(f"{spec.name}: a base URL override is not supported")
    url = url or spec.default_base_url
    if capabilities is None and resolved.model not in catalogued_models(spec.name):
        raise UnknownModelError(
            spec.name,
            resolved.model,
            "no capability profile for this model; pass capabilities= explicitly "
            "(capabilities are never guessed)",
        )
    try:
        return spec.build(
            resolved.model,
            api_key=key,
            base_url=url,
            http_client=http_client,
            capabilities=capabilities,
        )
    except ValueError as exc:  # anything else the SDK or adapter refuses
        raise ConfigurationError(f"{resolved}: {exc}") from exc


def create_adapter(
    ref: ModelRef | str,
    *,
    tier: str = CHEAP,
    api_key: str | None = None,
    base_url: str | None = None,
    http_client: httpx2.AsyncClient | None = None,
    capabilities: ModelCapabilities | None = None,
    env: Mapping[str, str] | None = None,
) -> ChatModel:
    """The bare adapter for ``ref`` (no reliability stack, no ledger, no price check). The
    caller owns its SDK client (prefer :func:`build_model`, whose setup closes it).

    Raises :class:`ConfigurationError` (:class:`MissingAPIKeyError` for a missing key,
    :class:`UnknownModelError` for a model without a capability profile).
    """
    return _build_adapter(
        ref,
        tier=tier,
        api_key=api_key,
        base_url=base_url,
        http_client=http_client,
        capabilities=capabilities,
        env=env,
    ).adapter


# =========================================================================== assembly


@dataclass
class ModelSetup:
    """What :func:`build_tiers` returns. ``model`` is the first tier's route. Close it with
    ``await setup.close()`` or ``async with``."""

    tiers: TierRegistry
    ledger: Ledger
    adapters: tuple[ChatModel, ...]
    """Every distinct configured adapter (primaries and fallbacks), in chain order."""
    prices: PriceTable
    owns_ledger: bool = False
    built: tuple[Built, ...] = ()
    """The adapters the factory built (not the ``ChatModel`` s passed in), with closers."""
    _detach: Callable[[], None] | None = None
    closed: bool = False

    @property
    def model(self) -> ChatModel:
        return self.tiers[self.tiers.names[0]]

    async def close(self) -> None:
        """Detach the ledger (closing it if this setup created it), close every SDK client
        the factory created and await each built adapter's ``aclose()``. Idempotent."""
        if self.closed:
            return
        self.closed = True
        if self._detach is not None:
            self._detach()
            self._detach = None
        try:
            if self.owns_ledger:
                self.ledger.close()
        finally:
            for b in self.built:
                for closer in b.closers:
                    await closer()
                aclose = getattr(b.adapter, "aclose", None)
                if aclose is not None and inspect.iscoroutinefunction(aclose):
                    await aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()


def build_tiers(
    tiers: Mapping[str, Sequence[ChainEntry]],
    *,
    ledger: Ledger | None = None,
    prices: PriceTable | None = None,
    http_client: httpx2.AsyncClient | None = None,
    api_keys: Mapping[str, str] | None = None,
    base_urls: Mapping[str, str] | None = None,
    capabilities: Mapping[str, ModelCapabilities] | None = None,
    retry: RetryPolicy | None = None,
    breaker: BreakerPolicy | None = None,
    rate_limits: Mapping[str, RateLimits] | None = None,
    clock: Clock | None = None,
    env: Mapping[str, str] | None = None,
) -> ModelSetup:
    """Routes per caller-named tier (``{"cheap": ["ollama", "anthropic"]}``: primary first,
    then fallbacks), price-checked, wrapped in the standard stack, recorded by a ledger.

    ``api_keys`` / ``base_urls`` are keyed by provider; ``capabilities`` by
    ``"provider/model"`` (for models the adapters do not catalogue). ``http_client`` is
    injected into every adapter built here (and stays the caller's to close).
    ``rate_limits`` (by provider) replaces the provider table's defaults entirely.
    ``ledger`` defaults to a new one over ``prices`` (default: the built-in table plus
    ``$SHOWRUNNER_PRICE_FILES``) indexed by :data:`LEDGER_INDEX_LABELS`; with both given
    they must agree (the ledger's table is the one checked).
    """
    if not tiers or any(not chain for chain in tiers.values()):
        raise ConfigurationError("every tier needs at least one model")
    if ledger is not None and prices is not None and ledger.table is not prices:
        raise ValueError("prices= must be the ledger's own table (ledger.table)")
    api_keys = api_keys or {}
    base_urls = base_urls or {}
    capabilities = capabilities or {}

    # 1-2. adapters (memoised per resolved ref, so a model shared by tiers is one adapter)
    built: dict[str, Built] = {}
    chains: dict[str, list[ChatModel]] = {}
    for tier, chain in tiers.items():
        models: list[ChatModel] = []
        for entry in chain:
            if not isinstance(entry, (str, ModelRef)):
                models.append(entry)
                continue
            ref = (ModelRef.parse(entry) if isinstance(entry, str) else entry).resolve(tier)
            key = str(ref)
            if key not in built:
                built[key] = _build_adapter(
                    ref,
                    tier=tier,
                    api_key=api_keys.get(ref.provider),
                    base_url=base_urls.get(ref.provider),
                    http_client=http_client,
                    capabilities=capabilities.get(key),
                    env=env,
                )
            models.append(built[key].adapter)
        chains[tier] = models
    adapters = tuple({id(m): m for chain in chains.values() for m in chain}.values())

    # 3. boot price check against the table the ledger will price with
    owns_ledger = ledger is None
    table = ledger.table if ledger is not None else prices
    table = require_prices(adapters, table=table)

    # 4. reliability stack
    limits = (
        dict(rate_limits)
        if rate_limits is not None
        else {
            name: spec.rate_limits
            for name, spec in PROVIDERS.items()
            if spec.rate_limits is not None
        }
    )
    registry = RateLimiterRegistry(limits, clock=clock) if limits else None
    builder = StackBuilder(retry=retry, breaker=breaker, rate_limits=registry, clock=clock)
    registry_of_tiers = builder.tiers(chains)

    # 5. ledger
    if ledger is None:
        ledger = Ledger(table=table, index_labels=LEDGER_INDEX_LABELS)
    detach = ledger.attach(registry_of_tiers)
    return ModelSetup(
        tiers=registry_of_tiers,
        ledger=ledger,
        adapters=adapters,
        prices=table,
        owns_ledger=owns_ledger,
        built=tuple(built.values()),
        _detach=detach,
    )


def build_model(
    primary: ChainEntry,
    *fallbacks: ChainEntry,
    tier: str = CHEAP,
    **options: Any,
) -> ModelSetup:
    """One route (``primary`` then ``fallbacks``) registered as ``tier``; ``setup.model`` is
    it. ``options`` as for :func:`build_tiers`."""
    return build_tiers({tier: [primary, *fallbacks]}, **options)
