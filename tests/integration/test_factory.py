"""``kit.llm.factory``: configuration errors, the boot price check, the stack it builds and
the ledger it attaches. Offline: ScriptedModel or a mock HTTP transport."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import httpx2
import pytest
from typer.testing import CliRunner

from examples.agent_demo import build_agent
from kit.llm.adapters.anthropic import AnthropicAdapter
from kit.llm.adapters.gemini import GeminiAdapter
from kit.llm.adapters.openai_compat import OpenAICompatAdapter
from kit.llm.factory import (
    LEDGER_INDEX_LABELS,
    PROVIDERS,
    ConfigurationError,
    MissingAPIKeyError,
    ModelRef,
    UnknownModelError,
    build_model,
    build_tiers,
    create_adapter,
)
from kit.llm.ledger import Ledger
from kit.llm.pricing import MissingPricesError, PriceTable, default_price_table
from kit.llm.ratelimit import RateLimitedModel, RateLimits
from kit.llm.retry import RetryingModel, RetryPolicy, leaf_models
from kit.llm.router import CircuitBreakerModel, FallbackRoute
from kit.llm.types import Message, Request, Usage
from kit.runtime import AGENT_LEDGER_LABELS
from kit.testing import ScriptedModel, http_error, reply
from serve.cli import app

NO_ENV: dict[str, str] = {}


def ok_reply(text: str = "hi") -> Any:
    return reply(text, usage=Usage(input_tokens=10, output_tokens=5))


# --------------------------------------------------------------- configuration errors


@pytest.mark.parametrize(
    ("provider", "env_var"),
    [
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
    ],
)
def test_missing_api_key_names_the_variable(provider: str, env_var: str) -> None:
    with pytest.raises(MissingAPIKeyError) as ei:
        build_model(provider, env=NO_ENV)
    assert ei.value.env_var == env_var
    also = " (or GOOGLE_API_KEY)" if provider == "gemini" else ""
    assert str(ei.value) == (
        f"{provider}: no API key; set the {env_var}{also} environment variable"
    )


def test_key_comes_from_the_environment_mapping() -> None:
    adapter = create_adapter("openai", env={"OPENAI_API_KEY": "sk-test"})
    assert (adapter.provider, adapter.model) == ("openai", "gpt-6-luna")
    gemini = create_adapter("gemini", env={"GOOGLE_API_KEY": "g-test"})  # second variable
    assert gemini.model == "gemini-3.5-flash-lite"


def test_ollama_needs_no_key() -> None:
    adapter = create_adapter("ollama", env=NO_ENV)
    assert (adapter.provider, adapter.model) == ("ollama", "qwen3:8b")


def test_cli_missing_key_is_one_actionable_line() -> None:
    runner = CliRunner(env={"ANTHROPIC_API_KEY": None})  # None unsets the variable
    out = runner.invoke(app, ["agent-demo", "--provider", "anthropic"])
    assert out.exit_code == 2
    assert out.output == (
        "error: anthropic: no API key; set the ANTHROPIC_API_KEY environment variable\n"
    )
    assert out.exception is None or isinstance(out.exception, SystemExit)


@pytest.mark.parametrize(
    ("ref", "message"),
    [
        ("nope", "unknown provider 'nope'"),
        ("openai/gpt-7-imaginary", "openai/gpt-7-imaginary: no capability profile"),
        ("anthropic/claude-imaginary", "anthropic/claude-imaginary: no capability profile"),
        ("anthropic/", "bad model reference"),
    ],
)
def test_unknown_providers_and_models_are_configuration_errors(ref: str, message: str) -> None:
    keys = {"openai": "k", "anthropic": "k"}
    with pytest.raises(ConfigurationError, match=message):
        build_model(ref, api_keys=keys, env=NO_ENV)


def test_tier_defaults_follow_the_plan_and_missing_ones_are_explicit() -> None:
    assert PROVIDERS["anthropic"].defaults == {
        "cheap": "claude-haiku-5-5",
        "writing": "claude-sonnet-5-5",
    }
    assert ModelRef.parse("ollama/qwen3:8b") == ModelRef("ollama", "qwen3:8b")
    assert ModelRef.parse("openrouter/vendor/model") == ModelRef("openrouter", "vendor/model")
    assert ModelRef("anthropic").resolve("writing").model == "claude-sonnet-5-5"
    with pytest.raises(ConfigurationError, match="gemini has no default model for tier 'writing'"):
        ModelRef("gemini").resolve("writing")
    # every default model of every provider is priced (or the provider is declared free)
    table = default_price_table()
    for spec in PROVIDERS.values():
        assert table.missing([(spec.name, m) for m in spec.defaults.values()]) == []


def test_gemini_refuses_a_base_url_override() -> None:
    with pytest.raises(ConfigurationError, match="base URL override is not supported"):
        create_adapter("gemini", base_url="http://localhost:1", env={"GEMINI_API_KEY": "k"})


async def test_base_url_override_for_local_hosts() -> None:
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(str(request.url))
        return httpx2.Response(500, json={"error": {"message": "stop here"}})

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    request = Request(messages=[Message.user("hi")])
    cases: list[tuple[str | None, dict[str, str]]] = [
        ("http://gpu-box:11434/v1", NO_ENV),
        (None, {"SHOWRUNNER_OLLAMA_URL": "http://other:11434/v1"}),
        (None, NO_ENV),
    ]
    for base_url, env in cases:
        adapter = create_adapter("ollama", http_client=http, env=env, base_url=base_url)
        assert isinstance(adapter, OpenAICompatAdapter)
        with pytest.raises(Exception):  # noqa: B017, PT011 - only the URL matters here
            await adapter.complete(request)
    assert seen == [
        "http://gpu-box:11434/v1/chat/completions",
        "http://other:11434/v1/chat/completions",
        "http://127.0.0.1:11434/v1/chat/completions",
    ]
    await http.aclose()


# --------------------------------------------------------------- boot price check


def test_boot_check_fails_for_a_model_without_a_price() -> None:
    with pytest.raises(MissingPricesError) as ei:
        build_model("anthropic", api_keys={"anthropic": "k"}, prices=PriceTable(), env=NO_ENV)
    assert [(m.provider, m.model) for m in ei.value.missing] == [("anthropic", "claude-haiku-5-5")]
    assert "no price for 1 configured model(s)" in str(ei.value)
    assert "anthropic/claude-haiku-5-5 (unknown model" in str(ei.value)


def test_boot_check_names_every_unpriced_model_of_every_tier() -> None:
    unpriced = ScriptedModel([], provider="anthropic", model="claude-imaginary-9")
    other = ScriptedModel([], provider="openrouter", model="vendor/model")
    priced = ScriptedModel([], provider="anthropic", model="claude-haiku-5-5")
    with pytest.raises(MissingPricesError) as ei:
        build_tiers({"cheap": [priced, unpriced], "writing": [other]})
    assert [(m.provider, m.model) for m in ei.value.missing] == [
        ("anthropic", "claude-imaginary-9"),
        ("openrouter", "vendor/model"),
    ]


def test_ledger_and_prices_must_agree() -> None:
    model = ScriptedModel([], provider="ollama", model="qwen3:8b")
    with pytest.raises(ValueError, match="ledger's own table"):
        build_model(model, ledger=Ledger(table=default_price_table()), prices=PriceTable())


# --------------------------------------------------------------- the stack and the ledger


async def test_stack_is_route_retry_breaker_ratelimit_adapter() -> None:
    setup = build_model("anthropic", "openai", api_keys={"anthropic": "k", "openai": "k"})
    route = setup.model
    assert isinstance(route, FallbackRoute)
    assert [m.model for m in leaf_models(route)] == ["claude-haiku-5-5", "gpt-6-luna"]
    for wrapped in route.models:
        assert isinstance(wrapped, RetryingModel)
        breaker = wrapped._inner
        assert isinstance(breaker, CircuitBreakerModel)
        assert isinstance(breaker._inner, RateLimitedModel)
    await setup.close()


async def test_ledger_records_every_billed_call_once_across_tiers_and_fallback() -> None:
    primary = ScriptedModel(
        [http_error(500, "boom"), http_error(500, "boom"), ok_reply("from primary")],
        provider="anthropic",
        model="claude-haiku-5-5",
    )
    fallback = ScriptedModel([ok_reply("from fallback")], provider="ollama", model="qwen3:8b")
    async with build_tiers(
        {"cheap": [primary, fallback], "writing": [primary]},  # primary shared by both tiers
        retry=RetryPolicy(max_attempts=2, base_delay=0),
    ) as setup:
        req = Request(messages=[Message.user("hi")])
        first = await setup.tiers["cheap"].complete(req)  # 2 failures → fallback
        second = await setup.tiers["writing"].complete(req)  # the shared primary again
        assert (first.text, second.text) == ("from fallback", "from primary")
        entries = setup.ledger.entries
        assert [(e.provider, e.model) for e in entries] == [
            ("ollama", "qwen3:8b"),
            ("anthropic", "claude-haiku-5-5"),
        ]
        assert entries[1].cost is not None
        assert entries[1].cost.total == Decimal("0.0000035")  # 10 x $0.10/M + 5 x $0.50/M
        assert setup.ledger.attached_count == 2
    assert setup.ledger.attached_count == 0  # close() detaches


async def test_no_rate_limiter_for_local_providers_and_overridable_limits() -> None:
    setup = build_model("ollama", env=NO_ENV)
    assert isinstance(setup.model, FallbackRoute)
    wrapped: Any = setup.model.models[0]
    assert not isinstance(wrapped._inner._inner, RateLimitedModel)
    await setup.close()
    limited = build_model(
        "ollama", env=NO_ENV, rate_limits={"ollama": RateLimits(requests_per_minute=5)}
    )
    assert isinstance(limited.model, FallbackRoute)
    inner: Any = limited.model.models[0]
    assert isinstance(inner._inner._inner, RateLimitedModel)
    await limited.close()


def test_factory_ledger_labels_are_the_runtimes() -> None:
    """kit.llm cannot import kit.runtime (it builds on kit.llm), so the factory repeats the
    tuple; this pins the two so they cannot drift again."""
    assert LEDGER_INDEX_LABELS == AGENT_LEDGER_LABELS


async def test_factory_ledger_is_one_agents_accept() -> None:
    model = ScriptedModel([], provider="ollama", model="qwen3:8b")
    async with build_model(model) as setup:
        assert set(AGENT_LEDGER_LABELS) <= setup.ledger.index_labels
        build_agent(setup.model, ledger=setup.ledger)  # accepted
        with (
            Ledger(table=default_price_table()) as plain,
            pytest.raises(ValueError, match="index_labels"),
        ):
            build_agent(setup.model, ledger=plain)


# --------------------------------------------------------------- closing


async def test_close_closes_every_sdk_client_the_factory_created() -> None:
    keys = {"anthropic": "k", "openai": "k", "gemini": "k"}
    setup = build_tiers(
        {"cheap": ["anthropic", "openai", "gemini"], "local": ["ollama/qwen3:8b"]},
        api_keys=keys,
        env=NO_ENV,
    )
    clients: list[Any] = []
    for built in setup.built:
        adapter: Any = built.adapter
        if isinstance(adapter, GeminiAdapter):
            clients.append(adapter._owned_http)  # closed by the adapter's aclose()
        else:
            assert isinstance(adapter, AnthropicAdapter | OpenAICompatAdapter)
            clients.append(adapter._client)
    assert len(clients) == 4
    assert not any(c.is_closed for c in clients if isinstance(c, httpx2.AsyncClient))
    assert not any(c.is_closed() for c in clients if not isinstance(c, httpx2.AsyncClient))
    await setup.close()
    for c in clients:
        assert c.is_closed if isinstance(c, httpx2.AsyncClient) else c.is_closed(), c
    assert setup.ledger.attached_count == 0
    await setup.close()  # idempotent


async def test_close_leaves_an_injected_http_client_open() -> None:
    http = httpx2.AsyncClient()
    setup = build_model(
        "anthropic", "gemini", http_client=http, api_keys={"anthropic": "k", "gemini": "k"}
    )
    await setup.close()
    assert not http.is_closed
    await http.aclose()


def test_cli_unknown_model_message_is_cli_flavoured() -> None:
    out = CliRunner().invoke(app, ["agent-demo", "-p", "ollama", "--model", "llama3:8b"])
    assert out.exit_code == 2
    assert out.output == (
        "error: ollama model 'llama3:8b' has no capability profile, so the CLI cannot run it "
        "(catalogued: qwen3:8b)\n"
    )
    with pytest.raises(UnknownModelError) as ei:
        create_adapter("ollama/llama3:8b", env=NO_ENV)
    assert ei.value.catalogued == ["qwen3:8b"]
