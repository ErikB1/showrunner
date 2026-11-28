"""Price table: dated lookup, aliases, no silent zero, cost math, boot check, file schema."""

from __future__ import annotations

import decimal
import os
import textwrap
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

from kit.llm.pricing import (
    MONEY_CONTEXT,
    PRICE_FILES_ENV,
    ComponentCosts,
    CostBreakdown,
    MissingPricesError,
    PriceNotFoundError,
    PriceTable,
    PriceTableError,
    UnpriceableUsageError,
    default_price_table,
    load_price_file,
    load_price_table,
    money_sum,
    parse_price_data,
    require_prices,
)
from kit.llm.types import Usage
from kit.testing import ScriptedModel

D = Decimal

TEST_TABLE = """
schema_version: 1
free_providers:
  - provider: local
    note: test-only local runtime
models:
  - provider: acme
    model: m1
    aliases: [m1-latest, m1-2026]
    prices:
      - effective_from: 2026-06-01
        source: https://example.com/acme/pricing
        checked: 2026-06-01
        tokens:
          input: 3
          output: 15
          cache_read: 0.30
          cache_write: 3.75
          cache_write_long: 6
          reasoning: 20
        long_context:
          - above_input_tokens: 200000
            tokens:
              input: 6
              output: 22.5
              cache_read: 0.6
              cache_write: 7.5
              cache_write_long: 12
              reasoning: 30
        service_tiers:
          batch: {multiplier: 0.5}
          flex:
            tokens:
              input: 1.4
              output: 7
              cache_read: 0.14
              cache_write: 1.75
              cache_write_long: 2.8
              reasoning: 9
            long_context:
              - above_input_tokens: 200000
                tokens:
                  input: 2.8
                  output: 11
                  cache_read: 0.28
                  cache_write: 3.5
                  cache_write_long: 5.6
                  reasoning: 14
      # deliberately listed second: entries are sorted by date on load
      - effective_from: 2026-01-01
        source: https://example.com/acme/pricing
        checked: 2026-01-01
        tokens: {input: 1, output: 4, cache_read: 0.1, cache_write: 1.25, cache_write_long: 2}
  - provider: acme
    model: m2
    prices:
      - effective_from: 2026-01-01
        source: https://example.com/acme/pricing
        checked: 2026-01-01
        verified: false
        note: copied from a blog post, not the official page
        tokens: {input: 0.1, output: 0.4}
  - provider: acme
    model: painter
    prices:
      - effective_from: 2026-01-01
        source: https://example.com/acme/images
        checked: 2026-01-01
        units: {image: 0.04, second: 0.0125}
"""


@pytest.fixture(autouse=True)
def _isolated_price_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The developer's own SHOWRUNNER_PRICE_FILES must not leak into these tests."""
    monkeypatch.delenv(PRICE_FILES_ENV, raising=False)
    default_price_table.cache_clear()
    yield
    default_price_table.cache_clear()


def write(tmp_path: Path, text: str, name: str = "prices.yaml") -> Path:
    p = tmp_path / name
    p.write_text(textwrap.dedent(text), encoding="utf-8")
    return p


@pytest.fixture
def table(tmp_path: Path) -> PriceTable:
    return load_price_table(write(tmp_path, TEST_TABLE), include_builtin=False, use_env=False)


@pytest.fixture
def builtin() -> PriceTable:
    return load_price_table(use_env=False)


# ---------------------------------------------------------------------- dated lookup


def test_before_first_entry_is_an_error_not_a_zero(table: PriceTable) -> None:
    with pytest.raises(PriceNotFoundError, match=r"effective on 2025-12-31.*2026-01-01"):
        table.lookup("acme", "m1", date(2025, 12, 31))


@pytest.mark.parametrize(
    ("day", "expected_from", "input_price"),
    [
        (date(2026, 1, 1), date(2026, 1, 1), D(1)),  # first day of the first entry
        (date(2026, 3, 15), date(2026, 1, 1), D(1)),  # between entries
        (date(2026, 5, 31), date(2026, 1, 1), D(1)),
        (date(2026, 6, 1), date(2026, 6, 1), D(3)),  # first day of the second entry
        (date(2030, 1, 1), date(2026, 6, 1), D(3)),  # after the last entry
    ],
)
def test_entry_effective_on_the_call_date(
    table: PriceTable, day: date, expected_from: date, input_price: Decimal
) -> None:
    quote = table.lookup("acme", "m1", day)
    assert quote.entry is not None
    assert quote.entry.effective_from == expected_from
    assert quote.entry.tokens is not None
    assert quote.entry.tokens.input == input_price


def test_datetime_is_converted_to_its_utc_date(table: PriceTable) -> None:
    # 23:30 on May 31 at UTC-2 is already June 1 in UTC
    at = datetime(2026, 5, 31, 23, 30, tzinfo=timezone(timedelta(hours=-2)))
    entry = table.lookup("acme", "m1", at).entry
    assert entry is not None
    assert entry.effective_from == date(2026, 6, 1)
    # naive datetimes are taken as UTC
    entry = table.lookup("acme", "m1", datetime(2026, 5, 31, 23, 30)).entry
    assert entry is not None
    assert entry.effective_from == date(2026, 1, 1)


def test_cost_uses_the_price_of_the_call_date(table: PriceTable) -> None:
    u = Usage(input_tokens=100_000)
    assert table.cost(u, provider="acme", model="m1", at=date(2026, 2, 1)).total == D("0.1")
    assert table.cost(u, provider="acme", model="m1", at=date(2026, 7, 1)).total == D("0.3")


# ---------------------------------------------------------------------- model ids


@pytest.mark.parametrize("alias", ["m1-latest", "m1-2026"])
def test_aliases_resolve_to_the_canonical_model(table: PriceTable, alias: str) -> None:
    quote = table.lookup("acme", alias, date(2026, 7, 1))
    assert quote.model == "m1"
    assert quote.entry == table.lookup("acme", "m1", date(2026, 7, 1)).entry


@pytest.mark.parametrize("model", ["m", "m1-", "m1-latest-2", "M1", "m1 ", "acme/m1"])
def test_no_prefix_or_fuzzy_matching(table: PriceTable, model: str) -> None:
    with pytest.raises(PriceNotFoundError, match="unknown model"):
        table.lookup("acme", model, date(2026, 7, 1))


def test_unknown_model_names_the_known_ones(table: PriceTable) -> None:
    with pytest.raises(PriceNotFoundError, match=r"acme/nope.*m1, m1-2026, m1-latest, m2"):
        table.lookup("acme", "nope", date(2026, 7, 1))
    with pytest.raises(PriceNotFoundError, match="no models priced for provider 'other'"):
        table.lookup("other", "m1", date(2026, 7, 1))


def test_same_model_id_under_another_provider_is_unknown(table: PriceTable) -> None:
    assert not table.has_price("not-acme", "m1", date(2026, 7, 1))
    assert table.has_price("acme", "m1", date(2026, 7, 1))


def test_builtin_never_prices_a_neighbouring_model(builtin: PriceTable) -> None:
    for model in ("claude-sonnet-5", "claude-sonnet-5-5-20260928", "claude-haiku", "gpt-6.2"):
        provider = "openai" if model.startswith("gpt") else "anthropic"
        assert not builtin.has_price(provider, model, date(2026, 11, 25)), model


# ---------------------------------------------------------------------- free models


def test_declared_free_provider_costs_zero_for_any_model(table: PriceTable) -> None:
    usage = Usage(input_tokens=5000, cache_read_tokens=100, output_tokens=900, reasoning_tokens=9)
    cost = table.cost(usage, provider="local", model="qwen3:8b", at=date(2026, 1, 1))
    assert cost.free
    assert cost.total == D(0)
    assert cost.effective_from is None
    # any tier: it is local
    assert table.cost(usage, provider="local", model="x", service_tier="batch").total == 0


def test_builtin_ollama_is_explicitly_free_and_other_local_hosts_are_not(
    builtin: PriceTable,
) -> None:
    assert [fp.provider for fp in builtin.free_providers] == ["ollama"]
    cost = builtin.cost(Usage(input_tokens=10, output_tokens=10), provider="ollama", model="any")
    assert cost.free
    assert cost.total == 0
    with pytest.raises(PriceNotFoundError):
        builtin.lookup("vllm", "qwen3-8b")


def test_a_provider_cannot_be_both_free_and_priced(tmp_path: Path) -> None:
    extra = write(
        tmp_path,
        """
        schema_version: 1
        free_providers: [{provider: acme, note: oops}]
        """,
        "extra.yaml",
    )
    with pytest.raises(PriceTableError, match="declared free but also has priced models"):
        load_price_table(write(tmp_path, TEST_TABLE), extra, include_builtin=False, use_env=False)


# ---------------------------------------------------------------------- cost math

AT_NEW = date(2026, 7, 1)
AT_OLD = date(2026, 2, 1)
MIXED = Usage(
    input_tokens=10_000,
    cache_read_tokens=50_000,
    cache_write_tokens=4_000,
    cache_write_long_tokens=2_000,
    output_tokens=3_000,
    reasoning_tokens=1_000,
)


def test_every_component_hand_computed(table: PriceTable) -> None:
    c = table.cost(MIXED, provider="acme", model="m1", at=AT_NEW)
    parts = c.components
    assert parts.input == D("0.03")  # 10_000 x $3/M
    assert parts.cache_read == D("0.015")  # 50_000 x $0.30/M
    assert parts.cache_write == D("0.015")  # 4_000 x $3.75/M
    assert parts.cache_write_long == D("0.012")  # 2_000 x $6/M
    assert parts.output == D("0.03")  # (3_000 - 1_000) x $15/M
    assert parts.reasoning == D("0.02")  # 1_000 x $20/M (separate reasoning price)
    assert c.total == D("0.122")
    assert (c.provider, c.model, c.service_tier, c.currency) == ("acme", "m1", "standard", "USD")
    assert c.context_tier_above is None
    assert not c.free


def test_reasoning_without_its_own_price_is_billed_as_output(table: PriceTable) -> None:
    c = table.cost(MIXED, provider="acme", model="m1", at=AT_OLD)
    assert c.components.output == D("0.008")  # 2_000 x $4/M
    assert c.components.reasoning == D("0.004")  # 1_000 x $4/M
    # input 0.01 + cache read 0.005 + cache write 0.005 + long write 0.004 + 0.008 + 0.004
    assert c.total == D("0.036")


def test_batch_multiplier_applies_to_every_component(table: PriceTable) -> None:
    c = table.cost(MIXED, provider="acme", model="m1", at=AT_NEW, service_tier="batch")
    assert c.components.input == D("0.015")
    assert c.components.cache_read == D("0.0075")
    assert c.components.cache_write == D("0.0075")
    assert c.components.cache_write_long == D("0.006")
    assert c.components.output == D("0.015")
    assert c.components.reasoning == D("0.01")
    assert c.total == D("0.061")
    assert c.service_tier == "batch"


def test_long_context_tier_prices_the_whole_request(table: PriceTable) -> None:
    usage = Usage(input_tokens=150_000, cache_read_tokens=60_000, output_tokens=1_000)
    c = table.cost(usage, provider="acme", model="m1", at=AT_NEW)
    assert c.context_tier_above == 200_000
    assert c.components.input == D("0.9")  # 150_000 x $6/M
    assert c.components.cache_read == D("0.036")  # 60_000 x $0.6/M
    assert c.components.output == D("0.0225")  # 1_000 x $22.5/M
    # exactly at the threshold is not above it
    at_limit = Usage(input_tokens=200_000, output_tokens=1_000)
    c = table.cost(at_limit, provider="acme", model="m1", at=AT_NEW)
    assert c.context_tier_above is None
    assert c.components.input == D("0.6")
    # multiplier tiers scale the long-context prices too
    c = table.cost(usage, provider="acme", model="m1", at=AT_NEW, service_tier="batch")
    assert c.components.input == D("0.45")
    assert c.context_tier_above == 200_000


def test_explicit_service_tier_prices_and_their_long_context(table: PriceTable) -> None:
    short = table.cost(
        Usage(input_tokens=100_000, output_tokens=1_000),
        provider="acme",
        model="m1",
        at=AT_NEW,
        service_tier="flex",
    )
    assert short.components.input == D("0.14")
    assert short.components.output == D("0.007")
    long = table.cost(
        Usage(input_tokens=210_000, output_tokens=1_000),
        provider="acme",
        model="m1",
        at=AT_NEW,
        service_tier="flex",
    )
    assert long.components.input == D("0.588")
    assert long.components.output == D("0.011")


def test_unlisted_service_tier_fails_instead_of_using_standard(table: PriceTable) -> None:
    with pytest.raises(UnpriceableUsageError, match=r"service tier 'priority'.*standard, batch"):
        table.cost(MIXED, provider="acme", model="m1", at=AT_NEW, service_tier="priority")


def test_tokens_on_an_unpriced_component_fail(table: PriceTable) -> None:
    usage = Usage(input_tokens=10, cache_read_tokens=5, cache_write_tokens=7, output_tokens=1)
    with pytest.raises(UnpriceableUsageError, match=r"cache_read \(5 tokens\), cache_write \(7"):
        table.cost(usage, provider="acme", model="m2", at=AT_NEW)
    # zero tokens on an unpriced component are fine
    ok = Usage(input_tokens=10, output_tokens=1)
    assert table.cost(ok, provider="acme", model="m2", at=AT_NEW).total > 0


def test_inconsistent_reasoning_count_fails(table: PriceTable) -> None:
    with pytest.raises(UnpriceableUsageError, match="reasoning_tokens"):
        table.cost(
            Usage(output_tokens=5, reasoning_tokens=6), provider="acme", model="m1", at=AT_NEW
        )


def test_money_is_exact_decimal(table: PriceTable) -> None:
    one = table.cost(Usage(input_tokens=1), provider="acme", model="m2", at=AT_NEW)
    assert isinstance(one.total, Decimal)
    assert one.total == D("0.0000001")  # 1 token x $0.10/M
    total = one.components
    for _ in range(9):
        total = total + one.components
    assert total.total == D("0.000001")  # 0.1 x 10 is exact (float gives 0.9999999999999999)
    assert total.as_dict()["total"] == "0.000001"
    # large counts stay exact too
    big = table.cost(Usage(input_tokens=987_654_321), provider="acme", model="m2", at=AT_NEW)
    assert big.total == D("98.7654321")


def test_breakdown_round_trips_through_a_dict(table: PriceTable) -> None:
    c = table.cost(MIXED, provider="acme", model="m1-latest", at=AT_NEW, service_tier="batch")
    assert CostBreakdown.from_dict(c.as_dict()) == c


def test_per_unit_prices(table: PriceTable) -> None:
    entry = table.lookup("acme", "painter", AT_NEW).entry
    assert entry is not None
    assert entry.unit_cost("image", 3) == D("0.12")
    assert entry.unit_cost("second", D("8")) == D("0.1")
    with pytest.raises(UnpriceableUsageError, match="'video'"):
        entry.unit_cost("video", 1)
    with pytest.raises(UnpriceableUsageError, match="per-unit only"):
        table.cost(Usage(input_tokens=1), provider="acme", model="painter", at=AT_NEW)


# ---------------------------------------------------------------------- built-in table


def test_builtin_file_ships_inside_the_package() -> None:
    assert resources.files("kit.llm").joinpath("prices.yaml").is_file()


def test_builtin_entries_have_provenance(builtin: PriceTable) -> None:
    for mp in builtin:
        for entry in mp.prices:
            assert entry.source.startswith("https://"), (mp.model, entry.source)
            assert entry.checked >= entry.effective_from
            assert entry.currency == "USD"
            if not entry.verified:
                assert entry.note.strip()


def test_builtin_covers_the_plan_models(builtin: PriceTable) -> None:
    plan_models = [
        ("anthropic", "claude-haiku-5-5"),
        ("anthropic", "claude-sonnet-5-5"),
        ("gemini", "gemini-3.5-flash-lite"),
        ("openai", "gpt-6.2-sol"),
        ("ollama", "qwen3:8b"),
    ]
    require_prices(plan_models, table=builtin, at=date(2026, 11, 25))


def test_builtin_spot_checks(builtin: PriceTable) -> None:
    at = date(2026, 11, 25)
    # Haiku 5.5 over 100k prompt tokens (cache counts toward the prompt): higher tier
    long = Usage(input_tokens=90_000, cache_read_tokens=20_000, output_tokens=1_000)
    c = builtin.cost(long, provider="anthropic", model="claude-haiku-5-5", at=at)
    assert c.context_tier_above == 100_000
    assert c.components.input == D("0.045")  # 90_000 x $0.50/M
    assert c.components.cache_read == D("0.001")  # 20_000 x $0.05/M
    assert c.components.output == D("0.0025")  # 1_000 x $2.50/M
    # Sonnet 5.5: cache hits at $0.10/M, 1h writes at $4/M, batch half price
    u = Usage(cache_read_tokens=1_000_000, cache_write_long_tokens=1_000_000)
    c = builtin.cost(u, provider="anthropic", model="claude-sonnet-5-5", at=at)
    assert c.total == D("4.10")
    c = builtin.cost(
        u, provider="anthropic", model="claude-sonnet-5-5", at=at, service_tier="batch"
    )
    assert c.total == D("2.05")
    # Anthropic Priority Tier has no list price: not guessed
    with pytest.raises(UnpriceableUsageError):
        builtin.cost(u, provider="anthropic", model="claude-sonnet-5-5", service_tier="priority")
    # GPT-6.2 Sol fast/priority is 2x, long context over 272k
    u = Usage(input_tokens=300_000, output_tokens=10_000)
    c = builtin.cost(u, provider="openai", model="gpt-6.2-sol", at=at, service_tier="priority")
    assert c.components.input == D("2.4")
    assert c.components.output == D("0.3")
    # Gemini Flash-Lite: explicit flex price; no per-token cache-write price
    u = Usage(input_tokens=1_000_000, cache_read_tokens=1_000_000, output_tokens=1_000_000)
    c = builtin.cost(
        u, provider="gemini", model="gemini-3.5-flash-lite", at=at, service_tier="flex"
    )
    assert c.total == D("0.15") + D("0.02") + D("1.25")
    with pytest.raises(UnpriceableUsageError, match="cache_write"):
        builtin.cost(
            Usage(cache_write_tokens=10), provider="gemini", model="gemini-3.5-flash-lite", at=at
        )


# ---------------------------------------------------------------------- require_prices


def test_require_prices_names_every_missing_model(table: PriceTable) -> None:
    configured = [
        ("acme", "m1"),
        ("acme", "missing-one"),
        ("local", "llama"),
        ("nobody", "missing-two"),
        ("acme", "missing-one"),  # duplicates are reported once
    ]
    with pytest.raises(MissingPricesError) as info:
        require_prices(configured, table=table, at=AT_NEW)
    err = info.value
    assert [(m.provider, m.model) for m in err.missing] == [
        ("acme", "missing-one"),
        ("nobody", "missing-two"),
    ]
    assert "acme/missing-one" in str(err)
    assert "nobody/missing-two" in str(err)
    assert "2 configured model(s)" in str(err)
    assert PRICE_FILES_ENV in str(err)


def test_require_prices_accepts_adapters_and_checks_the_date(table: PriceTable) -> None:
    adapters = [ScriptedModel(provider="acme", model="m1-latest"), ScriptedModel()]
    with pytest.raises(MissingPricesError) as info:
        require_prices(adapters, table=table, at=AT_NEW)
    assert [str(m).split(" ")[0] for m in info.value.missing] == ["scripted/scripted-model"]
    with pytest.raises(MissingPricesError, match="effective on 2025-01-01"):
        require_prices([("acme", "m1")], table=table, at=date(2025, 1, 1))
    assert require_prices([("acme", "m1")], table=table, at=AT_NEW) is table


def test_require_prices_defaults_to_the_process_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(PRICE_FILES_ENV, str(write(tmp_path, TEST_TABLE)))
    default_price_table.cache_clear()
    require_prices([("acme", "m1"), ("anthropic", "claude-haiku-5-5")], at=date(2026, 11, 25))
    with pytest.raises(MissingPricesError):
        require_prices([("acme", "zzz")])


# ---------------------------------------------------------------------- loading / schema


def test_yaml_numbers_become_exact_decimals(table: PriceTable) -> None:
    entry = table.lookup("acme", "m1", AT_NEW).entry
    assert entry is not None
    assert entry.tokens is not None
    assert entry.tokens.cache_read == D("0.30")
    assert entry.tokens.cache_read is not None
    assert str(entry.tokens.cache_read) == "0.30"  # not 0.299999999999999988897769753748...


VALID_ENTRY = """\
effective_from: 2026-01-01
source: https://example.com/p
checked: 2026-01-01
tokens: {input: 1, output: 2}
"""


def one_model(entry_yaml: str = VALID_ENTRY, extra: str = "") -> str:
    body = textwrap.indent(entry_yaml, " " * 6).lstrip()
    return (
        "schema_version: 1\n"
        "models:\n"
        "  - provider: acme\n"
        "    model: m\n"
        f"{extra}"
        "    prices:\n"
        f"    - {body}"
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("- just\n- a list\n", "mapping at the top level"),
        ("models: [unclosed\n", "not valid YAML"),
        ("schema_version: 2\n", "schema_version"),
        (one_model(VALID_ENTRY.replace("input:", "inptu:")), "inptu"),
        (one_model(VALID_ENTRY.replace("input: 1", "input: -1")), "non-negative"),
        (one_model(VALID_ENTRY.replace("input: 1", "input: .inf")), "finite decimal"),
        (one_model(VALID_ENTRY.replace("input: 1", "input: lots")), "input"),
        (one_model(VALID_ENTRY.replace("source: https://example.com/p\n", "")), "source"),
        (one_model(VALID_ENTRY.replace("https://example.com/p", "see the website")), "source"),
        (one_model(VALID_ENTRY.replace("checked: 2026-01-01\n", "")), "checked"),
        (one_model(VALID_ENTRY + "verified: false\n"), "needs a note"),
        (one_model(VALID_ENTRY + "currency: usd\n"), "currency"),
        (one_model(VALID_ENTRY + "tokens: {input: 3, output: 4}\n"), "duplicate key 'tokens'"),
        (one_model(VALID_ENTRY.replace("tokens: {input: 1, output: 2}\n", "")), "'tokens' or"),
        (one_model(VALID_ENTRY + "service_tiers: {standard: {multiplier: 1}}\n"), "standard"),
        (
            one_model(
                VALID_ENTRY
                + "service_tiers: {batch: {multiplier: 0.5, tokens: {input: 1, output: 1}}}\n"
            ),
            "exactly one of",
        ),
        (
            one_model(
                VALID_ENTRY
                + "long_context: [{above_input_tokens: 9, tokens: {input: 1, output: 1}},"
                + " {above_input_tokens: 5, tokens: {input: 1, output: 1}}]\n"
            ),
            "strictly increasing",
        ),
        (
            one_model(
                VALID_ENTRY
                + "long_context: [{above_input_tokens: 9, tokens: {input: 1, output: 1}}]\n"
                + "service_tiers: {flex: {tokens: {input: 1, output: 1}}}\n"
            ),
            "same long_context thresholds",
        ),
        (
            one_model(
                VALID_ENTRY
                + "long_context: [{above_input_tokens: '9', tokens: {input: 1, output: 1}}]\n"
            ),
            "above_input_tokens",
        ),
        (
            one_model(VALID_ENTRY.replace("effective_from: 2026-01-01", "effective_from: soon")),
            "effective_from",
        ),
        (one_model(extra="    aliases: [m]\n"), "alias"),
        (
            "schema_version: 1\n"
            "models:\n"
            "  - provider: acme\n"
            "    model: m\n"
            "    prices:\n"
            "      - {effective_from: 2026-01-01, source: 'https://x.io', checked: 2026-01-01,\n"
            "         tokens: {input: 1, output: 2}}\n"
            "      - {effective_from: 2026-01-01, source: 'https://x.io', checked: 2026-01-01,\n"
            "         tokens: {input: 3, output: 4}}\n",
            "duplicate effective_from",
        ),
    ],
)
def test_malformed_files_are_rejected(tmp_path: Path, text: str, message: str) -> None:
    path = write(tmp_path, text)
    with pytest.raises(PriceTableError, match=message) as info:
        load_price_file(path)
    assert str(path) in str(info.value)


def test_valid_minimal_file_loads(tmp_path: Path) -> None:
    pf = load_price_file(write(tmp_path, one_model()))
    assert pf.models[0].prices[0].tokens is not None


def test_floats_from_python_data_are_rejected() -> None:
    data: dict[str, Any] = {
        "schema_version": 1,
        "models": [
            {
                "provider": "acme",
                "model": "m",
                "prices": [
                    {
                        "effective_from": "2026-01-01",
                        "source": "https://example.com/p",
                        "checked": "2026-01-01",
                        "tokens": {"input": 0.1, "output": "2"},
                    }
                ],
            }
        ],
    }
    with pytest.raises(PriceTableError, match="exact decimals"):
        parse_price_data(data, origin="inline")
    data["models"][0]["prices"][0]["tokens"]["input"] = "0.1"
    tokens = parse_price_data(data).models[0].prices[0].tokens
    assert tokens is not None
    assert tokens.input == D("0.1")


@pytest.mark.parametrize(
    ("second", "message"),
    [
        (
            """
            schema_version: 1
            models:
              - provider: acme
                model: other
                aliases: [m1-latest]
                prices:
                  - {effective_from: 2026-01-01, source: "https://x.io", checked: 2026-01-01,
                     tokens: {input: 1, output: 1}}
            """,
            "claimed by both",
        ),
        (
            """
            schema_version: 1
            models:
              - provider: acme
                model: eur
                prices:
                  - {effective_from: 2026-01-01, source: "https://x.io", checked: 2026-01-01,
                     currency: EUR, tokens: {input: 1, output: 1}}
            """,
            "mixes currencies",
        ),
    ],
)
def test_merged_table_conflicts_are_rejected(tmp_path: Path, second: str, message: str) -> None:
    base = write(tmp_path, TEST_TABLE)
    extra = write(tmp_path, second, "extra.yaml")
    with pytest.raises(PriceTableError, match=message) as info:
        load_price_table(base, extra, include_builtin=False, use_env=False)
    assert "extra.yaml" in str(info.value)


def test_missing_price_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(PriceTableError, match="cannot read"):
        load_price_table(tmp_path / "nope.yaml", use_env=False)


# ---------------------------------------------------------------------- user overrides

OVERRIDE = """
schema_version: 1
models:
  - provider: anthropic
    model: claude-haiku-5-5
    aliases: [haiku]
    prices:
      - effective_from: 2027-01-01
        source: https://example.com/new-prices
        checked: 2026-12-20
        tokens: {input: 0.2, output: 1, cache_read: 0.02, cache_write: 0.25, cache_write_long: 0.4}
  - provider: openai
    model: gpt-6.2-sol
    prices:
      - effective_from: 2026-11-25
        source: https://example.com/corrected
        checked: 2026-11-26
        tokens: {input: 2.5, output: 10}
  - provider: openrouter
    model: some/model
    prices:
      - effective_from: 2026-01-01
        source: https://openrouter.ai/some/model
        checked: 2026-11-25
        tokens: {input: 0.5, output: 0.5}
"""


def check_override(t: PriceTable) -> None:
    usage = Usage(input_tokens=100_000)
    haiku = dict(provider="anthropic", model="claude-haiku-5-5")
    # old built-in entry still applies before the new date; the new one after it
    assert t.cost(usage, **haiku, at=date(2026, 12, 1)).total == D("0.01")
    assert t.cost(usage, **haiku, at=date(2027, 2, 1)).total == D("0.02")
    # alias added by the user file
    assert t.lookup("anthropic", "haiku", date(2027, 2, 1)).model == "claude-haiku-5-5"
    # same effective date replaces the built-in entry
    sol = t.lookup("openai", "gpt-6.2-sol", date(2026, 12, 1)).entry
    assert sol is not None
    assert sol.source == "https://example.com/corrected"
    # new model
    assert t.has_price("openrouter", "some/model", date(2026, 12, 1))
    # untouched built-in models are still there
    assert t.has_price("anthropic", "claude-sonnet-5-5", date(2026, 12, 1))


def test_user_file_extends_and_overrides_the_builtin(tmp_path: Path) -> None:
    check_override(load_price_table(write(tmp_path, OVERRIDE), use_env=False))


def test_env_var_adds_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import os

    other = write(tmp_path, one_model().replace("acme", "envco"), "env2.yaml")
    monkeypatch.setenv(
        PRICE_FILES_ENV, os.pathsep.join([str(write(tmp_path, OVERRIDE)), str(other)])
    )
    t = load_price_table()
    check_override(t)
    assert t.has_price("envco", "m", date(2026, 12, 1))
    assert not load_price_table(use_env=False).has_price("envco", "m", date(2026, 12, 1))
    monkeypatch.setenv(PRICE_FILES_ENV, str(tmp_path / "gone.yaml"))
    with pytest.raises(PriceTableError, match=r"gone\.yaml"):
        load_price_table()


def test_lookup_defaults_to_today_utc(table: PriceTable) -> None:
    today = datetime.now(UTC).date()
    quote = table.lookup("acme", "m1")
    assert quote.entry is not None
    assert quote.entry.effective_from <= today


# ---------------------------------------------------------------------- review 1 fixes


def test_money_does_not_depend_on_the_callers_decimal_context(table: PriceTable) -> None:
    usage = Usage(input_tokens=123_456, cache_read_tokens=7, output_tokens=3, reasoning_tokens=1)
    # 123_456 x $3/M + 7 x $0.30/M + 2 x $15/M + 1 x $20/M, written out exactly
    exact = D("0.3704201")
    with decimal.localcontext() as ctx:
        ctx.prec = 4  # an application that lowered its precision
        c = table.cost(usage, provider="acme", model="m1", at=AT_NEW)
        assert c.total == exact
        summed = c.components + c.components + c.components
        assert summed.total == D("1.1112603")
        assert summed.as_dict()["total"] == "1.1112603"
        assert money_sum([D("1.23456789"), D("0.000002")]) == D("1.23456989")
    assert MONEY_CONTEXT.prec >= 50


def test_total_of_components_is_exact() -> None:
    parts = ComponentCosts(input=D("1.23456789"), output=D("0.000002"))
    with decimal.localcontext() as ctx:
        ctx.prec = 4
        assert parts.total == D("1.234569890")


def test_duplicate_model_within_one_file_is_an_error(tmp_path: Path) -> None:
    text = """
    schema_version: 1
    models:
      - provider: p
        model: m
        prices:
          - {effective_from: 2026-01-01, source: 'https://x.io', checked: 2026-01-01,
             tokens: {input: 1, output: 1}}
      - provider: p
        model: m
        prices:
          - {effective_from: 2026-01-01, source: 'https://x.io', checked: 2026-01-01,
             tokens: {input: 9, output: 9}}
    """
    with pytest.raises(PriceTableError, match="p/m is listed twice"):
        load_price_file(write(tmp_path, text))


def test_duplicate_free_provider_within_one_file_is_an_error(tmp_path: Path) -> None:
    text = """
    schema_version: 1
    free_providers:
      - {provider: ollama, note: a}
      - {provider: ollama, note: b}
    """
    with pytest.raises(PriceTableError, match="declared twice"):
        load_price_file(write(tmp_path, text))


def test_the_same_model_in_two_files_still_merges(tmp_path: Path) -> None:
    one = write(tmp_path, one_model(), "one.yaml")
    two = write(
        tmp_path,
        one_model(VALID_ENTRY.replace("2026-01-01", "2026-03-01").replace("input: 1", "input: 5")),
        "two.yaml",
    )
    t = load_price_table(one, two, include_builtin=False, use_env=False)
    assert [p.effective_from for p in t.models[0].prices] == [date(2026, 1, 1), date(2026, 3, 1)]


TIER_BASE = """effective_from: 2026-01-01
source: https://example.com/p
checked: 2026-01-01
tokens: {input: 1, output: 2, cache_read: 0.1}
"""


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            "long_context: [{above_input_tokens: 9, tokens: {input: 2, output: 4}}]\n",
            r"long_context tier >9 must price the same components.*missing cache_read",
        ),
        (
            "service_tiers: {flex: {tokens: {input: 1, output: 1}}}\n",
            r"service tier 'flex' must price the same components.*missing cache_read",
        ),
        (
            "service_tiers: {flex: {tokens: {input: 1, output: 1, cache_read: 0.1,"
            " reasoning: 3}}}\n",
            r"service tier 'flex'.*extra reasoning",
        ),
        (
            "long_context: [{above_input_tokens: 9,"
            " tokens: {input: 2, output: 4, cache_read: 0.2}}]\n"
            "service_tiers: {flex: {tokens: {input: 1, output: 1, cache_read: 0.1},"
            " long_context: [{above_input_tokens: 9, tokens: {input: 2, output: 2}}]}}\n",
            r"service tier 'flex' long_context tier >9.*missing cache_read",
        ),
    ],
)
def test_tiers_must_price_the_same_components_as_the_base(
    tmp_path: Path, extra: str, message: str
) -> None:
    with pytest.raises(PriceTableError, match=message):
        load_price_file(write(tmp_path, one_model(TIER_BASE + extra)))


def test_consistent_tiers_are_accepted(tmp_path: Path) -> None:
    extra = (
        "long_context: [{above_input_tokens: 9, tokens: {input: 2, output: 4, cache_read: 0.2}}]\n"
        "service_tiers: {batch: {multiplier: 0.5}}\n"
    )
    assert load_price_file(write(tmp_path, one_model(TIER_BASE + extra))).models


def test_require_prices_rejects_unit_only_entries_for_chat_models(table: PriceTable) -> None:
    with pytest.raises(MissingPricesError, match="per-unit prices only") as info:
        require_prices([("acme", "painter"), ("acme", "m1")], table=table, at=AT_NEW)
    assert [m.model for m in info.value.missing] == ["painter"]
    # as a media model it is fine; a chat-only entry is not a media price
    require_prices([("acme", "painter")], table=table, at=AT_NEW, kind="media")
    with pytest.raises(MissingPricesError, match="no per-unit prices"):
        require_prices([("acme", "m1")], table=table, at=AT_NEW, kind="media")
    # free providers satisfy both
    require_prices([("local", "x")], table=table, kind="media")


def test_require_prices_checks_the_service_tiers_that_will_be_used(table: PriceTable) -> None:
    require_prices([("acme", "m1")], table=table, at=AT_NEW, service_tiers=("standard", "batch"))
    with pytest.raises(MissingPricesError, match=r"service tier\(s\) \['priority'\]") as info:
        require_prices(
            [("acme", "m1"), ("acme", "m2")],
            table=table,
            at=AT_NEW,
            service_tiers=("batch", "priority"),
        )
    assert [m.model for m in info.value.missing] == ["m1", "m2"]


def test_builtin_require_prices_with_service_tiers(builtin: PriceTable) -> None:
    at = date(2026, 11, 25)
    require_prices(
        [("anthropic", "claude-haiku-5-5")], table=builtin, at=at, service_tiers=["batch"]
    )
    with pytest.raises(MissingPricesError, match="priority"):
        require_prices(
            [("anthropic", "claude-haiku-5-5")], table=builtin, at=at, service_tiers=["priority"]
        )
    with pytest.raises(MissingPricesError, match="flex"):
        require_prices([("openai", "gpt-6.2-sol")], table=builtin, at=at, service_tiers=["flex"])


@pytest.mark.parametrize(
    ("value", "shown"),
    [("010", "'010'"), ("1:30", "'1:30'"), ("0x10", "'0x10'"), ("0b1", "'0b1'")],
)
def test_yaml_integer_oddities_are_rejected(tmp_path: Path, value: str, shown: str) -> None:
    text = one_model(VALID_ENTRY.replace("input: 1", f"input: {value}"))
    with pytest.raises(PriceTableError, match=f"ambiguous integer {shown}"):
        load_price_file(write(tmp_path, text))


def test_yaml_plain_integers_with_underscores_are_fine(tmp_path: Path) -> None:
    extra = "long_context: [{above_input_tokens: 100_000, tokens: {input: 2, output: 4}}]\n"
    pf = load_price_file(write(tmp_path, one_model(VALID_ENTRY + extra)))
    entry = pf.models[0].prices[0]
    assert entry.long_context[0].above_input_tokens == 100_000
    assert entry.tokens is not None
    assert entry.tokens.input == D(1)


def test_builtin_effective_dates_are_release_dates(builtin: PriceTable) -> None:
    expected = {
        ("anthropic", "claude-haiku-5-5"): date(2026, 10, 7),
        ("anthropic", "claude-sonnet-5-5"): date(2026, 9, 28),
        ("gemini", "gemini-3.5-flash-lite"): date(2026, 7, 21),
        ("gemini", "gemini-3.1-flash-lite"): date(2026, 5, 7),
        ("openai", "gpt-6.2-sol"): date(2026, 11, 17),
        ("openai", "gpt-6-sol"): date(2026, 9, 22),
        ("openai", "gpt-6-luna"): date(2026, 9, 22),
    }
    for (provider, model), released in expected.items():
        assert builtin.has_price(provider, model, released)
        assert not builtin.has_price(provider, model, released - timedelta(days=1))


def test_builtin_long_context_boundaries(builtin: PriceTable) -> None:
    at = date(2026, 11, 25)

    def haiku(u: Usage) -> CostBreakdown:
        return builtin.cost(u, provider="anthropic", model="claude-haiku-5-5", at=at)

    def sol(u: Usage) -> CostBreakdown:
        return builtin.cost(u, provider="openai", model="gpt-6.2-sol", at=at)

    # exactly 100,000 prompt tokens (input + read + both writes) stays on the short tier
    exact = Usage(
        input_tokens=90_000,
        cache_read_tokens=5_000,
        cache_write_tokens=3_000,
        cache_write_long_tokens=2_000,
        output_tokens=1_000,
    )
    c = haiku(exact)
    assert c.context_tier_above is None
    assert c.total == D("0.010325")
    over = exact.model_copy(update={"input_tokens": 90_001})
    c = haiku(over)
    assert c.context_tier_above == 100_000
    assert c.total == D("0.0516255")
    exact = Usage(input_tokens=200_000, cache_read_tokens=72_000, output_tokens=1_000)
    assert sol(exact).total == D("0.4172")
    over = exact.model_copy(update={"input_tokens": 200_001})
    assert sol(over).total == D("0.829404")


def test_env_isolation_fixture_cleared_the_variable() -> None:
    assert PRICE_FILES_ENV not in os.environ


def test_multiplier_and_unit_cost_ignore_the_callers_decimal_context(table: PriceTable) -> None:
    entry = table.lookup("acme", "painter", AT_NEW).entry
    assert entry is not None
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        # batch x0.5 of $3/M, $0.30/M, $15/M on 123,457 / 7,654 / 3,333 tokens
        u = Usage(input_tokens=123_457, cache_read_tokens=7_654, output_tokens=3_333)
        c = table.cost(u, provider="acme", model="m1", at=AT_NEW, service_tier="batch")
        assert c.components.input == D("0.1851855")
        assert c.components.cache_read == D("0.0011481")
        assert c.components.output == D("0.0249975")
        assert entry.unit_cost("second", 12_345) == D("154.3125")
        assert entry.unit_cost("image", D("1234.5")) == D("49.380")


def test_builtin_gpt_6_sol_and_luna(builtin: PriceTable) -> None:
    at = date(2026, 11, 25)
    require_prices(
        [("openai", "gpt-6-sol"), ("openai", "gpt-6-luna")],
        table=builtin,
        at=at,
        service_tiers=("standard", "batch", "flex", "priority"),
    )

    def sol(u: Usage, tier: str = "standard") -> CostBreakdown:
        return builtin.cost(u, provider="openai", model="gpt-6-sol", at=at, service_tier=tier)

    def luna(u: Usage, tier: str = "standard") -> CostBreakdown:
        return builtin.cost(u, provider="openai", model="gpt-6-luna", at=at, service_tier=tier)

    exact = Usage(input_tokens=200_000, cache_read_tokens=72_000, output_tokens=1_000)
    over = exact.model_copy(update={"input_tokens": 200_001})
    # Sol: 200k x $2 + 72k x $0.20 + 1k x $10 = 0.4 + 0.0144 + 0.01
    assert sol(exact).context_tier_above is None
    assert sol(exact).total == D("0.4244")
    # over 272K: 200,001 x $4 + 72k x $0.40 + 1k x $15
    assert sol(over).context_tier_above == 272_000
    assert sol(over).total == D("0.843804")
    # Luna: 200k x $0.10 + 72k x $0.01 + 1k x $0.50
    assert luna(exact).total == D("0.02122")
    # over 272K: 200,001 x $0.20 + 72k x $0.02 + 1k x $0.75
    assert luna(over).total == D("0.0421902")
    assert luna(over, "flex").total == D("0.0210951")  # flex = 50%
    # Fast mode (priority) 2x, with the 12-hour cache write: 1k x $4 + 10k x $10
    fast = Usage(input_tokens=1_000, cache_write_long_tokens=10_000)
    assert sol(fast, "priority").total == D("0.104")
    # Luna batch 30-minute cache write: 100k x $0.0625
    assert luna(Usage(cache_write_tokens=100_000), "batch").total == D("0.00625")


def test_multiplier_is_exact_where_a_low_precision_context_would_round(tmp_path: Path) -> None:
    text = """
    schema_version: 1
    models:
      - provider: p
        model: m
        prices:
          - effective_from: 2026-01-01
            source: https://example.com/p
            checked: 2026-01-01
            tokens: {input: 1.234567, output: 9.87654321}
            service_tiers:
              batch: {multiplier: 0.5}
              priority: {multiplier: 0.333}
    """
    t = load_price_table(write(tmp_path, text), include_builtin=False, use_env=False)
    u = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    with decimal.localcontext() as ctx:
        ctx.prec = 3  # would give 0.617 / 4.94 / 0.411 / 3.29
        batch = t.cost(u, provider="p", model="m", at=AT_NEW, service_tier="batch")
        assert batch.components.input == D("0.6172835")
        assert batch.components.output == D("4.938271605")
        prio = t.cost(u, provider="p", model="m", at=AT_NEW, service_tier="priority")
        assert prio.components.input == D("0.411110811")
        assert prio.components.output == D("3.28888888893")
        assert prio.total == D("3.69999969993")
