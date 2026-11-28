"""Media charges in the cost ledger, media prices, and reading version-1 ledger files."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from kit.llm.ledger import JsonlSink, Ledger, LedgerEntry, MediaInfo
from kit.llm.pricing import (
    ComponentCosts,
    PriceNotFoundError,
    PriceTable,
    UnpriceableUsageError,
    media_cost,
    parse_price_data,
    require_prices,
)
from kit.testing import ScriptedModel, reply
from tests.unit.test_ledger import ask, table, usage  # noqa: F401 (fixture)

KEY = "k" * 64


def charge(ledger: Ledger, cost: str, *, hit: bool = False, run: str = "r1") -> LedgerEntry:
    return ledger.record_media(
        provider="fake",
        model="fake-image",
        model_version="v1",
        kind="image",
        job_key=KEY,
        cost=Decimal(cost),
        cache_hit=hit,
        artifact="a" * 64,
        labels={"run_id": run, "stage": "keyframes"},
        latency_ms=12.5,
    )


async def test_media_and_llm_charges_share_run_totals(table: PriceTable) -> None:  # noqa: F811
    ledger = Ledger(table=table)
    model = ScriptedModel([reply("x", usage=usage(1000, 0))])
    ledger.attach(model)
    await model.complete(ask(run_id="r1", stage="script"))
    llm = ledger.totals(run_id="r1").cost_total
    charge(ledger, "0.004")
    charge(ledger, "0", hit=True)
    t = ledger.totals(run_id="r1")
    assert t.cost_total == llm + Decimal("0.004")
    assert (t.calls, t.media_calls, t.cache_hits) == (2, 1, 1)
    assert t.cost.media == Decimal("0.004")
    assert ledger.totals(run_id="r1", stage="keyframes").cost_total == Decimal("0.004")
    data = ledger.summary("r1")
    purposes = {(r["stage"], r["purpose"]) for r in data["runs"][0]["rows"]}
    assert purposes == {("script", "primary"), ("keyframes", "media"), ("keyframes", "cache_hit")}
    text = ledger.render_summary("r1")
    assert "2 call(s), 1 cache hit(s)" in text
    assert "hits" in text


def test_media_entry_fields_and_json_round_trip() -> None:
    ledger = Ledger(table=PriceTable())
    entry = charge(ledger, "0.0125")
    assert (entry.purpose, entry.provider_model, entry.tokens.total) == ("media", "v1", 0)
    assert entry.media == MediaInfo(kind="image", job_key=KEY, artifact="a" * 64)
    assert not entry.cache_hit
    assert entry.cost is not None
    assert entry.cost.components == ComponentCosts(media=Decimal("0.0125"))
    again = LedgerEntry.from_json(json.loads(json.dumps(entry.to_json())))
    assert again == entry
    assert hash(again) == hash(entry)
    assert entry.to_json()["v"] == 2


def test_record_media_rejects_bad_costs() -> None:
    ledger = Ledger(table=PriceTable())
    with pytest.raises(TypeError):
        ledger.record_media(
            provider="p",
            model="m",
            kind="image",
            job_key=KEY,
            cost=0.5,  # type: ignore[arg-type]
        )
    for bad in (Decimal(-1), Decimal("nan"), Decimal("inf")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            ledger.record_media(provider="p", model="m", kind="image", job_key=KEY, cost=bad)
    with pytest.raises(ValueError, match="cache hit"):
        charge(ledger, "0.01", hit=True)
    assert ledger.entries == ()


def test_media_entries_persist_and_restore(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    with Ledger(table=PriceTable(), sinks=[JsonlSink(path)]) as ledger:
        charge(ledger, "0.004")
        charge(ledger, "0", hit=True)
    with Ledger.restore(JsonlSink(path), table=PriceTable()) as restored:
        t = restored.totals(run_id="r1")
        assert (t.calls, t.cache_hits, t.cost_total) == (1, 1, Decimal("0.004"))
        assert restored.entries[1].cache_hit


V1_LINE = {
    "v": 1,
    "seq": 0,
    "at": "2026-11-20T10:00:00+00:00",
    "provider": "scripted",
    "model": "scripted-model",
    "provider_model": "scripted-model",
    "service_tier": "standard",
    "purpose": "primary",
    "streamed": False,
    "partial": False,
    "request_id": None,
    "latency_ms": 3.0,
    "tokens": {
        "input": 100,
        "cache_read": 0,
        "cache_write": 0,
        "cache_write_long": 0,
        "output": 10,
        "reasoning": 0,
    },
    "cost": {
        "components": {
            "input": "0.1",
            "cache_read": "0",
            "cache_write": "0",
            "cache_write_long": "0",
            "output": "0.02",
            "reasoning": "0",
            "total": "0.12",
        },
        "currency": "USD",
        "provider": "scripted",
        "model": "scripted-model",
        "service_tier": "standard",
        "effective_from": "2020-01-01",
        "context_tier_above": None,
        "free": False,
    },
    "cost_error": None,
    "labels": {"run_id": "old"},
}


def test_version_1_ledger_files_stay_readable(tmp_path: Path) -> None:
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps(V1_LINE) + "\n")
    with Ledger.restore(JsonlSink(path), table=PriceTable()) as ledger:
        (entry,) = ledger.entries
        assert entry.media is None
        assert entry.cost is not None
        assert entry.cost.components.media == 0
        assert ledger.totals(run_id="old").cost_total == Decimal("0.12")
        charge(ledger, "0.004", run="old")  # continues the old file in version 2
        assert ledger.totals(run_id="old").cost_total == Decimal("0.124")
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert [x["v"] for x in lines] == [1, 2]


MEDIA_PRICES = {
    "schema_version": 1,
    "free_providers": [{"provider": "local-free", "note": "our GPU"}],
    "models": [
        {
            "provider": "hosted",
            "model": "flash-image",
            "prices": [
                {
                    "effective_from": "2026-01-01",
                    "source": "https://example.com/a",
                    "checked": "2026-11-27",
                    "units": {"image": "0.005"},
                },
                {
                    "effective_from": "2026-06-01",
                    "source": "https://example.com/b",
                    "checked": "2026-11-27",
                    "units": {"image": "0.004", "megapixel": "0.003"},
                },
            ],
        },
        {
            "provider": "local",
            "model": "klein-4b",
            "prices": [
                {
                    "effective_from": "2026-01-01",
                    "source": "https://example.com/model-card",
                    "checked": "2026-11-27",
                    "note": "runs on our own GPU",
                    "units": {"image": 0},
                }
            ],
        },
    ],
}


def media_table() -> PriceTable:
    return PriceTable.from_files([parse_price_data(MEDIA_PRICES)])


def test_media_cost_uses_the_dated_unit_price() -> None:
    t = media_table()
    kw = {"provider": "hosted", "model": "flash-image", "unit": "image"}
    assert media_cost(t, **kw, quantity=2, at=date(2026, 3, 1)) == Decimal("0.010")
    assert media_cost(t, **kw, quantity=2, at=date(2026, 7, 1)) == Decimal("0.008")
    assert media_cost(
        t, provider="hosted", model="flash-image", unit="megapixel", quantity=Decimal("1.5")
    ) == Decimal("0.0045")


def test_local_models_cost_zero_only_when_declared() -> None:
    t = media_table()
    assert media_cost(t, provider="local", model="klein-4b", unit="image", quantity=4) == 0
    assert media_cost(t, provider="local-free", model="anything", unit="image", quantity=1) == 0
    with pytest.raises(PriceNotFoundError):
        media_cost(t, provider="local", model="other-model", unit="image", quantity=1)


def test_unpriced_media_is_an_error() -> None:
    t = media_table()
    with pytest.raises(PriceNotFoundError):
        media_cost(
            t, provider="hosted", model="flash-image", unit="image", quantity=1, at=date(2025, 1, 1)
        )
    with pytest.raises(UnpriceableUsageError, match="second"):
        media_cost(t, provider="hosted", model="flash-image", unit="second", quantity=5)
    with pytest.raises(PriceNotFoundError):
        media_cost(t, provider="nobody", model="x", unit="image", quantity=1)
    require_prices([("hosted", "flash-image"), ("local", "klein-4b")], table=t, kind="media")
    with pytest.raises(Exception, match="no price"):
        require_prices([("hosted", "missing")], table=t, kind="media")
