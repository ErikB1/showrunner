"""Cost ledger: adapter hook end to end, aggregation, sinks, concurrency, unknown prices."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from collections.abc import Iterator
from contextlib import aclosing
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from kit.llm.adapters.base import UsageRecord
from kit.llm.ledger import (
    JsonlSink,
    Ledger,
    LedgerEntry,
    LedgerError,
    LedgerSink,
    MemorySink,
    ReloadableSink,
    TokenCounts,
    Totals,
    UnpricedCallsError,
)
from kit.llm.pricing import (
    PRICE_FILES_ENV,
    PriceTable,
    PricingError,
    default_price_table,
    load_price_table,
    parse_price_data,
)
from kit.llm.streaming import MessageEnd
from kit.llm.types import Message, OutputSchema, Request, Usage
from kit.testing import ScriptedModel, json_reply, reply

D = Decimal

TABLE_DATA: dict[str, Any] = {
    "schema_version": 1,
    "free_providers": [{"provider": "local", "note": "test local runtime"}],
    "models": [
        {
            "provider": "scripted",
            "model": "scripted-model",
            "prices": [
                {
                    "effective_from": "2020-01-01",
                    "source": "https://example.com/scripted",
                    "checked": "2026-11-25",
                    "tokens": {
                        "input": "1",
                        "output": "2",
                        "cache_read": "0.1",
                        "cache_write": "1.25",
                        "cache_write_long": "2",
                    },
                    "service_tiers": {"batch": {"multiplier": "0.5"}},
                }
            ],
        },
        {
            "provider": "other",
            "model": "big",
            "prices": [
                {
                    "effective_from": "2020-01-01",
                    "source": "https://example.com/other",
                    "checked": "2026-11-25",
                    "tokens": {"input": "10", "output": "30"},
                }
            ],
        },
    ],
}


@pytest.fixture(autouse=True)
def _isolated_price_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The developer's own SHOWRUNNER_PRICE_FILES must not leak into these tests."""
    monkeypatch.delenv(PRICE_FILES_ENV, raising=False)
    default_price_table.cache_clear()
    yield
    default_price_table.cache_clear()


@pytest.fixture
def table() -> PriceTable:
    return PriceTable.from_files([parse_price_data(TABLE_DATA)])


def ask(text: str = "hi", **metadata: str) -> Request:
    return Request(messages=[Message.user(text)], metadata=metadata)


def usage(i: int = 0, o: int = 0, **kw: int) -> Usage:
    return Usage(input_tokens=i, output_tokens=o, **kw)


def make_record(
    *,
    provider: str = "scripted",
    model: str = "scripted-model",
    u: Usage | None = None,
    metadata: dict[str, str] | None = None,
    purpose: Any = "primary",
    partial: bool = False,
    service_tier: Any = "standard",
    at: datetime | None = None,
) -> UsageRecord:
    extra = {"at": at} if at is not None else {}
    return UsageRecord(
        provider=provider,
        model=model,
        provider_model=model,
        usage=u or usage(1000, 100),
        request_id=None,
        latency_ms=1.5,
        metadata=metadata or {},
        purpose=purpose,
        streamed=False,
        partial=partial,
        service_tier=service_tier,
        **extra,
    )


# ---------------------------------------------------------------------- end to end


async def test_complete_call_becomes_one_priced_entry(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    u = Usage(
        input_tokens=1_000,
        cache_read_tokens=10_000,
        cache_write_tokens=2_000,
        cache_write_long_tokens=500,
        output_tokens=400,
        reasoning_tokens=100,
    )
    model = ScriptedModel(
        [reply("ok", usage=u, model="scripted-model-2026-11-01", request_id="req-1")]
    )
    ledger.attach(model)
    await model.complete(ask(run_id="r1", stage="plot", agent="writer", shot="7"))

    (entry,) = ledger.entries
    assert entry.seq == 0
    assert (entry.provider, entry.model) == ("scripted", "scripted-model")
    assert entry.provider_model == "scripted-model-2026-11-01"
    assert (entry.purpose, entry.streamed, entry.partial) == ("primary", False, False)
    assert entry.service_tier == "standard"
    assert entry.request_id == "req-1"
    assert entry.latency_ms is not None
    assert entry.latency_ms >= 0
    assert entry.at.tzinfo is not None
    assert (entry.run_id, entry.stage, entry.agent) == ("r1", "plot", "writer")
    assert entry.labels["shot"] == "7"
    assert entry.tokens == TokenCounts(1_000, 10_000, 2_000, 500, 400, 100)
    assert entry.cost is not None
    assert entry.cost_known
    parts = entry.cost.components
    assert parts.input == D("0.001")  # 1_000 x $1/M
    assert parts.cache_read == D("0.001")  # 10_000 x $0.1/M
    assert parts.cache_write == D("0.0025")  # 2_000 x $1.25/M
    assert parts.cache_write_long == D("0.001")  # 500 x $2/M
    assert parts.output == D("0.0006")  # 300 x $2/M
    assert parts.reasoning == D("0.0002")  # 100 x $2/M (billed as output)
    assert entry.cost_total == D("0.0063")
    assert ledger.cost() == D("0.0063")


async def test_entries_are_immutable(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    entry = ledger.record(make_record(metadata={"run_id": "r"}))
    with pytest.raises(AttributeError):
        entry.seq = 5  # type: ignore[misc]
    with pytest.raises(TypeError):
        entry.labels["run_id"] = "other"  # type: ignore[index]


async def test_structured_output_repair_records_two_calls(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    model = ScriptedModel(
        [
            reply("not json at all", usage=usage(100, 10)),
            json_reply({"title": "Noir"}, usage=usage(300, 20)),
        ]
    )
    ledger.attach(model)
    schema = OutputSchema.from_json_schema(
        {"type": "object", "properties": {"title": {"type": "string"}}}
    )
    request = Request(
        messages=[Message.user("title?")], output_schema=schema, metadata={"run_id": "r1"}
    )
    response = await model.complete(request)

    assert response.repair_attempts == 1
    assert [e.purpose for e in ledger.entries] == ["primary", "repair"]
    assert [e.tokens.input for e in ledger.entries] == [100, 300]
    totals = ledger.totals(run_id="r1")
    assert totals.calls == 2
    assert totals.repair_calls == 1
    assert totals.tokens.as_usage() == response.usage  # the response sums both calls
    assert totals.cost_total == D("0.0004") + D("0.00006")


async def test_streamed_call_is_recorded_once(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    model = ScriptedModel([reply("a fairly long streamed answer", usage=usage(50, 20))])
    ledger.attach(model)
    events = [ev async for ev in model.stream(ask(run_id="r1", stage="script"))]
    assert isinstance(events[-1], MessageEnd)
    (entry,) = ledger.entries
    assert entry.streamed
    assert not entry.partial
    assert entry.tokens == TokenCounts(input=50, output=20)
    assert entry.cost_total == D("0.00009")


async def test_abandoned_stream_is_recorded_as_partial(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    model = ScriptedModel([reply("x" * 200, usage=usage(500, 300))], chunk_size=4)
    ledger.attach(model)
    async with aclosing(model.stream(ask(run_id="r1"))) as stream:
        seen = 0
        async for _ in stream:
            seen += 1
            if seen == 3:  # start, input usage, first block: then the consumer gives up
                break
    (entry,) = ledger.entries
    assert entry.partial
    assert entry.streamed
    assert entry.tokens.input == 500  # input usage arrives first; output not yet reported
    assert entry.tokens.output == 0
    t = ledger.totals(run_id="r1")
    assert t.partial_calls == 1
    assert t.cost_total == D("0.0005")
    assert "interrupted" in ledger.render_summary()


async def test_broken_stream_is_recorded_as_partial(table: PriceTable) -> None:
    from kit.llm.errors import ServerError

    ledger = Ledger(table=table)
    boom = ServerError("connection reset mid-stream")
    model = ScriptedModel(
        [reply("y" * 100, usage=usage(80, 40), interrupt_after=4, interrupt_with=boom)]
    )
    ledger.attach(model)
    with pytest.raises(ServerError):
        async for _ in model.stream(ask()):
            pass
    (entry,) = ledger.entries
    assert entry.partial
    assert entry.tokens.input == 80


async def test_service_tier_reaches_the_price(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    model = ScriptedModel([reply("x", usage=usage(1_000_000, 0), service_tier="batch")])
    ledger.attach(model)
    await model.complete(ask())
    (entry,) = ledger.entries
    assert entry.service_tier == "batch"
    assert entry.cost_total == D("0.5")


async def test_free_local_model_is_zero_and_known(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    model = ScriptedModel([reply("x", usage=usage(10_000, 500))], provider="local", model="qwen")
    ledger.attach(model)
    await model.complete(ask(run_id="r"))
    t = ledger.totals(run_id="r")
    assert t.cost_complete
    assert t.cost_total == 0
    assert t.tokens.total == 10_500


async def test_default_table_is_the_builtin_one() -> None:
    ledger = Ledger()
    model = ScriptedModel(
        [reply("x", usage=usage(100_000, 10_000))], provider="anthropic", model="claude-haiku-5-5"
    )
    ledger.attach(model)
    await model.complete(ask())
    assert ledger.cost() == D("0.015")  # 100k x $0.10/M + 10k x $0.50/M


# ---------------------------------------------------------------------- exactly once


async def test_attaching_twice_counts_once_and_detach_stops_recording(
    table: PriceTable,
) -> None:
    ledger = Ledger(table=table)
    model = ScriptedModel([reply("a"), reply("b"), reply("c")])
    detach_one = ledger.attach(model)
    detach_two = ledger.attach(model)  # harmless: the adapter keeps one hook of this ledger
    assert len(model._usage_hooks) == 1
    await model.complete(ask())
    assert len(ledger) == 1
    detach_one()
    await model.complete(ask())  # still attached through the second attach
    assert len(ledger) == 2
    detach_two()
    detach_two()  # idempotent
    await model.complete(ask())
    assert len(ledger) == 2
    assert model._usage_hooks == []
    ledger.attach(model)  # may re-attach after detaching


# ---------------------------------------------------------------------- aggregation


@pytest.fixture
async def busy(table: PriceTable) -> Ledger:
    ledger = Ledger(table=table)
    a = ScriptedModel(
        [
            reply("1", usage=usage(1000, 100)),
            reply("2", usage=usage(2000, 200)),
            reply("3", usage=usage(4000, 400)),
        ]
    )
    b = ScriptedModel(
        [reply("4", usage=usage(100, 10)), reply("5", usage=usage(200, 20))],
        provider="other",
        model="big",
    )
    ledger.attach(a)
    ledger.attach(b)
    await a.complete(ask(run_id="r1", stage="plot"))
    await b.complete(ask(run_id="r1", stage="script"))
    await a.complete(ask(run_id="r1", stage="script"))
    await a.complete(ask(run_id="r2", stage="script"))
    await b.complete(ask())  # no labels
    return ledger


def test_running_totals(busy: Ledger) -> None:
    all_ = busy.totals()
    assert all_.calls == 5
    assert all_.tokens.input == 7300
    assert all_.tokens.output == 730
    # scripted: 7000 in x $1/M + 700 out x $2/M; other: 300 in x $10/M + 30 out x $30/M
    assert all_.cost_total == D("0.007") + D("0.0014") + D("0.003") + D("0.0009")
    r1 = busy.totals(run_id="r1")
    assert r1.calls == 3
    assert r1.tokens.input == 3100
    assert r1.cost_total == busy.cost(run_id="r1") == D("0.0036") + D("0.0013")
    assert busy.totals(stage="script").calls == 3
    r1_script = busy.totals(run_id="r1", stage="script")
    assert r1_script.calls == 2
    assert r1_script.tokens.input == 2100
    empty = busy.totals(run_id="nope")
    assert empty.calls == 0
    assert empty.cost_total == 0
    assert empty.cost_complete


def test_group_by(busy: Ledger) -> None:
    by_run = busy.group_by("run")
    assert list(by_run) == [("r1",), ("r2",), (None,)]
    assert by_run[("r1",)] == busy.totals(run_id="r1")
    assert sum(t.calls for t in by_run.values()) == 5

    by_stage = busy.group_by("stage")
    assert {k: v.calls for k, v in by_stage.items()} == {("plot",): 1, ("script",): 3, (None,): 1}

    by_model = busy.group_by("provider", "model")
    assert {k: v.calls for k, v in by_model.items()} == {
        ("scripted", "scripted-model"): 3,
        ("other", "big"): 2,
    }
    assert by_model[("other", "big")].cost_total == D("0.003") + D("0.0009")

    assert {k: v.calls for k, v in busy.group_by("purpose").items()} == {("primary",): 5}
    in_r1 = busy.group_by("stage", "provider", run_id="r1")
    assert {k: v.calls for k, v in in_r1.items()} == {
        ("plot", "scripted"): 1,
        ("script", "other"): 1,
        ("script", "scripted"): 1,
    }
    with pytest.raises(ValueError, match="at least one key"):
        busy.group_by()


def test_runs_in_first_seen_order(busy: Ledger) -> None:
    assert busy.runs() == ["r1", "r2", None]


# ---------------------------------------------------------------------- summary


def test_render_summary_per_run(busy: Ledger) -> None:
    text = busy.render_summary("r1")
    assert "Run r1" in text
    assert "Run r2" not in text
    assert "3 call(s)" in text
    for word in ("plot", "script", "scripted-model", "big", "TOTAL", "USD"):
        assert word in text
    assert "$0.004900" in text  # r1 total, 6 decimals for display
    assert "3,100" in text  # r1 input tokens with separators
    assert "WARNING" not in text


def test_render_summary_all_runs(busy: Ledger) -> None:
    text = busy.render_summary()
    assert "Run r1" in text
    assert "Run r2" in text
    assert "(no run id)" in text
    assert "All runs: 5 call(s)" in text


def test_summary_dict_is_exact(busy: Ledger) -> None:
    data = busy.summary("r1")
    assert data["currency"] == "USD"
    (run,) = data["runs"]
    assert run["run_id"] == "r1"
    assert run["totals"]["cost"]["total"] == "0.0049"
    assert run["totals"]["cost_complete"] is True
    assert {(r["stage"], r["model"]) for r in run["rows"]} == {
        ("plot", "scripted-model"),
        ("script", "big"),
        ("script", "scripted-model"),
    }
    json.dumps(data)  # machine-readable: JSON-serialisable as is


def test_empty_summary() -> None:
    ledger = Ledger(table=PriceTable())
    assert "no billed calls" in ledger.render_summary()
    assert ledger.summary()["runs"] == []


# ---------------------------------------------------------------------- unknown prices


async def test_unknown_price_is_recorded_and_flagged_not_zeroed(
    table: PriceTable, caplog: pytest.LogCaptureFixture
) -> None:
    ledger = Ledger(table=table)
    priced = ScriptedModel([reply("a", usage=usage(1000, 0))])
    unpriced = ScriptedModel([reply("b", usage=usage(5000, 50))], model="mystery-model")
    ledger.attach(priced)
    ledger.attach(unpriced)
    with caplog.at_level(logging.ERROR, logger="kit.llm.ledger"):
        await priced.complete(ask(run_id="r1"))
        await unpriced.complete(ask(run_id="r1"))  # does not crash the generation

    entry = ledger.entries[1]
    assert entry.cost is None
    assert not entry.cost_known
    assert entry.cost_total is None
    assert entry.cost_error is not None
    assert "scripted/mystery-model" in entry.cost_error
    assert entry.tokens.input == 5000  # tokens are kept
    assert "UNKNOWN COST" in caplog.text

    t = ledger.totals(run_id="r1")
    assert t.unknown_cost_calls == 1
    assert not t.cost_complete
    assert t.unpriced_models == ("scripted/mystery-model",)
    assert t.cost_total == D("0.001")  # known part only
    assert t.tokens.input == 6000

    text = ledger.render_summary()
    assert "UNKNOWN" in text
    assert "INCOMPLETE" in text
    assert "scripted/mystery-model" in text
    data = ledger.summary()
    assert data["totals"]["cost_complete"] is False
    assert any("UNKNOWN" in w for w in data["warnings"])


async def test_unpriced_service_tier_is_unknown_cost(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    model = ScriptedModel([reply("x", usage=usage(10, 10), service_tier="priority")])
    ledger.attach(model)
    await model.complete(ask())
    (entry,) = ledger.entries
    assert entry.cost is None
    assert "priority" in (entry.cost_error or "")


async def test_strict_mode_fails_loudly_without_starving_later_hooks(table: PriceTable) -> None:
    ledger = Ledger(table=table, on_unknown_price="raise")
    model = ScriptedModel([reply("b", usage=usage(10, 1))], model="mystery-model")
    seen: list[UsageRecord] = []
    ledger.attach(model)
    model.add_usage_hook(seen.append)  # e.g. a budget enforcer registered after the ledger
    response = await model.complete(ask())  # the paid call is not broken
    assert response.text == "b"
    assert len(seen) == 1  # the hook after the ledger still saw the record
    assert len(ledger) == 1
    assert ledger.totals().unknown_cost_calls == 1
    with pytest.raises(UnpricedCallsError, match="mystery-model") as info:
        ledger.check_priced()
    assert isinstance(info.value.entries[0].cost_error, str)
    assert isinstance(info.value, PricingError)
    with pytest.raises(UnpricedCallsError):
        ledger.close()  # a test that closes its ledger fails


def test_flag_mode_close_does_not_raise(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    ledger.record(make_record(model="mystery-model"))
    ledger.close()
    with pytest.raises(UnpricedCallsError):
        ledger.check_priced()


# ---------------------------------------------------------------------- sinks


def test_sink_protocols() -> None:
    assert isinstance(MemorySink(), ReloadableSink)
    assert isinstance(JsonlSink("x.jsonl"), ReloadableSink)
    assert isinstance(MemorySink(), LedgerSink)


async def test_jsonl_round_trip_and_restore(table: PriceTable, tmp_path: Path) -> None:
    path = tmp_path / "ledger" / "costs.jsonl"
    ledger = Ledger(table=table, sinks=[JsonlSink(path)])
    model = ScriptedModel(
        [
            reply("a", usage=usage(1000, 10, cache_read_tokens=5)),
            reply("b", usage=usage(10, 1)),
            reply("c" * 50, usage=usage(70, 7)),
        ]
    )
    stranger = ScriptedModel([reply("d", usage=usage(3, 3))], model="mystery-model")
    ledger.attach(model)
    ledger.attach(stranger)
    await model.complete(ask(run_id="r1", stage="plot"))
    await stranger.complete(ask(run_id="r1", stage="plot"))
    await model.complete(ask(run_id="r1", stage="script"))
    async with aclosing(model.stream(ask(run_id="r1"))) as s:
        async for _ in s:
            break  # partial
    ledger.close()

    lines = path.read_text().splitlines()
    assert len(lines) == 4
    assert json.loads(lines[0])["cost"]["components"]["input"] == "0.001"

    loaded = JsonlSink(path).load()
    assert loaded == list(ledger.entries)
    assert loaded[1].cost is None
    assert loaded[3].partial

    restored = Ledger.restore(JsonlSink(path), table=table)
    assert restored.totals() == ledger.totals()
    assert restored.totals(run_id="r1", stage="plot") == ledger.totals(run_id="r1", stage="plot")
    resumed = ScriptedModel([reply("e", usage=usage(1, 1))])
    restored.attach(resumed)
    await resumed.complete(ask(run_id="r1"))
    restored.close()
    assert [e.seq for e in JsonlSink(path).load()] == [0, 1, 2, 3, 4]
    assert len(path.read_text().splitlines()) == 5


def test_jsonl_survives_a_torn_final_line(
    table: PriceTable, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "costs.jsonl"
    sink = JsonlSink(path)
    ledger = Ledger(table=table, sinks=[sink])
    ledger.record(make_record(metadata={"run_id": "r"}))
    ledger.close()
    with path.open("a") as fh:
        fh.write('{"v": 1, "seq": 1, "at": "2026-')  # crash mid-write

    with caplog.at_level(logging.WARNING, logger="kit.llm.ledger"):
        assert len(JsonlSink(path).load()) == 1
    assert "torn final line" in caplog.text

    again = Ledger.restore(JsonlSink(path), table=table)
    again.record(make_record(metadata={"run_id": "r"}))
    again.close()
    reloaded = JsonlSink(path).load()
    assert [e.seq for e in reloaded] == [0, 1]
    assert path.read_text().endswith("\n")


def test_jsonl_corruption_in_the_middle_is_an_error(table: PriceTable, tmp_path: Path) -> None:
    path = tmp_path / "costs.jsonl"
    ledger = Ledger(table=table, sinks=[JsonlSink(path)])
    ledger.record(make_record())
    ledger.close()
    with path.open("a") as fh:
        fh.write("garbage\n")
    with pytest.raises(LedgerError, match=r"costs.jsonl:2"):
        JsonlSink(path).load()


def test_missing_jsonl_loads_empty(tmp_path: Path) -> None:
    assert JsonlSink(tmp_path / "none.jsonl").load() == []


def test_memory_sink_and_restore(table: PriceTable) -> None:
    sink = MemorySink()
    ledger = Ledger(table=table, sinks=[sink])
    ledger.record(make_record())
    assert sink.entries == list(ledger.entries)
    restored = Ledger.restore(sink, table=table)
    assert len(restored) == 1
    assert restored.record(make_record()).seq == 1


def test_entries_need_not_be_contiguous(table: PriceTable) -> None:
    entry = Ledger(table=table).record(make_record())
    ledger = Ledger(table=table, entries=[entry, entry])  # e.g. a legacy file with repeats
    assert len(ledger) == 2
    assert ledger.record(make_record()).seq == 1


def test_entry_json_round_trip(table: PriceTable) -> None:
    rec = make_record(
        u=usage(1, 2, cache_write_long_tokens=3, reasoning_tokens=1),
        metadata={"run_id": "r", "agent": "critic"},
        purpose="repair",
        partial=True,
        service_tier="batch",
    )
    entry = Ledger(table=table).record(rec)
    assert LedgerEntry.from_json(json.loads(json.dumps(entry.to_json()))) == entry


# ---------------------------------------------------------------------- concurrency


def test_threads_record_concurrently(table: PriceTable) -> None:
    ledger = Ledger(table=table, sinks=[MemorySink()])
    n_threads, per_thread = 8, 250
    barrier = threading.Barrier(n_threads)

    def work(t: int) -> None:
        barrier.wait()
        for _ in range(per_thread):
            ledger.record(make_record(u=usage(1000, 10), metadata={"run_id": f"r{t % 2}"}))

    threads = [threading.Thread(target=work, args=(t,)) for t in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    n = n_threads * per_thread
    assert len(ledger) == n
    assert sorted(e.seq for e in ledger.entries) == list(range(n))
    t = ledger.totals()
    assert t.calls == n
    assert t.tokens.input == 1000 * n
    assert t.cost_total == D("0.00102") * n  # exact: 1000 x $1/M + 10 x $2/M per call
    assert ledger.totals(run_id="r0").calls + ledger.totals(run_id="r1").calls == n


async def test_concurrent_async_calls(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    n = 100
    model = ScriptedModel([reply(str(i), usage=usage(10, 1)) for i in range(n)], delay_s=0.001)
    ledger.attach(model)
    await asyncio.gather(*(model.complete(ask(run_id="r", stage=f"s{i % 4}")) for i in range(n)))
    assert len(ledger) == n
    assert ledger.totals(run_id="r").cost_total == D("0.000012") * n
    assert sum(ledger.totals(stage=f"s{i}").calls for i in range(4)) == n


# ---------------------------------------------------------------------- dated prices


def test_records_are_priced_on_their_own_date(tmp_path: Path) -> None:
    path = tmp_path / "p.yaml"
    path.write_text(
        "schema_version: 1\n"
        "models:\n"
        "  - provider: scripted\n"
        "    model: scripted-model\n"
        "    prices:\n"
        "      - {effective_from: 2026-01-01, source: 'https://x.io', checked: 2026-01-01,\n"
        "         tokens: {input: 1, output: 1}}\n"
        "      - {effective_from: 2026-06-01, source: 'https://x.io', checked: 2026-06-01,\n"
        "         tokens: {input: 2, output: 2}}\n"
    )
    ledger = Ledger(table=load_price_table(path, include_builtin=False, use_env=False))
    old = make_record(u=usage(1_000_000, 0), at=datetime(2026, 3, 1, tzinfo=UTC))
    new = make_record(u=usage(1_000_000, 0), at=datetime(2026, 7, 1, tzinfo=UTC))
    assert ledger.record(old).cost_total == D(1)
    entry = ledger.record(new)
    assert entry.cost_total == D(2)
    assert entry.cost is not None
    assert entry.cost.effective_from == date(2026, 6, 1)


# ---------------------------------------------------------------------- review 1 fixes


def jsonl_seqs(path: Path) -> list[int]:
    return [json.loads(line)["seq"] for line in path.read_text().splitlines()]


def test_a_fresh_ledger_refuses_an_existing_jsonl_file(table: PriceTable, tmp_path: Path) -> None:
    path = tmp_path / "costs.jsonl"
    first = Ledger(table=table, sinks=[JsonlSink(path)])
    first.record(make_record())
    first.record(make_record())
    first.close()
    with pytest.raises(LedgerError, match=r"already holds ledger entries.*Ledger.restore"):
        Ledger(table=table, sinks=[JsonlSink(path)])
    # the sink refuses on its own too, if used directly
    with pytest.raises(LedgerError, match="already holds ledger entries"):
        JsonlSink(path).open()
    with pytest.raises(LedgerError, match="not open"):
        JsonlSink(path).write(first.entries[0])
    assert jsonl_seqs(path) == [0, 1]
    # the supported way continues the numbering
    resumed = Ledger.restore(JsonlSink(path), table=table)
    resumed.record(make_record())
    resumed.close()
    assert jsonl_seqs(path) == [0, 1, 2]
    assert Ledger.restore(JsonlSink(path), table=table).totals().calls == 3


def test_an_empty_or_missing_file_is_fine_for_a_fresh_ledger(
    table: PriceTable, tmp_path: Path
) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.touch()
    for path in (empty, tmp_path / "missing.jsonl"):
        ledger = Ledger(table=table, sinks=[JsonlSink(path)])
        ledger.record(make_record())
        ledger.close()
        assert jsonl_seqs(path) == [0]


class _HalfThenFail:
    """File handle stand-in: the first write puts half of the line on disk and fails (disk
    full); later writes go through."""

    def __init__(self, real: Any) -> None:
        self.real = real
        self.failed = False

    def write(self, data: bytes) -> int:
        if not self.failed:
            self.failed = True
            self.real.write(data[: len(data) // 2])
            raise OSError(28, "No space left on device")
        return self.real.write(data)

    def fileno(self) -> int:
        return self.real.fileno()

    def close(self) -> None:
        self.real.close()


async def test_sink_write_failure_never_fails_the_paid_call(
    table: PriceTable, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "costs.jsonl"
    sink = JsonlSink(path)
    ledger = Ledger(table=table, sinks=[sink])
    model = ScriptedModel(
        [
            reply("a", usage=usage(1000, 0)),
            reply("b", usage=usage(2000, 0)),
            reply("c", usage=usage(4000, 0)),
        ]
    )
    ledger.attach(model)
    await model.complete(ask(run_id="r1"))
    assert sink._fh is not None
    sink._fh = _HalfThenFail(sink._fh)  # type: ignore[assignment]
    with caplog.at_level(logging.ERROR, logger="kit.llm.ledger"):
        response = await model.complete(ask(run_id="r1"))  # must not raise
    assert response.text == "b"
    assert "LEDGER SINK FAILURE" in caplog.text
    await model.complete(ask(run_id="r1"))  # the sink recovers on the next write
    ledger.close()

    # in memory: every paid call is counted
    t = ledger.totals(run_id="r1")
    assert t.calls == 3
    assert t.cost_total == D("0.007")
    assert t.unpersisted_calls == 1
    assert ledger.degraded
    (failure,) = ledger.sink_failures
    assert failure.seq == 1
    assert "No space left" in failure.error
    assert "JsonlSink" in failure.sink
    text = ledger.render_summary()
    assert "NOT PERSISTED" in text
    assert "LEDGER DEGRADED" in text
    data = ledger.summary()
    assert data["degraded"] is True
    assert data["totals"]["unpersisted_calls"] == 1
    assert ledger.group_by("run")[("r1",)].unpersisted_calls == 1

    # on disk: the torn half line was cut off, the file reloads, the gap is visible
    assert jsonl_seqs(path) == [0, 2]
    restored = Ledger.restore(JsonlSink(path), table=table)
    assert restored.totals().calls == 2
    assert restored.cost() == D("0.005")
    assert restored.record(make_record()).seq == 3


def test_a_raising_custom_sink_is_reported_not_raised(table: PriceTable) -> None:
    class Broken:
        def open(self, *, existing_ok: bool = False) -> None:
            pass

        def write(self, entry: LedgerEntry) -> None:
            raise RuntimeError("database is down")

        def close(self) -> None:
            raise RuntimeError("still down")

    good = MemorySink()
    ledger = Ledger(table=table, sinks=[Broken(), good])
    entry = ledger.record(make_record(metadata={"run_id": "r", "stage": "s"}))
    assert good.entries == [entry]  # the other sinks still get it
    assert ledger.totals(run_id="r", stage="s").unpersisted_calls == 1
    assert ledger.totals(stage="s").unpersisted_calls == 1
    ledger.close()  # a failing close is logged, not raised


def test_complete_final_entry_without_newline_is_kept(table: PriceTable, tmp_path: Path) -> None:
    path = tmp_path / "costs.jsonl"
    ledger = Ledger(table=table, sinks=[JsonlSink(path)])
    ledger.record(make_record(u=usage(1_000_000, 0)))
    ledger.record(make_record(u=usage(1_000_000, 0)))
    ledger.close()
    path.write_text(path.read_text().rstrip("\n"))  # the crash took only the last newline

    loaded = JsonlSink(path).load()
    assert [e.seq for e in loaded] == [0, 1]
    restored = Ledger.restore(JsonlSink(path), table=table)
    assert restored.cost() == D(2)  # both paid calls
    restored.record(make_record(u=usage(1_000_000, 0)))
    restored.close()
    assert jsonl_seqs(path) == [0, 1, 2]
    assert path.read_text().endswith("\n")


def test_long_torn_tail_is_cut_at_the_last_newline(table: PriceTable, tmp_path: Path) -> None:
    path = tmp_path / "costs.jsonl"
    ledger = Ledger(table=table, sinks=[JsonlSink(path)])
    ledger.record(make_record())
    ledger.close()
    with path.open("a") as fh:
        fh.write('{"v": 1, "labels": {"x": "' + "y" * 20_000)  # longer than one read chunk
    restored = Ledger.restore(JsonlSink(path), table=table)
    restored.record(make_record())
    restored.close()
    assert jsonl_seqs(path) == [0, 1]


def test_jsonl_append_does_not_read_the_whole_file(
    table: PriceTable, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs.jsonl"
    ledger = Ledger(table=table, sinks=[JsonlSink(path)])
    for _ in range(50):
        ledger.record(make_record())
    ledger.close()
    with path.open("a") as fh:
        fh.write('{"torn')
    sink = JsonlSink(path)

    def forbidden(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("read the whole file")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    reads: list[int] = []
    real_open = Path.open

    def counting_open(self: Path, mode: str = "r", *a: Any, **k: Any) -> Any:
        fh = real_open(self, mode, *a, **k)
        if "b" in mode:
            real_read = fh.read

            def read(n: int = -1) -> bytes:
                data = real_read(n)
                reads.append(len(data))
                return data

            fh.read = read
        return fh

    monkeypatch.setattr(Path, "open", counting_open)
    sink.open(existing_ok=True)  # repairs the torn tail
    sink.write(make_entry(table, 50))
    sink.close()
    assert sum(reads) < 8192 + 100  # the last chunk and the torn line, not 50 entries
    monkeypatch.undo()
    assert jsonl_seqs(path)[-2:] == [49, 50]


def make_entry(table: PriceTable, seq: int) -> LedgerEntry:
    entry = Ledger(table=table).record(make_record())
    return LedgerEntry.from_json({**entry.to_json(), "seq": seq})


def test_restore_reads_in_file_order_without_contiguous_seq(
    table: PriceTable, tmp_path: Path
) -> None:
    path = tmp_path / "legacy.jsonl"
    lines = [make_entry(table, s).to_json() for s in (0, 1, 0, 7, 3)]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    loaded = JsonlSink(path).load()
    assert [e.seq for e in loaded] == [0, 1, 0, 7, 3]
    restored = Ledger.restore(JsonlSink(path), table=table)
    assert restored.totals().calls == 5
    assert restored.record(make_record()).seq == 8
    restored.close()
    assert jsonl_seqs(path) == [0, 1, 0, 7, 3, 8]


def test_totals_ignore_the_callers_decimal_context(table: PriceTable) -> None:
    import decimal

    tbl = PriceTable.from_files(
        [
            parse_price_data(
                {
                    "schema_version": 1,
                    "models": [
                        {
                            "provider": "p",
                            "model": "m",
                            "prices": [
                                {
                                    "effective_from": "2020-01-01",
                                    "source": "https://x.io",
                                    "checked": "2020-01-01",
                                    "tokens": {"input": "1.23456789", "output": "2"},
                                }
                            ],
                        }
                    ],
                }
            )
        ]
    )
    ledger = Ledger(table=tbl)
    with decimal.localcontext() as ctx:
        ctx.prec = 4
        ledger.record(make_record(provider="p", model="m", u=usage(1_000_000, 1)))
        ledger.record(make_record(provider="p", model="m", u=usage(1_000_000, 1)))
        assert ledger.cost() == D("2.46913978")  # 2 x (1.23456789 + 0.000002)
        assert ledger.summary()["totals"]["cost"]["total"] == "2.46913978"
        assert "$2.469140" in ledger.render_summary()


def test_group_by_unknown_key_raises(busy: Ledger) -> None:
    with pytest.raises(ValueError, match=r"unknown group_by key 'stgae'.*label:"):
        busy.group_by("stgae")
    assert busy.group_by("run_id") == busy.group_by("run")


def test_group_by_arbitrary_label(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    ledger.record(make_record(metadata={"shot": "1"}))
    ledger.record(make_record(metadata={"shot": "2"}))
    ledger.record(make_record())
    groups = ledger.group_by("label:shot")
    assert {k: v.calls for k, v in groups.items()} == {("1",): 1, ("2",): 1, (None,): 1}


def test_summary_is_one_consistent_snapshot(table: PriceTable) -> None:
    ledger = Ledger(table=table)

    def writer() -> None:
        for i in range(3000):
            ledger.record(make_record(metadata={"run_id": f"r{i % 3}"}))

    thread = threading.Thread(target=writer)
    thread.start()
    checks = 0
    try:
        while thread.is_alive() and checks < 100:
            data = ledger.summary()
            per_run = sum(r["totals"]["calls"] for r in data["runs"])
            per_row = sum(row["calls"] for r in data["runs"] for row in r["rows"])
            assert data["totals"]["calls"] == per_run == per_row
            checks += 1
    finally:
        thread.join()
    assert checks > 0
    assert ledger.summary()["totals"]["calls"] == 3000


async def test_attach_does_not_keep_adapters_alive(table: PriceTable) -> None:
    import gc
    import weakref

    ledger = Ledger(table=table)
    model = ScriptedModel([reply("a")])
    ledger.attach(model)
    await model.complete(ask())
    assert ledger.attached_count == 1
    alive = weakref.ref(model)
    del model
    gc.collect()
    assert alive() is None
    assert ledger.attached_count == 0
    assert len(ledger) == 1  # entries are kept


async def test_close_detaches_from_live_adapters(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    model = ScriptedModel([reply("a"), reply("b")])
    ledger.attach(model)
    ledger.close()
    await model.complete(ask())
    assert len(ledger) == 0
    assert ledger.attached_count == 0
    ledger.attach(model)  # can attach again after close
    await model.complete(ask())
    assert len(ledger) == 1


# ---------------------------------------------------------------------- review 2 fixes

REPO_ROOT = Path(__file__).resolve().parents[2]


class _Wrapper:
    """A reliability-wrapper stand-in: it exposes ``wrapped_models()`` (the protocol of
    ``kit.llm.retry``) and forwards calls; it reports no usage itself."""

    def __init__(self, *inner: ScriptedModel) -> None:
        self.inner = inner

    def wrapped_models(self) -> list[ScriptedModel]:
        return list(self.inner)

    def add_usage_hook(self, hook: Any) -> Any:
        # like kit.llm.retry.attach_usage_hook: once on each distinct adapter underneath
        leaves = list({id(m): m for m in self.inner}.values())
        removers = [m.add_usage_hook(hook) for m in leaves]
        return lambda: [r() for r in removers]

    async def complete(self, request: Request) -> Any:
        return await self.inner[0].complete(request)


async def test_per_run_wrappers_attach_every_time(table: PriceTable) -> None:
    # One long-lived ledger, a new wrapper (around a new adapter) per run, no gc.collect():
    # CPython reuses the ids of dead wrappers immediately.
    ledger = Ledger(table=table)
    runs = 200
    for i in range(runs):
        wrapper = _Wrapper(ScriptedModel([reply("x", usage=usage(10, 1))]))
        ledger.attach(wrapper)  # must never be refused
        await wrapper.complete(ask(run_id=f"r{i}"))
        del wrapper
    assert len(ledger) == runs
    assert all(ledger.totals(run_id=f"r{i}").calls == 1 for i in range(runs))


async def test_per_run_wrappers_around_an_attached_adapter_count_once(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    shared = ScriptedModel([reply(str(i), usage=usage(10, 1)) for i in range(60)])
    ledger.attach(shared)
    for i in range(50):
        wrapper = _Wrapper(shared)
        ledger.attach(wrapper)  # a different object: fine, the adapter already has the hook
        await wrapper.complete(ask(run_id=f"r{i}"))
    assert len(ledger) == 50
    assert len(shared._usage_hooks) == 1
    assert ledger.attached_count == 1
    # detaching one wrapper's attachment keeps the adapter recorded for the others
    detach = ledger.attach(_Wrapper(shared))
    detach()
    await shared.complete(ask())
    assert len(ledger) == 51
    # the same live object twice is harmless
    wrapper = _Wrapper(shared)
    ledger.attach(wrapper)
    ledger.attach(wrapper)
    assert len(shared._usage_hooks) == 1
    ledger.close()
    assert shared._usage_hooks == []
    await shared.complete(ask())
    assert len(ledger) == 51


async def test_route_with_a_shared_adapter_counts_once(table: PriceTable) -> None:
    ledger = Ledger(table=table)
    a = ScriptedModel([reply("a", usage=usage(10, 1))])
    b = ScriptedModel([reply("b", usage=usage(10, 1))], provider="other", model="big")
    route = _Wrapper(a, b)
    outer = _Wrapper(*route.wrapped_models(), a)  # nested sharing: a appears twice
    ledger.attach(outer)
    assert ledger.attached_count == 2
    await a.complete(ask())
    await b.complete(ask())
    assert len(ledger) == 2


def test_attach_rejects_leaves_without_usage_hooks(table: PriceTable) -> None:
    with pytest.raises(TypeError, match="no add_usage_hook"):
        Ledger(table=table).attach(object())


def test_same_entry_failing_in_two_sinks_counts_once(table: PriceTable) -> None:
    class Broken:
        def open(self, *, existing_ok: bool = False) -> None:
            pass

        def write(self, entry: LedgerEntry) -> None:
            raise OSError("down")

        def close(self) -> None:
            pass

    ledger = Ledger(table=table, sinks=[Broken(), Broken()])
    ledger.record(make_record(metadata={"run_id": "r", "stage": "s"}))
    assert len(ledger.sink_failures) == 2
    assert ledger.totals().unpersisted_calls == 1
    assert ledger.totals(run_id="r", stage="s").unpersisted_calls == 1
    assert ledger.group_by("stage")[("s",)].unpersisted_calls == 1
    assert ledger.summary()["totals"]["unpersisted_calls"] == 1


def test_torn_tail_inside_a_multibyte_character_is_skipped(
    table: PriceTable, tmp_path: Path
) -> None:
    path = tmp_path / "costs.jsonl"
    ledger = Ledger(table=table, sinks=[JsonlSink(path)])
    ledger.record(make_record())
    ledger.close()
    with path.open("ab") as fh:
        fh.write('{"v": 1, "labels": {"x": "é'.encode()[:-1])  # cut inside the é
    assert [e.seq for e in JsonlSink(path).load()] == [0]
    restored = Ledger.restore(JsonlSink(path), table=table)
    restored.record(make_record())
    restored.close()
    assert jsonl_seqs(path) == [0, 1]


def test_a_second_writer_on_the_same_file_is_refused(table: PriceTable, tmp_path: Path) -> None:
    path = tmp_path / "costs.jsonl"
    first = Ledger(table=table, sinks=[JsonlSink(path)])
    first.record(make_record())
    with pytest.raises(LedgerError, match="locked by another ledger writer"):
        Ledger.restore(JsonlSink(path), table=table)
    first.record(make_record())
    first.close()  # releases the lock
    resumed = Ledger.restore(JsonlSink(path), table=table)
    resumed.record(make_record())
    resumed.close()
    assert jsonl_seqs(path) == [0, 1, 2]


def test_a_stale_worker_process_blocks_a_resume(table: PriceTable, tmp_path: Path) -> None:
    import subprocess
    import sys

    path = tmp_path / "costs.jsonl"
    seed = Ledger(table=table, sinks=[JsonlSink(path)])
    seed.record(make_record())
    seed.close()
    script = (
        "import sys\n"
        "from kit.llm.ledger import JsonlSink, Ledger\n"
        "from kit.llm.pricing import PriceTable\n"
        f"ledger = Ledger.restore(JsonlSink({str(path)!r}), table=PriceTable())\n"
        "print('holding', flush=True)\n"
        "sys.stdin.readline()\n"
        "ledger.close()\n"
    )
    worker = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert worker.stdout is not None
        assert worker.stdout.readline().strip() == "holding"
        with pytest.raises(LedgerError, match="locked by another ledger writer"):
            Ledger.restore(JsonlSink(path), table=table)
    finally:
        worker.communicate("\n", timeout=30)
    resumed = Ledger.restore(JsonlSink(path), table=table)  # the worker is gone
    resumed.close()


def test_ledger_entries_are_hashable(table: PriceTable) -> None:
    entry = Ledger(table=table).record(make_record(metadata={"run_id": "r"}))
    twin = LedgerEntry.from_json(json.loads(json.dumps(entry.to_json())))
    assert twin == entry
    assert hash(twin) == hash(entry)
    assert len({entry, twin}) == 1


# ---------------------------------------------------------------------- review 3 fixes


def test_restore_takes_the_lock_before_loading(
    table: PriceTable, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "costs.jsonl"
    writer = Ledger(table=table, sinks=[JsonlSink(path)])  # a live writer holds the lock
    writer.record(make_record())
    loads: list[Path] = []
    real_load = JsonlSink.load

    def spying_load(self: JsonlSink) -> list[LedgerEntry]:
        loads.append(self.path)
        return real_load(self)

    monkeypatch.setattr(JsonlSink, "load", spying_load)
    with pytest.raises(LedgerError, match=r"locked by another ledger writer.*fuser"):
        Ledger.restore(JsonlSink(path), table=table)
    assert loads == []  # never read a snapshot the live writer is extending
    writer.close()
    resumed = Ledger.restore(JsonlSink(path), table=table)
    assert loads == [path]
    assert resumed.totals().calls == 1
    resumed.close()


def _line_for(seq: int, template: dict[str, Any]) -> str:
    return json.dumps({**template, "seq": seq}, separators=(",", ":")) + "\n"


APPENDER_SCRIPT = """
import sys, time
from kit.llm.adapters.base import UsageRecord
from kit.llm.ledger import JsonlSink, Ledger
from kit.llm.pricing import PriceTable, parse_price_data
from kit.llm.types import Usage

table = PriceTable.from_files([parse_price_data(
    {"schema_version": 1, "free_providers": [{"provider": "local", "note": "test"}]})])
ledger = Ledger.restore(JsonlSink(sys.argv[1]), table=table)
print("ready", flush=True)
for _ in range(int(sys.argv[2])):
    ledger.record(UsageRecord(provider="local", model="m", provider_model="m",
        usage=Usage(input_tokens=1), request_id=None, latency_ms=1.0, metadata={},
        purpose="primary", streamed=False))
    time.sleep(0.002)
ledger.close()
"""


def test_resume_while_an_old_worker_is_still_appending(tmp_path: Path) -> None:
    import subprocess
    import sys
    import time

    table = PriceTable.from_files(
        [
            parse_price_data(
                {"schema_version": 1, "free_providers": [{"provider": "local", "note": "t"}]}
            )
        ]
    )
    path = tmp_path / "costs.jsonl"
    template = Ledger(table=table).record(make_record(provider="local", model="m")).to_json()
    seeded = 20_000  # a big file makes load() slow, widening any load-before-lock window
    path.write_text("".join(_line_for(i, template) for i in range(seeded)))
    appended = 150
    worker = subprocess.Popen(
        [sys.executable, "-c", APPENDER_SCRIPT, str(path), str(appended)],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert worker.stdout is not None
        assert worker.stdout.readline().strip() == "ready"
        deadline = time.monotonic() + 30
        while True:
            try:
                resumed = Ledger.restore(JsonlSink(path), table=table)
                break
            except LedgerError as exc:
                if "locked" not in str(exc) or time.monotonic() > deadline:
                    raise
                time.sleep(0.005)
    finally:
        worker.wait(timeout=30)
    # the resume waited for the old worker: it saw every entry, and continues after them
    assert resumed.totals().calls == seeded + appended
    entry = resumed.record(make_record(provider="local", model="m"))
    resumed.close()
    assert entry.seq == seeded + appended
    seqs = jsonl_seqs(path)
    assert len(seqs) == len(set(seqs)) == seeded + appended + 1


def test_after_close_writes_are_reported_and_the_lock_is_released(
    table: PriceTable, tmp_path: Path
) -> None:
    path = tmp_path / "costs.jsonl"
    ledger = Ledger(table=table, sinks=[JsonlSink(path)])
    ledger.record(make_record(metadata={"run_id": "r"}))
    ledger.close()
    late = ledger.record(make_record(metadata={"run_id": "r"}))  # e.g. a late hook call
    assert ledger.totals(run_id="r").calls == 2  # still counted in memory
    assert ledger.totals(run_id="r").unpersisted_calls == 1
    assert ledger.degraded
    assert "closed" in ledger.sink_failures[0].error
    assert ledger.sink_failures[0].seq == late.seq
    assert jsonl_seqs(path) == [0]  # the file was not reopened
    resumed = Ledger.restore(JsonlSink(path), table=table)  # and not relocked
    resumed.close()


def test_ledger_is_a_context_manager(table: PriceTable, tmp_path: Path) -> None:
    path = tmp_path / "costs.jsonl"
    model = ScriptedModel([reply("a", usage=usage(10, 1)), reply("b")])
    with Ledger(table=table, sinks=[JsonlSink(path)]) as ledger:
        ledger.attach(model)
        ledger.record(make_record())
    assert model._usage_hooks == []
    with Ledger.restore(JsonlSink(path), table=table) as resumed:  # lock was released
        assert resumed.totals().calls == 1


def test_failed_construction_releases_what_it_took(table: PriceTable, tmp_path: Path) -> None:
    path, busy_path = tmp_path / "costs.jsonl", tmp_path / "busy.jsonl"
    holder = Ledger(table=table, sinks=[JsonlSink(busy_path)])  # holds busy_path's lock
    with pytest.raises(LedgerError, match="locked"):
        # path is opened (locked) before busy_path fails
        Ledger(table=table, sinks=[JsonlSink(path), JsonlSink(busy_path)])
    Ledger(table=table, sinks=[JsonlSink(path)]).close()  # path's lock was released
    holder.close()
    with pytest.raises(LedgerError, match="already holds"):
        Ledger(table=table, sinks=[MemorySink([make_entry(table, 0)])])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork only")
def test_a_forked_child_does_not_write_through_an_inherited_ledger(
    table: PriceTable, tmp_path: Path
) -> None:
    path = tmp_path / "costs.jsonl"
    ledger = Ledger(table=table, sinks=[JsonlSink(path)])
    ledger.record(make_record())
    result_r, result_w = os.pipe()
    go_r, go_w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        code = 1
        try:
            os.close(result_r)
            os.close(go_w)
            ledger.record(make_record())
            failure = ledger.sink_failures[-1].error if ledger.sink_failures else "none"
            os.write(result_w, failure.encode()[:500])
            os.close(result_w)
            os.read(go_r, 1)  # stay alive while the parent resumes
            code = 0
        finally:
            os._exit(code)
    os.close(result_w)
    os.close(go_r)
    try:
        child_failure = os.read(result_r, 1000).decode()
        assert "inherited across fork" in child_failure
        ledger.close()
        # the live child does not keep the parent's lock
        resumed = Ledger.restore(JsonlSink(path), table=table)
        resumed.close()
    finally:
        os.write(go_w, b"x")
        os.close(go_w)
        os.close(result_r)
        _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert jsonl_seqs(path) == [0]  # the child wrote nothing


def test_a_filesystem_without_flock_gives_a_clear_error(
    table: PriceTable, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    import kit.llm.ledger as ledger_module

    assert ledger_module.fcntl is not None

    def no_locks(fd: int, op: int) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(ledger_module.fcntl, "flock", no_locks)
    path = tmp_path / "costs.jsonl"
    with pytest.raises(LedgerError, match=r"cannot lock .*lock=False"):
        Ledger(table=table, sinks=[JsonlSink(path)])
    with Ledger(table=table, sinks=[JsonlSink(path, lock=False)]) as ledger:
        ledger.record(make_record())
    assert jsonl_seqs(path) == [0]


def test_a_short_write_is_reported_and_repaired(table: PriceTable, tmp_path: Path) -> None:
    class ShortOnce:
        def __init__(self, real: Any) -> None:
            self.real = real
            self.done = False

        def write(self, data: bytes) -> int:
            if not self.done:
                self.done = True
                return self.real.write(data[: len(data) - 5])  # the OS wrote less
            return self.real.write(data)

        def fileno(self) -> int:
            return self.real.fileno()

        def close(self) -> None:
            self.real.close()

    path = tmp_path / "costs.jsonl"
    sink = JsonlSink(path)
    ledger = Ledger(table=table, sinks=[sink])
    ledger.record(make_record())
    sink._fh = ShortOnce(sink._fh)  # type: ignore[assignment]
    ledger.record(make_record())  # short write: reported, not raised
    assert [f.seq for f in ledger.sink_failures] == [1]
    assert "short write" in ledger.sink_failures[0].error
    ledger.record(make_record())  # repairs the torn line first
    ledger.close()
    assert jsonl_seqs(path) == [0, 2]


async def test_attaching_again_picks_up_new_adapters(table: PriceTable) -> None:
    # e.g. TierRegistry.register() after the registry was attached
    ledger = Ledger(table=table)
    a = ScriptedModel([reply("a", usage=usage(10, 1)), reply("a2", usage=usage(10, 1))])
    b = ScriptedModel([reply("b", usage=usage(10, 1))], provider="other", model="big")
    registry = _Wrapper(a)
    ledger.attach(registry)
    registry.inner = (a, b)  # a new tier was registered
    ledger.attach(registry)
    assert len(a._usage_hooks) == 1
    assert len(b._usage_hooks) == 1
    await a.complete(ask())
    await b.complete(ask())
    assert len(ledger) == 2


# ---------------------------------------------------------------------- indexed label totals


def recomputed(ledger: Ledger, key: str) -> dict[str | None, Totals]:
    return {k[0]: v for k, v in ledger.group_by(f"label:{key}").items()}


def test_label_totals_match_a_recomputation_under_concurrent_recording(
    table: PriceTable,
) -> None:
    ledger = Ledger(table=table, index_labels=("invocation_id",))
    n_threads, per_thread = 6, 300
    barrier = threading.Barrier(n_threads + 1)
    stop = threading.Event()

    def work(t: int) -> None:
        barrier.wait()
        for i in range(per_thread):
            labels = {"run_id": "r", "invocation_id": f"inv{(t + i) % 5}"}
            ledger.record(make_record(u=usage(1000 + t, 10 + i % 3), metadata=labels))

    def reader() -> None:
        barrier.wait()
        last = 0
        while not stop.is_set():
            calls = ledger.totals(label=("invocation_id", "inv0")).calls
            assert calls >= last  # monotonic while recording
            last = calls

    threads = [threading.Thread(target=work, args=(t,)) for t in range(n_threads)]
    read = threading.Thread(target=reader)
    read.start()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    stop.set()
    read.join()

    expected = recomputed(ledger, "invocation_id")
    assert set(expected) == {f"inv{i}" for i in range(5)}
    for value, totals in expected.items():
        assert value is not None
        assert ledger.totals(label=("invocation_id", value)) == totals
        assert ledger.cost(label=("invocation_id", value)) == totals.cost_total
    assert sum(t.calls for t in expected.values()) == n_threads * per_thread


def test_label_totals_flag_unknown_cost_partial_and_unpersisted(table: PriceTable) -> None:
    class Broken:
        def open(self, *, existing_ok: bool = False) -> None:
            pass

        def write(self, entry: LedgerEntry) -> None:
            if entry.labels.get("fail") == "yes":
                raise OSError("down")

        def close(self) -> None:
            pass

    ledger = Ledger(table=table, sinks=[Broken()], index_labels=("invocation_id",))
    inv = {"invocation_id": "a"}
    ledger.record(make_record(u=usage(1_000_000, 0), metadata=inv))
    ledger.record(make_record(model="mystery-model", metadata=inv))  # unknown cost
    ledger.record(make_record(u=usage(10, 0), metadata=inv, partial=True))
    ledger.record(make_record(u=usage(10, 0), metadata={**inv, "fail": "yes"}))
    ledger.record(make_record(metadata={"invocation_id": "b"}))
    t = ledger.totals(label=("invocation_id", "a"))
    assert t.calls == 4
    assert t.unknown_cost_calls == 1
    assert not t.cost_complete
    assert t.unpriced_models == ("scripted/mystery-model",)
    assert t.partial_calls == 1
    assert t.unpersisted_calls == 1
    assert t.cost_total == D("1.00002")  # 1M x $1/M + 2 x 10 x $1/M; unknown excluded
    assert t == recomputed(ledger, "invocation_id")["a"]
    assert ledger.totals(label=("invocation_id", "b")).calls == 1
    assert ledger.totals(label=("invocation_id", "nope")) == Totals()


def test_label_totals_are_rebuilt_on_restore(table: PriceTable, tmp_path: Path) -> None:
    path = tmp_path / "costs.jsonl"
    with Ledger(table=table, sinks=[JsonlSink(path)], index_labels=("invocation_id",)) as first:
        for i in range(10):
            first.record(make_record(metadata={"invocation_id": f"i{i % 3}"}))
        first.record(make_record(model="mystery-model", metadata={"invocation_id": "i0"}))
        before = {v: first.totals(label=("invocation_id", v)) for v in ("i0", "i1", "i2")}
    with Ledger.restore(JsonlSink(path), table=table, index_labels=("invocation_id",)) as again:
        for value, totals in before.items():
            assert again.totals(label=("invocation_id", value)) == totals
        again.record(make_record(metadata={"invocation_id": "i0"}))
        assert again.totals(label=("invocation_id", "i0")).calls == before["i0"].calls + 1
        assert again.totals(label=("invocation_id", "i0")).unknown_cost_calls == 1
    with (
        Ledger.restore(JsonlSink(path), table=table) as plain,
        pytest.raises(LedgerError, match="not indexed"),
    ):
        plain.totals(label=("invocation_id", "i0"))


def test_unindexed_label_raises_instead_of_scanning(table: PriceTable) -> None:
    ledger = Ledger(table=table, index_labels=("invocation_id",))
    ledger.record(make_record(metadata={"run_id": "r", "stage": "s", "agent": "x"}))
    with pytest.raises(LedgerError, match=r"label 'agent' is not indexed.*index_labels"):
        ledger.totals(label=("agent", "x"))
    with pytest.raises(LedgerError, match="not indexed"):
        ledger.cost(label=("agent", "x"))
    with pytest.raises(ValueError, match="label= alone"):
        ledger.totals(run_id="r", label=("invocation_id", "x"))
    # run_id / stage are always indexed
    assert ledger.totals(label=("run_id", "r")) == ledger.totals(run_id="r")
    assert ledger.totals(label=("stage", "s")) == ledger.totals(stage="s")
    assert ledger.index_labels == frozenset({"invocation_id"})
