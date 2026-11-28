"""Cost and latency per finished short (``evals/latency.py``) on hand-built run folders:
stage times without the human's waits, the first pass only, offline runs left out."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals.latency import find_runs, latency_report, percentile, time_run
from kit.llm.ledger import JsonlSink, Ledger
from kit.llm.pricing import default_price_table
from kit.llm.types import Usage
from kit.runtime import (
    Event,
    EventEmitter,
    JsonlEventSink,
    MediaJobFinished,
    MediaJobStarted,
    MemoryEventSink,
    ModelCallStarted,
    RunFinished,
    RunStarted,
    StopInfo,
)

T0 = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)


def test_percentile_by_nearest_rank() -> None:
    assert percentile([], 50) is None
    assert percentile([3.0], 95) == 3.0
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile(list(range(1, 21)), 95) == 19
    assert percentile([5, 1, 9], 95) == 9  # fewer than 20 values: the largest


class Log:
    """Events at given seconds after T0."""

    def __init__(self) -> None:
        self.sink = MemoryEventSink()

    def emit(self, at: float, stage: str, inv: str, cls: type[Any], **fields: Any) -> None:
        EventEmitter(
            envelope={
                "run_id": "r",
                "invocation_id": inv,
                "root_invocation_id": inv,
                "agent": stage,
                "stage": stage,
            },
            seq=0,
            sinks=[self.sink],
            now=lambda: T0 + timedelta(seconds=at),
        ).emit(cls, span_id=inv, parent_span_id=None, **fields)

    def agent(self, start: float, end: float, stage: str, inv: str) -> None:
        self.emit(start, stage, inv, RunStarted, provider="p", model="m")
        self.emit(
            start,
            stage,
            inv,
            ModelCallStarted,
            turn=1,
            provider="p",
            model="m",
            streamed=False,
            messages=1,
        )
        self.emit(
            end,
            stage,
            inv,
            RunFinished,
            stop=StopInfo(reason="completed"),
            turns=1,
            usage=Usage(),
            elapsed_s=end - start,
        )

    def media(self, start: float, end: float, stage: str, inv: str) -> None:
        common = {"job_key": "a" * 64, "kind": "image", "provider": "p", "model": "flux"}
        self.emit(start, stage, inv, MediaJobStarted, attempt=1, reason="new", **common)
        self.emit(
            end,
            stage,
            inv,
            MediaJobFinished,
            attempt=1,
            artifact="b" * 64,
            media_type="image/png",
            cost=Decimal(0),
            latency_ms=1.0,
            **common,
        )

    @property
    def events(self) -> list[Event]:
        return self.sink.events


def a_run() -> Log:
    log = Log()
    log.agent(0, 5, "interview", "i1")  # 5 s machine
    log.agent(35, 40, "interview", "i2")  # 30 s of the human answering, 5 s machine
    log.agent(42, 52, "plot", "p1")  # research: 40 -> 42
    log.agent(52, 82, "script", "s1")
    log.agent(142, 182, "storyboard", "b1")  # 60 s at the script approval
    log.media(202, 302, "keyframes", "keyframes:r:p1:s1")  # 20 s at the storyboard approval
    log.media(302, 312, "audio", "audio:r:p1")
    log.media(312, 322, "clips", "clips:r:p1")
    log.media(322, 330, "assemble", "assemble:r:p1")
    log.media(400, 401, "keyframes", "keyframes:r:p2:s1")  # a second pass: cut off
    return log


def ledger(provider: str = "ollama", media_model: str = "flux2-klein", sinks: Any = ()) -> Ledger:
    led = Ledger(table=default_price_table(), sinks=sinks)  # ollama is priced free
    from kit.llm.adapters.base import UsageRecord

    led.record(
        UsageRecord(
            provider=provider,
            model="qwen3:8b",
            provider_model="qwen3:8b",
            usage=Usage(input_tokens=1, output_tokens=1),
            request_id=None,
            latency_ms=1000.0,
            metadata={"run_id": "r", "stage": "plot"},
            purpose="primary",
            streamed=False,
        )
    )
    for n, (stage, cost) in enumerate([("keyframes", "0.01"), ("audio", "0")]):
        for p in ("1", "2"):
            led.record_media(
                provider="local",
                model=media_model,
                kind="image",
                job_key=f"{n}{p}".ljust(64, "0"),
                cost=Decimal(cost) if p == "1" else Decimal(0),
                cache_hit=p == "2",
                labels={"run_id": "r", "stage": stage, "keyframes_pass": p, "media_pass": p},
            )
    return led


def test_time_run_leaves_out_the_human_waits_and_the_second_pass() -> None:
    led = ledger()
    t = time_run(a_run().events, led.entries, run_id="r")
    assert t.stages == {
        "interview": 10.0,
        "plot": 10.0,
        "script": 30.0,
        "storyboard": 40.0,
        "keyframes": 100.0,
        "audio": 10.0,
        "clips": 10.0,
        "assemble": 8.0,
        "research": 2.0,
    }
    assert t.human_waits == {
        "interview answers": 30.0,
        "script approval": 60.0,
        "storyboard approval": 20.0,
    }
    assert t.machine_s == 220.0
    assert t.wall_s == 330.0  # the p2 event at 401 s is not in pass 1
    assert t.dollars == Decimal("0.01")  # pass 1 only
    unknown = time_run(a_run().events, ledger(provider="offline").entries)
    assert unknown.dollars is None  # an unpriced call: the total is unknown, not $0
    assert unknown.offline
    assert t.media_jobs == 2  # pass 2's cache hits are not counted
    assert t.cache_hits == 0
    assert t.providers == ["ollama/qwen3:8b"]
    assert not t.offline


def _write_run(
    root: Path,
    run_id: str,
    *,
    finished: bool,
    provider: str = "ollama",
    media_model: str = "flux2-klein",
) -> None:
    (root / "events").mkdir(parents=True, exist_ok=True)
    sink = JsonlEventSink(root / "events" / f"{run_id}.jsonl")
    for e in a_run().events:
        sink.write(e)
    sink.close()
    (root / "ledger").mkdir(parents=True, exist_ok=True)
    led = ledger(provider, media_model, sinks=[JsonlSink(root / "ledger" / f"{run_id}.jsonl")])
    led.close()
    if finished:
        video = root / "videos" / run_id / "pass-1" / f"{run_id}.mp4"
        video.parent.mkdir(parents=True)
        video.write_bytes(b"mp4")


def test_find_runs_and_the_report_count_only_finished_real_runs(tmp_path: Path) -> None:
    _write_run(tmp_path / "a" / "runs", "run-a", finished=True)
    _write_run(
        tmp_path / "b" / "runs",
        "run-b",
        finished=True,
        provider="offline",
        media_model="fake-image",
    )
    _write_run(tmp_path / "c" / "runs", "run-c", finished=False)
    _write_run(tmp_path / "venv" / "runs", "run-v", finished=True)  # never searched
    folders = find_runs([tmp_path])
    assert [f.run_id for f in folders] == ["run-a", "run-b", "run-c"]
    report = latency_report(folders, searched=[tmp_path])
    assert report.summary["finished_real"] == 1
    assert report.summary["finished_offline"] == 1
    assert report.summary["unfinished"] == 1
    assert report.summary["stages"]["keyframes"] == {"runs": 1, "p50": 100.0, "p95": 100.0}
    assert report.summary["machine_p50"] == 220.0
    assert report.summary["dollars_p50"] == 0.01
    first = report.tables[0]
    assert "Denominator: 1 finished shorts" in (first.note or "")
    assert any("run-b" in n and "Left out" in n for n in report.notes)
    assert any("run-c" in n and "Not finished" in n for n in report.notes)
    json.dumps(report.cases)  # JSON-ready


def test_archived_runs_count_as_finished_without_their_video(tmp_path: Path) -> None:
    from evals.latency import archive_runs

    _write_run(tmp_path / "src" / "runs", "run-a", finished=True)
    _write_run(tmp_path / "src" / "runs", "run-c", finished=False)
    copies = archive_runs(find_runs([tmp_path / "src"]), tmp_path / "archive", label=lambda f: "x")
    assert [c.run_id for c in copies] == ["run-a"]  # an unfinished run is not archived
    (copy,) = find_runs([tmp_path / "archive"])
    assert copy.finished
    assert not copy.video_path.exists()
    marker = json.loads(copy.marker_path.read_text())
    assert marker == {"run_id": "run-a", "source": str(tmp_path / "src" / "runs"), "video_bytes": 3}
    original = latency_report(find_runs([tmp_path / "src"]), searched=[tmp_path])
    archived = latency_report([copy], searched=[tmp_path])
    assert archived.summary["stages"] == original.summary["stages"]
    assert archived.summary["machine_p50"] == original.summary["machine_p50"]


def _llm(led: Ledger, stage: str, usage: Usage) -> None:
    from kit.llm.adapters.base import UsageRecord

    led.record(
        UsageRecord(
            provider="ollama",
            model="qwen3:8b",
            provider_model="qwen3:8b",
            usage=usage,
            request_id=None,
            latency_ms=10.0,
            metadata={"run_id": "r", "stage": stage},
            purpose="primary",
            streamed=False,
        )
    )


def test_tokens_per_stage_count_every_input_token_and_leave_media_out() -> None:
    from evals.latency import StageTokens

    led = ledger()  # one plot call of 1 / 1 tokens, media jobs
    _llm(led, "script", Usage(input_tokens=100, cache_read_tokens=40, output_tokens=30))
    _llm(led, "script", Usage(input_tokens=10, output_tokens=5))
    t = time_run(a_run().events, led.entries, run_id="r")
    assert t.tokens == {
        "plot": StageTokens(calls=1, input=1, output=1),
        "script": StageTokens(calls=2, input=150, output=35, cache_read=40),
    }
    assert t.total_tokens == StageTokens(calls=3, input=151, output=36, cache_read=40)
    assert len(t.llm_usage) == 3


def test_projection_prices_each_call_at_the_hosted_rate_without_caching() -> None:
    from evals.latency import hosted_chat_models, project_dollars
    from kit.llm.ledger import TokenCounts

    table = default_price_table()
    at = datetime(2026, 11, 28, tzinfo=UTC)
    hosted = {f"{h.provider}/{h.model}": h for h in hosted_chat_models(table, at)}
    assert "ollama/qwen3:8b" not in hosted  # a free provider is not projected
    assert not any(h.provider in {"diffusers", "ffmpeg"} for h in hosted.values())  # media
    haiku = hosted["anthropic/claude-haiku-5-5"]
    assert (haiku.input, haiku.output) == (Decimal("0.10"), Decimal("0.50"))
    calls = [TokenCounts(input=60_000, cache_read=40_000, output=10_000)]
    # 100,000 input tokens at $0.10 per 1M (cache reads priced as uncached) + 10,000 at $0.50
    assert project_dollars(calls, table, haiku, at) == Decimal("0.015")
    # per call: a call above 100,000 input tokens takes Haiku's long-context prices
    big = [TokenCounts(input=100_001, output=0)]
    assert project_dollars(big, table, haiku, at) == Decimal("0.0500005")


def test_the_report_has_tokens_and_a_labelled_projection(tmp_path: Path) -> None:
    _write_run(tmp_path / "a" / "runs", "run-a", finished=True)
    report = latency_report(find_runs([tmp_path]), searched=[tmp_path])
    titles = [t.title for t in report.tables]
    assert "LLM tokens per stage, per finished short (first pass)" in titles
    projection = next(t for t in report.tables if t.title.startswith("PROJECTION"))
    assert "not a measurement" in projection.title
    assert "Media is left out" in (projection.note or "")
    assert report.summary["tokens_per_short"]["input_p50"] == 1
    assert "anthropic/claude-haiku-5-5" in report.summary["projection_not_measured"]


def test_only_the_archive_writes_the_committed_report_name(tmp_path: Path) -> None:
    from evals.latency import ARCHIVE_DIR, report_subject, shown_path

    assert report_subject([ARCHIVE_DIR]) == "finished-runs"
    assert report_subject([Path("evals/datasets/finished-runs")]) == "finished-runs"
    assert report_subject([Path("runs")]) == "run-folders"
    assert report_subject([ARCHIVE_DIR, tmp_path]) == "run-folders"
    assert shown_path(ARCHIVE_DIR) == "evals/datasets/finished-runs"  # never absolute
    assert shown_path(tmp_path) == str(tmp_path)


def test_the_committed_report_matches_its_archive() -> None:
    """The committed report's headline numbers are what the archive gives today."""
    from evals.latency import ARCHIVE_DIR
    from evals.report import REPORTS_DIR

    committed = json.loads(
        (REPORTS_DIR / "latency-finished-runs-2026-11-27.json").read_text(encoding="utf-8")
    )
    now = latency_report(find_runs([ARCHIVE_DIR]), searched=[ARCHIVE_DIR])
    for key in ("finished_real", "machine_p50", "machine_p95", "stages", "tokens_per_short"):
        assert committed["summary"][key] == now.summary[key], key
