"""Cost ledger: every billed provider call as an immutable entry with tokens and money.

Use one :class:`Ledger` per process (or per batch of runs) and ``ledger.attach(model)``
where ``model`` is an adapter or a reliability wrapper / route / tier registry around
adapters; the adapter base class calls the ledger's hook once per provider call,
including the structured-output repair call and interrupted streams. Each
:class:`~kit.llm.adapters.base.UsageRecord` becomes a :class:`LedgerEntry` with tokens and
money by component, identity (provider, configured model, provider-reported model,
service tier), purpose, partial flag, timestamp, latency and **labels** copied from the
request metadata (``run_id``, ``stage``, ``agent`` and anything else).

Media charges
-------------
Media provider calls (images, video, speech, music) land in the same ledger, so run
totals, budgets (:func:`kit.runtime.ledger_meter`) and the cost summary include them.
The media job runner calls :meth:`Ledger.record_media` once per provider call with the
dollars the provider charged (priced per unit with :func:`kit.llm.pricing.media_cost`),
and once with **zero** dollars for every job served from the job table without calling
the provider (``purpose="cache_hit"``), so a run that was all cache hits shows its hits
and a $0 total in its own ledger. Media entries have no tokens; their money is the
``media`` cost component; :attr:`LedgerEntry.media` holds the media kind, job key and
output artifact. :attr:`Totals.calls` counts billed provider calls (LLM and media);
cache hits are counted separately in :attr:`Totals.cache_hits`.

File format: entries are written as format version 2 (version 1 had no media fields);
both versions load, and a version-1 entry reads as an LLM call with no media cost.

**Close the ledger** (``ledger.close()``, or ``with Ledger(...) as ledger:``): closing
detaches it, closes the sinks and releases the JSONL writer lock deterministically. A
ledger that is still attached to an adapter is kept alive by that adapter, so without
``close()`` its file lock is only released when the garbage collector frees both.

Recording never fails a paid call
---------------------------------
By the time a usage record arrives the call has been paid for, so the ledger's hook does
not raise for pricing or persistence problems (it is also never the reason another usage
hook, such as a budget enforcer, misses a record). Both are made loud instead:

* **Unknown price.** Calls are priced with the price table (:mod:`kit.llm.pricing`) on the
  call's UTC date, keyed on the *configured* model. :func:`~kit.llm.pricing.require_prices`
  at boot should make a miss impossible, so a miss here is a bug. It never becomes a
  silent $0: the entry keeps its tokens with ``cost=None`` and ``cost_error`` set, an ERROR
  is logged, totals count it in ``unknown_cost_calls`` (``Totals.cost_complete`` is False)
  and the summary says the dollar total is a lower bound. With
  ``on_unknown_price="raise"`` (for tests and strict runs) the ledger additionally raises
  :class:`UnpricedCallsError` from :meth:`Ledger.check_priced` and from :meth:`Ledger.close`
  (after the sinks are closed), so a test that closes its ledger fails loudly. It does not
  raise from the hook itself: that would stop the adapter from calling the hooks
  registered after the ledger.
* **Sink failure.** An entry is committed in memory (and counted in every total) *before*
  it is written to the sinks. A sink that raises is logged at ERROR with the exception;
  the ledger becomes ``degraded`` (:attr:`Ledger.sink_failures`), the entry is counted in
  ``Totals.unpersisted_calls`` and the summary warns about it. Later entries are still
  offered to the failed sink, and the persisted file stays loadable (see
  :class:`JsonlSink`). Writes after ``close()`` and writes from a forked child through an
  inherited ledger fail the same way.

Exactly once
------------
The adapter emits one record per billed call. :meth:`Ledger.attach` puts at most one hook
of the ledger on each adapter, however many objects around it are attached (or how often
the same one is), so no call is counted twice. Partial (interrupted-stream) usage is
recorded with ``partial=True``; the provider may bill more than was reported.

Running totals
--------------
Totals overall, per run, per stage, per (run, stage) and per value of each label key
named in ``index_labels`` (e.g. ``Ledger(index_labels=("invocation_id",))``, read with
``ledger.totals(label=("invocation_id", value))``) are maintained incrementally and
rebuilt on restore, so :meth:`Ledger.totals` is O(1): a budget enforcer can read them
after every call. Each indexed value costs one small accumulator for the ledger's
lifetime.
:meth:`Ledger.group_by` aggregates over entries on demand. All money arithmetic uses
:data:`kit.llm.pricing.MONEY_CONTEXT`, independent of the thread's decimal context.

Grouping is by the *configured* model id: an alias and its canonical id are separate
groups (``entry.cost.model`` holds the canonical id of the price used).

Memory and lifetime
-------------------
A ledger keeps every entry it recorded (or restored) in memory, plus small per-run and
per-stage accumulators; persist through a sink. Attaching does not keep an adapter (or
wrapper) alive: the adapter holds the ledger's hook, the ledger only weak references
(an adapter that is garbage-collected drops its hook with it).

Concurrency
-----------
``record`` is synchronous and serialised by a lock, so the ledger is safe to share
between threads and between tasks on any event loop. Sinks are written under the same
lock, in record order, on the caller's thread (the event loop, for adapter hooks).

Sinks
-----
A :class:`LedgerSink` is ``open(existing_ok=...)``, ``write(entry)`` and ``close()``;
:class:`ReloadableSink` adds ``load()`` so :meth:`Ledger.restore` can continue a persisted
ledger. **Contract for any sink:** ``write`` must have stored the entry durably when it
returns (the ledger counts it as persisted), and it must return quickly because it runs
on the event loop under the ledger lock. A slow sink (e.g. a future Postgres sink) does
its own buffering or background writing and reports what it could not store by raising
from a later ``write`` or ``close``.

A ledger opens its sinks when it is built. A fresh ledger requires empty sinks (appending
a new ledger's numbering to an old file would mix two ledgers silently); a restored one
opens its sink *before* loading it. :class:`JsonlSink` takes an exclusive writer lock on
open, so a second writer on the same file (e.g. a stale worker during a resume) fails at
``Ledger(...)`` / :meth:`Ledger.restore` with a clear error, and a resume can never load a
snapshot that a still-running writer is extending.
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import threading
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import IO, Any, Literal, Protocol, Self, runtime_checkable

from kit.llm.adapters.base import UsageRecord
from kit.llm.pricing import (
    MONEY_CONTEXT,
    ComponentCosts,
    CostBreakdown,
    PriceTable,
    PricingError,
    default_price_table,
)
from kit.llm.retry import leaf_models
from kit.llm.types import Usage

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None

__all__ = [
    "JsonlSink",
    "Ledger",
    "LedgerEntry",
    "LedgerError",
    "LedgerSink",
    "MediaInfo",
    "MemorySink",
    "ReloadableSink",
    "SinkFailure",
    "TokenCounts",
    "Totals",
    "UnpricedCallsError",
]

log = logging.getLogger(__name__)

RUN_LABEL = "run_id"
STAGE_LABEL = "stage"
AGENT_LABEL = "agent"

ENTRY_FORMAT_VERSION = 2
_READABLE_FORMATS = frozenset({1, 2})
"""Version 1: LLM calls only. Version 2 adds the ``media`` field and cost component."""

MEDIA_PURPOSE = "media"
"""``LedgerEntry.purpose`` of a media provider call."""
CACHE_HIT_PURPOSE = "cache_hit"
"""``LedgerEntry.purpose`` of a media job served from the job table (zero cost)."""


class LedgerError(Exception):
    """Ledger misuse or a corrupt persisted ledger."""


class UnpricedCallsError(PricingError):
    """Raised by :meth:`Ledger.check_priced` (and ``close`` in ``"raise"`` mode) when some
    recorded calls could not be priced. ``entries`` lists them."""

    def __init__(self, entries: Sequence[LedgerEntry]) -> None:
        self.entries = list(entries)
        lines = "\n".join(f"  - seq {e.seq}: {e.cost_error}" for e in self.entries[:20])
        more = f"\n  ... and {len(self.entries) - 20} more" if len(self.entries) > 20 else ""
        super().__init__(f"{len(self.entries)} recorded call(s) have no price:\n{lines}{more}")


# =========================================================================== entries


@dataclass(frozen=True)
class TokenCounts:
    """Token counts by component (same meaning as :class:`~kit.llm.types.Usage`:
    ``input`` excludes cache, ``output`` includes ``reasoning``)."""

    input: int = 0
    cache_read: int = 0
    cache_write: int = 0
    cache_write_long: int = 0
    output: int = 0
    reasoning: int = 0

    @classmethod
    def from_usage(cls, u: Usage) -> TokenCounts:
        return cls(
            input=u.input_tokens,
            cache_read=u.cache_read_tokens,
            cache_write=u.cache_write_tokens,
            cache_write_long=u.cache_write_long_tokens,
            output=u.output_tokens,
            reasoning=u.reasoning_tokens,
        )

    def as_usage(self) -> Usage:
        return Usage(
            input_tokens=self.input,
            cache_read_tokens=self.cache_read,
            cache_write_tokens=self.cache_write,
            cache_write_long_tokens=self.cache_write_long,
            output_tokens=self.output,
            reasoning_tokens=self.reasoning,
        )

    @property
    def total_input(self) -> int:
        return self.input + self.cache_read + self.cache_write + self.cache_write_long

    @property
    def total(self) -> int:
        return self.total_input + self.output

    def __add__(self, other: TokenCounts) -> TokenCounts:
        return TokenCounts(
            **{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)}
        )

    def as_dict(self) -> dict[str, int]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class MediaInfo:
    """What a media entry was for (see "Media charges" in the module docstring)."""

    kind: str
    """``image``, ``video``, ``tts`` or ``music``."""
    job_key: str
    """The media job's key (hash of the canonical request)."""
    artifact: str | None = None
    """sha256 of the output in the artifact store (None if not stored)."""

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "job_key": self.job_key, "artifact": self.artifact}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> MediaInfo:
        return cls(kind=data["kind"], job_key=data["job_key"], artifact=data.get("artifact"))


@dataclass(frozen=True)
class LedgerEntry:
    """One billed provider call (LLM or media), or one zero-cost media cache hit.
    Immutable."""

    seq: int
    """Number assigned by the ledger that recorded it, increasing in record order. A
    restored ledger continues after the highest loaded ``seq``; persisted files are read
    in file order and need not be contiguous (a failed sink write leaves a gap)."""
    at: datetime
    provider: str
    model: str
    """Configured model id (what was priced)."""
    provider_model: str
    """Model id the provider reported."""
    service_tier: str
    purpose: str
    """LLM calls: ``primary`` or ``repair`` (structured-output repair call). Media:
    ``media`` (a provider call) or ``cache_hit`` (served from the job table, $0)."""
    streamed: bool
    partial: bool
    """Interrupted / abandoned stream: tokens are what was reported so far."""
    request_id: str | None
    latency_ms: float | None
    tokens: TokenCounts
    cost: CostBreakdown | None
    """None = the call could not be priced (see ``cost_error``); never a silent zero."""
    cost_error: str | None
    labels: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    """Request metadata (``run_id``, ``stage``, ``agent``, ...), read-only."""
    media: MediaInfo | None = None
    """Set for media entries (``purpose`` ``media`` / ``cache_hit``), None for LLM calls."""

    @property
    def cache_hit(self) -> bool:
        return self.purpose == CACHE_HIT_PURPOSE

    @property
    def run_id(self) -> str | None:
        return self.labels.get(RUN_LABEL)

    @property
    def stage(self) -> str | None:
        return self.labels.get(STAGE_LABEL)

    @property
    def agent(self) -> str | None:
        return self.labels.get(AGENT_LABEL)

    @property
    def cost_known(self) -> bool:
        return self.cost is not None

    @property
    def cost_total(self) -> Decimal | None:
        return self.cost.total if self.cost is not None else None

    def __hash__(self) -> int:
        # frozen and hashable: the labels mapping is hashed as its sorted items
        return hash(
            (
                self.seq,
                self.at,
                self.provider,
                self.model,
                self.provider_model,
                self.service_tier,
                self.purpose,
                self.streamed,
                self.partial,
                self.request_id,
                self.latency_ms,
                self.tokens,
                self.cost,
                self.cost_error,
                tuple(sorted(self.labels.items())),
                self.media,
            )
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "v": ENTRY_FORMAT_VERSION,
            "seq": self.seq,
            "at": self.at.isoformat(),
            "provider": self.provider,
            "model": self.model,
            "provider_model": self.provider_model,
            "service_tier": self.service_tier,
            "purpose": self.purpose,
            "streamed": self.streamed,
            "partial": self.partial,
            "request_id": self.request_id,
            "latency_ms": self.latency_ms,
            "tokens": self.tokens.as_dict(),
            "cost": self.cost.as_dict() if self.cost is not None else None,
            "cost_error": self.cost_error,
            "labels": dict(self.labels),
            "media": self.media.to_json() if self.media is not None else None,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> LedgerEntry:
        if data.get("v") not in _READABLE_FORMATS:
            raise LedgerError(f"unsupported ledger entry format {data.get('v')!r}")
        cost = data.get("cost")
        media = data.get("media")
        return cls(
            seq=int(data["seq"]),
            at=datetime.fromisoformat(data["at"]),
            provider=data["provider"],
            model=data["model"],
            provider_model=data["provider_model"],
            service_tier=data["service_tier"],
            purpose=data["purpose"],
            streamed=bool(data["streamed"]),
            partial=bool(data["partial"]),
            request_id=data.get("request_id"),
            latency_ms=data.get("latency_ms"),
            tokens=TokenCounts(**data["tokens"]),
            cost=CostBreakdown.from_dict(cost) if cost is not None else None,
            cost_error=data.get("cost_error"),
            labels=MappingProxyType(dict(data.get("labels") or {})),
            media=MediaInfo.from_json(media) if media is not None else None,
        )


def _entry_line(entry: LedgerEntry) -> str:
    return json.dumps(entry.to_json(), sort_keys=True, separators=(",", ":")) + "\n"


def _parse_line(line: str | bytes) -> LedgerEntry:
    return LedgerEntry.from_json(json.loads(line))


# =========================================================================== totals


@dataclass(frozen=True)
class Totals:
    """Aggregate over a set of entries. ``cost`` sums only entries with a known cost; check
    ``cost_complete`` before trusting it as the full spend."""

    calls: int = 0
    """Billed provider calls (LLM and media); media cache hits are not calls."""
    cache_hits: int = 0
    """Media jobs served from the job table at $0 (``purpose="cache_hit"``)."""
    media_calls: int = 0
    """Media provider calls (part of ``calls``)."""
    repair_calls: int = 0
    partial_calls: int = 0
    unknown_cost_calls: int = 0
    unpersisted_calls: int = 0
    """Entries that at least one sink reported it failed to store (they are counted here
    anyway). Conservative: a write can fail after the line reached the file (e.g. the
    ``fsync`` failed), so the stored ledger may hold more than this suggests; on
    restore the file is the truth."""
    tokens: TokenCounts = field(default_factory=TokenCounts)
    cost: ComponentCosts = field(default_factory=ComponentCosts)
    unpriced_models: tuple[str, ...] = ()
    """``provider/model`` of entries with unknown cost."""
    latency_ms: float = 0.0
    """Sum of call latencies."""

    @property
    def cost_total(self) -> Decimal:
        return self.cost.total

    @property
    def cost_complete(self) -> bool:
        return self.unknown_cost_calls == 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "media_calls": self.media_calls,
            "repair_calls": self.repair_calls,
            "partial_calls": self.partial_calls,
            "unknown_cost_calls": self.unknown_cost_calls,
            "unpersisted_calls": self.unpersisted_calls,
            "cost_complete": self.cost_complete,
            "unpriced_models": list(self.unpriced_models),
            "tokens": self.tokens.as_dict(),
            "cost": self.cost.as_dict(),
            "latency_ms": self.latency_ms,
        }


class _Acc:
    """Mutable accumulator behind the O(1) running totals."""

    __slots__ = (
        "cache_hits",
        "calls",
        "cost",
        "latency",
        "media",
        "partial",
        "repair",
        "tokens",
        "unknown",
        "unpersisted",
        "unpriced",
    )

    def __init__(self) -> None:
        self.calls = 0
        self.cache_hits = 0
        self.media = 0
        self.repair = 0
        self.partial = 0
        self.unknown = 0
        self.unpersisted = 0
        self.tokens = TokenCounts()
        self.cost = ComponentCosts()
        self.unpriced: dict[str, None] = {}
        self.latency = 0.0

    def add(self, e: LedgerEntry, *, unpersisted: bool = False) -> None:
        hit = e.purpose == CACHE_HIT_PURPOSE
        self.calls += not hit
        self.cache_hits += hit
        self.media += e.purpose == MEDIA_PURPOSE
        self.repair += e.purpose == "repair"
        self.partial += e.partial
        self.unpersisted += unpersisted
        self.tokens = self.tokens + e.tokens
        self.latency += e.latency_ms or 0.0
        if e.cost is None:
            self.unknown += 1
            self.unpriced.setdefault(f"{e.provider}/{e.model}")
        else:
            self.cost = self.cost + e.cost.components  # MONEY_CONTEXT arithmetic

    def snapshot(self) -> Totals:
        return Totals(
            calls=self.calls,
            cache_hits=self.cache_hits,
            media_calls=self.media,
            repair_calls=self.repair,
            partial_calls=self.partial,
            unknown_cost_calls=self.unknown,
            unpersisted_calls=self.unpersisted,
            tokens=self.tokens,
            cost=self.cost,
            unpriced_models=tuple(self.unpriced),
            latency_ms=self.latency,
        )


def _totals_of(entries: Iterable[LedgerEntry], unpersisted: frozenset[int]) -> Totals:
    acc = _Acc()
    for e in entries:
        acc.add(e, unpersisted=e.seq in unpersisted)
    return acc.snapshot()


# =========================================================================== sinks


@runtime_checkable
class LedgerSink(Protocol):
    """Where entries are persisted (see the module docstring for the contract).

    ``open`` is called once when the ledger is built: with ``existing_ok=False`` it must
    raise :class:`LedgerError` if the sink already holds entries. ``write`` is called
    under the ledger lock, in order, and must be durable on return and fast; an exception
    from it is caught and reported by the ledger. After ``close`` a ``write`` must raise.
    """

    def open(self, *, existing_ok: bool = False) -> None: ...

    def write(self, entry: LedgerEntry) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class ReloadableSink(LedgerSink, Protocol):
    """A sink that can return what it holds (for :meth:`Ledger.restore`)."""

    def load(self) -> list[LedgerEntry]: ...


@dataclass(frozen=True)
class SinkFailure:
    """One failed sink write."""

    sink: str
    seq: int
    error: str
    at: datetime


class MemorySink:
    """Keeps entries in a list (tests, or handing entries to something else)."""

    def __init__(self, entries: Iterable[LedgerEntry] = ()) -> None:
        self.entries: list[LedgerEntry] = list(entries)
        self._closed = False

    def open(self, *, existing_ok: bool = False) -> None:
        if self.entries and not existing_ok:
            raise LedgerError(
                f"{self!r} already holds ledger entries; continue it with "
                "Ledger.restore(sink) (or use an empty sink)"
            )
        self._closed = False

    def write(self, entry: LedgerEntry) -> None:
        if self._closed:
            raise LedgerError(f"{self!r} is closed")
        self.entries.append(entry)

    def load(self) -> list[LedgerEntry]:
        return list(self.entries)

    def close(self) -> None:
        self._closed = True

    def __repr__(self) -> str:
        return f"MemorySink({len(self.entries)} entries)"


_TAIL_CHUNK = 8192
_OPEN_JSONL_SINKS: weakref.WeakSet[JsonlSink] = weakref.WeakSet()


def _lock_exclusive(fh: IO[bytes], path: Path) -> None:
    """Exclusive, non-blocking advisory lock (POSIX ``flock``) on an open file."""
    if fcntl is None:  # pragma: no cover - non-POSIX
        raise LedgerError(
            f"cannot lock {path}: no flock on this platform; pass "
            "JsonlSink(path, lock=False) if you guarantee a single writer yourself"
        )
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise LedgerError(
            f"{path} is locked by another ledger writer (another process, or another "
            "JsonlSink on the same file, still has it open; find it with "
            f"`fuser {path}` or `lsof {path}`). Only one writer per file: stop a stale "
            "worker before resuming."
        ) from None
    except OSError as exc:
        if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):  # pragma: no cover - see above
            raise
        raise LedgerError(
            f"cannot lock {path}: {exc} (the filesystem may not support flock); pass "
            "JsonlSink(path, lock=False) if you guarantee a single writer yourself"
        ) from exc


class JsonlSink:
    """Append-only JSON-lines file, one entry per line, written with one unbuffered
    ``write`` per entry.

    * **One writer per file.** :meth:`open` takes an exclusive advisory lock (``flock``)
      *first*, then checks / repairs the file, so a ledger restored from it loads a
      snapshot no other writer is extending. A second writer, in this process or another
      (e.g. a stale worker still alive during a resume), gets a :class:`LedgerError`
      naming ``fuser`` / ``lsof`` to find it. ``lock=False`` opts out (for filesystems
      without ``flock``; you then guarantee a single writer). Readers (:meth:`load`) do
      not lock.
    * **Fresh vs continued.** ``open(existing_ok=False)`` (what a fresh :class:`Ledger`
      does) refuses a non-empty file; :meth:`Ledger.restore` opens with
      ``existing_ok=True`` and then loads.
    * **Closed means closed.** After :meth:`close` (which releases the lock), ``write``
      raises instead of reopening the file; only an explicit :meth:`open` reopens.
    * **Fork.** A forked child does not write through an inherited sink: at fork the
      child's copy of the descriptor is closed (so it does not keep the parent's lock)
      and its writes raise; the child opens its own sink (and lock) if it must write.
    * **Crash safety.** Each entry is one ``write()`` of a full line on an ``O_APPEND``
      descriptor (and ``os.fsync`` with ``fsync=True``). A crash, failed or short write
      can leave a final line without its newline. :meth:`load` keeps it if it is a
      complete entry and skips it (with a warning) if it is torn, including one cut
      inside a multi-byte character. Before the next append the sink repairs the tail the
      same way (completes a whole final entry with its newline, or cuts off a torn one).
      The repair reads only the last line (seeking from the end). A malformed *complete*
      line in the middle is corruption and :meth:`load` raises :class:`LedgerError`.
    """

    def __init__(self, path: str | Path, *, fsync: bool = False, lock: bool = True) -> None:
        self.path = Path(path)
        self.fsync = fsync
        self.lock = lock
        self._fh: IO[bytes] | None = None
        self._pid: int | None = None
        self._needs_repair = False
        self._closed = False
        self._inherited = False

    def __repr__(self) -> str:
        return f"JsonlSink({str(self.path)!r})"

    def is_empty(self) -> bool:
        try:
            return self.path.stat().st_size == 0
        except FileNotFoundError:
            return True

    def open(self, *, existing_ok: bool = False) -> None:
        """Take the writer lock, then (unless ``existing_ok``) require an empty file, then
        repair a torn tail. Idempotent while open."""
        if self._fh is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.path.open("ab", buffering=0)
        try:
            if self.lock:
                _lock_exclusive(fh, self.path)
            if not existing_ok and not self.is_empty():
                raise LedgerError(
                    f"{self.path} already holds ledger entries; continue it with "
                    "Ledger.restore(JsonlSink(path)) or write to a new file"
                )
            self._repair_tail()
        except BaseException:
            fh.close()
            raise
        self._fh = fh
        self._pid = os.getpid()
        self._needs_repair = False
        self._closed = False
        self._inherited = False
        _OPEN_JSONL_SINKS.add(self)

    def _repair_tail(self) -> None:
        with self.path.open("r+b") as fh:
            size = fh.seek(0, os.SEEK_END)
            if size == 0:
                return
            fh.seek(size - 1)
            if fh.read(1) == b"\n":
                return
            start, pos = 0, size
            while pos > 0:
                step = min(_TAIL_CHUNK, pos)
                pos -= step
                fh.seek(pos)
                cut = fh.read(step).rfind(b"\n")
                if cut >= 0:
                    start = pos + cut + 1
                    break
            fh.seek(start)
            tail = fh.read(size - start)
            try:
                _parse_line(tail)
            except (ValueError, KeyError, TypeError, LedgerError):
                log.warning(
                    "ledger %s: dropping a torn final line (%d bytes) left by an interrupted write",
                    self.path,
                    len(tail),
                )
                fh.truncate(start)
            else:
                log.warning(
                    "ledger %s: completing a final entry that lacked its newline", self.path
                )
                fh.seek(size)
                fh.write(b"\n")

    def write(self, entry: LedgerEntry) -> None:
        fh = self._fh
        if self._inherited or (fh is not None and self._pid != os.getpid()):
            raise LedgerError(
                f"{self!r} was inherited across fork; the child must open its own ledger"
            )
        if fh is None:
            state = "closed" if self._closed else "not open"
            raise LedgerError(f"{self!r} is {state}; nothing written")
        if self._needs_repair:
            self._repair_tail()
            self._needs_repair = False
        data = _entry_line(entry).encode("utf-8")
        try:
            written = fh.write(data)
            if written != len(data):
                raise OSError(f"short write to {self.path}: {written} of {len(data)} bytes")
            if self.fsync:
                os.fsync(fh.fileno())
        except BaseException:
            self._needs_repair = True  # the next write fixes a partial line first
            raise

    def load(self) -> list[LedgerEntry]:
        """Entries in file order (a trailing torn line is skipped with a warning)."""
        out: list[LedgerEntry] = []
        if not self.path.exists():
            return out
        with self.path.open("rb") as fh:
            last: tuple[int, bytes] | None = None
            for n, line in enumerate(fh, start=1):
                if not line.endswith(b"\n"):  # only the final line can lack it
                    last = (n, line)
                    break
                if not line.strip():
                    continue
                try:
                    out.append(_parse_line(line))
                except (ValueError, KeyError, TypeError, LedgerError) as exc:
                    raise LedgerError(f"{self.path}:{n}: corrupt ledger line: {exc}") from None
        if last is not None and last[1].strip():
            try:
                out.append(_parse_line(last[1]))
            except (ValueError, KeyError, TypeError, LedgerError):
                log.warning(
                    "ledger %s: ignoring a torn final line (interrupted write): %.80r",
                    self.path,
                    last[1],
                )
        return out

    def close(self) -> None:
        """Close the file and release the writer lock; later writes raise."""
        self._closed = True
        _OPEN_JSONL_SINKS.discard(self)
        if self._fh is not None:
            fh, self._fh = self._fh, None
            fh.close()

    def _after_fork_in_child(self) -> None:
        fh, self._fh = self._fh, None
        if fh is not None:
            with contextlib.suppress(OSError):
                fh.close()  # the child's descriptor only; the parent keeps its lock
        self._closed = True
        self._inherited = True


def _disable_inherited_sinks() -> None:
    for sink in list(_OPEN_JSONL_SINKS):
        sink._after_fork_in_child()
    _OPEN_JSONL_SINKS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_disable_inherited_sinks)


# =========================================================================== the ledger


_FIELD_KEYS = frozenset(
    {"provider", "model", "provider_model", "service_tier", "purpose", "streamed", "partial"}
)
_LABEL_KEYS = {"run": RUN_LABEL, "run_id": RUN_LABEL, "stage": STAGE_LABEL, "agent": AGENT_LABEL}
_LABEL_PREFIX = "label:"


def _key_getter(key: str) -> Callable[[LedgerEntry], Any]:
    if key in _FIELD_KEYS:
        return lambda e: getattr(e, key)
    label = _LABEL_KEYS.get(key)
    if label is None and key.startswith(_LABEL_PREFIX) and len(key) > len(_LABEL_PREFIX):
        label = key[len(_LABEL_PREFIX) :]
    if label is None:
        allowed = sorted(_FIELD_KEYS | set(_LABEL_KEYS))
        raise ValueError(
            f"unknown group_by key {key!r}; use one of {allowed} or 'label:<metadata key>'"
        )
    name = label
    return lambda e: e.labels.get(name)


class _LeafHook:
    """The hook an adapter holds (one per adapter per ledger).

    It references the ledger and the adapter strongly; the ledger references it only
    weakly. So attaching never keeps an adapter alive (adapter <-> hook is a plain
    cycle), and while this hook exists its adapter is alive and the adapter's ``id()``
    cannot be reused. ``users`` counts the live ``attach()`` calls sharing it.
    """

    __slots__ = ("__weakref__", "active", "leaf", "ledger", "remove", "users")

    def __init__(self, ledger: Ledger, leaf: object) -> None:
        self.ledger = ledger
        self.leaf = leaf
        self.active = True
        self.users = 0
        self.remove: Callable[[], None] | None = None

    def __call__(self, record: UsageRecord) -> None:
        if self.active:
            self.ledger.record(record)

    def detach(self) -> None:
        self.active = False
        remove, self.remove = self.remove, None
        if remove is not None:
            with contextlib.suppress(ValueError):  # already removed from the adapter
                remove()


class Ledger:
    """Records usage hooks as priced entries; see the module docstring."""

    def __init__(
        self,
        *,
        table: PriceTable | None = None,
        sinks: Sequence[LedgerSink] = (),
        on_unknown_price: Literal["flag", "raise"] = "flag",
        entries: Iterable[LedgerEntry] = (),
        index_labels: Iterable[str] = (),
    ) -> None:
        self.table = table if table is not None else default_price_table()
        self.index_labels: frozenset[str] = frozenset(index_labels)
        """Label keys with O(1) running totals per value (``totals(label=(key, value))``)."""
        self.currency = self.table.currency
        self.on_unknown_price = on_unknown_price
        self._lock = threading.RLock()
        self._sinks: list[LedgerSink] = []
        self._entries: list[LedgerEntry] = []
        self._total = _Acc()
        self._by_run: dict[str, _Acc] = {}
        self._by_stage: dict[str, _Acc] = {}
        self._by_run_stage: dict[tuple[str, str], _Acc] = {}
        self._by_label: dict[tuple[str, str], _Acc] = {}
        self._leaf_hooks: dict[int, weakref.ref[_LeafHook]] = {}
        self._unpersisted: set[int] = set()
        self._sink_failures: list[SinkFailure] = []
        self._next_seq = 0
        for e in entries:
            if e.cost is not None and e.cost.currency != self.currency:
                raise LedgerError(
                    f"entry {e.seq} is in {e.cost.currency}, the ledger in {self.currency}"
                )
            self._add(e)
            self._next_seq = max(self._next_seq, e.seq + 1)
        _open_all(sinks, existing_ok=False)
        self._sinks.extend(sinks)

    # ------------------------------------------------------------------ construction

    @classmethod
    def restore(
        cls,
        sink: ReloadableSink,
        *,
        table: PriceTable | None = None,
        extra_sinks: Sequence[LedgerSink] = (),
        on_unknown_price: Literal["flag", "raise"] = "flag",
        index_labels: Iterable[str] = (),
    ) -> Ledger:
        """A ledger holding everything ``sink`` already has (in its stored order), that
        keeps writing to it (e.g. resuming a run after a crash: earlier charges stay
        counted). The sink is opened (for :class:`JsonlSink`: locked) *before* it is
        loaded. New entries are numbered after the highest loaded ``seq``."""
        sink.open(existing_ok=True)
        try:
            ledger = cls(
                table=table,
                sinks=extra_sinks,
                on_unknown_price=on_unknown_price,
                entries=sink.load(),
                index_labels=index_labels,
            )
        except BaseException:
            sink.close()
            raise
        ledger._sinks.insert(0, sink)
        return ledger

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------------ recording

    def attach(self, model: object) -> Callable[[], None]:
        """Record the usage of ``model``: an adapter, or a wrapper / route / tier registry
        (the hook goes on each distinct adapter underneath, found with
        :func:`kit.llm.retry.leaf_models`). Returns a function that detaches.

        Each adapter carries at most one hook of this ledger, shared by every ``attach``
        that reaches it, so attaching the same object again, or another object around the
        same adapters (e.g. a new per-run wrapper), never counts a call twice. Attaching
        again after adapters were added (e.g. ``TierRegistry.register``) hooks the new
        ones. A hook stays until every ``attach`` using it was detached, or the ledger is
        closed. The ledger keeps no strong reference to what it is attached to.
        """
        leaves = leaf_models(model)
        unusable = [x for x in leaves if not callable(getattr(x, "add_usage_hook", None))]
        if unusable:
            raise TypeError(f"cannot attach a ledger: {unusable!r} have no add_usage_hook")
        hooks: list[weakref.ref[_LeafHook]] = []
        with self._lock:
            for leaf in leaves:
                hook = self._live_leaf_hook(leaf)
                if hook is None:
                    hook = _LeafHook(self, leaf)
                    hook.remove = leaf.add_usage_hook(hook)
                    self._leaf_hooks[id(leaf)] = weakref.ref(
                        hook, _forget_in(self._leaf_hooks, id(leaf))
                    )
                hook.users += 1
                hooks.append(weakref.ref(hook))
        detached = False

        def detach() -> None:
            nonlocal detached
            to_remove: list[_LeafHook] = []
            with self._lock:
                if detached:
                    return
                detached = True
                for ref in hooks:
                    hook = ref()
                    if hook is not None and hook.active:
                        hook.users -= 1
                        if hook.users <= 0:
                            hook.active = False
                            to_remove.append(hook)
            for hook in to_remove:
                hook.detach()

        return detach

    def _live_leaf_hook(self, leaf: object) -> _LeafHook | None:
        ref = self._leaf_hooks.get(id(leaf))
        hook = ref() if ref is not None else None
        if hook is not None and hook.active and hook.leaf is leaf:
            return hook
        return None

    @property
    def attached_count(self) -> int:
        """Adapters this ledger currently has a live hook on."""
        with self._lock:
            return sum(1 for r in self._leaf_hooks.values() if (h := r()) is not None and h.active)

    def record(self, record: UsageRecord) -> LedgerEntry:
        """Turn one usage record into an entry. Never raises for pricing or sink problems
        (see module docstring)."""
        cost: CostBreakdown | None = None
        error: PricingError | None = None
        try:
            cost = self.table.cost(
                record.usage,
                provider=record.provider,
                model=record.model,
                at=record.at,
                service_tier=record.service_tier,
            )
        except PricingError as exc:
            error = exc
        with self._lock:
            entry = LedgerEntry(
                seq=self._next_seq,
                at=record.at,
                provider=record.provider,
                model=record.model,
                provider_model=record.provider_model,
                service_tier=record.service_tier,
                purpose=record.purpose,
                streamed=record.streamed,
                partial=record.partial,
                request_id=record.request_id,
                latency_ms=record.latency_ms,
                tokens=TokenCounts.from_usage(record.usage),
                cost=cost,
                cost_error=str(error) if error is not None else None,
                labels=MappingProxyType(dict(record.metadata)),
            )
            self._next_seq += 1
            self._add(entry)  # committed and counted before any sink sees it
            for sink in self._sinks:
                try:
                    sink.write(entry)
                except Exception as exc:  # noqa: BLE001 - reported; never fails a paid call
                    self._sink_failed(sink, entry, exc)
        if error is not None:
            log.error(
                "UNKNOWN COST for %s/%s (entry %d, run %s): %s; tokens recorded, dollars "
                "missing from totals",
                record.provider,
                record.model,
                entry.seq,
                entry.run_id,
                error,
            )
        return entry

    def record_media(
        self,
        *,
        provider: str,
        model: str,
        kind: str,
        job_key: str,
        cost: Decimal,
        cache_hit: bool = False,
        model_version: str = "",
        artifact: str | None = None,
        labels: Mapping[str, str] | None = None,
        latency_ms: float | None = None,
        request_id: str | None = None,
        at: datetime | None = None,
    ) -> LedgerEntry:
        """Record one media provider call that cost ``cost`` (in the ledger's currency,
        as the provider priced it), or with ``cache_hit=True`` a media job served from the
        job table (``cost`` must then be zero). ``labels`` are the attribution labels
        (``run_id``, ``stage``, ...), as ``Request.metadata`` is for LLM calls.

        Raises ``TypeError`` / ``ValueError`` for a cost that is not a finite,
        non-negative ``Decimal`` (or a non-zero cache hit) before anything is recorded:
        that is a bug in the caller. Sink failures are handled as for :meth:`record`.
        """
        if not isinstance(cost, Decimal):
            raise TypeError(f"media cost must be a Decimal, got {type(cost).__name__}")
        if not cost.is_finite() or cost < 0:
            raise ValueError(f"media cost must be finite and non-negative, got {cost}")
        if cache_hit and cost != 0:
            raise ValueError(f"a cache hit costs nothing, got {cost}")
        breakdown = CostBreakdown(
            components=ComponentCosts(media=cost),
            currency=self.currency,
            provider=provider,
            model=model,
            service_tier="standard",
            effective_from=None,
        )
        with self._lock:
            entry = LedgerEntry(
                seq=self._next_seq,
                at=at or datetime.now(UTC),
                provider=provider,
                model=model,
                provider_model=model_version or model,
                service_tier="standard",
                purpose=CACHE_HIT_PURPOSE if cache_hit else MEDIA_PURPOSE,
                streamed=False,
                partial=False,
                request_id=request_id,
                latency_ms=latency_ms,
                tokens=TokenCounts(),
                cost=breakdown,
                cost_error=None,
                labels=MappingProxyType(dict(labels or {})),
                media=MediaInfo(kind=kind, job_key=job_key, artifact=artifact),
            )
            self._next_seq += 1
            self._add(entry)
            for sink in self._sinks:
                try:
                    sink.write(entry)
                except Exception as exc:  # noqa: BLE001 - reported; never fails a paid call
                    self._sink_failed(sink, entry, exc)
        return entry

    def _accs(self, e: LedgerEntry) -> list[_Acc]:
        accs = [self._total]
        run, stage = e.run_id, e.stage
        if run is not None:
            accs.append(self._by_run.setdefault(run, _Acc()))
        if stage is not None:
            accs.append(self._by_stage.setdefault(stage, _Acc()))
        if run is not None and stage is not None:
            accs.append(self._by_run_stage.setdefault((run, stage), _Acc()))
        for key in self.index_labels:
            value = e.labels.get(key)
            if value is not None:
                accs.append(self._by_label.setdefault((key, value), _Acc()))
        return accs

    def _add(self, e: LedgerEntry) -> None:
        self._entries.append(e)
        for acc in self._accs(e):
            acc.add(e)

    def _sink_failed(self, sink: object, entry: LedgerEntry, exc: BaseException) -> None:
        log.error(
            "LEDGER SINK FAILURE: %r could not store entry %d (run %s): %r; the entry is "
            "kept in memory and counted, but is missing from that sink",
            sink,
            entry.seq,
            entry.run_id,
            exc,
            exc_info=exc,
        )
        with self._lock:
            self._sink_failures.append(
                SinkFailure(sink=repr(sink), seq=entry.seq, error=repr(exc), at=datetime.now(UTC))
            )
            if entry.seq not in self._unpersisted:
                self._unpersisted.add(entry.seq)
                for acc in self._accs(entry):
                    acc.unpersisted += 1

    # ------------------------------------------------------------------ lifecycle

    def close(self) -> None:
        """Detach from every adapter and close the sinks (releasing file locks). Later
        records are still counted in memory but reported as sink failures. In ``"raise"``
        mode, then raise :class:`UnpricedCallsError` if any recorded call has no price."""
        with self._lock:
            hooks = [h for r in self._leaf_hooks.values() if (h := r()) is not None]
            self._leaf_hooks.clear()
        for hook in hooks:
            hook.detach()
        for sink in list(self._sinks):
            try:
                sink.close()
            except Exception as exc:  # keep closing the others
                log.error("ledger sink %r failed to close: %r", sink, exc, exc_info=exc)
        if self.on_unknown_price == "raise":
            self.check_priced()

    def check_priced(self) -> None:
        """Raise :class:`UnpricedCallsError` if any recorded call has unknown cost."""
        unpriced = [e for e in self.entries if e.cost is None]
        if unpriced:
            raise UnpricedCallsError(unpriced)

    # ------------------------------------------------------------------ reading

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        with self._lock:
            return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def sink_failures(self) -> tuple[SinkFailure, ...]:
        with self._lock:
            return tuple(self._sink_failures)

    @property
    def degraded(self) -> bool:
        """True once any sink write failed: persisted data is missing entries."""
        return bool(self._sink_failures)

    def totals(
        self,
        *,
        run_id: str | None = None,
        stage: str | None = None,
        label: tuple[str, str] | None = None,
    ) -> Totals:
        """Running totals, O(1): overall, for a run, for a stage (across runs), for a stage
        within a run, or for one value of a label.

        ``label=(key, value)`` reads the totals of every entry whose metadata has
        ``key == value`` (e.g. ``("invocation_id", inv)``). ``key`` must be ``run_id``,
        ``stage`` or one of the ledger's ``index_labels``; any other key raises
        :class:`LedgerError` instead of silently scanning the entries (use
        :meth:`group_by` with ``"label:<key>"`` for ad-hoc aggregation). ``label`` cannot
        be combined with ``run_id`` / ``stage``. Memory: one small accumulator per
        distinct value of each indexed key, kept for the ledger's lifetime.
        """
        if label is not None:
            if run_id is not None or stage is not None:
                raise ValueError("totals(): pass label= alone, not with run_id= / stage=")
            key, value = label
            if key == RUN_LABEL:
                return self.totals(run_id=value)
            if key == STAGE_LABEL:
                return self.totals(stage=value)
            if key not in self.index_labels:
                raise LedgerError(
                    f"label {key!r} is not indexed; build the ledger with "
                    f"index_labels=({key!r}, ...) (indexed: {sorted(self.index_labels)})"
                )
            with self._lock:
                acc = self._by_label.get((key, value))
                return acc.snapshot() if acc is not None else Totals()
        with self._lock:
            if run_id is None and stage is None:
                acc = self._total
            elif stage is None:
                acc = self._by_run.get(run_id)  # type: ignore[arg-type]
            elif run_id is None:
                acc = self._by_stage.get(stage)
            else:
                acc = self._by_run_stage.get((run_id, stage))
            return acc.snapshot() if acc is not None else Totals()

    def cost(
        self,
        *,
        run_id: str | None = None,
        stage: str | None = None,
        label: tuple[str, str] | None = None,
    ) -> Decimal:
        """Known dollars so far (O(1)). Check ``totals(...).cost_complete`` for unknowns."""
        return self.totals(run_id=run_id, stage=stage, label=label).cost_total

    def runs(self) -> list[str | None]:
        """Run ids in first-seen order (``None`` for entries without a run label)."""
        return list(dict.fromkeys(e.run_id for e in self.entries))

    def _snapshot(self) -> tuple[tuple[LedgerEntry, ...], frozenset[int], int]:
        with self._lock:
            return tuple(self._entries), frozenset(self._unpersisted), len(self._sink_failures)

    def group_by(self, *keys: str, run_id: str | None = None) -> dict[tuple[Any, ...], Totals]:
        """Totals per distinct value of ``keys`` (in first-seen order).

        A key is an entry field (``provider``, ``model``, ``provider_model``,
        ``service_tier``, ``purpose``, ``streamed``, ``partial``), a standard label
        (``run``/``run_id``, ``stage``, ``agent``) or ``label:<metadata key>``; missing
        labels group under ``None``. Any other key raises ``ValueError``."""
        if not keys:
            raise ValueError("group_by needs at least one key")
        getters = [_key_getter(k) for k in keys]
        entries, unpersisted, _ = self._snapshot()
        groups: dict[tuple[Any, ...], list[LedgerEntry]] = {}
        for e in entries:
            if run_id is not None and e.run_id != run_id:
                continue
            groups.setdefault(tuple(g(e) for g in getters), []).append(e)
        return {k: _totals_of(v, unpersisted) for k, v in groups.items()}

    # ------------------------------------------------------------------ summaries

    def summary(self, run_id: str | None = None) -> dict[str, Any]:
        """Machine-readable per-run summary (decimals as exact strings), computed from one
        consistent snapshot of the ledger."""
        entries, unpersisted, n_failures = self._snapshot()
        if run_id is not None:
            entries = tuple(e for e in entries if e.run_id == run_id)
        by_run: dict[str | None, list[LedgerEntry]] = {}
        for e in entries:
            by_run.setdefault(e.run_id, []).append(e)
        out_runs = []
        for run, run_entries in by_run.items():
            groups: dict[tuple[Any, ...], list[LedgerEntry]] = {}
            for e in run_entries:
                groups.setdefault((e.stage, e.provider, e.model, e.purpose), []).append(e)
            rows = [
                {
                    "stage": stage,
                    "provider": provider,
                    "model": model,
                    "purpose": purpose,
                    **_totals_of(group, unpersisted).as_dict(),
                }
                for (stage, provider, model, purpose), group in groups.items()
            ]
            totals = _totals_of(run_entries, unpersisted)
            out_runs.append(
                {
                    "run_id": run,
                    "totals": totals.as_dict(),
                    "rows": rows,
                    "warnings": _warnings(totals),
                }
            )
        overall = _totals_of(entries, unpersisted)
        warnings = _warnings(overall)
        if n_failures:
            warnings.append(
                f"LEDGER DEGRADED: {n_failures} sink write(s) failed; persisted cost data is "
                "incomplete (see the log)."
            )
        return {
            "currency": self.currency,
            "runs": out_runs,
            "totals": overall.as_dict(),
            "warnings": warnings,
            "degraded": bool(n_failures),
        }

    def render_summary(self, run_id: str | None = None) -> str:
        """Human-readable per-run cost/token table (plain text)."""
        data = self.summary(run_id)
        cur = data["currency"]
        if not data["runs"]:
            return f"Cost summary ({cur}): no billed calls recorded."
        blocks: list[str] = []
        for run in data["runs"]:
            t = run["totals"]
            name = run["run_id"] if run["run_id"] is not None else "(no run id)"
            cost = _money(t["cost"]["total"])
            cost_txt = cost if t["cost_complete"] else f">= {cost} (INCOMPLETE)"
            hits = f", {t['cache_hits']} cache hit(s)" if t["cache_hits"] else ""
            head = (
                f"Run {name}: {t['calls']} call(s){hits}, "
                f"{_int(_tok_total(t['tokens']))} tokens, cost {cost_txt} {cur}"
            )
            header = [
                "stage",
                "provider",
                "model",
                "purpose",
                "calls",
                "hits",
                "input",
                "cache_read",
                "cache_write",
                "output",
                "reasoning",
                "cost",
            ]
            table = [header]
            for r in run["rows"]:
                table.append(_row(r, r["stage"] or "-", r["provider"], r["model"], r["purpose"]))
            table.append(_row(t, "TOTAL", "", "", ""))
            blocks.append(head + "\n" + _format_table(table))
            blocks.extend(f"  ! {w}" for w in run["warnings"])
        if run_id is None and len(data["runs"]) > 1:
            t = data["totals"]
            cost = _money(t["cost"]["total"])
            suffix = "" if t["cost_complete"] else " (INCOMPLETE: some calls have unknown cost)"
            blocks.append(
                f"All runs: {t['calls']} call(s), {_int(_tok_total(t['tokens']))} tokens, "
                f"cost {cost} {cur}{suffix}"
            )
        if data["degraded"]:
            blocks.append(f"! {data['warnings'][-1]}")
        return "\n".join(blocks)


# ---------------------------------------------------------------------- rendering helpers


def _warnings(t: Totals) -> list[str]:
    out = []
    if t.unknown_cost_calls:
        out.append(
            f"WARNING: {t.unknown_cost_calls} call(s) have UNKNOWN cost (no price for "
            f"{', '.join(t.unpriced_models)}); their tokens are counted but the dollar "
            "total is a lower bound."
        )
    if t.partial_calls:
        out.append(
            f"{t.partial_calls} call(s) were interrupted streams (partial usage); the "
            "provider may bill more than recorded."
        )
    if t.unpersisted_calls:
        out.append(
            f"WARNING: {t.unpersisted_calls} call(s) are NOT PERSISTED (a sink write failed); "
            "they are counted here but missing from the stored ledger."
        )
    return out


_MICRO = Decimal("0.000001")


def _money(s: str) -> str:
    rounded = Decimal(s).quantize(_MICRO, rounding=ROUND_HALF_UP, context=MONEY_CONTEXT)
    return "$" + format(rounded, "f")


def _int(n: int) -> str:
    return f"{n:,}"


def _tok_total(tokens: Mapping[str, int]) -> int:
    return (
        tokens["input"]
        + tokens["cache_read"]
        + tokens["cache_write"]
        + tokens["cache_write_long"]
        + tokens["output"]
    )


def _row(t: Mapping[str, Any], stage: str, provider: str, model: str, purpose: str) -> list[str]:
    tok = t["tokens"]
    cost = _money(t["cost"]["total"])
    if t["unknown_cost_calls"]:
        cost += f" +{t['unknown_cost_calls']} UNKNOWN"
    return [
        stage,
        provider,
        model,
        purpose,
        _int(t["calls"]),
        _int(t["cache_hits"]),
        _int(tok["input"]),
        _int(tok["cache_read"]),
        _int(tok["cache_write"] + tok["cache_write_long"]),
        _int(tok["output"]),
        _int(tok["reasoning"]),
        cost,
    ]


def _format_table(rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    numeric_from = 4  # calls onward are right-aligned
    lines = []
    for r in rows:
        cells = [
            c.rjust(w) if i >= numeric_from else c.ljust(w)
            for i, (c, w) in enumerate(zip(r, widths, strict=True))
        ]
        lines.append("  " + "  ".join(cells).rstrip())
    return "\n".join(lines)


def _open_all(sinks: Sequence[LedgerSink], *, existing_ok: bool) -> None:
    """Open every sink, or none: on failure close the ones already opened."""
    opened: list[LedgerSink] = []
    try:
        for sink in sinks:
            sink.open(existing_ok=existing_ok)
            opened.append(sink)
    except BaseException:
        for sink in opened:
            with contextlib.suppress(Exception):
                sink.close()
        raise


def _forget_in(table: dict[int, Any], key: int) -> Callable[[Any], None]:
    """Weakref callback: drop ``table[key]`` if it still refers to the dead object."""

    def forget(ref: Any) -> None:
        if table.get(key) is ref:
            table.pop(key, None)

    return forget
