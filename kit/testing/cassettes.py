"""Record/replay HTTP cassettes for provider adapters.

A :class:`CassetteTransport` sits under an SDK's HTTP client. In **replay**
mode (the default; used by every test and CI) it answers each request from a
human-readable YAML/JSON file and never touches the network. In **record**
mode it forwards requests to the real provider and writes what happened to the
file, with credentials scrubbed.

httpx vs httpx2 (verified 2026-11-25 against the installed SDKs)
-----------------------------------------------------------------
``anthropic`` 2.14, ``openai`` 3.59 and ``google-genai`` 3.6 all run on
**httpx2** (Pydantic's maintained fork of httpx, same API under the ``httpx2``
import name). ``anthropic`` and ``openai`` *reject* a plain
``httpx.AsyncClient`` (isinstance check on ``httpx2.AsyncClient``), so this
transport is an ``httpx2`` transport. Wire it like this (async clients shown;
sync works the same way with ``httpx2.Client``)::

    import httpx2
    from kit.testing import CassetteTransport

    transport = CassetteTransport("tests/contract/fixtures/anthropic/text_basic.yaml")
    http = httpx2.AsyncClient(transport=transport)

    # Anthropic: http_client=, and disable SDK retries (ours live in kit/llm/retry.py)
    anthropic.AsyncAnthropic(api_key=key, http_client=http, max_retries=0)

    # OpenAI / OpenAI-compatible (Ollama, vLLM, OpenRouter): same shape
    openai.AsyncOpenAI(api_key=key, base_url=url, http_client=http, max_retries=0)

    # Gemini: through HttpOptions; it accepts httpx or httpx2 clients. Giving an
    # async client also stops it from using aiohttp. It does not retry unless
    # HttpOptions.retry_options is set, so leave that unset.
    genai.Client(api_key=key, http_options=types.HttpOptions(httpx_async_client=http))

    ...
    transport.finish()   # replay: fail on unplayed interactions; record: write the file

SDK retries must be off: with retries on, an SDK re-sends a 429/5xx, and
strict replay fails on the extra request.

Cassette file format (YAML; ``.json`` files with the same structure also load)
------------------------------------------------------------------------------
::

    version: 1
    provider: anthropic                # informational
    scenario: tool_round_trip          # informational
    source: recorded                   # or: authored-from-docs
    recorded_at: '2026-11-25'          # optional
    notes: free text                   # optional; for authored ones cite the doc page
    interactions:
    - request:
        method: POST
        url: https://api.anthropic.com/v1/messages
        headers: {content-type: application/json, anthropic-version: '2023-06-01'}
        body: {model: ..., messages: [...]}     # JSON body as a mapping
      response:
        status: 200
        headers: {content-type: application/json, request-id: req_123}
        body: {id: msg_1, content: [...]}       # JSON body ...
        # sse:                                  # ... or a server-sent-event stream:
        # - {event: message_start, data: {...}} #   JSON data as a mapping
        # - {data_text: '[DONE]'}               #   non-JSON data verbatim
        # text: plain body                      # ... or plain text
        # then_error: read                      # optional: after the body, drop the
                                                #   connection (timeout | read | protocol)
    - request: {...}
      error: timeout                           # instead of a response: timeout | connect | read
    - request: {...}
      todo: write the response from the API reference   # a capture-mode stub (see below)

``source`` is **required**. ``source: authored-from-docs`` marks fixtures written by
hand from provider documentation (no live recording yet). They work exactly like recorded ones;
the contract suite reports them so they can be re-recorded when keys exist.

Request matching rule (strict, ordered)
---------------------------------------
The *n*-th request must match the *n*-th interaction on:

1. HTTP method;
2. URL: scheme, host, port, path, and query parameters compared as a sorted
   multiset, ignoring credential parameters (``key``, ``api_key``);
3. body: if both bodies are JSON, compared as parsed JSON (key order and
   whitespace don't matter, values and list order do); otherwise as text.

4. the semantic request headers ``anthropic-version``, ``anthropic-beta`` and
   ``openai-beta`` (they change behaviour), compared by value; absent on both
   sides counts as equal. All other headers are ignored.

Any mismatch, or a request after the last interaction, raises
:class:`CassetteMismatch` with a unified diff.

Keyed matching (``match="keyed"``)
----------------------------------
For recordings of many independent calls whose order is not fixed (concurrent fan-out,
e.g. the stage eval cassettes under ``evals/cassettes/``), a request is answered by the
first not yet played interaction whose request is *equal* to it by rules 1-4 above (the
same key), wherever it is in the file; identical requests are answered in recorded
order. A request with no unplayed equal one raises :class:`CassetteMismatch` (no diff:
there is no "expected" request to diff against). ``finish`` fails on unplayed
interactions as in ordered mode. Recording is the same in both modes. SDKs tend to
wrap transport exceptions in their own connection errors, so the mismatch is
also kept and re-raised by :meth:`CassetteTransport.finish` (call it in test
teardown); ``finish`` also fails if interactions were left unplayed.

Every request the transport sees (in any mode) is kept in
:attr:`CassetteTransport.captured`, so tests can assert on what an adapter
actually sent (e.g. that a reasoning signature was replayed), independently
of what the fixture says.

Recording
---------
Set ``SHOWRUNNER_CASSETTES=record`` (and provide real API keys). Request
headers are stored only from an allowlist (no ``authorization``,
``x-api-key``, ``x-goog-api-key``, ...); response headers likewise; credential
query params are dropped; credential header names inside any ``headers``
mapping are replaced by ``<REDACTED>``, as are the values of known key
environment variables (plus any ``scrub_values``) wherever they occur. Bodies
are scrubbed by secret value only (a tool argument named ``key`` is data and
must replay exactly).
Scrubbing works on the data structure before it is serialised. Response
bodies are stored decoded (``content-encoding`` dropped).

Capturing stubs (authoring without API keys)
--------------------------------------------
Set ``SHOWRUNNER_CASSETTES=capture``. Interactions that already have a
response are replayed as usual; the first request without one is written into
the cassette with ``todo:`` instead of a response, and answered with an HTTP
599 so the test stops there. The fixture author then writes that response
**from the provider's API reference** (never from the adapter's parser), and
re-runs capture to get the next request. The 599 is a retryable server error to
most clients; a retry of the request just captured (identical method, URL, body and
semantic headers) does not add a duplicate stub, so capture works under retry
policies. A cassette that still contains a
``todo`` fails in replay mode. Capture marks its stubs ``authored: true`` and
sets ``source: authored-from-docs`` on the cassette (also on an existing
recorded one it extends); a cassette claiming ``source: recorded`` while
containing authored interactions is refused.
"""

from __future__ import annotations

import base64
import difflib
import hashlib
import json
import os
from collections.abc import AsyncIterator, Iterable, Iterator
from datetime import date
from pathlib import Path
from typing import Any, Literal, NoReturn
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx2
import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

__all__ = [
    "Cassette",
    "CassetteError",
    "CassetteMismatch",
    "CassetteTransport",
    "Interaction",
    "RecordedRequest",
    "RecordedResponse",
    "SSEEvent",
    "cassette_mode",
    "request_key",
]

MODE_ENV = "SHOWRUNNER_CASSETTES"
REDACTED = "<REDACTED>"
SECRET_QUERY_PARAMS = frozenset({"key", "api_key", "apikey", "access_token"})
SECRET_ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
)
REQUEST_HEADER_ALLOWLIST = frozenset(
    {
        "content-type",
        "accept",
        "anthropic-version",
        "anthropic-beta",
        "openai-beta",
    }
)
RESPONSE_HEADER_ALLOWLIST_PREFIXES = (
    "content-type",
    "retry-after",
    "request-id",
    "x-request-id",
    "anthropic-ratelimit-",
    "x-ratelimit-",
    "x-should-retry",
    "x-gemini-service-tier",
    "openai-processing-ms",
)


class CassetteError(Exception):
    """Cassette file missing or malformed, or used in the wrong mode."""


class CassetteMismatch(AssertionError):
    """A request did not match the next recorded interaction (or there was none left)."""


Mode = Literal["replay", "record", "capture"]
Match = Literal["ordered", "keyed"]
MATCHED_REQUEST_HEADERS = ("anthropic-version", "anthropic-beta", "openai-beta")
SECRET_KEYS = frozenset(
    {"authorization", "x-api-key", "api-key", "api_key", "apikey", "x-goog-api-key", "key"}
)
CAPTURE_STATUS = 599


def cassette_mode() -> Mode:
    """``replay`` unless ``SHOWRUNNER_CASSETTES`` is ``record`` or ``capture``."""
    value = os.environ.get(MODE_ENV, "replay").strip().lower() or "replay"
    if value == "record":
        return "record"
    if value == "capture":
        return "capture"
    if value == "replay":
        return "replay"
    raise CassetteError(f"{MODE_ENV} must be 'replay', 'record' or 'capture', got {value!r}")


def scrub(data: Any, secrets: Iterable[str]) -> Any:
    """Copy of ``data`` with credentials redacted: values of credential header names
    inside any ``headers`` mapping, and every occurrence of a known secret value. Bodies
    are scrubbed by secret *value* only, so a tool argument named ``key`` survives (it must
    replay exactly)."""
    secret_list = [x for x in secrets if x]

    def walk(node: Any, key: str | None = None, in_headers: bool = False) -> Any:
        if in_headers and key is not None and key.lower() in SECRET_KEYS:
            return REDACTED
        if isinstance(node, dict):
            is_headers = (key or "").lower() == "headers"
            return {k: walk(v, k, is_headers) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        if isinstance(node, str):
            for x in secret_list:
                node = node.replace(x, REDACTED)
            return node
        return node

    return walk(data)


# ---------------------------------------------------------------------- file model


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SSEEvent(_M):
    event: str | None = None
    id: str | None = None
    data: JsonValue = None
    """Parsed JSON data."""
    data_text: str | None = None
    """Verbatim data when it is not JSON (e.g. ``[DONE]``)."""


class _Body(_M):
    body: JsonValue = None
    text: str | None = None
    body_b64: str | None = None

    def content(self) -> bytes:
        if self.body_b64 is not None:
            return base64.b64decode(self.body_b64)
        if self.text is not None:
            return self.text.encode()
        if self.body is not None:
            return json.dumps(self.body, ensure_ascii=False).encode()
        return b""


class RecordedRequest(_Body):
    method: str
    url: str
    headers: dict[str, str] = Field(default_factory=dict)


TransportErrorKind = Literal["timeout", "read", "protocol"]
_TRANSPORT_ERRORS: dict[str, type[httpx2.TransportError]] = {
    "timeout": httpx2.ReadTimeout,
    "read": httpx2.ReadError,
    "protocol": httpx2.RemoteProtocolError,
}


class RecordedResponse(_Body):
    status: int
    headers: dict[str, str] = Field(default_factory=dict)
    sse: list[SSEEvent] | None = None
    then_error: TransportErrorKind | None = None
    """Deliver the body (e.g. the SSE events) and then fail the connection with this
    transport error while the client is still reading: a stream dropped mid-way."""

    def content(self) -> bytes:
        if self.sse is not None:
            return render_sse(self.sse).encode()
        return super().content()


class Interaction(_M):
    request: RecordedRequest
    response: RecordedResponse | None = None
    error: Literal["timeout", "connect", "read"] | None = None
    todo: str | None = None
    """Capture-mode stub: the response still has to be written from the API reference."""
    authored: bool | None = None
    """True for interactions created by capture mode (their responses are hand-written).
    Keep it when filling in the response: a ``recorded`` cassette may not contain any."""

    @model_validator(mode="after")
    def _one(self) -> Interaction:
        given = (self.response is not None) + (self.error is not None) + (self.todo is not None)
        if given != 1:
            raise ValueError("an interaction needs exactly one of `response`, `error` or `todo`")
        return self


class Cassette(_M):
    version: int = 1
    provider: str | None = None
    scenario: str | None = None
    source: Literal["recorded", "authored-from-docs"]
    recorded_at: str | None = None
    notes: str | None = None
    meta: dict[str, JsonValue] | None = None
    """Free-form data the cassette's user keeps with it (e.g. the prompt versions an eval
    cassette was recorded with); not used for matching."""
    interactions: list[Interaction] = Field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> Cassette:
        p = Path(path)
        try:
            raw = p.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise CassetteError(
                f"cassette {p} does not exist. Record it with {MODE_ENV}=record (needs a real "
                "API key) or author it from the provider docs (source: authored-from-docs)."
            ) from None
        data = json.loads(raw) if p.suffix == ".json" else yaml.safe_load(raw)
        return cls.model_validate(data or {})

    def dump(self, path: str | Path, *, scrub_values: Iterable[str] = ()) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = scrub(self.model_dump(mode="json", exclude_none=True), scrub_values)
        if p.suffix == ".json":
            text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        else:
            text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)
        p.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------- SSE + normalisation


def parse_sse(text: str) -> list[SSEEvent]:
    """Parse a ``text/event-stream`` body into events (comments dropped)."""
    events: list[SSEEvent] = []
    for chunk in text.replace("\r\n", "\n").split("\n\n"):
        if not chunk.strip():
            continue
        event: str | None = None
        ev_id: str | None = None
        data_lines: list[str] = []
        for line in chunk.split("\n"):
            if not line or line.startswith(":"):
                continue
            name, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if name == "event":
                event = value
            elif name == "data":
                data_lines.append(value)
            elif name == "id":
                ev_id = value
        if not data_lines and event is None:
            continue
        data = "\n".join(data_lines)
        try:
            events.append(SSEEvent(event=event, id=ev_id, data=json.loads(data)))
        except json.JSONDecodeError:
            events.append(SSEEvent(event=event, id=ev_id, data_text=data))
    return events


def render_sse(events: Iterable[SSEEvent]) -> str:
    out: list[str] = []
    for ev in events:
        lines = []
        if ev.event is not None:
            lines.append(f"event: {ev.event}")
        if ev.id is not None:
            lines.append(f"id: {ev.id}")
        data = (
            ev.data_text
            if ev.data_text is not None
            else json.dumps(ev.data, ensure_ascii=False, separators=(",", ":"))
        )
        lines.extend(f"data: {part}" for part in data.split("\n"))
        out.append("\n".join(lines) + "\n\n")
    return "".join(out)


def normalize_url(url: str) -> str:
    """Scheme/host/path plus sorted query, without credential params."""
    parts = urlsplit(url)
    query = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in SECRET_QUERY_PARAMS
    )
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path, urlencode(query), ""))


def _decode_body(content: bytes, content_type: str | None) -> dict[str, Any]:
    if not content:
        return {}
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return {"body_b64": base64.b64encode(content).decode("ascii")}
    if "json" in (content_type or "") or text[:1] in "{[":
        try:
            return {"body": json.loads(text)}
        except json.JSONDecodeError:
            pass
    return {"text": text}


def _comparable(body: _Body) -> Any:
    if body.body is not None:
        return ("json", body.body)
    if body.text is not None:
        try:
            return ("json", json.loads(body.text))
        except json.JSONDecodeError:
            return ("text", body.text)
    if body.body_b64 is not None:
        return ("b64", body.body_b64)
    return ("empty", None)


def request_key(request: RecordedRequest) -> str:
    """The identity of a request under matching rules 1-4 (keyed mode): sha256 over the
    method, the normalised URL, the matched semantic headers and the body as compared."""
    payload = [
        request.method.upper(),
        normalize_url(request.url),
        [request.headers.get(name) for name in MATCHED_REQUEST_HEADERS],
        _comparable(request),
    ]
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pretty(kind_value: Any) -> list[str]:
    kind, value = kind_value
    if kind == "json":
        return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False).splitlines()
    return [] if value is None else str(value).splitlines()


# ---------------------------------------------------------------------- transport


def _error_kind(exc: httpx2.TransportError) -> TransportErrorKind:
    if isinstance(exc, httpx2.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx2.RemoteProtocolError):
        return "protocol"
    return "read"


class _FailingStream(httpx2.AsyncByteStream, httpx2.SyncByteStream):
    """Yields ``content`` (line by line, so SSE events arrive separately), then raises."""

    def __init__(self, content: bytes, kind: str, request: httpx2.Request) -> None:
        self._chunks = content.splitlines(keepends=True)
        self._kind = kind
        self._request = request

    def _error(self) -> httpx2.TransportError:
        return _TRANSPORT_ERRORS[self._kind](
            f"cassette: simulated {self._kind} error mid-response", request=self._request
        )

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        raise self._error()

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks
        raise self._error()


class CassetteTransport(httpx2.AsyncBaseTransport, httpx2.BaseTransport):
    """httpx2 transport that replays (or records) a cassette. See the module docstring."""

    def __init__(
        self,
        path: str | Path,
        *,
        mode: Mode | None = None,
        live_transport: Any = None,
        provider: str | None = None,
        scenario: str | None = None,
        scrub_values: Iterable[str] = (),
        match: Match = "ordered",
    ) -> None:
        self.path = Path(path)
        self.mode = mode or cassette_mode()
        self.match: Match = match
        self._played: set[int] = set()
        self._by_key: dict[str, list[int]] = {}
        self.scrub_values = [v for v in scrub_values if v] + [
            v for name in SECRET_ENV_VARS if (v := os.environ.get(name))
        ]
        self.failures: list[CassetteMismatch] = []
        self.captured: list[RecordedRequest] = []
        """Every request seen, as normalised for matching (body parsed as JSON)."""
        self.position = 0
        self._live: Any = None
        if self.mode == "replay":
            self.cassette = Cassette.load(self.path)
            if self.cassette.source == "recorded" and any(
                i.authored for i in self.cassette.interactions
            ):
                raise CassetteError(
                    f"{self.path} says source: recorded but contains interactions authored "
                    "via capture mode; set source: authored-from-docs"
                )
            if match == "keyed":
                for i, interaction in enumerate(self.cassette.interactions):
                    self._by_key.setdefault(request_key(interaction.request), []).append(i)
        elif self.mode == "capture":
            self.cassette = (
                Cassette.load(self.path)
                if self.path.exists()
                else Cassette(
                    provider=provider,
                    scenario=scenario,
                    source="authored-from-docs",
                    notes="STUB from capture mode: write each response from the provider's "
                    "API reference (cite the page here).",
                )
            )
        else:
            self.cassette = Cassette(
                provider=provider,
                scenario=scenario,
                source="recorded",
                recorded_at=date.today().isoformat(),
            )
            self._live = live_transport

    @property
    def source(self) -> str:
        return self.cassette.source

    @property
    def remaining(self) -> int:
        if self.match == "keyed" and self.mode == "replay":
            return len(self.cassette.interactions) - len(self._played)
        return len(self.cassette.interactions) - self.position

    def _first_unplayed(self) -> int:
        if self.match == "keyed" and self.mode == "replay":
            return next(i for i in range(len(self.cassette.interactions)) if i not in self._played)
        return self.position

    @property
    def captured_bodies(self) -> list[Any]:
        """Parsed JSON (or text) bodies of :attr:`captured`, in order."""
        return [_comparable(r)[1] for r in self.captured]

    # -- replay
    def _replay(self, request: httpx2.Request) -> httpx2.Response:
        if self.match == "keyed" and self.mode == "replay":
            return self._replay_keyed(request)
        recorded = self._capture_request(request)
        self.captured.append(recorded)
        index = self.position
        if index >= len(self.cassette.interactions):
            self._fail(
                f"unexpected request #{index + 1}: the cassette {self.path} has only "
                f"{len(self.cassette.interactions)} interaction(s).\n"
                f"{recorded.method} {recorded.url}\n"
                + "\n".join(_pretty(_comparable(recorded))[:60])
            )
        expected = self.cassette.interactions[index]
        problems = self._diff(expected.request, recorded)
        if problems:
            self._fail(f"request #{index + 1} does not match cassette {self.path}:\n{problems}")
        self.position += 1
        return self._respond(expected, index, request)

    def _replay_keyed(self, request: httpx2.Request) -> httpx2.Response:
        recorded = self._capture_request(request)
        self.captured.append(recorded)
        candidates = self._by_key.get(request_key(recorded), [])
        index = next((i for i in candidates if i not in self._played), None)
        if index is None:
            why = (
                f"{len(candidates)} equal request(s) recorded, all already played"
                if candidates
                else "no equal request recorded"
            )
            self._fail(
                f"request #{len(self.captured)} is not in the keyed cassette {self.path} "
                f"({why}).\n"
                f"{recorded.method} {recorded.url}\n"
                + "\n".join(_pretty(_comparable(recorded))[:60])
            )
        self._played.add(index)
        return self._respond(self.cassette.interactions[index], index, request)

    def _respond(
        self, expected: Interaction, index: int, request: httpx2.Request
    ) -> httpx2.Response:
        if expected.todo is not None:
            self._fail(
                f"interaction #{index + 1} in {self.path} is an unfinished capture stub "
                f"(todo: {expected.todo}). Write its response from the provider's API reference."
            )
        if expected.error is not None:
            exc_type = {
                "timeout": httpx2.ReadTimeout,
                "connect": httpx2.ConnectError,
                "read": httpx2.ReadError,
            }[expected.error]
            raise exc_type(f"cassette: simulated {expected.error} error", request=request)
        assert expected.response is not None
        resp = expected.response
        headers = dict(resp.headers)
        if resp.sse is not None:
            headers.setdefault("content-type", "text/event-stream")
        elif resp.body is not None:
            headers.setdefault("content-type", "application/json")
        if resp.then_error is not None:
            return httpx2.Response(
                resp.status,
                headers=headers,
                stream=_FailingStream(resp.content(), resp.then_error, request),
                request=request,
            )
        return httpx2.Response(
            resp.status, headers=headers, content=resp.content(), request=request
        )

    def _diff(self, expected: RecordedRequest, actual: RecordedRequest) -> str:
        out: list[str] = []
        if expected.method.upper() != actual.method.upper():
            out.append(f"method: expected {expected.method}, got {actual.method}")
        eu, au = normalize_url(expected.url), normalize_url(actual.url)
        if eu != au:
            out.append(f"url: expected {eu}\n     got      {au}")
        for name in MATCHED_REQUEST_HEADERS:
            ev, av = expected.headers.get(name), actual.headers.get(name)
            if ev != av:
                out.append(f"header {name}: expected {ev!r}, got {av!r}")
        eb, ab = _comparable(expected), _comparable(actual)
        if eb != ab:
            diff = difflib.unified_diff(
                _pretty(eb), _pretty(ab), "cassette body", "actual body", lineterm="", n=3
            )
            out.append("body differs:\n" + "\n".join(diff))
        return "\n".join(out)

    def _fail(self, message: str) -> NoReturn:
        err = CassetteMismatch(message)
        self.failures.append(err)
        raise err

    @staticmethod
    def _capture_request(request: httpx2.Request) -> RecordedRequest:
        content = request.content
        return RecordedRequest(
            method=request.method,
            url=normalize_url(str(request.url)),
            headers={
                k.lower(): v
                for k, v in request.headers.items()
                if k.lower() in REQUEST_HEADER_ALLOWLIST
            },
            **_decode_body(content, request.headers.get("content-type")),
        )

    # -- record
    def _record(
        self,
        request: httpx2.Request,
        response: httpx2.Response,
        content: bytes,
        then_error: TransportErrorKind | None = None,
    ) -> httpx2.Response:
        ctype = response.headers.get("content-type", "")
        headers = {
            k.lower(): v
            for k, v in response.headers.items()
            if k.lower().startswith(RESPONSE_HEADER_ALLOWLIST_PREFIXES)
        }
        if "text/event-stream" in ctype:
            rec = RecordedResponse(
                status=response.status_code,
                headers=headers,
                sse=parse_sse(content.decode("utf-8", errors="replace")),
                then_error=then_error,
            )
        else:
            rec = RecordedResponse(
                status=response.status_code,
                headers=headers,
                then_error=then_error,
                **_decode_body(content, ctype),
            )
        captured = self._capture_request(request)
        self.captured.append(captured)
        self.cassette.interactions.append(Interaction(request=captured, response=rec))
        replay_headers = {
            k: v
            for k, v in response.headers.items()
            if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")
        }
        return httpx2.Response(
            response.status_code, headers=replay_headers, content=content, request=request
        )

    def _record_error(self, request: httpx2.Request, exc: Exception) -> None:
        kind: Literal["timeout", "connect", "read"] = (
            "timeout"
            if isinstance(exc, httpx2.TimeoutException)
            else "connect"
            if isinstance(exc, httpx2.ConnectError)
            else "read"
        )
        captured = self._capture_request(request)
        self.captured.append(captured)
        self.cassette.interactions.append(Interaction(request=captured, error=kind))

    # -- capture
    def _capture(self, request: httpx2.Request) -> httpx2.Response:
        index = self.position
        interactions = self.cassette.interactions
        if index < len(interactions) and interactions[index].todo is None:
            actual = self._capture_request(request)
            if not self._diff(interactions[index].request, actual):
                return self._replay(request)
        actual = self._capture_request(request)
        self.captured.append(actual)
        previous = interactions[index - 1] if 0 < index == len(interactions) else None
        if (
            previous is not None
            and previous.todo is not None
            and not self._diff(previous.request, actual)
        ):
            # A retry of the request just captured (retrying wrappers / SDK retries treat
            # the 599 as a retryable server error): don't write a duplicate stub.
            return self._stub_response(request)
        todo = Interaction(
            request=actual,
            todo="write this response from the provider's API reference",
            authored=True,
        )
        # A hand-written response makes the whole cassette authored, whatever it was.
        self.cassette.source = "authored-from-docs"
        # Later interactions belonged to the old request sequence: drop them.
        del interactions[index:]
        interactions.append(todo)
        self.position = len(interactions)
        return self._stub_response(request)

    def _stub_response(self, request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            CAPTURE_STATUS,
            json={"error": {"message": f"cassette capture stub written to {self.path}"}},
            request=request,
        )

    # -- httpx2 entry points
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        await request.aread()
        if self.mode == "replay":
            return self._replay(request)
        if self.mode == "capture":
            return self._capture(request)
        live = self._live or httpx2.AsyncHTTPTransport()
        self._live = live
        try:
            response = await live.handle_async_request(request)
        except httpx2.TransportError as exc:
            self._record_error(request, exc)
            raise
        chunks: list[bytes] = []
        try:
            if response.is_stream_consumed:  # already read (e.g. a mock transport)
                chunks.append(response.content)
            else:
                async for chunk in response.aiter_bytes():  # decoded, like aread()
                    chunks.append(chunk)
        except httpx2.TransportError as exc:  # dropped mid-body: keep what arrived
            self._record(request, response, b"".join(chunks), then_error=_error_kind(exc))
            raise
        finally:
            await response.aclose()
        return self._record(request, response, b"".join(chunks))

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        request.read()
        if self.mode == "replay":
            return self._replay(request)
        if self.mode == "capture":
            return self._capture(request)
        live = self._live or httpx2.HTTPTransport()
        self._live = live
        try:
            response = live.handle_request(request)
        except httpx2.TransportError as exc:
            self._record_error(request, exc)
            raise
        chunks: list[bytes] = []
        try:
            if response.is_stream_consumed:  # already read (e.g. a mock transport)
                chunks.append(response.content)
            else:
                for chunk in response.iter_bytes():  # decoded, like read()
                    chunks.append(chunk)
        except httpx2.TransportError as exc:  # dropped mid-body: keep what arrived
            self._record(request, response, b"".join(chunks), then_error=_error_kind(exc))
            raise
        finally:
            response.close()
        return self._record(request, response, b"".join(chunks))

    # -- lifecycle
    def finish(self) -> None:
        """Replay: re-raise the first mismatch and fail on unplayed interactions.
        Record / capture: write the cassette (scrubbed)."""
        if self.mode in ("record", "capture"):
            self.cassette.dump(self.path, scrub_values=self.scrub_values)
            return
        if self.failures:
            raise self.failures[0]
        if self.remaining:
            first = self.cassette.interactions[self._first_unplayed()].request
            raise CassetteMismatch(
                f"{self.remaining} of {len(self.cassette.interactions)} interaction(s) in "
                f"{self.path} were never requested (first unplayed: "
                f"{first.method} {first.url})"
            )
