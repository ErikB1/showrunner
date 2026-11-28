"""The public surface of ``showrunner serve --public``: deny by default.

Anonymous visitors may only **read the recordings** (:mod:`serve.recordings`): ``GET`` /
``HEAD`` on the replay page and its three static files, ``/recordings...`` and
``/healthz``; any other scope than HTTP (a websocket) is closed.
Every other request (starting or driving a run, reading a real run, the labelling page,
the OpenAPI schema) is refused before it reaches a route by :class:`PublicGate`:

* no operator token configured: ``404`` for everything outside the public list (the
  server has no live surface at all, and no service or database behind it);
* a token configured (``SHOWRUNNER_OPERATOR_TOKEN``, at least 32 characters): the request
  must carry ``Authorization: Bearer <token>`` (compared in constant time; read from that
  header only, never from a query string or a cookie; never logged or echoed), else
  ``401``. The live routes then run under the global spend cap (:mod:`serve.spend`).

The gate also caps every request body (``Content-Length`` checked up front, a chunked
body counted as it arrives: ``413``) and adds security headers to every response (a
strict same-origin Content-Security-Policy, ``nosniff``, no framing, no referrer).
"""

from __future__ import annotations

import hmac
import json
import os
import re
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MIN_TOKEN_CHARS",
    "OPERATOR_TOKEN_ENV",
    "PublicGate",
    "PublicSettings",
    "is_public_request",
    "operator_token_from_env",
    "token_matches",
]

OPERATOR_TOKEN_ENV = "SHOWRUNNER_OPERATOR_TOKEN"
MIN_TOKEN_CHARS = 32
MAX_BODY_BYTES = 16 * 1024
"""The largest request body accepted (the API's bodies are a few hundred bytes)."""
MAX_STREAMS = 64
"""Concurrent replay streams one server serves (more: 503, the browser retries)."""

_PUBLIC_EXACT = frozenset(
    {"/", "/demo", "/healthz", "/recordings", "/ui/demo.js", "/ui/demo.css", "/ui/style.css"}
)
_PUBLIC_PREFIXES = ("/recordings/",)
_TOKEN = re.compile(r"[A-Za-z0-9._~+/=-]+")

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (
        b"content-security-policy",
        b"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        b"media-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; "
        b"frame-ancestors 'none'",
    ),
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
)


class TokenError(ValueError):
    """The configured operator token is unusable (``str(err)`` never contains it)."""


@dataclass(frozen=True)
class PublicSettings:
    operator_token: str | None = None
    """None: no live surface (recordings only)."""
    max_body_bytes: int = MAX_BODY_BYTES
    max_streams: int = MAX_STREAMS

    def __post_init__(self) -> None:
        if self.operator_token is not None:
            check_token(self.operator_token)

    def __repr__(self) -> str:  # never print the token
        live = "set" if self.operator_token else "none"
        return f"PublicSettings(operator_token=<{live}>, max_body_bytes={self.max_body_bytes})"


def check_token(token: str) -> None:
    if len(token) < MIN_TOKEN_CHARS or not _TOKEN.fullmatch(token):
        raise TokenError(
            f"{OPERATOR_TOKEN_ENV} must be at least {MIN_TOKEN_CHARS} characters of "
            "[A-Za-z0-9._~+/=-] (e.g. `openssl rand -hex 32`)"
        )


def operator_token_from_env(env: MutableMapping[str, str] | None = None) -> str | None:
    """The operator token from the environment (unset or empty: None); raises
    :class:`TokenError` for a weak one."""
    value = (env if env is not None else os.environ).get(OPERATOR_TOKEN_ENV, "").strip()
    if not value:
        return None
    check_token(value)
    return value


def token_matches(authorization: str | None, token: str) -> bool:
    """Whether an ``Authorization`` header value is ``Bearer <token>`` (constant time
    in the token's content)."""
    scheme, _, given = (authorization or "").strip().partition(" ")
    if scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(given.strip().encode(), token.encode())


def is_public_request(method: str, path: str) -> bool:
    """What an anonymous visitor may do: read the recordings and the replay page."""
    if method not in ("GET", "HEAD"):
        return False
    segments = path.split("/")
    if any(s in (".", "..") for s in segments) or "\\" in path or "//" in path:
        return False
    return path in _PUBLIC_EXACT or path.startswith(_PUBLIC_PREFIXES)


Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class _TooLarge(Exception):
    pass


class PublicGate:
    """ASGI middleware enforcing the module docstring's rules."""

    def __init__(self, app: ASGIApp, settings: PublicSettings) -> None:
        self.app = app
        self.settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":  # websockets and anything else: nothing is public
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return

        async def send_secure(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower() not in {name for name, _ in SECURITY_HEADERS}
                ]
                message["headers"] = [*headers, *SECURITY_HEADERS]
            await send(message)

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", ""))
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        if not is_public_request(method, path):
            token = self.settings.operator_token
            if token is None:
                await _reply(send_secure, 404, "not_found", "not found")
                return
            raw = headers.get(b"authorization")
            given = raw.decode("latin-1") if raw is not None else None
            if not token_matches(given, token):
                await _reply(
                    send_secure,
                    401,
                    "unauthorized",
                    "this route needs the operator token (Authorization: Bearer ...)",
                    extra=[(b"www-authenticate", b'Bearer realm="showrunner"')],
                )
                return

        limit = self.settings.max_body_bytes
        length = headers.get(b"content-length")
        if length is not None:
            try:
                declared = int(length)
            except ValueError:
                await _reply(send_secure, 400, "bad_request", "bad Content-Length")
                return
            if declared > limit:
                await _reply(send_secure, 413, "too_large", f"request bodies are at most {limit} B")
                return
        try:
            first = await _read_body(receive, limit)
        except _TooLarge:
            await _reply(send_secure, 413, "too_large", f"request bodies are at most {limit} B")
            return
        delivered = False

        async def replay_receive() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return first
            return await receive()

        await self.app(scope, replay_receive, send_secure)


async def _read_body(receive: Receive, limit: int) -> Message:
    """The whole request body as one message (at most ``limit`` bytes)."""
    chunks: list[bytes] = []
    size = 0
    while True:
        message = await receive()
        if message["type"] != "http.request":
            return message  # a disconnect: pass it on
        body = message.get("body", b"")
        size += len(body)
        if size > limit:
            raise _TooLarge
        chunks.append(body)
        if not message.get("more_body", False):
            return {"type": "http.request", "body": b"".join(chunks), "more_body": False}


async def _reply(
    send: Send,
    status: int,
    code: str,
    detail: str,
    *,
    extra: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps({"error": code, "detail": detail, "view": None}).encode()
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
        *(extra or []),
    ]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})
