"""Error taxonomy for every LLM call made through the kit.

Every adapter maps its provider/SDK exceptions onto exactly one class below
(see :meth:`kit.llm.adapters.base.LLMAdapter._map_error`). Reliability code
(retry, rate limiter, router, circuit breaker) switches on these classes and on
three flags, never on provider exception types or status codes:

``retryable``
    Re-sending the *same request to the same model* may succeed (after a
    delay). Retry code backs off and retries only these.
``fallback_ok``
    Sending the request to a *different* provider/model is sensible. The router
    falls back on these once retries are exhausted (or immediately for
    non-retryable ones).
``trips_breaker``
    The error is evidence that the provider/model is unhealthy, so it counts
    toward a circuit-breaker trip. Server, overload, timeout and connection
    errors count; caller errors, unusable answers and adapter bugs do not.
    **Rate limits do not count by default**: a 429 means "slow down", which the
    rate limiter and ``retry_after`` handle; a breaker may opt in by policy.

The flags are class-level defaults that a single error *instance* may override
(e.g. the provider's ``x-should-retry: false`` header makes one 5xx
non-retryable), so reliability code must read them **from the instance**
(``err.retryable``), never from the class.

``retry_after`` (seconds, or None) lives on every error, because 503/529 carry
``retry-after`` too and Gemini puts the delay in its error body.

Hierarchy (flags: retryable / fallback_ok / trips_breaker)::

    LLMError
    ├── RetryableError                 T / T / T
    │   ├── RateLimitError             T / T / F   429, temporary
    │   ├── ServerError                T / T / T   5xx
    │   │   └── OverloadedError        T / T / T   529 / 503 / in-stream "overloaded"
    │   ├── ConflictError              T / T / F   409 (both SDKs retry it)
    │   ├── LLMTimeoutError            T / T / T   request or read timeout, 408 / 504
    │   └── LLMConnectionError         T / T / T   DNS / TCP / TLS failure, dropped connection
    │       └── StreamInterruptedError T / T / T   stream ended before the stop event
    ├── CallerError                    F / . / F   fix the config or the request
    │   ├── AuthError                  F / T / F   401 / 403 (another provider may work)
    │   ├── QuotaExhaustedError        F / T / F   402, hard-quota 429 (spend limit, daily quota)
    │   ├── ModelNotFoundError         F / T / F   404 / unknown or deprecated model id
    │   ├── BadRequestError            F / F / F   400 / 413 / 415 / 422: our request is malformed
    │   │   └── ContextLengthError     F / T / F   input too long (larger window may work)
    │   └── UnsupportedCapability      F / T / F   raised before any network call
    ├── UnusableAnswerError            F / T / F   call succeeded, answer can't be used
    │   ├── RefusalError               F / F / F   model refused / safety filter (see policy)
    │   ├── SchemaValidationError      F / T / F   structured output invalid after the repair retry
    │   └── TruncatedError             F / T / F   hit max_output_tokens / context window
    ├── AdapterError                   F / F / F   adapter bug or unsupported provider behaviour
    └── ProviderError                  F / T / T   anything unclassified

Refusal policy: a refusal is an answer about the *content*, not a provider health
problem. ``RefusalError`` is not retryable, does not trip the breaker, and does **not**
fall back to another model by default (``fallback_ok=False``): shopping a refused
request around providers until one complies is a decision the caller must make
explicitly (catch ``RefusalError`` and re-route, or construct it with
``fallback_ok=True``).

In-stream errors (an error event inside an HTTP-200 stream) are classified by the
error *type* in their payload, not by the status: adapters pass
``**flags_for_error_type(payload_type, extra=<their provider's table>)`` (or the
explicit flags) to :func:`error_from_status` with ``status_code=200``. Type
strings are provider-specific (see the note above the per-provider tables): never
reuse another provider's table. Every classification an adapter needs is a flag
(including ``timeout`` and ``conflict``), so adapters never construct taxonomy
errors by hand and always get ``x-should-retry``, ``retry_after``, headers and the
request id handled uniformly.

Names avoid shadowing builtins (``LLMTimeoutError``, ``LLMConnectionError``).
"""

from __future__ import annotations

import email.utils
import time
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, TypedDict


class LLMError(Exception):
    """Base class of every error raised by the LLM layer.

    Attributes are filled by the adapter that raised it; the adapter base class
    fills ``provider`` and ``model`` when a subclass left them empty.
    """

    # Class defaults; an instance may override them (see module docstring).
    retryable: bool = False
    fallback_ok: bool = True
    trips_breaker: bool = False

    def __init__(
        self,
        message: str = "",
        *,
        provider: str | None = None,
        model: str | None = None,
        status_code: int | None = None,
        request_id: str | None = None,
        body: Any = None,
        retry_after: float | None = None,
        retryable: bool | None = None,
        fallback_ok: bool | None = None,
        trips_breaker: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.request_id = request_id
        self.body = body
        self.retry_after = retry_after
        """Seconds to wait before retrying, if the provider said (header or body)."""
        if retryable is not None:
            self.retryable = retryable
        if fallback_ok is not None:
            self.fallback_ok = fallback_ok
        if trips_breaker is not None:
            self.trips_breaker = trips_breaker

    def __str__(self) -> str:
        where = "/".join(p for p in (self.provider, self.model) if p)
        parts = [self.message or type(self).__name__]
        if self.status_code is not None:
            parts.append(f"status={self.status_code}")
        if where:
            parts.append(f"at {where}")
        if self.request_id:
            parts.append(f"request_id={self.request_id}")
        return " ".join(parts)


# --------------------------------------------------------------------------- retryable


class RetryableError(LLMError):
    """Transient failure: the same request may succeed if retried later."""

    retryable = True
    fallback_ok = True
    trips_breaker = True


class RateLimitError(RetryableError):
    """Temporary rate limit (HTTP 429). Not a health signal by default (see module doc)."""

    trips_breaker = False


class ServerError(RetryableError):
    """HTTP 5xx from the provider."""


class OverloadedError(ServerError):
    """Provider reports overload (Anthropic 529 / in-stream ``overloaded_error``, 503)."""


class ConflictError(RetryableError):
    """HTTP 409 (e.g. a lock/concurrency conflict). The SDKs retry it; so do we."""

    trips_breaker = False


class LLMTimeoutError(RetryableError):
    """Connect/read/write timeout or provider-side deadline exceeded (HTTP 408/504 too)."""


class LLMConnectionError(RetryableError):
    """Network-level failure before a complete response was received."""


class StreamInterruptedError(LLMConnectionError):
    """A stream ended (or broke) before the provider signalled the end of the message."""


# --------------------------------------------------------------------------- caller / config


class CallerError(LLMError):
    """The request or configuration is wrong; retrying the same request will not help."""

    retryable = False
    trips_breaker = False


class AuthError(CallerError):
    """HTTP 401/403: missing/invalid key or no permission. Another provider may still work."""

    fallback_ok = True


class QuotaExhaustedError(CallerError):
    """A hard quota or spend limit: HTTP 402, or a 429 the provider marks as non-temporary
    (OpenAI ``insufficient_quota``, Anthropic spend-limit errors, Gemini daily quota).
    Backing off will not help; another provider may."""

    fallback_ok = True


class ModelNotFoundError(CallerError):
    """The model id is unknown, deprecated or not available to this key (usually HTTP 404).
    A configuration problem like auth, so another provider/model may work."""

    fallback_ok = True


class BadRequestError(CallerError):
    """HTTP 400/413/415/422: the provider rejected the request as malformed.

    Usually a bug in our request or in an adapter's compile step, so falling
    back would just hide it: ``fallback_ok`` is False.
    """

    fallback_ok = False


class ContextLengthError(BadRequestError):
    """Input (plus max output) exceeds the model's context window.

    A model with a larger window may succeed, and context compaction can react
    to this specifically.
    """

    fallback_ok = True


class UnsupportedCapability(CallerError):
    """The request needs something the target model does not support.

    Raised by :func:`kit.llm.capabilities.check_request` or an adapter's
    ``_check_request`` *before* any network call, instead of silently dropping
    or degrading the feature. ``capability`` names the offending feature (e.g.
    ``"effort"``, ``"input_modalities.image"``, ``"effort+tool_choice"``).
    """

    fallback_ok = True

    def __init__(self, message: str = "", *, capability: str = "", **kw: Any) -> None:
        super().__init__(message, **kw)
        self.capability = capability


# --------------------------------------------------------------------------- unusable answer


class UnusableAnswerError(LLMError):
    """The provider call succeeded but the answer cannot be used.

    ``response`` holds the canonical :class:`~kit.llm.types.Response` that was
    judged unusable (for logging / failure analysis). Not retryable as-is (the
    same request tends to produce the same answer); a different model may do
    better, so ``fallback_ok`` is True. Raised directly for answers that are
    not final (e.g. ``StopReason.PAUSE`` / ``OTHER`` where a final answer was
    required).
    """

    retryable = False
    fallback_ok = True
    trips_breaker = False

    def __init__(self, message: str = "", *, response: Any = None, **kw: Any) -> None:
        super().__init__(message, **kw)
        self.response = response


class RefusalError(UnusableAnswerError):
    """The model refused, or a provider safety filter blocked the output.

    No fallback by default (see the refusal policy in the module docstring)."""

    fallback_ok = False


class SchemaValidationError(UnusableAnswerError):
    """Structured output failed validation, including after the one repair retry.

    ``errors`` is a human-readable list of validation problems from the last
    attempt; ``raw_output`` is the text that failed to validate.
    """

    def __init__(
        self,
        message: str = "",
        *,
        errors: list[str] | None = None,
        raw_output: str | None = None,
        **kw: Any,
    ) -> None:
        super().__init__(message, **kw)
        self.errors = errors or []
        self.raw_output = raw_output


class TruncatedError(UnusableAnswerError):
    """Output stopped at ``max_output_tokens`` (or the context window) where a complete
    answer was required."""


# --------------------------------------------------------------------------- other


class AdapterError(LLMError):
    """An adapter bug or provider behaviour the kit does not support.

    Examples: a stream that violates the event protocol, canonical objects that
    fail validation, a provider-executed (server-side) tool block, and HTTP
    client/configuration errors (unsupported URL scheme, local protocol error, too
    many redirects). Not retried, no fallback (it would hide the bug), not a
    provider-health signal.
    """

    retryable = False
    fallback_ok = False
    trips_breaker = False


class ProviderError(LLMError):
    """An error the adapter could not classify. Not retried; the router may fall back,
    and it counts toward the breaker (unknown provider failures are a health signal)."""

    retryable = False
    fallback_ok = True
    trips_breaker = True


# --------------------------------------------------------------------------- helpers for adapters


def parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    """Seconds to wait from ``retry-after`` / ``retry-after-ms`` headers, or None.

    Accepts delta-seconds, an HTTP date, or OpenAI-style ``retry-after-ms``.
    Header lookup is case-insensitive.
    """
    if not headers:
        return None
    lower = {k.lower(): v for k, v in headers.items()}
    ms = lower.get("retry-after-ms")
    if ms is not None:
        try:
            return max(0.0, float(ms) / 1000.0)
        except ValueError:
            pass
    value = lower.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, when.timestamp() - time.time())


def _should_retry_header(headers: Mapping[str, str] | None) -> bool | None:
    if not headers:
        return None
    value = {k.lower(): v for k, v in headers.items()}.get("x-should-retry")
    if value is None:
        return None
    if value.strip().lower() == "true":
        return True
    if value.strip().lower() == "false":
        return False
    return None


def error_from_status(
    status_code: int,
    message: str = "",
    *,
    headers: Mapping[str, str] | None = None,
    provider: str | None = None,
    model: str | None = None,
    request_id: str | None = None,
    body: Any = None,
    retry_after: float | None = None,
    overloaded: bool = False,
    server_error: bool = False,
    rate_limited: bool = False,
    quota_exhausted: bool = False,
    context_length: bool = False,
    model_not_found: bool = False,
    auth: bool = False,
    bad_request: bool = False,
    timeout: bool = False,
    conflict: bool = False,
) -> LLMError:
    """Map an HTTP status (plus what the adapter learned from the error body) to the taxonomy.

    Adapters call this from ``_map_error``. The classification flags come from
    the provider's error *body* and **win over the status code**, because the
    status alone is ambiguous: Anthropic sends ``overloaded_error`` /
    ``rate_limit_error`` / ``api_error`` inside an HTTP 200 stream (use
    :func:`flags_for_error_type`); a 429 may be a temporary
    limit or a hard quota; a 400 may be a context-length problem.

    ``retry_after`` (e.g. from Gemini's ``RetryInfo.retryDelay``) wins over the
    ``retry-after`` headers. An ``x-should-retry: true|false`` header overrides
    ``retryable`` on the returned instance, as the provider SDKs do.
    """
    kw: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "status_code": status_code,
        "request_id": request_id,
        "body": body,
        "retry_after": retry_after if retry_after is not None else parse_retry_after(headers),
        "retryable": _should_retry_header(headers),
    }
    # Explicit flags always win over the status (in this order); the status only decides
    # when no flag is set.
    flagged: list[tuple[bool, type[LLMError]]] = [
        (quota_exhausted, QuotaExhaustedError),
        (rate_limited, RateLimitError),
        (overloaded, OverloadedError),
        (server_error, ServerError),
        (timeout, LLMTimeoutError),
        (conflict, ConflictError),
        (context_length, ContextLengthError),
        (model_not_found, ModelNotFoundError),
        (auth, AuthError),
        (bad_request, BadRequestError),
    ]
    cls: type[LLMError] = next((c for flag, c in flagged if flag), _class_for_status(status_code))
    return cls(message, **kw)


def _class_for_status(status_code: int) -> type[LLMError]:
    """The default class for an HTTP status (used only when no flag is set)."""
    if status_code == 402:
        return QuotaExhaustedError
    if status_code == 404:
        return ModelNotFoundError
    if status_code == 429:
        return RateLimitError
    if status_code in (401, 403):
        return AuthError
    if status_code in (408, 504):
        return LLMTimeoutError
    if status_code == 409:
        return ConflictError
    if status_code in (503, 529):
        return OverloadedError
    if status_code >= 500:
        return ServerError
    if status_code in (400, 413, 415, 422):
        return BadRequestError
    return ProviderError


class ErrorFlags(TypedDict, total=False):
    """The classification flags of :func:`error_from_status` (for ``**`` unpacking)."""

    overloaded: bool
    server_error: bool
    rate_limited: bool
    quota_exhausted: bool
    context_length: bool
    model_not_found: bool
    auth: bool
    bad_request: bool
    timeout: bool
    conflict: bool


# There is deliberately no shared error-type table: type strings mean different things
# at different providers, and the flags win over the HTTP status, so a shared meaning is
# a trap (Anthropic's ``invalid_request_error`` is a 400, but OpenAI also sends
# ``invalid_request_error`` with 401 and 404 responses; Anthropic's ``api_error`` is a
# 5xx, but Ollama sends ``api_error`` for every status except 400/404). Each adapter
# passes its own table to :func:`flags_for_error_type` (``extra=``), e.g. one of the
# per-provider tables below, copied and adjusted.

#: Anthropic's documented error ``type`` strings (HTTP error bodies and in-stream
#: ``event: error``). Only correct for the Anthropic API.
ANTHROPIC_ERROR_TYPE_FLAGS: Mapping[str, ErrorFlags] = MappingProxyType(
    {
        "overloaded_error": {"overloaded": True},
        "api_error": {"server_error": True},
        "rate_limit_error": {"rate_limited": True},
        "billing_error": {"quota_exhausted": True},
        "not_found_error": {"model_not_found": True},
        "authentication_error": {"auth": True},
        "permission_error": {"auth": True},
        "invalid_request_error": {"bad_request": True},
        "request_too_large": {"bad_request": True},
        "timeout_error": {"timeout": True},
        "conflict_error": {"conflict": True},
    }
)

#: OpenAI's error ``code`` strings whose meaning does not depend on the status. Not the
#: ``type`` field: OpenAI's ``invalid_request_error`` type covers 400, 401 and 404 alike,
#: so it must not be mapped to a flag (let the status decide).
OPENAI_ERROR_CODE_FLAGS: Mapping[str, ErrorFlags] = MappingProxyType(
    {
        "insufficient_quota": {"quota_exhausted": True},
        "context_length_exceeded": {"context_length": True},
        "model_not_found": {"model_not_found": True},
        "rate_limit_exceeded": {"rate_limited": True},
        "server_error": {"server_error": True},
    }
)


def flags_for_error_type(
    error_type: str | None, extra: Mapping[str, ErrorFlags] | None = None
) -> ErrorFlags:
    """Classification flags for a provider error type string, looked up in the adapter's
    own table ``extra`` (e.g. :data:`ANTHROPIC_ERROR_TYPE_FLAGS`). Empty if the string is
    unknown or no table is given: there is no shared default (see the note above the
    tables), and with no flags the HTTP status decides.
    """
    key = (error_type or "").strip().lower()
    if extra is not None and key in extra:
        return ErrorFlags(**extra[key])
    return ErrorFlags()
