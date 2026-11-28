from __future__ import annotations

import email.utils
import time
from collections.abc import Mapping
from typing import Any

import pytest

from kit.llm.errors import (
    ANTHROPIC_ERROR_TYPE_FLAGS,
    OPENAI_ERROR_CODE_FLAGS,
    AdapterError,
    AuthError,
    BadRequestError,
    CallerError,
    ConflictError,
    ContextLengthError,
    ErrorFlags,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    ModelNotFoundError,
    OverloadedError,
    ProviderError,
    QuotaExhaustedError,
    RateLimitError,
    RefusalError,
    RetryableError,
    SchemaValidationError,
    ServerError,
    StreamInterruptedError,
    TruncatedError,
    UnsupportedCapability,
    UnusableAnswerError,
    error_from_status,
    flags_for_error_type,
    parse_retry_after,
)


@pytest.mark.parametrize(
    ("cls", "retryable", "fallback_ok", "trips_breaker"),
    [
        (RateLimitError, True, True, False),
        (ServerError, True, True, True),
        (OverloadedError, True, True, True),
        (ConflictError, True, True, False),
        (LLMTimeoutError, True, True, True),
        (LLMConnectionError, True, True, True),
        (StreamInterruptedError, True, True, True),
        (AuthError, False, True, False),
        (QuotaExhaustedError, False, True, False),
        (ModelNotFoundError, False, True, False),
        (BadRequestError, False, False, False),
        (ContextLengthError, False, True, False),
        (UnsupportedCapability, False, True, False),
        (RefusalError, False, False, False),  # refusal policy: no fallback by default
        (SchemaValidationError, False, True, False),
        (TruncatedError, False, True, False),
        (AdapterError, False, False, False),
        (ProviderError, False, True, True),
    ],
)
def test_flags(
    cls: type[LLMError], retryable: bool, fallback_ok: bool, trips_breaker: bool
) -> None:
    err = cls("x")
    assert (err.retryable, err.fallback_ok, err.trips_breaker) == (
        retryable,
        fallback_ok,
        trips_breaker,
    )
    assert issubclass(cls, LLMError)


def test_hierarchy() -> None:
    assert issubclass(OverloadedError, ServerError)
    assert issubclass(StreamInterruptedError, LLMConnectionError)
    assert issubclass(ContextLengthError, BadRequestError)
    for cls in (AuthError, BadRequestError, UnsupportedCapability):
        assert issubclass(cls, CallerError)
    for cls in (RefusalError, SchemaValidationError, TruncatedError):
        assert issubclass(cls, UnusableAnswerError)
    for cls in (RateLimitError, ServerError, LLMTimeoutError, LLMConnectionError):
        assert issubclass(cls, RetryableError)


@pytest.mark.parametrize(
    ("status", "kw", "cls"),
    [
        (429, {}, RateLimitError),
        (401, {}, AuthError),
        (403, {}, AuthError),
        (400, {}, BadRequestError),
        (404, {}, ModelNotFoundError),
        (400, {"model_not_found": True}, ModelNotFoundError),
        (402, {}, QuotaExhaustedError),
        (429, {"quota_exhausted": True}, QuotaExhaustedError),
        (409, {}, ConflictError),
        (200, {"overloaded": True}, OverloadedError),
        (200, {"rate_limited": True}, RateLimitError),
        (400, {"rate_limited": True}, RateLimitError),
        (500, {"context_length": True}, ContextLengthError),
        (422, {}, BadRequestError),
        (400, {"context_length": True}, ContextLengthError),
        (408, {}, LLMTimeoutError),
        (504, {}, LLMTimeoutError),
        (500, {}, ServerError),
        (502, {}, ServerError),
        (500, {"overloaded": True}, OverloadedError),
        (503, {}, OverloadedError),
        (529, {}, OverloadedError),
        (418, {}, ProviderError),
    ],
)
def test_error_from_status(status: int, kw: dict[str, Any], cls: type[LLMError]) -> None:
    err = error_from_status(status, "boom", provider="p", model="m", request_id="r", **kw)
    assert type(err) is cls
    assert err.status_code == status
    assert "boom" in str(err)
    assert "p/m" in str(err)
    assert "request_id=r" in str(err)


def test_rate_limit_carries_retry_after() -> None:
    err = error_from_status(429, headers={"Retry-After": "7"})
    assert isinstance(err, RateLimitError)
    assert err.retry_after == 7.0


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (None, None),
        ({}, None),
        ({"retry-after": "3"}, 3.0),
        ({"retry-after": "1.5"}, 1.5),
        ({"retry-after-ms": "250"}, 0.25),
        ({"retry-after": "-4"}, 0.0),
        ({"retry-after": "soon"}, None),
    ],
)
def test_parse_retry_after(headers: dict[str, str] | None, expected: float | None) -> None:
    assert parse_retry_after(headers) == expected


def test_parse_retry_after_http_date() -> None:
    when = email.utils.formatdate(time.time() + 30, usegmt=True)
    value = parse_retry_after({"Retry-After": when})
    assert value is not None
    assert 25 <= value <= 31


def test_unusable_answer_carries_response_and_schema_errors() -> None:
    err = SchemaValidationError("bad", errors=["x: missing"], raw_output="{}", response="R")
    assert err.errors == ["x: missing"]
    assert err.raw_output == "{}"
    assert err.response == "R"


def test_retry_after_on_any_error_and_explicit_value_wins() -> None:
    err = error_from_status(503, headers={"retry-after": "3"})
    assert isinstance(err, OverloadedError)
    assert err.retry_after == 3.0
    gemini = error_from_status(429, headers={"retry-after": "3"}, retry_after=12.5)
    assert gemini.retry_after == 12.5  # e.g. RetryInfo.retryDelay from the error body
    assert LLMError("x").retry_after is None


@pytest.mark.parametrize(
    ("status", "header", "retryable"),
    [(500, "false", False), (400, "true", True), (500, None, True), (429, "FALSE", False)],
)
def test_x_should_retry_overrides_instance_only(
    status: int, header: str | None, retryable: bool
) -> None:
    headers = {"x-should-retry": header} if header is not None else {}
    err = error_from_status(status, headers=headers)
    assert err.retryable is retryable
    assert type(err).retryable is not retryable or header is None  # class default untouched


def test_instance_override_does_not_leak_to_class() -> None:
    err = ServerError("x", retryable=False, fallback_ok=False)
    assert (err.retryable, err.fallback_ok) == (False, False)
    assert (ServerError("y").retryable, ServerError("y").fallback_ok) == (True, True)


# ---------------------------------------------------------------------- review round 2


@pytest.mark.parametrize(
    ("error_type", "table", "cls"),
    [
        ("api_error", ANTHROPIC_ERROR_TYPE_FLAGS, ServerError),
        ("overloaded_error", ANTHROPIC_ERROR_TYPE_FLAGS, OverloadedError),
        ("rate_limit_error", ANTHROPIC_ERROR_TYPE_FLAGS, RateLimitError),
        ("billing_error", ANTHROPIC_ERROR_TYPE_FLAGS, QuotaExhaustedError),
        ("invalid_request_error", ANTHROPIC_ERROR_TYPE_FLAGS, BadRequestError),
        ("authentication_error", ANTHROPIC_ERROR_TYPE_FLAGS, AuthError),
        ("permission_error", ANTHROPIC_ERROR_TYPE_FLAGS, AuthError),
        ("not_found_error", ANTHROPIC_ERROR_TYPE_FLAGS, ModelNotFoundError),
        ("insufficient_quota", OPENAI_ERROR_CODE_FLAGS, QuotaExhaustedError),
        ("context_length_exceeded", OPENAI_ERROR_CODE_FLAGS, ContextLengthError),
        ("model_not_found", OPENAI_ERROR_CODE_FLAGS, ModelNotFoundError),
        ("server_error", OPENAI_ERROR_CODE_FLAGS, ServerError),
    ],
)
def test_in_stream_errors_classified_by_payload_type(
    error_type: str, table: Mapping[str, ErrorFlags], cls: type[LLMError]
) -> None:
    err = error_from_status(200, "in-stream", **flags_for_error_type(error_type, extra=table))
    assert type(err) is cls


def test_in_stream_api_error_is_retryable() -> None:  # R2 MINOR 3
    err = error_from_status(200, server_error=True)
    assert isinstance(err, ServerError)
    assert (err.retryable, err.trips_breaker) == (True, True)
    assert flags_for_error_type("unknown_thing") == {}
    assert flags_for_error_type(None) == {}


def test_trips_breaker_overridable_per_instance() -> None:  # R2 NIT 1
    err = ServerError("x", trips_breaker=False)
    assert err.trips_breaker is False
    assert ServerError("y").trips_breaker is True


def test_refusal_policy() -> None:  # R2 policy
    err = RefusalError("no")
    assert (err.retryable, err.fallback_ok, err.trips_breaker) == (False, False, False)
    assert RefusalError("opt-in", fallback_ok=True).fallback_ok is True


# ---------------------------------------------------------------------- review round 3


def test_error_type_table_is_read_only_and_extensible_per_adapter() -> None:
    with pytest.raises(TypeError):
        ANTHROPIC_ERROR_TYPE_FLAGS["x"] = {"overloaded": True}  # type: ignore[index]
    extra: dict[str, ErrorFlags] = {
        "resource_exhausted": {"rate_limited": True},
        "api_error": {"overloaded": True},
    }
    assert flags_for_error_type("RESOURCE_EXHAUSTED", extra=extra) == {"rate_limited": True}
    assert flags_for_error_type("api_error", extra=extra) == {"overloaded": True}  # extra wins
    assert flags_for_error_type("resource_exhausted") == {}  # did not leak into the table


def test_no_provider_meaning_in_the_shared_default() -> None:
    """The trap: the same type string means different things per provider, and flags win
    over the status. With no table, the HTTP status decides."""
    for t in ("invalid_request_error", "api_error", "overloaded_error", "insufficient_quota"):
        assert flags_for_error_type(t) == {}
    # OpenAI sends invalid_request_error with 401 / 404: the status must win there
    assert type(error_from_status(401, **flags_for_error_type("invalid_request_error"))) is (
        AuthError
    )
    assert type(error_from_status(404, **flags_for_error_type("invalid_request_error"))) is (
        ModelNotFoundError
    )
    # Ollama sends api_error for e.g. 429: the status must win
    assert type(error_from_status(429, **flags_for_error_type("api_error"))) is RateLimitError
    # the OpenAI table deliberately leaves the ambiguous *type* unmapped
    assert "invalid_request_error" not in OPENAI_ERROR_CODE_FLAGS


# ---------------------------------------------------------------------- review round 4


@pytest.mark.parametrize(
    ("error_type", "cls"),
    [("timeout_error", LLMTimeoutError), ("conflict_error", ConflictError)],
)
def test_timeout_and_conflict_flags(error_type: str, cls: type[LLMError]) -> None:
    flags = flags_for_error_type(error_type, extra=ANTHROPIC_ERROR_TYPE_FLAGS)
    err = error_from_status(
        200,
        "in-stream",
        headers={"x-should-retry": "false", "retry-after": "3"},
        request_id="req_9",
        **flags,
    )
    assert type(err) is cls
    # the uniform handling adapters used to lose by building errors by hand
    assert (err.retryable, err.retry_after, err.request_id) == (False, 3.0, "req_9")


ALL_FLAGS: list[tuple[str, type[LLMError]]] = [
    ("quota_exhausted", QuotaExhaustedError),
    ("rate_limited", RateLimitError),
    ("overloaded", OverloadedError),
    ("server_error", ServerError),
    ("timeout", LLMTimeoutError),
    ("conflict", ConflictError),
    ("context_length", ContextLengthError),
    ("model_not_found", ModelNotFoundError),
    ("auth", AuthError),
    ("bad_request", BadRequestError),
]
STATUSES = [200, 400, 401, 402, 403, 404, 408, 409, 413, 429, 500, 503, 504, 529]


@pytest.mark.parametrize(("flag", "cls"), ALL_FLAGS)
@pytest.mark.parametrize("status", STATUSES)
def test_every_explicit_flag_wins_over_every_status(
    flag: str, cls: type[LLMError], status: int
) -> None:
    """R4 (Gemini author item 2): e.g. a non-model 404 mapped with bad_request=True."""
    err = error_from_status(status, **{flag: True})  # type: ignore[arg-type]
    assert type(err) is cls
    assert err.status_code == status
