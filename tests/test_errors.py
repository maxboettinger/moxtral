from __future__ import annotations

from collections.abc import Iterator

import httpx2
import pytest

from moxtral import errors as errors_module
from moxtral.errors import (
    ApiError,
    ConfigError,
    MoxtralError,
    format_debug_exception,
    redact,
    translate_exception,
    translate_private_exception,
)


class FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class FakeSdkError(Exception):
    def __init__(
        self,
        *,
        status_code: object | None = None,
        raw_status_code: int | None = None,
        message: str = "untrusted response body",
        body: object | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.headers = {"x-request-id": "request-id"}
        self.body = body
        self.raw_response = FakeResponse(raw_status_code) if raw_status_code is not None else None


_DEBUG_HINT = " Run 'moxtral --debug <command> ...' to see the API response."


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (401, "Authentication failed. Check your Mistral API key and configuration."),
        (
            403,
            "Permission denied. Check your Mistral API key and account permissions.",
        ),
        (429, "Mistral rate limit reached. Wait and retry the request."),
        (422, "Invalid API request. Check the supplied options and try again." + _DEBUG_HINT),
        (400, "Mistral rejected the request (HTTP 400)." + _DEBUG_HINT),
        (404, "Mistral rejected the request (HTTP 404)." + _DEBUG_HINT),
        (413, "Mistral rejected the request (HTTP 413)." + _DEBUG_HINT),
        (418, "Mistral rejected the request (HTTP 418)." + _DEBUG_HINT),
        (503, "Mistral server error (HTTP 503). Wait and retry the request."),
    ],
)
def test_translate_exception_maps_api_statuses(
    status_code: int,
    expected: str,
) -> None:
    translated = translate_exception(
        FakeSdkError(status_code=status_code, message="private response body")
    )

    assert isinstance(translated, ApiError)
    assert translated.status_code == status_code
    assert str(translated) == expected
    assert "private response body" not in str(translated)


def test_translate_exception_reads_raw_response_status() -> None:
    translated = translate_exception(FakeSdkError(status_code="not-a-status", raw_status_code=401))

    assert isinstance(translated, ApiError)
    assert translated.status_code == 401
    assert "API key" in str(translated)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (TimeoutError("secret body"), "The Mistral request timed out. Try again."),
        (
            httpx2.ReadTimeout("secret body"),
            "The Mistral request timed out. Try again.",
        ),
        (
            ConnectionError("secret body"),
            "Could not connect to Mistral. Check your network and try again.",
        ),
        (
            httpx2.ConnectError("secret body"),
            "Could not connect to Mistral. Check your network and try again.",
        ),
    ],
    ids=["timeout", "read", "connection", "connect"],
)
def test_translate_exception_maps_transport_failures(
    error: Exception,
    expected: str,
) -> None:
    translated = translate_exception(error)

    assert errors_module.error_code(translated) == "api_error"
    assert isinstance(translated, ApiError)
    assert str(translated) == expected
    assert "secret body" not in str(translated)


def test_translate_exception_preserves_domain_error_identity() -> None:
    error = ConfigError("fix the config")

    assert translate_exception(error) is error


def test_translate_exception_hides_unknown_exception_details() -> None:
    translated = translate_exception(RuntimeError("response body with credentials"))

    assert type(translated) is MoxtralError
    assert str(translated) == (
        "Unexpected failure. Run again with 'moxtral --debug <command> ...' for details."
    )
    assert errors_module.error_code(translated) == "unexpected_error"
    assert "credentials" not in str(translated)


def test_translate_exception_tolerates_hostile_public_attributes() -> None:
    class HostileError(Exception):
        @property
        def status_code(self) -> object:
            raise RuntimeError("property failed")

        @property
        def raw_response(self) -> object:
            raise RuntimeError("property failed")

    translated = translate_exception(HostileError("private response body"))

    assert type(translated) is MoxtralError
    assert "private response body" not in str(translated)


_HIDDEN_HINT = " The details are hidden because they can contain voice samples."


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (401, "Authentication failed. Check your Mistral API key and configuration."),
        (422, "Invalid API request. Check the supplied options and try again." + _HIDDEN_HINT),
        (413, "Mistral rejected the request (HTTP 413)." + _HIDDEN_HINT),
        (503, "Mistral server error (HTTP 503). Wait and retry the request."),
    ],
    ids=["401", "422", "413", "503"],
)
def test_translate_private_exception_keeps_status_alone(status_code: int, expected: str) -> None:
    error = FakeSdkError(status_code=status_code, message="private", body="private")

    translated = translate_private_exception(error)

    assert isinstance(translated, ApiError)
    assert translated.status_code == status_code
    assert str(translated) == expected
    assert "private" not in format_debug_exception(translated)


@pytest.mark.parametrize(
    ("error", "code", "expected"),
    [
        (httpx2.ReadTimeout("private"), "api_error", "The Mistral request timed out. Try again."),
        (
            httpx2.ConnectError("private"),
            "api_error",
            "Could not connect to Mistral. Check your network and try again.",
        ),
        (RuntimeError("private"), "unexpected_error", "Unexpected failure." + _HIDDEN_HINT),
        (ConfigError("private"), "unexpected_error", "Unexpected failure." + _HIDDEN_HINT),
    ],
    ids=["read", "connect", "other", "domain"],
)
def test_translate_private_exception_keeps_category_alone(
    error: Exception, code: str, expected: str
) -> None:
    translated = translate_private_exception(error)

    assert translated is not error
    assert errors_module.error_code(translated) == code
    assert str(translated) == expected


def test_redact_replaces_overlaps_repeats_blanks_and_unicode() -> None:
    text = "token-long token-long token blank 🔑秘密 and token"

    assert redact(
        text,
        ["token", "token-long", "", "   ", "🔑秘密"],
    ) == ("[REDACTED] [REDACTED] [REDACTED] blank [REDACTED] and [REDACTED]")


def _raised_error(api_key: str) -> Iterator[Exception]:
    try:
        local_context = f"key={api_key}"
        raise RuntimeError(f"request body contained {api_key}: {local_context}")
    except RuntimeError as error:
        yield error


def test_debug_exception_has_traceback_context_and_redacts_secrets() -> None:
    api_key = "mistral-secret-🔑"
    error = next(_raised_error(api_key))

    formatted = format_debug_exception(
        error,
        secrets=[api_key],
        context=f"processing with {api_key}",
    )

    assert "Traceback (most recent call last)" in formatted
    assert "RuntimeError" in formatted
    assert "Context: processing with [REDACTED]" in formatted
    assert api_key not in formatted


def test_debug_exception_includes_safe_public_sdk_diagnostics() -> None:
    api_key = "sdk-secret-key"
    error = FakeSdkError(
        status_code=422,
        message=f"invalid key {api_key}",
        body={"detail": f"request contained {api_key}"},
    )
    error.headers = {"authorization": f"Bearer {api_key}"}

    formatted = format_debug_exception(error, secrets=[api_key])

    assert "Status code: 422" in formatted
    assert "SDK message:" in formatted
    assert "Response body:" in formatted
    assert "Headers:" in formatted
    assert "request contained [REDACTED]" in formatted
    assert api_key not in formatted


def test_exit_code_constants_are_stable() -> None:
    assert errors_module.EXIT_FAILURE == 1
    assert errors_module.EXIT_USAGE == 2
    assert errors_module.EXIT_SETUP == 3
    assert errors_module.EXIT_INTERRUPTED == 130


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (errors_module.InputError("x"), "input_error"),
        (ConfigError("x"), "config_error"),
        (ApiError("x", status_code=429), "api_error"),
        (errors_module.PersistenceError("x"), "persistence_error"),
        (MoxtralError("x"), "unexpected_error"),
    ],
)
def test_error_code_maps_taxonomy(error: MoxtralError, expected: str) -> None:
    assert errors_module.error_code(error) == expected
