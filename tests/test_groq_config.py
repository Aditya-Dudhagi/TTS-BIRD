"""Tests for centralized Groq configuration and live-client initialization."""

from types import SimpleNamespace

import httpx
import pytest
from groq import APIStatusError, AuthenticationError, NotFoundError

from decosearch.client import (
    GroqAPIError,
    GroqAuthenticationError,
    GroqClientWrapper,
    GroqConfigurationError,
    GroqModelError,
)
from decosearch.config import ENV_FILE, PROJECT_ROOT, get_groq_api_key


def test_groq_configuration_uses_project_root_env_file():
    assert ENV_FILE == PROJECT_ROOT / ".env"
    assert ENV_FILE.is_absolute()


def test_canonical_groq_key_takes_precedence_over_legacy_alias(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "canonical-test-key")
    monkeypatch.setenv("API_KEY", "legacy-test-key")

    assert get_groq_api_key() == "canonical-test-key"


def test_legacy_api_key_remains_compatible(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("API_KEY", "legacy-test-key")

    assert get_groq_api_key() == "legacy-test-key"


def test_live_client_requires_a_key_without_falling_back_to_mock(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)

    with pytest.raises(GroqConfigurationError, match="GROQ_API_KEY is not configured"):
        GroqClientWrapper(offline_mode=False)


@pytest.mark.parametrize(
    ("error_type", "status_code", "expected_error"),
    [
        (AuthenticationError, 401, GroqAuthenticationError),
        (NotFoundError, 404, GroqModelError),
        (APIStatusError, 503, GroqAPIError),
    ],
)
def test_groq_request_failures_are_reported_by_category(
    error_type, status_code, expected_error
):
    response = httpx.Response(
        status_code,
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )
    error = error_type(
        "test failure",
        response=response,
        body={"error": "test failure"},
    )

    def fail_request(**_kwargs):
        raise error

    client = GroqClientWrapper(api_key="unit-test-key")
    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=fail_request)
        )
    )

    with pytest.raises(expected_error) as raised:
        client.complete("test prompt")

    assert "unit-test-key" not in str(raised.value)
