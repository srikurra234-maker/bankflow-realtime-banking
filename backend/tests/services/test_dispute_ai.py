import json
from unittest.mock import Mock

import httpx
import pytest

from app.core.config import settings
from app.services import dispute_ai


@pytest.fixture
def configured_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "test-key")


def mock_api_response(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, object],
    status_code: int = 200,
) -> Mock:
    response = httpx.Response(
        status_code=status_code,
        json=payload,
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )

    mock_post = Mock(return_value=response)
    monkeypatch.setattr(httpx, "post", mock_post)

    return mock_post


def classification_response(classification: dict[str, object]) -> dict[str, object]:
    return {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": json.dumps(classification),
                    }
                ],
            }
        ],
    }


def test_classify_dispute_missing_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "")

    with pytest.raises(
        dispute_ai.DisputeAIError,
        match="OpenAI API key is not configured",
    ):
        dispute_ai.classify_dispute("I was charged twice for the same purchase.")


def test_classify_dispute_empty_description(
    configured_api_key: None,  # noqa: ARG001,
) -> None:
    with pytest.raises(
        dispute_ai.DisputeAIError,
        match="Dispute description cannot be empty",
    ):
        dispute_ai.classify_dispute("   ")


def test_classify_dispute_success(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
) -> None:
    payload = classification_response(
        {
            "category": "duplicate_charge",
            "priority": "medium",
            "reasoning": "Customer reports a duplicate charge.",
        }
    )

    mock_post = mock_api_response(monkeypatch, payload)

    description = "I was charged twice for the same purchase."

    result = dispute_ai.classify_dispute(description)

    assert result.category == "duplicate_charge"
    assert result.priority == "medium"
    assert result.reasoning == ("Customer reports a duplicate charge.")

    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["json"]["input"] == description


def test_classify_dispute_timeout(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
) -> None:
    mock_post = Mock(side_effect=httpx.ReadTimeout("Request timed out"))

    monkeypatch.setattr(httpx, "post", mock_post)

    with pytest.raises(
        dispute_ai.DisputeAIError,
        match="AI classification timed out",
    ):
        dispute_ai.classify_dispute("I do not recognize this transaction.")


def test_classify_dispute_http_error(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
) -> None:
    mock_api_response(
        monkeypatch,
        {"error": "Service unavailable"},
        status_code=503,
    )

    with pytest.raises(
        dispute_ai.DisputeAIError,
        match="OpenAI returned HTTP 503",
    ):
        dispute_ai.classify_dispute("I do not recognize this transaction.")


def test_classify_dispute_connection_error(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
) -> None:
    mock_post = Mock(side_effect=httpx.ConnectError("Connection failed"))

    monkeypatch.setattr(httpx, "post", mock_post)

    with pytest.raises(
        dispute_ai.DisputeAIError,
        match="Unable to connect to OpenAI",
    ):
        dispute_ai.classify_dispute("I have not received my refund.")


def test_classify_dispute_invalid_response(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
) -> None:
    payload = classification_response(
        {
            "category": "invalid_category",
            "priority": "urgent",
            "reasoning": "Invalid classification.",
        }
    )

    mock_api_response(monkeypatch, payload)

    with pytest.raises(
        dispute_ai.DisputeAIError,
        match="Invalid AI classification response",
    ):
        dispute_ai.classify_dispute("I was charged an incorrect amount.")


def test_classify_dispute_incomplete_response(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
) -> None:
    mock_api_response(
        monkeypatch,
        {
            "status": "incomplete",
            "output": [],
        },
    )

    with pytest.raises(
        dispute_ai.DisputeAIError,
        match="AI classification did not complete",
    ):
        dispute_ai.classify_dispute("I did not receive the purchased service.")


def test_classify_dispute_missing_classification(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
) -> None:
    mock_api_response(
        monkeypatch,
        {
            "status": "completed",
            "output": [],
        },
    )

    with pytest.raises(
        dispute_ai.DisputeAIError,
        match="No classification returned by OpenAI",
    ):
        dispute_ai.classify_dispute("I was charged twice for the same purchase.")
