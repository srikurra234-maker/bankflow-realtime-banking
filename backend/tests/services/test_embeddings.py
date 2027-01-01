from unittest.mock import patch

import pytest

from app.core.config import settings
from app.services.embeddings import generate_embedding


@pytest.fixture
def _embedding_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "test-api-key")
    monkeypatch.setattr(settings, "OPENAI_EMBEDDING_DIMENSIONS", 1536)
    monkeypatch.setattr(
        settings,
        "OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-small",
    )


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_embedding_input(text: str) -> None:
    with pytest.raises(ValueError, match="Embedding input cannot be empty"):
        generate_embedding(text)


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "")

    with pytest.raises(RuntimeError, match="OpenAI API key is not configured"):
        generate_embedding("Unauthorized transaction")


def test_invalid_configured_dimensions(
    _embedding_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "OPENAI_EMBEDDING_DIMENSIONS", 768)

    with pytest.raises(
        ValueError,
        match="Embedding dimensions must match database schema",
    ):
        generate_embedding("Unauthorized transaction")


def test_generate_embedding_success(
    _embedding_settings: None,
) -> None:
    expected_embedding = [0.1] * 1536

    with patch("app.services.embeddings.OpenAI") as mock_openai:
        client = mock_openai.return_value
        response = client.embeddings.create.return_value
        response.data[0].embedding = expected_embedding

        result = generate_embedding("Unauthorized transaction")

        assert result == expected_embedding
        assert len(result) == 1536

        mock_openai.assert_called_once_with(
            api_key="test-api-key",
            timeout=30.0,
            max_retries=2,
        )

        client.embeddings.create.assert_called_once_with(
            model="text-embedding-3-small",
            input="Unauthorized transaction",
            dimensions=1536,
        )


def test_unexpected_embedding_dimensions(
    _embedding_settings: None,
) -> None:
    with patch("app.services.embeddings.OpenAI") as mock_openai:
        client = mock_openai.return_value
        response = client.embeddings.create.return_value
        response.data[0].embedding = [0.1] * 768

        with pytest.raises(
            ValueError,
            match="Unexpected embedding dimensions",
        ):
            generate_embedding("Unauthorized transaction")


def test_embedding_request_failure(
    _embedding_settings: None,
) -> None:
    with patch("app.services.embeddings.OpenAI") as mock_openai:
        client = mock_openai.return_value
        client.embeddings.create.side_effect = RuntimeError("Embedding request failed")

        with pytest.raises(RuntimeError, match="Embedding request failed"):
            generate_embedding("Unauthorized transaction")
