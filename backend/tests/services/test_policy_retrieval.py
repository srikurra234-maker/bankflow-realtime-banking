from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from sqlmodel import Session

from app.services.policy_retrieval import retrieve_policy_chunks


@pytest.mark.parametrize("query", ["", " ", "\n\t"])
def test_empty_search_query(query: str) -> None:
    session = MagicMock(spec=Session)

    with pytest.raises(ValueError, match="Search query cannot be empty"):
        retrieve_policy_chunks(session=session, query=query)

    session.exec.assert_not_called()


@pytest.mark.parametrize("top_k", [-1, 0, 21, 100])
def test_invalid_top_k(top_k: int) -> None:
    session = MagicMock(spec=Session)

    with pytest.raises(ValueError, match="top_k must be between 1 and 20"):
        retrieve_policy_chunks(
            session=session,
            query="Unauthorized transaction",
            top_k=top_k,
        )

    session.exec.assert_not_called()


def test_retrieve_policy_chunks_success() -> None:
    session = MagicMock(spec=Session)

    document = MagicMock()
    document.id = uuid4()
    document.title = "Unauthorized Transaction Policy"
    document.source = "Internal Banking Policy"
    document.version = "1.0"

    chunk = MagicMock()
    chunk.chunk_index = 0
    chunk.content = "Investigate unauthorized transactions."

    session.exec.return_value.all.return_value = [(chunk, document, 0.1)]

    with patch(
        "app.services.policy_retrieval.generate_embedding",
        return_value=[0.1] * 1536,
    ) as mock_embedding:
        result = retrieve_policy_chunks(
            session=session,
            query="Unauthorized transaction",
            top_k=5,
        )

    assert len(result) == 1
    assert result[0]["document_id"] == str(document.id)
    assert result[0]["title"] == document.title
    assert result[0]["source"] == document.source
    assert result[0]["version"] == document.version
    assert result[0]["chunk_index"] == 0
    assert result[0]["content"] == chunk.content
    assert result[0]["similarity_score"] == pytest.approx(0.9)

    mock_embedding.assert_called_once_with("Unauthorized transaction")
    session.exec.assert_called_once()


def test_retrieve_multiple_policy_chunks() -> None:
    session = MagicMock(spec=Session)

    document = MagicMock()
    document.id = uuid4()
    document.title = "Dispute Investigation Policy"
    document.source = "Internal Banking Policy"
    document.version = "1.0"

    first_chunk = MagicMock()
    first_chunk.chunk_index = 0
    first_chunk.content = "Review transaction history."

    second_chunk = MagicMock()
    second_chunk.chunk_index = 1
    second_chunk.content = "Collect supporting evidence."

    session.exec.return_value.all.return_value = [
        (first_chunk, document, 0.05),
        (second_chunk, document, 0.25),
    ]

    with patch(
        "app.services.policy_retrieval.generate_embedding",
        return_value=[0.1] * 1536,
    ):
        result = retrieve_policy_chunks(
            session=session,
            query="Dispute investigation",
            top_k=2,
        )

    assert len(result) == 2
    assert result[0]["chunk_index"] == 0
    assert result[1]["chunk_index"] == 1
    assert result[0]["similarity_score"] == pytest.approx(0.95)
    assert result[1]["similarity_score"] == pytest.approx(0.75)


def test_retrieve_no_policy_chunks() -> None:
    session = MagicMock(spec=Session)
    session.exec.return_value.all.return_value = []

    with patch(
        "app.services.policy_retrieval.generate_embedding",
        return_value=[0.1] * 1536,
    ):
        result = retrieve_policy_chunks(
            session=session,
            query="Unknown policy",
        )

    assert result == []


def test_retrieval_embedding_failure() -> None:
    session = MagicMock(spec=Session)

    with (
        patch(
            "app.services.policy_retrieval.generate_embedding",
            side_effect=RuntimeError("Embedding generation failed"),
        ),
        pytest.raises(RuntimeError, match="Embedding generation failed"),
    ):
        retrieve_policy_chunks(
            session=session,
            query="Transaction dispute",
        )

    session.exec.assert_not_called()


def test_retrieval_database_failure() -> None:
    session = MagicMock(spec=Session)
    session.exec.side_effect = RuntimeError("Database query failed")

    with (
        patch(
            "app.services.policy_retrieval.generate_embedding",
            return_value=[0.1] * 1536,
        ),
        pytest.raises(RuntimeError, match="Database query failed"),
    ):
        retrieve_policy_chunks(
            session=session,
            query="Transaction dispute",
        )

    session.exec.assert_called_once()
