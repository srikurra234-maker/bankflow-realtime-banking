from unittest.mock import MagicMock, patch

import pytest
from sqlmodel import Session

from app.models import PolicyChunk, PolicyDocument
from app.services.policy_ingestion import ingest_policy_document


@pytest.fixture
def mock_session() -> MagicMock:
    return MagicMock(spec=Session)


@pytest.mark.parametrize(
    ("title", "source", "version", "content", "error"),
    [
        (
            "",
            "Internal Policy",
            "1.0",
            "Dispute investigation policy",
            "Policy title cannot be empty",
        ),
        (
            "Dispute Policy",
            "",
            "1.0",
            "Dispute investigation policy",
            "Policy source cannot be empty",
        ),
        (
            "Dispute Policy",
            "Internal Policy",
            "",
            "Dispute investigation policy",
            "Policy version cannot be empty",
        ),
        (
            "Dispute Policy",
            "Internal Policy",
            "1.0",
            "   ",
            "Policy content cannot be empty",
        ),
    ],
)
def test_invalid_policy_input(
    mock_session: MagicMock,
    title: str,
    source: str,
    version: str,
    content: str,
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        ingest_policy_document(
            session=mock_session,
            title=title,
            source=source,
            version=version,
            content=content,
        )

    mock_session.add.assert_not_called()
    mock_session.commit.assert_not_called()


def test_ingest_policy_success(mock_session: MagicMock) -> None:
    embedding = [0.1] * 1536
    content = "Investigate unauthorized transactions."

    with patch(
        "app.services.policy_ingestion.generate_embedding",
        return_value=embedding,
    ) as mock_embedding:
        result = ingest_policy_document(
            session=mock_session,
            title=" Dispute Policy ",
            source=" Internal Policy ",
            version=" 1.0 ",
            content=content,
        )

    assert isinstance(result, PolicyDocument)
    assert result.title == "Dispute Policy"
    assert result.source == "Internal Policy"
    assert result.version == "1.0"
    assert result.content == content

    mock_embedding.assert_called_once_with(content)
    assert mock_session.add.call_count == 2

    chunk = mock_session.add.call_args_list[1].args[0]

    assert isinstance(chunk, PolicyChunk)
    assert chunk.document_id == result.id
    assert chunk.chunk_index == 0
    assert chunk.content == content
    assert list(chunk.embedding) == embedding

    mock_session.flush.assert_called_once()
    mock_session.commit.assert_called_once()
    mock_session.refresh.assert_called_once_with(result)
    mock_session.rollback.assert_not_called()


def test_ingest_multiple_chunks(mock_session: MagicMock) -> None:
    content = " ".join(f"word{i}" for i in range(350))
    embedding = [0.1] * 1536

    with patch(
        "app.services.policy_ingestion.generate_embedding",
        return_value=embedding,
    ) as mock_embedding:
        result = ingest_policy_document(
            session=mock_session,
            title="Dispute Policy",
            source="Internal Policy",
            version="1.0",
            content=content,
        )

    assert mock_embedding.call_count == 2
    assert mock_session.add.call_count == 3

    chunks = [call.args[0] for call in mock_session.add.call_args_list[1:]]

    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert all(chunk.document_id == result.id for chunk in chunks)

    first_words = chunks[0].content.split()
    second_words = chunks[1].content.split()

    assert len(first_words) == 200
    assert len(second_words) == 190
    assert first_words[-40:] == second_words[:40]

    mock_session.commit.assert_called_once()


def test_ingestion_embedding_failure(
    mock_session: MagicMock,
) -> None:
    with (
        patch(
            "app.services.policy_ingestion.generate_embedding",
            side_effect=RuntimeError("Embedding generation failed"),
        ),
        pytest.raises(
            RuntimeError,
            match="Embedding generation failed",
        ),
    ):
        ingest_policy_document(
            session=mock_session,
            title="Dispute Policy",
            source="Internal Policy",
            version="1.0",
            content="Investigate unauthorized transactions.",
        )

    mock_session.add.assert_not_called()
    mock_session.commit.assert_not_called()


def test_ingestion_database_failure(
    mock_session: MagicMock,
) -> None:
    mock_session.commit.side_effect = RuntimeError("Database commit failed")

    with (
        patch(
            "app.services.policy_ingestion.generate_embedding",
            return_value=[0.1] * 1536,
        ),
        pytest.raises(
            RuntimeError,
            match="Database commit failed",
        ),
    ):
        ingest_policy_document(
            session=mock_session,
            title="Dispute Policy",
            source="Internal Policy",
            version="1.0",
            content="Investigate unauthorized transactions.",
        )

    mock_session.rollback.assert_called_once()
    mock_session.refresh.assert_not_called()
