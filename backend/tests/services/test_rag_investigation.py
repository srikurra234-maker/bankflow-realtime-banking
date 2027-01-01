import json
from collections.abc import Mapping
from unittest.mock import Mock

import httpx
import pytest
from sqlmodel import Session

from app.core.config import settings
from app.services import rag_investigation

DESCRIPTION = "Customer reports an unauthorized debit card transaction."


@pytest.fixture
def configured_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        settings,
        "OPENAI_API_KEY",
        "test-key",
    )


@pytest.fixture
def mock_session() -> Session:
    return Mock(spec=Session)


@pytest.fixture
def mock_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> Mock:
    mock = Mock(
        return_value=[
            {
                "document_id": "test-document",
                "title": "Unauthorized Transaction Policy",
                "source": "synthetic-test",
                "version": "1.0",
                "chunk_index": 0,
                "content": "Review unauthorized transaction records.",
                "similarity_score": 0.85,
            }
        ]
    )

    monkeypatch.setattr(
        rag_investigation,
        "retrieve_policy_chunks",
        mock,
    )

    return mock


def mock_api_response(
    monkeypatch: pytest.MonkeyPatch,
    payload: Mapping[str, object],
    status_code: int = 200,
) -> Mock:
    response = httpx.Response(
        status_code=status_code,
        json=payload,
        request=httpx.Request(
            "POST",
            "https://api.openai.com/v1/responses",
        ),
    )

    mock_post = Mock(return_value=response)
    monkeypatch.setattr(
        httpx,
        "post",
        mock_post,
    )

    return mock_post


def investigation_response(
    reference_ids: list[int],
) -> dict[str, object]:
    return {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": json.dumps(
                            {
                                "summary": "Unauthorized transaction reported.",
                                "evidence_status": "insufficient",
                                "recommended_steps": [
                                    {
                                        "action": "Review transaction records.",
                                        "policy_reference_ids": reference_ids,
                                    }
                                ],
                                "required_evidence": ["Transaction records"],
                                "limitations": ["Human review is required."],
                            }
                        ),
                    }
                ],
            }
        ],
    }


def test_investigation_success(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
    mock_session: Session,
    mock_retrieval: Mock,
) -> None:
    mock_post = mock_api_response(
        monkeypatch,
        investigation_response([1]),
    )

    result = rag_investigation.investigate_dispute(
        session=mock_session,
        description=DESCRIPTION,
        top_k=3,
    )

    investigation = result["investigation"]
    assert isinstance(investigation, dict)
    assert investigation["evidence_status"] == "insufficient"
    assert len(investigation["recommended_steps"]) == 1
    references = result["policy_references"]
    assert isinstance(references, list)
    assert isinstance(references[0], dict)
    assert references[0]["reference_id"] == 1

    mock_retrieval.assert_called_once_with(
        session=mock_session,
        query=DESCRIPTION,
        top_k=3,
    )

    mock_post.assert_called_once()

    request_input = json.loads(mock_post.call_args.kwargs["json"]["input"])

    assert request_input["dispute_description"] == DESCRIPTION
    assert request_input["policy_references"][0]["reference_id"] == 1


def test_investigation_empty_description(
    mock_session: Session,
) -> None:
    with pytest.raises(
        rag_investigation.RAGInvestigationError,
        match="Dispute description cannot be empty",
    ):
        rag_investigation.investigate_dispute(
            session=mock_session,
            description="   ",
        )


def test_investigation_missing_api_key(
    monkeypatch: pytest.MonkeyPatch,
    mock_session: Session,
) -> None:
    monkeypatch.setattr(
        settings,
        "OPENAI_API_KEY",
        "",
    )

    with pytest.raises(
        rag_investigation.RAGInvestigationError,
        match="OpenAI API key is not configured",
    ):
        rag_investigation.investigate_dispute(
            session=mock_session,
            description=DESCRIPTION,
        )


def test_investigation_retrieval_failure(
    configured_api_key: None,  # noqa: ARG001
    mock_session: Session,
    mock_retrieval: Mock,
) -> None:
    mock_retrieval.side_effect = RuntimeError("Policy retrieval failed")

    with pytest.raises(
        rag_investigation.RAGInvestigationError,
        match="Unable to retrieve policy documents",
    ):
        rag_investigation.investigate_dispute(
            session=mock_session,
            description=DESCRIPTION,
        )


def test_investigation_no_policies(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
    mock_session: Session,
    mock_retrieval: Mock,
) -> None:
    mock_retrieval.return_value = []

    mock_post = Mock()
    monkeypatch.setattr(
        httpx,
        "post",
        mock_post,
    )

    result = rag_investigation.investigate_dispute(
        session=mock_session,
        description=DESCRIPTION,
    )

    investigation = result["investigation"]
    assert isinstance(investigation, dict)
    assert investigation["evidence_status"] == "insufficient"
    assert investigation["recommended_steps"] == []
    assert result["policy_references"] == []

    mock_post.assert_not_called()


@pytest.mark.parametrize(
    ("reference_ids", "error_message"),
    [
        (
            [99],
            "Investigation contains invalid policy references",
        ),
        (
            [],
            "Investigation step is missing policy references",
        ),
    ],
)
def test_investigation_invalid_references(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
    mock_session: Session,
    mock_retrieval: Mock,  # noqa: ARG001
    reference_ids: list[int],
    error_message: str,
) -> None:
    mock_api_response(
        monkeypatch,
        investigation_response(reference_ids),
    )

    with pytest.raises(
        rag_investigation.RAGInvestigationError,
        match=error_message,
    ):
        rag_investigation.investigate_dispute(
            session=mock_session,
            description=DESCRIPTION,
        )


@pytest.mark.parametrize(
    ("exception", "error_message"),
    [
        (
            httpx.ReadTimeout("Request timed out"),
            "AI investigation timed out",
        ),
        (
            httpx.ConnectError("Connection failed"),
            "Unable to connect to OpenAI",
        ),
    ],
)
def test_investigation_request_failure(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
    mock_session: Session,
    mock_retrieval: Mock,  # noqa: ARG001
    exception: httpx.RequestError,
    error_message: str,
) -> None:
    monkeypatch.setattr(
        httpx,
        "post",
        Mock(side_effect=exception),
    )

    with pytest.raises(
        rag_investigation.RAGInvestigationError,
        match=error_message,
    ):
        rag_investigation.investigate_dispute(
            session=mock_session,
            description=DESCRIPTION,
        )


def test_investigation_http_error(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
    mock_session: Session,
    mock_retrieval: Mock,  # noqa: ARG001
) -> None:
    mock_api_response(
        monkeypatch,
        {"error": "Service unavailable"},
        status_code=503,
    )

    with pytest.raises(
        rag_investigation.RAGInvestigationError,
        match="OpenAI returned HTTP 503",
    ):
        rag_investigation.investigate_dispute(
            session=mock_session,
            description=DESCRIPTION,
        )


def test_investigation_invalid_response(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
    mock_session: Session,
    mock_retrieval: Mock,  # noqa: ARG001
) -> None:
    payload = {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": json.dumps({"evidence_status": "invalid"}),
                    }
                ],
            }
        ],
    }

    mock_api_response(monkeypatch, payload)

    with pytest.raises(
        rag_investigation.RAGInvestigationError,
        match="Invalid AI investigation response",
    ):
        rag_investigation.investigate_dispute(
            session=mock_session,
            description=DESCRIPTION,
        )


@pytest.mark.parametrize(
    ("status", "error_message"),
    [
        (
            "incomplete",
            "AI investigation did not complete",
        ),
        (
            "completed",
            "No investigation returned by OpenAI",
        ),
    ],
)
def test_investigation_missing_output(
    monkeypatch: pytest.MonkeyPatch,
    configured_api_key: None,  # noqa: ARG001
    mock_session: Session,
    mock_retrieval: Mock,  # noqa: ARG001
    status: str,
    error_message: str,
) -> None:
    mock_api_response(
        monkeypatch,
        {
            "status": status,
            "output": [],
        },
    )

    with pytest.raises(
        rag_investigation.RAGInvestigationError,
        match=error_message,
    ):
        rag_investigation.investigate_dispute(
            session=mock_session,
            description=DESCRIPTION,
        )
