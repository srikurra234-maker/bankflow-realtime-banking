import uuid
from decimal import Decimal
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.core.config import settings
from app.models import (
    Dispute,
    Transaction,
    TransactionStatus,
    TransactionType,
    User,
)
from app.services.dispute_ai import DisputeClassification


def create_test_transaction(
    db: Session,
    customer_id: uuid.UUID,
    status: TransactionStatus = TransactionStatus.COMPLETED,
) -> Transaction:
    transaction = Transaction(
        customer_id=customer_id,
        merchant_name="Test Merchant",
        amount=Decimal("100.00"),
        currency="USD",
        transaction_type=TransactionType.DEBIT,
        status=status,
    )
    db.add(transaction)
    db.commit()
    db.refresh(transaction)
    return transaction


def get_test_customer(db: Session) -> User:
    customer = db.exec(select(User).where(User.email == settings.EMAIL_TEST_USER)).one()
    return customer


def dispute_payload(transaction_id: uuid.UUID) -> dict[str, str]:
    return {
        "transaction_id": str(transaction_id),
        "description": "I do not recognize this transaction",
        "disputed_amount": "50.00",
        "currency": "USD",
    }


def test_create_dispute_success(
    client: TestClient,
    normal_user_token_headers: dict[str, str],
    db: Session,
) -> None:
    customer = get_test_customer(db)
    transaction = create_test_transaction(db, customer.id)

    response = client.post(
        f"{settings.API_V1_STR}/disputes/",
        headers=normal_user_token_headers,
        json=dispute_payload(transaction.id),
    )

    assert response.status_code == 201
    content = response.json()
    assert content["transaction_id"] == str(transaction.id)
    assert content["customer_id"] == str(customer.id)
    assert content["status"] == "submitted"
    assert "id" in content


def test_create_dispute_transaction_not_found(
    client: TestClient,
    normal_user_token_headers: dict[str, str],
) -> None:
    response = client.post(
        f"{settings.API_V1_STR}/disputes/",
        headers=normal_user_token_headers,
        json=dispute_payload(uuid.uuid4()),
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Transaction not found"


def test_create_dispute_not_enough_permissions(
    client: TestClient,
    normal_user_token_headers: dict[str, str],
    db: Session,
) -> None:
    owner = db.exec(select(User).where(User.email == settings.FIRST_SUPERUSER)).one()

    transaction = create_test_transaction(db, owner.id)

    response = client.post(
        f"{settings.API_V1_STR}/disputes/",
        headers=normal_user_token_headers,
        json=dispute_payload(transaction.id),
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Not enough permissions"


def test_create_dispute_pending_transaction(
    client: TestClient,
    normal_user_token_headers: dict[str, str],
    db: Session,
) -> None:
    customer = get_test_customer(db)
    transaction = create_test_transaction(db, customer.id, TransactionStatus.PENDING)

    response = client.post(
        f"{settings.API_V1_STR}/disputes/",
        headers=normal_user_token_headers,
        json=dispute_payload(transaction.id),
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only completed transactions can be disputed"


def test_create_dispute_amount_exceeds_transaction(
    client: TestClient,
    normal_user_token_headers: dict[str, str],
    db: Session,
) -> None:
    customer = get_test_customer(db)
    transaction = create_test_transaction(db, customer.id)

    data = dispute_payload(transaction.id)
    data["disputed_amount"] = "150.00"

    response = client.post(
        f"{settings.API_V1_STR}/disputes/",
        headers=normal_user_token_headers,
        json=data,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Disputed amount exceeds transaction amount"


def test_create_dispute_currency_mismatch(
    client: TestClient,
    normal_user_token_headers: dict[str, str],
    db: Session,
) -> None:
    customer = get_test_customer(db)
    transaction = create_test_transaction(db, customer.id)

    data = dispute_payload(transaction.id)
    data["currency"] = "EUR"

    response = client.post(
        f"{settings.API_V1_STR}/disputes/",
        headers=normal_user_token_headers,
        json=data,
    )

    assert response.status_code == 400
    assert (
        response.json()["detail"] == "Dispute currency must match transaction currency"
    )


def test_create_duplicate_dispute(
    client: TestClient,
    normal_user_token_headers: dict[str, str],
    db: Session,
) -> None:
    customer = get_test_customer(db)
    transaction = create_test_transaction(db, customer.id)

    data = dispute_payload(transaction.id)

    first_response = client.post(
        f"{settings.API_V1_STR}/disputes/",
        headers=normal_user_token_headers,
        json=data,
    )

    assert first_response.status_code == 201

    second_response = client.post(
        f"{settings.API_V1_STR}/disputes/",
        headers=normal_user_token_headers,
        json=data,
    )

    assert second_response.status_code == 409
    assert (
        second_response.json()["detail"]
        == "A dispute already exists for this transaction"
    )


def test_classify_dispute_success(
    client: TestClient,
    normal_user_token_headers: dict[str, str],
    db: Session,
) -> None:
    customer = get_test_customer(db)
    transaction = create_test_transaction(db, customer.id)

    create_response = client.post(
        f"{settings.API_V1_STR}/disputes/",
        headers=normal_user_token_headers,
        json=dispute_payload(transaction.id),
    )

    assert create_response.status_code == 201

    dispute_id = create_response.json()["id"]

    classification = DisputeClassification(
        category="unauthorized_transaction",
        priority="high",
        reasoning="Customer does not recognize the transaction.",
    )

    with patch(
        "app.api.routes.disputes.classify_dispute",
        return_value=classification,
    ) as mock_classifier:
        response = client.post(
            f"{settings.API_V1_STR}/disputes/{dispute_id}/classify",
            headers=normal_user_token_headers,
        )

        mock_classifier.assert_called_once_with("I do not recognize this transaction")

    assert response.status_code == 200
    assert response.json() == classification.model_dump()

    dispute = db.get(Dispute, uuid.UUID(dispute_id))

    assert dispute is not None

    db.refresh(dispute)

    assert dispute.ai_category == classification.category
    assert dispute.ai_priority == classification.priority
    assert dispute.ai_reasoning == classification.reasoning
    assert dispute.ai_classified_at is not None
