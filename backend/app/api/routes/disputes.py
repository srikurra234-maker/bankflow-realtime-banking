import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import select

from app.api.deps import (
    CurrentUser,
    SessionDep,
    get_current_active_superuser,
)
from app.models import (
    Dispute,
    DisputeCreate,
    DisputePublic,
    Transaction,
    TransactionStatus,
)
from app.services.dispute_ai import (
    DisputeClassification,
    classify_dispute,
)
from app.services.rag_investigation import (
    RAGInvestigationError,
    investigate_dispute,
)

router = APIRouter(prefix="/disputes", tags=["disputes"])


@router.post("/", response_model=DisputePublic, status_code=201)
def create_dispute(
    *,
    session: SessionDep,
    current_user: CurrentUser,
    dispute_in: DisputeCreate,
) -> Dispute:
    transaction = session.get(Transaction, dispute_in.transaction_id)

    if not transaction:
        raise HTTPException(
            status_code=404,
            detail="Transaction not found",
        )

    if transaction.customer_id != current_user.id:
        raise HTTPException(
            status_code=403,
            detail="Not enough permissions",
        )
    if transaction.status != TransactionStatus.COMPLETED:
        raise HTTPException(
            status_code=400,
            detail="Only completed transactions can be disputed",
        )

    if dispute_in.disputed_amount > transaction.amount:
        raise HTTPException(
            status_code=400,
            detail="Disputed amount exceeds transaction amount",
        )
    if dispute_in.currency != transaction.currency:
        raise HTTPException(
            status_code=400,
            detail="Dispute currency must match transaction currency",
        )

    existing_dispute = session.exec(
        select(Dispute).where(Dispute.transaction_id == dispute_in.transaction_id)
    ).first()

    if existing_dispute:
        raise HTTPException(
            status_code=409,
            detail="A dispute already exists for this transaction",
        )
    dispute = Dispute.model_validate(
        dispute_in,
        update={"customer_id": current_user.id},
    )

    session.add(dispute)
    session.commit()
    session.refresh(dispute)

    return dispute


@router.post(
    "/{dispute_id}/classify",
    response_model=DisputeClassification,
)
def classify_existing_dispute(
    *,
    session: SessionDep,
    current_user: CurrentUser,
    dispute_id: uuid.UUID,
) -> DisputeClassification:

    dispute = session.get(Dispute, dispute_id)

    if not dispute:
        raise HTTPException(
            status_code=404,
            detail="Dispute not found",
        )

    if dispute.customer_id != current_user.id:
        raise HTTPException(
            status_code=403,
            detail="Not enough permissions",
        )

    classification = classify_dispute(dispute.description)

    dispute.ai_category = classification.category
    dispute.ai_priority = classification.priority
    dispute.ai_reasoning = classification.reasoning
    dispute.ai_classified_at = datetime.now(UTC)
    dispute.updated_at = datetime.now(UTC)

    session.add(dispute)
    session.commit()
    session.refresh(dispute)

    return classification


@router.post(
    "/{dispute_id}/investigate",
    dependencies=[Depends(get_current_active_superuser)],
)
def investigate_existing_dispute(
    *,
    session: SessionDep,
    dispute_id: uuid.UUID,
) -> dict[str, object]:
    dispute = session.get(Dispute, dispute_id)

    if not dispute:
        raise HTTPException(
            status_code=404,
            detail="Dispute not found",
        )

    try:
        return investigate_dispute(
            session=session,
            description=dispute.description,
            top_k=3,
        )

    except RAGInvestigationError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI investigation is currently unavailable",
        ) from exc
