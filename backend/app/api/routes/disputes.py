from fastapi import APIRouter, HTTPException
from sqlmodel import select

from app.api.deps import CurrentUser, SessionDep
from app.models import (
    Transaction,
    TransactionStatus,
    Dispute,
    DisputeCreate,
    DisputePublic,
)
router = APIRouter(prefix="/disputes", tags=["disputes"])
@router.post("/", response_model=DisputePublic, status_code=201)
def create_dispute(
    *,
    session: SessionDep,
    current_user: CurrentUser,
    dispute_in: DisputeCreate,
):
    transaction = session.get(
        Transaction, dispute_in.transaction_id
    )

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
        select(Dispute).where(
            Dispute.transaction_id == dispute_in.transaction_id
        )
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
