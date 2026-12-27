"""add transaction model

Revision ID: 80197ea4369f
Revises: a599729ba4ef
"""

import sqlalchemy as sa
import sqlmodel.sql.sqltypes
from alembic import op

revision = "80197ea4369f"
down_revision = "a599729ba4ef"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "transaction",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.Uuid(), nullable=False),
        sa.Column(
            "merchant_name",
            sqlmodel.sql.sqltypes.AutoString(length=255),
            nullable=False,
        ),
        sa.Column(
            "amount",
            sa.Numeric(precision=12, scale=2),
            nullable=False,
        ),
        sa.Column(
            "currency",
            sqlmodel.sql.sqltypes.AutoString(length=3),
            nullable=False,
        ),
        sa.Column(
            "transaction_type",
            sa.Enum("DEBIT", "CREDIT", name="transactiontype"),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.Enum(
                "PENDING",
                "COMPLETED",
                "FAILED",
                "REVERSED",
                name="transactionstatus",
            ),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sqlmodel.sql.sqltypes.UTCDateTime(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["customer_id"], ["user.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index(
        op.f("ix_transaction_customer_id"),
        "transaction",
        ["customer_id"],
        unique=False,
    )

    op.create_index(
        op.f("ix_transaction_status"),
        "transaction",
        ["status"],
        unique=False,
    )


def downgrade():
    op.drop_index(
        op.f("ix_transaction_status"),
        table_name="transaction",
    )
    op.drop_index(
        op.f("ix_transaction_customer_id"),
        table_name="transaction",
    )
    op.drop_table("transaction")

    sa.Enum(name="transactionstatus").drop(op.get_bind())
    sa.Enum(name="transactiontype").drop(op.get_bind())
