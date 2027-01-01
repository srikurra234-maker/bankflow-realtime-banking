"""enable pgvector extension

Revision ID: e8e70b436970
Revises: b3cad7f34683
Create Date: 2026-12-31 16:44:24.274553

"""

from alembic import op

# revision identifiers, used by Alembic.
revision = "e8e70b436970"
down_revision = "b3cad7f34683"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade():
    op.execute("DROP EXTENSION IF EXISTS vector")
