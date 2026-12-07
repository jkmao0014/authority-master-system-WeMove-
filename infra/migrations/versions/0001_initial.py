"""Initial MVP tables. Generic versioned resources, not the final normalized domain schema."""
from alembic import op
from wemove.db import Base
revision='0001'
down_revision=None
branch_labels=None
depends_on=None
def upgrade():Base.metadata.create_all(bind=op.get_bind())
def downgrade():Base.metadata.drop_all(bind=op.get_bind())
