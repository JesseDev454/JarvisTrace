"""Add camera location and grouping metadata."""
from alembic import op
import sqlalchemy as sa

revision = "0007_camera_configuration"
down_revision = "0006_crop_search"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("app_cameras", sa.Column("location", sa.String(120)))
    op.add_column("app_cameras", sa.Column("camera_group", sa.String(120)))


def downgrade():
    op.drop_column("app_cameras", "camera_group")
    op.drop_column("app_cameras", "location")
