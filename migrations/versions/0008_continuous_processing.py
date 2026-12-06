"""Publish recording-local observations atomically with the processing result."""
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB
import sqlalchemy as sa

revision = '0008_continuous_processing'
down_revision = '0007_camera_configuration'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('app_recordings', sa.Column('observation_report', JSONB))
    for table, name in (
        ('app_recordings', 'app_recording_status'),
        ('indexing_jobs', 'indexing_job_status'),
    ):
        op.drop_constraint(name, table, type_='check')
        op.create_check_constraint(name, table, "status IN ('queued','processing','ready','partial','failed')")


def downgrade():
    raise RuntimeError('Back up observation reports before removing continuous processing metadata')
