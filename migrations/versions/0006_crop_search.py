"""Store the workspace crop opt-in and completed evidence revision."""
from alembic import op
import sqlalchemy as sa

revision = '0006_crop_search'
down_revision = '0005_indexed_coverage_only'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'workspace_search_settings',
        sa.Column('singleton', sa.Boolean, primary_key=True),
        sa.Column('crop_search_enabled', sa.Boolean, nullable=False, server_default=sa.false()),
        sa.CheckConstraint('singleton', name='workspace_search_settings_singleton'),
    )
    op.execute('INSERT INTO workspace_search_settings (singleton) VALUES (true)')
    op.add_column('app_recordings', sa.Column('crop_revision', sa.Text))


def downgrade():
    op.drop_column('app_recordings', 'crop_revision')
    op.drop_table('workspace_search_settings')
