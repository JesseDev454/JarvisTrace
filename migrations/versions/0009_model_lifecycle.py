"""Fence successful publication at commit and preserve recorder notification time."""
from alembic import op
import sqlalchemy as sa

revision = '0009_model_lifecycle'
down_revision = '0008_continuous_processing'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('mediamtx_segment_events', sa.Column('notified_at', sa.DateTime(timezone=True)))
    op.execute("""CREATE FUNCTION verify_index_lease_at_commit() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        IF OLD.lease_until IS NULL OR OLD.lease_until <= clock_timestamp() THEN
            RAISE EXCEPTION 'Processing lease expired before commit' USING ERRCODE = '40001';
        END IF;
        RETURN NULL;
    END;
    $$""")
    op.execute("""CREATE CONSTRAINT TRIGGER indexing_job_lease_commit
        AFTER UPDATE ON indexing_jobs DEFERRABLE INITIALLY DEFERRED
        FOR EACH ROW WHEN (OLD.status = 'processing' AND NEW.status IN ('ready','partial'))
        EXECUTE FUNCTION verify_index_lease_at_commit()""")


def downgrade():
    raise RuntimeError('Back up the processing notification and lease audit data before downgrading')
