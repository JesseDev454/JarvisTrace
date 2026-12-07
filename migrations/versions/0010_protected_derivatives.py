"""Keep verified derivative bytes and provenance in the publication transaction."""
from alembic import op

revision = '0010_protected_derivatives'
down_revision = '0009_model_lifecycle'
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""CREATE TABLE protected_derivatives (
        video_id text NOT NULL REFERENCES video_recordings(video_id) ON DELETE CASCADE,
        camera_id text NOT NULL,
        source_sha256 text NOT NULL CHECK (source_sha256 ~ '^[0-9a-f]{64}$'),
        kind text NOT NULL CHECK (kind IN ('timeline','poster','crop')),
        slot text NOT NULL CHECK (length(slot) <= 120),
        revision text NOT NULL,
        presentation_seconds double precision NOT NULL CHECK (presentation_seconds >= 0
            AND presentation_seconds < 'Infinity'::float8),
        observation jsonb,
        body_sha256 text NOT NULL CHECK (body_sha256 ~ '^[0-9a-f]{64}$'),
        body bytea NOT NULL CHECK (octet_length(body) BETWEEN 1 AND 262144),
        PRIMARY KEY (video_id, kind, slot),
        CHECK ((kind = 'crop') = (observation IS NOT NULL))
    )""")
    op.execute("""CREATE INDEX protected_derivatives_timeline
        ON protected_derivatives (video_id, presentation_seconds) WHERE kind = 'timeline'""")


def downgrade():
    op.drop_table('protected_derivatives')
