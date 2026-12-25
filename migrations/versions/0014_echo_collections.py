"""Private clip references, independent of source retention."""
from alembic import op

revision = "0014_echo_collections"
down_revision = "0013_d2_siglip768_assoc"
branch_labels = depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE echo_collections (
            owner text NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
            id uuid NOT NULL,
            name text NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 100),
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY(owner, id)
        )
    """)
    # No recording FK or hold. Removal of footage leaves a non-playable reference.
    op.execute("""
        CREATE TABLE echo_clips (
            owner text NOT NULL,
            collection_id uuid NOT NULL,
            id uuid NOT NULL,
            video_id text NOT NULL,
            media_id text NOT NULL,
            camera_id text NOT NULL,
            start_ms bigint NOT NULL CHECK (start_ms >= 0),
            end_ms bigint NOT NULL CHECK (end_ms > start_ms),
            note text NOT NULL CHECK (length(note) <= 2000),
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY(owner, id),
            FOREIGN KEY(owner, collection_id) REFERENCES echo_collections(owner, id) ON DELETE CASCADE
        )
    """)
    op.create_index("echo_clip_folder", "echo_clips", ["owner","collection_id","created_at"])


def downgrade():
    op.drop_table("echo_clips")
    op.drop_table("echo_collections")
