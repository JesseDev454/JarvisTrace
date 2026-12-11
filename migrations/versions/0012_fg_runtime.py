"""Upgrade both published 0011 and interrupted development databases without replaying 0011."""
from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector

revision = "0012_fg_runtime"
down_revision = "0011_fine_grained_retrieval"
branch_labels = None
depends_on = None


def upgrade():
    db = op.get_bind()
    schema = db.scalar(sa.text("SELECT current_schema()"))
    inspector = sa.inspect(db)
    columns = {col["name"] for col in inspector.get_columns("fg_observations", schema=schema)}
    for col in (sa.Column("source_video_path", sa.Text(), nullable=False, server_default=""),
                sa.Column("duration_seconds", sa.Float(), nullable=False, server_default="0"),
                sa.Column("semantic_vec", sa.LargeBinary()), sa.Column("appearance_vec", sa.LargeBinary())):
        if col.name not in columns:
            op.add_column("fg_observations", col)
    if not inspector.has_table("fg_frames", schema=schema):
        _create_runtime_tables()
    for table in ("fg_frames", "fg_observations"):
        op.add_column(table, sa.Column("embedding_512", Vector(512)))
        op.create_index("ix_"+table+"_cosine", table, ["embedding_512"],
                        postgresql_using="hnsw", postgresql_ops={"embedding_512":"vector_cosine_ops"})


def _create_runtime_tables():
    op.create_table(
        "fg_frames",
        sa.Column("frame_id", sa.Text(), primary_key=True),
        sa.Column("camera_id", sa.Text(), nullable=False),
        sa.Column("video_id", sa.Text(), nullable=False),
        sa.Column("source_sha256", sa.Text(), nullable=False),
        sa.Column("source_video_path", sa.Text(), nullable=False, server_default=""),
        sa.Column("frame_idx", sa.Integer(), nullable=False),
        sa.Column("timestamp_seconds", sa.Float(), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=False, server_default="0"),
        sa.Column("frame_path", sa.Text(), nullable=False),
        sa.Column("tile_id", sa.Text(), nullable=False),
        sa.Column("tile_bbox_json", sa.Text(), nullable=False),
        sa.Column("semantic_model", sa.Text(), nullable=False),
        sa.Column("semantic_vec", sa.LargeBinary(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_fg_frames_camera_video_ts", "fg_frames", ["camera_id", "video_id", "timestamp_seconds"])

    op.create_table(
        "fg_track_histories",
        sa.Column("track_key", sa.Text(), primary_key=True),
        sa.Column("video_id", sa.Text(), nullable=False),
        sa.Column("camera_id", sa.Text(), nullable=False),
        sa.Column("track_id", sa.Integer(), nullable=False),
        sa.Column("category", sa.Text(), nullable=False),
        sa.Column("first_seen_seconds", sa.Float(), nullable=False),
        sa.Column("last_seen_seconds", sa.Float(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("history_json", sa.Text(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_fg_track_histories_video", "fg_track_histories", ["video_id"])

    op.create_table(
        "fg_inference_jobs",
        sa.Column("job_id", sa.Text(), primary_key=True),
        sa.Column("job_type", sa.Text(), nullable=False),
        sa.Column("video_id", sa.Text(), nullable=False, server_default=""),
        sa.Column("camera_id", sa.Text(), nullable=False, server_default=""),
        sa.Column("source_sha256", sa.Text(), nullable=False, server_default=""),
        sa.Column("status", sa.Text(), nullable=False, server_default="queued"),
        sa.Column("priority", sa.Integer(), nullable=False, server_default="10"),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="3"),
        sa.Column("lease_owner", sa.Text(), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("payload_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("result_json", sa.Text(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_fg_jobs_status_priority", "fg_inference_jobs", ["status", "priority", "created_at"])



def downgrade():
    op.drop_table("fg_inference_jobs")
    op.drop_table("fg_track_histories")
    op.drop_table("fg_frames")
    op.drop_index("ix_fg_observations_cosine",table_name="fg_observations")
    for name in ("embedding_512","semantic_vec","appearance_vec","duration_seconds","source_video_path"):
        op.drop_column("fg_observations",name)
