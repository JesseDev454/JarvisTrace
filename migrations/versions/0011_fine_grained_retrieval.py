"""Fine-grained portable object observations, frame fallbacks, tracks, durable jobs, and audit logs.

Revision ID: 0011_fine_grained_retrieval
Revises: 0010_protected_derivatives
Create Date: 2026-12-11
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0011_fine_grained_retrieval"
down_revision = "0010_protected_derivatives"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "fg_observations",
        sa.Column("observation_id", sa.Text(), primary_key=True),
        sa.Column("camera_id", sa.Text(), nullable=False),
        sa.Column("video_id", sa.Text(), nullable=False),
        sa.Column("source_sha256", sa.Text(), nullable=False),
        sa.Column("source_video_path", sa.Text(), nullable=False, server_default=""),
        sa.Column("frame_idx", sa.Integer(), nullable=False),
        sa.Column("timestamp_seconds", sa.Float(), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=False, server_default="0"),
        sa.Column("track_id", sa.Integer(), nullable=False),
        sa.Column("category", sa.Text(), nullable=False),
        sa.Column("detector_confidence", sa.Float(), nullable=False),
        sa.Column("detector_model", sa.Text(), nullable=False),
        sa.Column("bbox_json", sa.Text(), nullable=False),
        sa.Column("crop_path", sa.Text(), nullable=False),
        sa.Column("mask_ref", sa.Text(), nullable=True),
        sa.Column("quality_json", sa.Text(), nullable=False),
        sa.Column("attributes_json", sa.Text(), nullable=False),
        sa.Column("ocr_flat_text", sa.Text(), nullable=False, server_default=""),
        sa.Column("ocr_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("spatial_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("semantic_model", sa.Text(), nullable=False, server_default=""),
        sa.Column("semantic_vec", sa.LargeBinary(), nullable=True),
        sa.Column("appearance_model", sa.Text(), nullable=False, server_default=""),
        sa.Column("appearance_vec", sa.LargeBinary(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_fg_observations_camera_video_ts", "fg_observations", ["camera_id", "video_id", "timestamp_seconds"])
    op.create_index("ix_fg_observations_category", "fg_observations", ["category"])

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
        "fg_track_events",
        sa.Column("event_id", sa.Text(), primary_key=True),
        sa.Column("camera_id", sa.Text(), nullable=False),
        sa.Column("video_id", sa.Text(), nullable=False),
        sa.Column("track_id", sa.Integer(), nullable=False),
        sa.Column("category", sa.Text(), nullable=False),
        sa.Column("event_type", sa.Text(), nullable=False),
        sa.Column("start_seconds", sa.Float(), nullable=False),
        sa.Column("end_seconds", sa.Float(), nullable=False),
        sa.Column("displacement_px", sa.Float(), nullable=False, server_default="0"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0"),
        sa.Column("uncertainty_note", sa.Text(), nullable=False, server_default=""),
    )
    op.create_index("ix_fg_track_events_video_type", "fg_track_events", ["video_id", "event_type"])

    op.create_table(
        "fg_security_audit_logs",
        sa.Column("audit_id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("occurred_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("actor_user_id", sa.Text(), nullable=True),
        sa.Column("actor_role", sa.Text(), nullable=True),
        sa.Column("action", sa.Text(), nullable=False),
        sa.Column("resource_scope", sa.Text(), nullable=False, server_default=""),
        sa.Column("outcome", sa.Text(), nullable=False),
        sa.Column("detail_json", sa.Text(), nullable=False, server_default="{}"),
    )
    op.create_index("ix_fg_audit_occurred", "fg_security_audit_logs", ["occurred_at"])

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


def downgrade() -> None:
    op.drop_index("ix_fg_jobs_status_priority", table_name="fg_inference_jobs")
    op.drop_table("fg_inference_jobs")
    op.drop_index("ix_fg_audit_occurred", table_name="fg_security_audit_logs")
    op.drop_table("fg_security_audit_logs")
    op.drop_index("ix_fg_track_events_video_type", table_name="fg_track_events")
    op.drop_table("fg_track_events")
    op.drop_index("ix_fg_track_histories_video", table_name="fg_track_histories")
    op.drop_table("fg_track_histories")
    op.drop_index("ix_fg_frames_camera_video_ts", table_name="fg_frames")
    op.drop_table("fg_frames")
    op.drop_index("ix_fg_observations_category", table_name="fg_observations")
    op.drop_index("ix_fg_observations_camera_video_ts", table_name="fg_observations")
    op.drop_table("fg_observations")
