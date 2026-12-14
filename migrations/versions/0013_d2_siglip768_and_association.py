"""Add 768-dim SigLIP 2 pgvector HNSW columns and evidence association JSON for Gate D.2."""
from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector

revision = "0013_d2_siglip768_assoc"
down_revision = "0012_fg_runtime"
branch_labels = None
depends_on = None


def upgrade():
    db = op.get_bind()
    schema = db.scalar(sa.text("SELECT current_schema()"))
    inspector = sa.inspect(db)

    obs_cols = {col["name"] for col in inspector.get_columns("fg_observations", schema=schema)}
    if "evidence_json" not in obs_cols:
        op.add_column("fg_observations", sa.Column("evidence_json", sa.Text(), nullable=False, server_default="{}"))
    if "embedding_768" not in obs_cols:
        op.add_column("fg_observations", sa.Column("embedding_768", Vector(768), nullable=True))
        op.create_index(
            "ix_fg_observations_cosine_768",
            "fg_observations",
            ["embedding_768"],
            postgresql_using="hnsw",
            postgresql_ops={"embedding_768": "vector_cosine_ops"},
        )

    fr_cols = {col["name"] for col in inspector.get_columns("fg_frames", schema=schema)}
    if "embedding_768" not in fr_cols:
        op.add_column("fg_frames", sa.Column("embedding_768", Vector(768), nullable=True))
        op.create_index(
            "ix_fg_frames_cosine_768",
            "fg_frames",
            ["embedding_768"],
            postgresql_using="hnsw",
            postgresql_ops={"embedding_768": "vector_cosine_ops"},
        )


def downgrade():
    op.drop_index("ix_fg_frames_cosine_768", table_name="fg_frames")
    op.drop_column("fg_frames", "embedding_768")
    op.drop_index("ix_fg_observations_cosine_768", table_name="fg_observations")
    op.drop_column("fg_observations", "embedding_768")
    op.drop_column("fg_observations", "evidence_json")
