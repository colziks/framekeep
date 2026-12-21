"""Сцены, дубли, кадры, сравнения и замечания."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "scene",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("description", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "take",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("scene_id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(["scene_id"], ["scene.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_take_scene_id"), "take", ["scene_id"], unique=False)
    op.create_table(
        "frame",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("take_id", sa.Uuid(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("timecode_ms", sa.BigInteger(), nullable=True),
        sa.ForeignKeyConstraint(["take_id"], ["take.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_frame_take_id"), "frame", ["take_id"], unique=False)
    op.create_table(
        "comparison",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("reference_frame_id", sa.Uuid(), nullable=False),
        sa.Column("candidate_frame_id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("algo_version", sa.String(), nullable=True),
        sa.Column("alignment", postgresql.JSONB(none_as_null=True), nullable=True),
        sa.Column("coordinate_space", postgresql.JSONB(none_as_null=True), nullable=True),
        sa.Column("artifacts", postgresql.JSONB(none_as_null=True), nullable=True),
        sa.Column("error", postgresql.JSONB(none_as_null=True), nullable=True),
        sa.CheckConstraint("reference_frame_id <> candidate_frame_id", name="comparison_distinct_frames"),
        sa.ForeignKeyConstraint(["candidate_frame_id"], ["frame.id"]),
        sa.ForeignKeyConstraint(["reference_frame_id"], ["frame.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "finding",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("comparison_id", sa.Uuid(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("type", sa.String(), nullable=False),
        sa.Column("bbox_xywh", postgresql.JSONB(), nullable=False),
        sa.Column("score", sa.Double(), nullable=False),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("review_status", sa.String(), nullable=False),
        sa.Column("comment", sa.String(length=2000), nullable=True),
        sa.ForeignKeyConstraint(["comparison_id"], ["comparison.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("comparison_id", "position"),
    )


def downgrade() -> None:
    op.drop_table("finding")
    op.drop_table("comparison")
    op.drop_index(op.f("ix_frame_take_id"), table_name="frame")
    op.drop_table("frame")
    op.drop_index(op.f("ix_take_scene_id"), table_name="take")
    op.drop_table("take")
    op.drop_table("scene")
