"""Add Routine Memory columns and index to analysis_jobs.

Revision ID: 0002_routine_memory
Revises: 0001_initial_schema
Create Date: 2026-12-27
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_routine_memory"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("analysis_jobs") as batch_op:
        batch_op.add_column(sa.Column("song_name", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("routine_key", sa.Text(), nullable=True))
        batch_op.add_column(
            sa.Column("take_number", sa.Integer(), nullable=False, server_default="1")
        )
        batch_op.add_column(sa.Column("previous_job_id", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("resolved_from_last_take_json", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("persistent_focus_areas_json", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("overlap_video_storage_key", sa.Text(), nullable=True))

    op.create_index(
        "idx_job_owner_routine",
        "analysis_jobs",
        ["owner_id", "routine_key", "take_number"],
    )


def downgrade() -> None:
    op.drop_index("idx_job_owner_routine", table_name="analysis_jobs")
    with op.batch_alter_table("analysis_jobs") as batch_op:
        batch_op.drop_column("overlap_video_storage_key")
        batch_op.drop_column("persistent_focus_areas_json")
        batch_op.drop_column("resolved_from_last_take_json")
        batch_op.drop_column("previous_job_id")
        batch_op.drop_column("take_number")
        batch_op.drop_column("routine_key")
        batch_op.drop_column("song_name")
