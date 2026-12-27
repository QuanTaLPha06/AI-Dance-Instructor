"""Add song_start_s and song_end_s timestamp columns for beat-grid fallback.

Revision ID: 0003_song_timestamps
Revises: 0002_routine_memory
Create Date: 2026-12-27
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0003_song_timestamps"
down_revision = "0002_routine_memory"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("analysis_jobs") as batch_op:
        batch_op.add_column(sa.Column("song_start_s", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("song_end_s", sa.Float(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("analysis_jobs") as batch_op:
        batch_op.drop_column("song_end_s")
        batch_op.drop_column("song_start_s")
