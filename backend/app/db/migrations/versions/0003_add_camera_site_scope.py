"""Add site_id column to cameras for site-scoped camera/track/observation isolation.

Revision ID: 0003_add_camera_site_scope
Revises: 0002_add_cases_and_site_scope
Create Date: 2026-12-22
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0003_add_camera_site_scope"
down_revision = "0002_add_cases_and_site_scope"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("cameras") as batch_op:
        batch_op.add_column(
            sa.Column("site_id", sa.String(length=128), nullable=False, server_default="default")
        )
    op.create_index("ix_cameras_site_id", "cameras", ["site_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_cameras_site_id", table_name="cameras")
    with op.batch_alter_table("cameras") as batch_op:
        batch_op.drop_column("site_id")
