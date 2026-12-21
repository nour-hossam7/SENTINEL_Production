"""Add cases, case_events tables and user site-scoping column.

Revision ID: 0002_add_cases_and_site_scope
Revises: 0001_initial_sentinel_backend
Create Date: 2026-12-21
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0002_add_cases_and_site_scope"
down_revision = "0001_initial_sentinel_backend"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("users") as batch_op:
        batch_op.add_column(sa.Column("allowed_sites", sa.JSON(), nullable=True))

    op.create_table(
        "cases",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("case_id", sa.String(length=128), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("site_id", sa.String(length=128), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("priority", sa.String(length=32), nullable=False),
        sa.Column("assigned_to_id", sa.Integer(), nullable=True),
        sa.Column("created_by_id", sa.Integer(), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('open', 'in_review', 'closed', 'archived')",
            name="ck_cases_valid_case_status",
        ),
        sa.CheckConstraint(
            "priority IN ('low', 'medium', 'high', 'critical')",
            name="ck_cases_valid_case_priority",
        ),
        sa.ForeignKeyConstraint(["assigned_to_id"], ["users.id"], name="fk_cases_assigned_to_id_users", ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["created_by_id"], ["users.id"], name="fk_cases_created_by_id_users", ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id", name="pk_cases"),
        sa.UniqueConstraint("case_id", name="uq_cases_case_id"),
    )
    op.create_index("ix_cases_case_id", "cases", ["case_id"], unique=True)
    op.create_index("ix_cases_site_id", "cases", ["site_id"], unique=False)
    op.create_index("ix_cases_site_status", "cases", ["site_id", "status"], unique=False)
    op.create_index("ix_cases_assigned_to", "cases", ["assigned_to_id"], unique=False)

    op.create_table(
        "case_events",
        sa.Column("case_id", sa.String(length=128), nullable=False),
        sa.Column("event_id", sa.String(length=160), nullable=False),
        sa.Column("linked_by_id", sa.Integer(), nullable=True),
        sa.Column("linked_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["case_id"], ["cases.case_id"], name="fk_case_events_case_id_cases", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["event_id"], ["events.event_id"], name="fk_case_events_event_id_events", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["linked_by_id"], ["users.id"], name="fk_case_events_linked_by_id_users", ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("case_id", "event_id", name="pk_case_events"),
        sa.UniqueConstraint("case_id", "event_id", name="uq_case_events_case_event"),
    )
    op.create_index("ix_case_events_event_id", "case_events", ["event_id"], unique=False)


def downgrade() -> None:
    op.drop_table("case_events")
    op.drop_table("cases")
    with op.batch_alter_table("users") as batch_op:
        batch_op.drop_column("allowed_sites")
