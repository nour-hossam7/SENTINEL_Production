"""Initial SENTINEL Person 3 backend schema.

Revision ID: 0001_initial_sentinel_backend
Revises:
Create Date: 2026-12-21
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0001_initial_sentinel_backend"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "permissions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("description", sa.String(length=255), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_permissions"),
        sa.UniqueConstraint("name", name="uq_permissions_name"),
    )
    op.create_index("ix_permissions_name", "permissions", ["name"], unique=True)

    op.create_table(
        "roles",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=64), nullable=False),
        sa.Column("description", sa.String(length=255), nullable=False),
        sa.Column("is_system", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_roles"),
        sa.UniqueConstraint("name", name="uq_roles_name"),
    )
    op.create_index("ix_roles_name", "roles", ["name"], unique=True)

    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("username", sa.String(length=64), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("full_name", sa.String(length=150), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("is_verified", sa.Boolean(), nullable=False),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("failed_login_attempts", sa.Integer(), nullable=False),
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("mfa_enabled", sa.Boolean(), nullable=False),
        sa.Column("mfa_secret_encrypted", sa.String(length=512), nullable=True),
        sa.Column("mfa_recovery_hashes", sa.JSON(), nullable=True),
        sa.Column("oidc_provider", sa.String(length=64), nullable=True),
        sa.Column("oidc_subject", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_users"),
        sa.UniqueConstraint("username", name="uq_users_username"),
        sa.UniqueConstraint("email", name="uq_users_email"),
    )
    op.create_index("ix_users_username", "users", ["username"], unique=True)
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    op.create_table(
        "user_roles",
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("role_id", sa.Integer(), nullable=False),
        sa.Column("assigned_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name="fk_user_roles_user_id_users", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["role_id"], ["roles.id"], name="fk_user_roles_role_id_roles", ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("user_id", "role_id", name="pk_user_roles"),
        sa.UniqueConstraint("user_id", "role_id", name="uq_user_roles_user_role"),
    )
    op.create_index("ix_user_roles_role_id", "user_roles", ["role_id"], unique=False)

    op.create_table(
        "role_permissions",
        sa.Column("role_id", sa.Integer(), nullable=False),
        sa.Column("permission_id", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["role_id"], ["roles.id"], name="fk_role_permissions_role_id_roles", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["permission_id"], ["permissions.id"], name="fk_role_permissions_permission_id_permissions", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("role_id", "permission_id", name="pk_role_permissions"),
        sa.UniqueConstraint("role_id", "permission_id", name="uq_role_permissions_role_perm"),
    )
    op.create_index("ix_role_permissions_permission_id", "role_permissions", ["permission_id"], unique=False)

    op.create_table(
        "refresh_token_sessions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("token_jti", sa.String(length=64), nullable=False),
        sa.Column("token_hash", sa.String(length=128), nullable=False),
        sa.Column("token_family_id", sa.String(length=64), nullable=False),
        sa.Column("replaced_by_jti", sa.String(length=64), nullable=True),
        sa.Column("is_revoked", sa.Boolean(), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("user_agent", sa.String(length=255), nullable=True),
        sa.Column("ip_address", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name="fk_refresh_token_sessions_user_id_users", ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name="pk_refresh_token_sessions"),
        sa.UniqueConstraint("token_jti", name="uq_refresh_token_sessions_token_jti"),
        sa.UniqueConstraint("token_hash", name="uq_refresh_token_sessions_token_hash"),
    )
    op.create_index("ix_refresh_token_sessions_user_id", "refresh_token_sessions", ["user_id"], unique=False)
    op.create_index("ix_refresh_token_sessions_token_jti", "refresh_token_sessions", ["token_jti"], unique=True)
    op.create_index("ix_refresh_sessions_user_active", "refresh_token_sessions", ["user_id", "is_revoked"], unique=False)
    op.create_index("ix_refresh_sessions_family_id", "refresh_token_sessions", ["token_family_id"], unique=False)

    op.create_table(
        "password_reset_tokens",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("token_hash", sa.String(length=128), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name="fk_password_reset_tokens_user_id_users", ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name="pk_password_reset_tokens"),
        sa.UniqueConstraint("token_hash", name="uq_password_reset_tokens_token_hash"),
    )
    op.create_index("ix_password_reset_tokens_user_id", "password_reset_tokens", ["user_id"], unique=False)
    op.create_index("ix_password_reset_tokens_token_hash", "password_reset_tokens", ["token_hash"], unique=True)

    op.create_table(
        "cameras",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("camera_id", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("location", sa.String(length=255), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("configuration", sa.JSON(), nullable=False),
        sa.Column("health_snapshot", sa.JSON(), nullable=True),
        sa.Column("clock_sync_verified", sa.Boolean(), nullable=False),
        sa.Column("clock_uncertainty_ms", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_cameras"),
        sa.UniqueConstraint("camera_id", name="uq_cameras_camera_id"),
    )
    op.create_index("ix_cameras_camera_id", "cameras", ["camera_id"], unique=True)
    op.create_index("ix_cameras_status", "cameras", ["status"], unique=False)

    op.create_table(
        "track_segments",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("segment_id", sa.String(length=160), nullable=False),
        sa.Column("camera_id", sa.String(length=128), nullable=False),
        sa.Column("tracker_epoch", sa.Integer(), nullable=False),
        sa.Column("local_track_id", sa.Integer(), nullable=False),
        sa.Column("start_sec", sa.Float(), nullable=False),
        sa.Column("end_sec", sa.Float(), nullable=False),
        sa.Column("start_at", sa.String(length=64), nullable=True),
        sa.Column("end_at", sa.String(length=64), nullable=True),
        sa.Column("coverage_state", sa.String(length=32), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("samples", sa.Integer(), nullable=False),
        sa.Column("mean_conf", sa.Float(), nullable=False),
        sa.Column("clock_uncertainty_ms", sa.Float(), nullable=True),
        sa.Column("provisional_global_id", sa.String(length=64), nullable=True),
        sa.Column("identity_verified", sa.Boolean(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_track_segments"),
        sa.UniqueConstraint("segment_id", name="uq_track_segments_segment_id"),
    )
    op.create_index("ix_track_segments_segment_id", "track_segments", ["segment_id"], unique=True)
    op.create_index("ix_track_segments_camera_id", "track_segments", ["camera_id"], unique=False)
    op.create_index("ix_track_segments_provisional_global_id", "track_segments", ["provisional_global_id"], unique=False)
    op.create_index("ix_track_segments_scope", "track_segments", ["camera_id", "tracker_epoch", "local_track_id"], unique=False)
    op.create_index("ix_track_segments_camera_time", "track_segments", ["camera_id", "start_sec", "end_sec"], unique=False)

    op.create_table(
        "tracking_observations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("camera_id", sa.String(length=128), nullable=False),
        sa.Column("frame_id", sa.Integer(), nullable=False),
        sa.Column("frame_timestamp", sa.Float(), nullable=False),
        sa.Column("timestamp_source", sa.String(length=64), nullable=False),
        sa.Column("timestamp_uncertainty_ms", sa.Float(), nullable=True),
        sa.Column("local_track_id", sa.Integer(), nullable=False),
        sa.Column("tracker_epoch", sa.Integer(), nullable=False),
        sa.Column("track_segment_id", sa.String(length=160), nullable=False),
        sa.Column("bbox_x1", sa.Float(), nullable=False),
        sa.Column("bbox_y1", sa.Float(), nullable=False),
        sa.Column("bbox_x2", sa.Float(), nullable=False),
        sa.Column("bbox_y2", sa.Float(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("camera_health_state", sa.String(length=32), nullable=False),
        sa.Column("coverage_gap_active", sa.Boolean(), nullable=False),
        sa.Column("media_timestamp", sa.Float(), nullable=True),
        sa.Column("frame_width", sa.Integer(), nullable=True),
        sa.Column("frame_height", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["track_segment_id"],
            ["track_segments.segment_id"],
            name="fk_tracking_observations_track_segment_id_track_segments",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_tracking_observations"),
        sa.UniqueConstraint(
            "camera_id",
            "tracker_epoch",
            "frame_id",
            "local_track_id",
            "track_segment_id",
            name="uq_obs_camera_epoch_frame_track_segment",
        ),
    )
    op.create_index("ix_tracking_observations_camera_id", "tracking_observations", ["camera_id"], unique=False)
    op.create_index("ix_tracking_observations_frame_timestamp", "tracking_observations", ["frame_timestamp"], unique=False)
    op.create_index("ix_tracking_observations_track_segment_id", "tracking_observations", ["track_segment_id"], unique=False)
    op.create_index(
        "ix_obs_camera_epoch_track",
        "tracking_observations",
        ["camera_id", "tracker_epoch", "local_track_id"],
        unique=False,
    )
    op.create_index("ix_obs_segment_time", "tracking_observations", ["track_segment_id", "frame_timestamp"], unique=False)

    op.create_table(
        "events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("event_id", sa.String(length=160), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("rule_id", sa.String(length=128), nullable=False),
        sa.Column("rule_version", sa.String(length=64), nullable=False),
        sa.Column("site_id", sa.String(length=128), nullable=False),
        sa.Column("camera_id", sa.String(length=128), nullable=False),
        sa.Column("zone_id", sa.String(length=128), nullable=True),
        sa.Column("segment_id", sa.String(length=160), nullable=True),
        sa.Column("observed_interval", sa.JSON(), nullable=False),
        sa.Column("confirmed_intervals", sa.JSON(), nullable=False),
        sa.Column("missing_intervals", sa.JSON(), nullable=False),
        sa.Column("uncertain_boundaries", sa.Boolean(), nullable=False),
        sa.Column("duration_sec", sa.Float(), nullable=True),
        sa.Column("event_confidence", sa.Float(), nullable=True),
        sa.Column("quality_state", sa.String(length=32), nullable=False),
        sa.Column("clock_uncertainty_ms", sa.Float(), nullable=True),
        sa.Column("coverage_gaps", sa.JSON(), nullable=False),
        sa.Column("related_candidate_links", sa.JSON(), nullable=False),
        sa.Column("detection_source", sa.String(length=64), nullable=False),
        sa.Column("event_status", sa.String(length=32), nullable=False),
        sa.Column("severity", sa.String(length=32), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("review_state", sa.String(length=32), nullable=False),
        sa.Column("identity_verified", sa.Boolean(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("source_created_at", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "review_state IN ('pending', 'confirmed', 'rejected', 'uncertain')",
            name="ck_events_valid_review_state",
        ),
        sa.CheckConstraint(
            "quality_state IN ('valid', 'degraded', 'partial', 'unavailable')",
            name="ck_events_valid_quality_state",
        ),
        sa.CheckConstraint(
            "event_status IN ('active', 'closed', 'incomplete')",
            name="ck_events_valid_event_status",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_events"),
        sa.UniqueConstraint("event_id", name="uq_events_event_id"),
    )
    op.create_index("ix_events_event_id", "events", ["event_id"], unique=True)
    op.create_index("ix_events_event_type", "events", ["event_type"], unique=False)
    op.create_index("ix_events_camera_id", "events", ["camera_id"], unique=False)
    op.create_index("ix_events_segment_id", "events", ["segment_id"], unique=False)
    op.create_index("ix_events_camera_type_created", "events", ["camera_id", "event_type", "created_at"], unique=False)
    op.create_index("ix_events_review_state", "events", ["review_state"], unique=False)
    op.create_index("ix_events_zone_id", "events", ["zone_id"], unique=False)

    op.create_table(
        "evidence",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("evidence_id", sa.String(length=128), nullable=False),
        sa.Column("event_id", sa.String(length=160), nullable=True),
        sa.Column("camera_id", sa.String(length=128), nullable=False),
        sa.Column("storage_key", sa.String(length=512), nullable=False),
        sa.Column("clip_interval", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("content_type", sa.String(length=64), nullable=False),
        sa.Column("expires_at", sa.String(length=64), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('available', 'pending', 'unavailable', 'expired')",
            name="ck_evidence_valid_evidence_status",
        ),
        sa.ForeignKeyConstraint(["event_id"], ["events.event_id"], name="fk_evidence_event_id_events", ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name="pk_evidence"),
        sa.UniqueConstraint("evidence_id", name="uq_evidence_evidence_id"),
    )
    op.create_index("ix_evidence_evidence_id", "evidence", ["evidence_id"], unique=True)
    op.create_index("ix_evidence_camera_id", "evidence", ["camera_id"], unique=False)
    op.create_index("ix_evidence_event_id", "evidence", ["event_id"], unique=False)
    op.create_index("ix_evidence_camera_status", "evidence", ["camera_id", "status"], unique=False)

    op.create_table(
        "review_records",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("event_id", sa.String(length=160), nullable=False),
        sa.Column("reviewer_id", sa.Integer(), nullable=True),
        sa.Column("reviewer_username", sa.String(length=64), nullable=False),
        sa.Column("previous_state", sa.String(length=32), nullable=False),
        sa.Column("new_state", sa.String(length=32), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("identity_verified_set", sa.Boolean(), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "new_state IN ('pending', 'confirmed', 'rejected', 'uncertain')",
            name="ck_review_records_valid_review_record_state",
        ),
        sa.ForeignKeyConstraint(["event_id"], ["events.event_id"], name="fk_review_records_event_id_events", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["reviewer_id"], ["users.id"], name="fk_review_records_reviewer_id_users", ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id", name="pk_review_records"),
    )
    op.create_index("ix_review_records_event_id", "review_records", ["event_id"], unique=False)
    op.create_index("ix_review_records_reviewer_id", "review_records", ["reviewer_id"], unique=False)
    op.create_index("ix_review_records_event_time", "review_records", ["event_id", "reviewed_at"], unique=False)

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("actor_id", sa.Integer(), nullable=True),
        sa.Column("actor_username", sa.String(length=64), nullable=False),
        sa.Column("action", sa.String(length=100), nullable=False),
        sa.Column("resource_type", sa.String(length=64), nullable=False),
        sa.Column("resource_id", sa.String(length=160), nullable=True),
        sa.Column("result", sa.String(length=32), nullable=False),
        sa.Column("correlation_id", sa.String(length=64), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["actor_id"], ["users.id"], name="fk_audit_logs_actor_id_users", ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id", name="pk_audit_logs"),
    )
    op.create_index("ix_audit_logs_actor_id", "audit_logs", ["actor_id"], unique=False)
    op.create_index("ix_audit_logs_action", "audit_logs", ["action"], unique=False)
    op.create_index("ix_audit_logs_created_at", "audit_logs", ["created_at"], unique=False)
    op.create_index("ix_audit_logs_action_created", "audit_logs", ["action", "created_at"], unique=False)
    op.create_index("ix_audit_logs_resource", "audit_logs", ["resource_type", "resource_id"], unique=False)
    op.create_index("ix_audit_logs_correlation", "audit_logs", ["correlation_id"], unique=False)

    op.create_table(
        "outbox_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("idempotency_key", sa.String(length=192), nullable=False),
        sa.Column("aggregate_type", sa.String(length=64), nullable=False),
        sa.Column("aggregate_id", sa.String(length=160), nullable=False),
        sa.Column("event_type", sa.String(length=100), nullable=False),
        sa.Column("payload_json", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("max_attempts", sa.Integer(), nullable=False),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("correlation_id", sa.String(length=64), nullable=False),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('pending', 'processing', 'delivered', 'failed', 'dead_letter')",
            name="ck_outbox_events_valid_outbox_status",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_outbox_events"),
        sa.UniqueConstraint("idempotency_key", name="uq_outbox_events_idempotency_key"),
    )
    op.create_index("ix_outbox_events_idempotency_key", "outbox_events", ["idempotency_key"], unique=True)
    op.create_index("ix_outbox_status_next_attempt", "outbox_events", ["status", "next_attempt_at"], unique=False)
    op.create_index("ix_outbox_aggregate", "outbox_events", ["aggregate_type", "aggregate_id"], unique=False)


def downgrade() -> None:
    op.drop_table("outbox_events")
    op.drop_table("audit_logs")
    op.drop_table("review_records")
    op.drop_table("evidence")
    op.drop_table("events")
    op.drop_table("tracking_observations")
    op.drop_table("track_segments")
    op.drop_table("cameras")
    op.drop_table("password_reset_tokens")
    op.drop_table("refresh_token_sessions")
    op.drop_table("role_permissions")
    op.drop_table("user_roles")
    op.drop_table("users")
    op.drop_table("roles")
    op.drop_table("permissions")
